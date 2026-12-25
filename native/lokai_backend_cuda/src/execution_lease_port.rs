//! Backend-owned CUDA submission leases and physical completion boundaries.
//!
//! Model code may enqueue a chain of kernels before one completion event. This
//! owner keeps both kernel-temporary leases and every device allocation read by
//! that chain alive until the event is physically complete.

use crate::completion_queue::{
    CudaCompletionQueue, CudaCompletionQueueError, CudaEventRuntime, CudaRecordError,
};
use crate::execution::{
    CudaCompletion, CudaCompletionScope, CudaExecutionStage, CudaLifecycleAttribution,
    CudaSubmission,
};
use std::fmt;

#[derive(Debug)]
pub struct CudaExecutionLeaseBundle<L, D> {
    work_leases: Vec<L>,
    dependencies: Vec<D>,
}

impl<L, D> CudaExecutionLeaseBundle<L, D> {
    pub fn work_lease_count(&self) -> usize {
        self.work_leases.len()
    }

    pub fn dependency_count(&self) -> usize {
        self.dependencies.len()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaExecutionLeasePortCounters {
    pub submissions_recorded: u64,
    pub completions_retired: u64,
    pub work_leases_retained: u64,
    pub work_lease_peak: usize,
    pub dependencies_retained: u64,
    pub dependency_peak: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CudaExecutionLeasePortError {
    SubmissionIdentityOverflow,
    EmptyWorkLeaseSet,
    PendingWorkWithoutCompletion(usize),
    Queue(String),
}

impl fmt::Display for CudaExecutionLeasePortError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CudaExecutionLeasePortError {}

/// Physical lifecycle owner for one model execution session.
///
/// Field order is intentional. The event queue synchronizes and releases its
/// bundles before any still-unsubmitted lease or dependency can be dropped.
pub struct CudaExecutionLeasePort<R, L, D>
where
    R: CudaEventRuntime,
{
    queue: CudaCompletionQueue<R, CudaExecutionLeaseBundle<L, D>>,
    pending_work_leases: Vec<L>,
    pending_dependencies: Vec<D>,
    next_submission_id: u64,
    counters: CudaExecutionLeasePortCounters,
}

impl<R, L, D> CudaExecutionLeasePort<R, L, D>
where
    R: CudaEventRuntime,
{
    pub fn new(runtime: R) -> Self {
        Self {
            queue: CudaCompletionQueue::new(runtime),
            pending_work_leases: Vec::new(),
            pending_dependencies: Vec::new(),
            next_submission_id: 1,
            counters: CudaExecutionLeasePortCounters::default(),
        }
    }

    pub fn next_submission(
        &mut self,
        token_ordinal: u64,
        block_ordinal: u32,
        group_ordinal: u32,
        priority: u16,
        stage: CudaExecutionStage,
        completion_scope: CudaCompletionScope,
        source_bytes: u64,
        device_bytes: u64,
    ) -> Result<(CudaSubmission, CudaCompletion), CudaExecutionLeasePortError> {
        let submission_id = self.next_submission_id;
        self.next_submission_id = self
            .next_submission_id
            .checked_add(1)
            .ok_or(CudaExecutionLeasePortError::SubmissionIdentityOverflow)?;
        Ok((
            CudaSubmission {
                submission_id,
                token_ordinal,
                block_ordinal,
                group_ordinal,
                priority,
                stage,
                completion_scope,
                source: None,
                source_demands: Vec::new(),
                source_demand_block_counts: Vec::new(),
            },
            CudaCompletion {
                submission_id,
                ok: true,
                source_bytes,
                device_bytes,
                source_cache_hit: None,
                completion_event_id: None,
                attribution: CudaLifecycleAttribution::default(),
            },
        ))
    }

    pub fn retain_work_lease(&mut self, lease: L) {
        self.pending_work_leases.push(lease);
        self.counters.work_leases_retained = self.counters.work_leases_retained.saturating_add(1);
        self.counters.work_lease_peak = self
            .counters
            .work_lease_peak
            .max(self.pending_work_leases.len());
    }

    pub fn retain_dependency(&mut self, dependency: D) {
        self.pending_dependencies.push(dependency);
        self.counters.dependencies_retained = self.counters.dependencies_retained.saturating_add(1);
        self.counters.dependency_peak = self
            .counters
            .dependency_peak
            .max(self.pending_dependencies.len());
    }

    pub fn record_pending_completion(
        &mut self,
        submission: &CudaSubmission,
        stream_identity: u64,
        label: &str,
        completion: CudaCompletion,
    ) -> Result<u64, CudaRecordError<CudaExecutionLeaseBundle<L, D>>> {
        if self.pending_work_leases.is_empty() {
            return Err(CudaRecordError {
                error: CudaCompletionQueueError::Runtime(
                    CudaExecutionLeasePortError::EmptyWorkLeaseSet.to_string(),
                ),
                lease: Some(CudaExecutionLeaseBundle {
                    work_leases: Vec::new(),
                    dependencies: std::mem::take(&mut self.pending_dependencies),
                }),
            });
        }
        let bundle = CudaExecutionLeaseBundle {
            work_leases: std::mem::take(&mut self.pending_work_leases),
            dependencies: std::mem::take(&mut self.pending_dependencies),
        };
        let event_id = self.queue.record_after_submission_with_lease(
            submission,
            stream_identity,
            label,
            completion,
            bundle,
        )?;
        self.counters.submissions_recorded = self.counters.submissions_recorded.saturating_add(1);
        Ok(event_id)
    }

    pub fn poll_completions(&mut self) -> Result<Vec<CudaCompletion>, CudaExecutionLeasePortError> {
        let mut completions = Vec::new();
        while let Some(completion) = self.queue.poll_next().map_err(queue_error)? {
            completions.push(completion);
        }
        self.counters.completions_retired = self
            .counters
            .completions_retired
            .saturating_add(completions.len() as u64);
        Ok(completions)
    }

    pub fn synchronize_boundary(&mut self) -> Result<usize, CudaExecutionLeasePortError> {
        if !self.pending_work_leases.is_empty() {
            return Err(CudaExecutionLeasePortError::PendingWorkWithoutCompletion(
                self.pending_work_leases.len(),
            ));
        }
        let pending = self.queue.pending_count();
        self.queue.synchronize_and_clear().map_err(queue_error)?;
        self.counters.completions_retired = self
            .counters
            .completions_retired
            .saturating_add(pending as u64);
        Ok(pending)
    }

    pub fn pending_work_lease_count(&self) -> usize {
        self.pending_work_leases.len()
    }

    pub fn pending_dependency_count(&self) -> usize {
        self.pending_dependencies.len()
    }

    pub fn pending_completion_count(&self) -> usize {
        self.queue.pending_count()
    }

    pub fn next_submission_id(&self) -> u64 {
        self.next_submission_id
    }

    pub fn counters(&self) -> CudaExecutionLeasePortCounters {
        self.counters
    }
}

fn queue_error(error: CudaCompletionQueueError) -> CudaExecutionLeasePortError {
    CudaExecutionLeasePortError::Queue(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::completion_queue::RecordedCudaEvent;
    use std::collections::BTreeMap;
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    };

    #[derive(Default)]
    struct Runtime {
        next: u64,
        ready: BTreeMap<u64, bool>,
        synchronized: Arc<AtomicBool>,
    }

    impl CudaEventRuntime for Runtime {
        type Event = u64;
        type Error = &'static str;

        fn record_after_submission(
            &mut self,
            _stream_identity: u64,
            _label: &str,
        ) -> Result<RecordedCudaEvent<Self::Event>, Self::Error> {
            self.next += 1;
            self.ready.insert(self.next, false);
            Ok(RecordedCudaEvent {
                identity: self.next,
                event: self.next,
            })
        }

        fn query(&mut self, event: &Self::Event) -> Result<bool, Self::Error> {
            self.ready.get(event).copied().ok_or("unknown")
        }

        fn synchronize(&mut self, event: &Self::Event) -> Result<(), Self::Error> {
            *self.ready.get_mut(event).ok_or("unknown")? = true;
            self.synchronized.store(true, Ordering::SeqCst);
            Ok(())
        }
    }

    #[derive(Debug)]
    struct GuardedDrop {
        drops: Arc<AtomicUsize>,
        synchronized: Arc<AtomicBool>,
    }

    impl Drop for GuardedDrop {
        fn drop(&mut self) {
            assert!(self.synchronized.load(Ordering::SeqCst));
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn one_physical_event_owns_work_and_dependencies() {
        let runtime = Runtime::default();
        let synchronized = Arc::clone(&runtime.synchronized);
        let work_drops = Arc::new(AtomicUsize::new(0));
        let dependency_drops = Arc::new(AtomicUsize::new(0));
        let mut port = CudaExecutionLeasePort::new(runtime);
        port.retain_work_lease(GuardedDrop {
            drops: Arc::clone(&work_drops),
            synchronized: Arc::clone(&synchronized),
        });
        port.retain_dependency(GuardedDrop {
            drops: Arc::clone(&dependency_drops),
            synchronized: Arc::clone(&synchronized),
        });
        let (submission, completion) = port
            .next_submission(
                3,
                7,
                0,
                7,
                CudaExecutionStage::ModelBlockBody,
                CudaCompletionScope::Node,
                0,
                4096,
            )
            .unwrap();
        port.record_pending_completion(&submission, 1, "token.3", completion)
            .unwrap();

        assert_eq!(work_drops.load(Ordering::SeqCst), 0);
        assert_eq!(dependency_drops.load(Ordering::SeqCst), 0);
        assert_eq!(port.pending_work_lease_count(), 0);
        assert_eq!(port.pending_dependency_count(), 0);
        assert_eq!(port.pending_completion_count(), 1);

        assert_eq!(port.synchronize_boundary().unwrap(), 1);
        assert_eq!(work_drops.load(Ordering::SeqCst), 1);
        assert_eq!(dependency_drops.load(Ordering::SeqCst), 1);
        assert_eq!(port.counters().submissions_recorded, 1);
        assert_eq!(port.counters().completions_retired, 1);
    }

    #[test]
    fn boundary_fails_closed_when_work_has_no_event() {
        let synchronized = Arc::new(AtomicBool::new(true));
        let drops = Arc::new(AtomicUsize::new(0));
        let mut port =
            CudaExecutionLeasePort::<Runtime, GuardedDrop, GuardedDrop>::new(Runtime::default());
        port.retain_work_lease(GuardedDrop {
            drops,
            synchronized,
        });
        assert_eq!(
            port.synchronize_boundary(),
            Err(CudaExecutionLeasePortError::PendingWorkWithoutCompletion(1))
        );
    }
}
