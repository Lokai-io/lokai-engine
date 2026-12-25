//! Backend-owned physical CUDA completion lifecycle.
//!
//! A completion enters this queue only after the runtime records an event on
//! the stream that owns the submitted work. Polling can retire any ready event
//! out of order; synchronization is reserved for the scheduler's wait path.

use crate::execution::{CudaCompletion, CudaSubmission};
use std::collections::{BTreeSet, VecDeque};
use std::fmt;

#[derive(Debug)]
pub struct RecordedCudaEvent<E> {
    pub identity: u64,
    pub event: E,
}

pub trait CudaEventRuntime {
    type Event;
    type Error: fmt::Display;

    /// Record an event after the caller has enqueued the associated work.
    fn record_after_submission(
        &mut self,
        stream_identity: u64,
        label: &str,
    ) -> Result<RecordedCudaEvent<Self::Event>, Self::Error>;

    fn query(&mut self, event: &Self::Event) -> Result<bool, Self::Error>;
    fn synchronize(&mut self, event: &Self::Event) -> Result<(), Self::Error>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CudaCompletionQueueError {
    InvalidStreamIdentity,
    EmptyLabel,
    SubmissionIdentityMismatch { expected: u64, actual: u64 },
    InvalidEventIdentity,
    DuplicateEventIdentity(u64),
    EmptyQueue,
    Runtime(String),
}

impl fmt::Display for CudaCompletionQueueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CudaCompletionQueueError {}

struct PendingCompletion<E, L> {
    completion: CudaCompletion,
    event: E,
    lease: Option<L>,
}

/// Failure to transfer a submitted work lease into the completion queue.
///
/// A returned lease is still owned by the caller. If CUDA event recording or
/// synchronization failed after device work was submitted, the lease is
/// deliberately leaked and this field is `None`; releasing possibly-live
/// device resources would be less safe than retaining them.
#[derive(Debug)]
pub struct CudaRecordError<L> {
    pub error: CudaCompletionQueueError,
    pub lease: Option<L>,
}

pub struct CudaCompletionQueue<R, L = ()>
where
    R: CudaEventRuntime,
{
    runtime: Option<R>,
    pending: VecDeque<PendingCompletion<R::Event, L>>,
    live_event_identities: BTreeSet<u64>,
}

impl<R, L> CudaCompletionQueue<R, L>
where
    R: CudaEventRuntime,
{
    pub fn new(runtime: R) -> Self {
        Self {
            runtime: Some(runtime),
            pending: VecDeque::new(),
            live_event_identities: BTreeSet::new(),
        }
    }

    pub fn runtime(&self) -> &R {
        self.runtime
            .as_ref()
            .expect("completion queue runtime was already removed")
    }

    pub fn runtime_mut(&mut self) -> &mut R {
        self.runtime
            .as_mut()
            .expect("completion queue runtime was already removed")
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    pub fn record_after_submission_with_lease(
        &mut self,
        submission: &CudaSubmission,
        stream_identity: u64,
        label: &str,
        mut completion: CudaCompletion,
        lease: L,
    ) -> Result<u64, CudaRecordError<L>> {
        if stream_identity == 0 {
            return Err(record_error(
                CudaCompletionQueueError::InvalidStreamIdentity,
                lease,
            ));
        }
        if label.trim().is_empty() {
            return Err(record_error(CudaCompletionQueueError::EmptyLabel, lease));
        }
        if completion.submission_id != submission.submission_id {
            return Err(record_error(
                CudaCompletionQueueError::SubmissionIdentityMismatch {
                    expected: submission.submission_id,
                    actual: completion.submission_id,
                },
                lease,
            ));
        }
        let recorded = match self
            .runtime_mut()
            .record_after_submission(stream_identity, label)
        {
            Ok(recorded) => recorded,
            Err(error) => {
                std::mem::forget(lease);
                return Err(CudaRecordError {
                    error: CudaCompletionQueueError::Runtime(error.to_string()),
                    lease: None,
                });
            }
        };
        if recorded.identity == 0 {
            return Err(self.retire_rejected_event(
                recorded.event,
                CudaCompletionQueueError::InvalidEventIdentity,
                lease,
            ));
        }
        if !self.live_event_identities.insert(recorded.identity) {
            return Err(self.retire_rejected_event(
                recorded.event,
                CudaCompletionQueueError::DuplicateEventIdentity(recorded.identity),
                lease,
            ));
        }
        completion.completion_event_id = Some(recorded.identity);
        self.pending.push_back(PendingCompletion {
            completion,
            event: recorded.event,
            lease: Some(lease),
        });
        Ok(recorded.identity)
    }

    /// Return any physically complete entry without synchronizing the stream.
    pub fn poll_next(&mut self) -> Result<Option<CudaCompletion>, CudaCompletionQueueError> {
        let mut ready_index = None;
        let runtime = self
            .runtime
            .as_mut()
            .expect("completion queue runtime was already removed");
        for (index, pending) in self.pending.iter().enumerate() {
            let ready = runtime
                .query(&pending.event)
                .map_err(|error| CudaCompletionQueueError::Runtime(error.to_string()))?;
            if ready {
                ready_index = Some(index);
                break;
            }
        }
        let Some(index) = ready_index else {
            return Ok(None);
        };
        Ok(Some(self.remove(index)))
    }

    /// Wait for one physical completion only after polling every pending event.
    pub fn wait_next(&mut self) -> Result<CudaCompletion, CudaCompletionQueueError> {
        if let Some(completion) = self.poll_next()? {
            return Ok(completion);
        }
        let pending = self
            .pending
            .front()
            .ok_or(CudaCompletionQueueError::EmptyQueue)?;
        self.runtime
            .as_mut()
            .expect("completion queue runtime was already removed")
            .synchronize(&pending.event)
            .map_err(|error| CudaCompletionQueueError::Runtime(error.to_string()))?;
        Ok(self.remove(0))
    }

    /// Drain physical work before releasing event-backed resources.
    pub fn synchronize_and_clear(&mut self) -> Result<(), CudaCompletionQueueError> {
        while let Some(pending) = self.pending.front() {
            self.runtime
                .as_mut()
                .expect("completion queue runtime was already removed")
                .synchronize(&pending.event)
                .map_err(|error| CudaCompletionQueueError::Runtime(error.to_string()))?;
            self.remove(0);
        }
        Ok(())
    }

    pub fn into_runtime(mut self) -> Result<R, CudaCompletionQueueError> {
        self.synchronize_and_clear()?;
        Ok(self
            .runtime
            .take()
            .expect("completion queue runtime was already removed"))
    }

    fn remove(&mut self, index: usize) -> CudaCompletion {
        let pending = self
            .pending
            .remove(index)
            .expect("completion index came from the pending queue");
        if let Some(identity) = pending.completion.completion_event_id {
            self.live_event_identities.remove(&identity);
        }
        drop(pending.lease);
        pending.completion
    }

    fn retire_rejected_event(
        &mut self,
        event: R::Event,
        error: CudaCompletionQueueError,
        lease: L,
    ) -> CudaRecordError<L> {
        match self.runtime_mut().synchronize(&event) {
            Ok(()) => record_error(error, lease),
            Err(sync_error) => {
                std::mem::forget(lease);
                CudaRecordError {
                    error: CudaCompletionQueueError::Runtime(format!(
                        "{error}; rejected_event_sync_failed:{sync_error}"
                    )),
                    lease: None,
                }
            }
        }
    }
}

impl<R> CudaCompletionQueue<R, ()>
where
    R: CudaEventRuntime,
{
    pub fn record_after_submission(
        &mut self,
        submission: &CudaSubmission,
        stream_identity: u64,
        label: &str,
        completion: CudaCompletion,
    ) -> Result<u64, CudaCompletionQueueError> {
        self.record_after_submission_with_lease(submission, stream_identity, label, completion, ())
            .map_err(|failure| failure.error)
    }
}

impl<R, L> Drop for CudaCompletionQueue<R, L>
where
    R: CudaEventRuntime,
{
    fn drop(&mut self) {
        let Some(runtime) = self.runtime.as_mut() else {
            return;
        };
        while let Some(mut pending) = self.pending.pop_front() {
            if runtime.synchronize(&pending.event).is_err() {
                if let Some(lease) = pending.lease.take() {
                    std::mem::forget(lease);
                }
            }
        }
        self.live_event_identities.clear();
    }
}

fn record_error<L>(error: CudaCompletionQueueError, lease: L) -> CudaRecordError<L> {
    CudaRecordError {
        error,
        lease: Some(lease),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::{CudaExecutionStage, CudaLifecycleAttribution, CudaSubmission};
    use std::collections::BTreeMap;
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    };

    #[derive(Default)]
    struct Runtime {
        next_identity: u64,
        ready: BTreeMap<u64, bool>,
        synchronize_count: usize,
        synchronized_signal: Option<Arc<AtomicBool>>,
        fail_record: bool,
        fail_synchronize: bool,
    }

    impl CudaEventRuntime for Runtime {
        type Event = u64;
        type Error = &'static str;

        fn record_after_submission(
            &mut self,
            _stream_identity: u64,
            _label: &str,
        ) -> Result<RecordedCudaEvent<Self::Event>, Self::Error> {
            if self.fail_record {
                return Err("record_failed");
            }
            self.next_identity += 1;
            let identity = self.next_identity;
            self.ready.insert(identity, false);
            Ok(RecordedCudaEvent {
                identity,
                event: identity,
            })
        }

        fn query(&mut self, event: &Self::Event) -> Result<bool, Self::Error> {
            self.ready.get(event).copied().ok_or("unknown_event")
        }

        fn synchronize(&mut self, event: &Self::Event) -> Result<(), Self::Error> {
            self.synchronize_count += 1;
            if self.fail_synchronize {
                return Err("synchronize_failed");
            }
            *self.ready.get_mut(event).ok_or("unknown_event")? = true;
            if let Some(signal) = &self.synchronized_signal {
                signal.store(true, Ordering::SeqCst);
            }
            Ok(())
        }
    }

    #[derive(Debug)]
    struct Lease {
        drops: Arc<AtomicUsize>,
        synchronized: Option<Arc<AtomicBool>>,
    }

    impl Lease {
        fn tracked(drops: &Arc<AtomicUsize>) -> Self {
            Self {
                drops: Arc::clone(drops),
                synchronized: None,
            }
        }
    }

    impl Drop for Lease {
        fn drop(&mut self) {
            if let Some(synchronized) = &self.synchronized {
                assert!(
                    synchronized.load(Ordering::SeqCst),
                    "completion lease released before its event synchronized"
                );
            }
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn submission(id: u64) -> CudaSubmission {
        CudaSubmission {
            submission_id: id,
            token_ordinal: 0,
            block_ordinal: 0,
            group_ordinal: 0,
            priority: 0,
            stage: CudaExecutionStage::ModelBlockBody,
            completion_scope: crate::execution::CudaCompletionScope::Node,
            source: None,
            source_demands: Vec::new(),
            source_demand_block_counts: Vec::new(),
        }
    }

    fn completion(id: u64) -> CudaCompletion {
        CudaCompletion {
            submission_id: id,
            ok: true,
            source_bytes: 0,
            device_bytes: 64,
            source_cache_hit: None,
            completion_event_id: None,
            attribution: CudaLifecycleAttribution::default(),
        }
    }

    #[test]
    fn poll_retires_ready_work_out_of_order_without_a_fence() {
        let mut queue = CudaCompletionQueue::new(Runtime::default());
        queue
            .record_after_submission(&submission(7), 1, "block.0", completion(7))
            .unwrap();
        let second_event = queue
            .record_after_submission(&submission(8), 2, "block.1", completion(8))
            .unwrap();
        queue.runtime_mut().ready.insert(second_event, true);

        let ready = queue.poll_next().unwrap().unwrap();

        assert_eq!(ready.submission_id, 8);
        assert_eq!(ready.completion_event_id, Some(second_event));
        assert_eq!(queue.pending_count(), 1);
        assert_eq!(queue.runtime().synchronize_count, 0);
    }

    #[test]
    fn wait_polls_before_synchronizing_and_drains_exactly_one_event() {
        let mut queue = CudaCompletionQueue::new(Runtime::default());
        let event = queue
            .record_after_submission(&submission(7), 1, "block.0", completion(7))
            .unwrap();

        let ready = queue.wait_next().unwrap();

        assert_eq!(ready.completion_event_id, Some(event));
        assert_eq!(queue.runtime().synchronize_count, 1);
        assert_eq!(queue.pending_count(), 0);
    }

    #[test]
    fn invalid_identity_never_enters_the_pending_queue() {
        let mut queue = CudaCompletionQueue::new(Runtime::default());
        assert_eq!(
            queue.record_after_submission(&submission(7), 0, "block.0", completion(7)),
            Err(CudaCompletionQueueError::InvalidStreamIdentity)
        );
        assert_eq!(queue.pending_count(), 0);
    }

    #[test]
    fn lease_remains_live_until_its_physical_event_is_ready() {
        let drops = Arc::new(AtomicUsize::new(0));
        let mut queue = CudaCompletionQueue::new(Runtime::default());
        let event = queue
            .record_after_submission_with_lease(
                &submission(7),
                1,
                "block.0",
                completion(7),
                Lease::tracked(&drops),
            )
            .unwrap();

        assert!(queue.poll_next().unwrap().is_none());
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        queue.runtime_mut().ready.insert(event, true);
        assert_eq!(queue.poll_next().unwrap().unwrap().submission_id, 7);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn out_of_order_completion_releases_only_the_matching_lease() {
        let first_drops = Arc::new(AtomicUsize::new(0));
        let second_drops = Arc::new(AtomicUsize::new(0));
        let mut queue = CudaCompletionQueue::new(Runtime::default());
        queue
            .record_after_submission_with_lease(
                &submission(7),
                1,
                "block.0",
                completion(7),
                Lease::tracked(&first_drops),
            )
            .unwrap();
        let second_event = queue
            .record_after_submission_with_lease(
                &submission(8),
                1,
                "block.1",
                completion(8),
                Lease::tracked(&second_drops),
            )
            .unwrap();
        queue.runtime_mut().ready.insert(second_event, true);

        assert_eq!(queue.poll_next().unwrap().unwrap().submission_id, 8);
        assert_eq!(first_drops.load(Ordering::SeqCst), 0);
        assert_eq!(second_drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn dropping_queue_synchronizes_before_releasing_live_lease() {
        let drops = Arc::new(AtomicUsize::new(0));
        let synchronized = Arc::new(AtomicBool::new(false));
        let runtime = Runtime {
            synchronized_signal: Some(Arc::clone(&synchronized)),
            ..Default::default()
        };
        let mut queue = CudaCompletionQueue::new(runtime);
        queue
            .record_after_submission_with_lease(
                &submission(7),
                1,
                "block.0",
                completion(7),
                Lease {
                    drops: Arc::clone(&drops),
                    synchronized: Some(Arc::clone(&synchronized)),
                },
            )
            .unwrap();

        drop(queue);

        assert!(synchronized.load(Ordering::SeqCst));
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn synchronization_failure_leaks_instead_of_releasing_live_resources() {
        let drops = Arc::new(AtomicUsize::new(0));
        let runtime = Runtime {
            fail_synchronize: true,
            ..Default::default()
        };
        let mut queue = CudaCompletionQueue::new(runtime);
        queue
            .record_after_submission_with_lease(
                &submission(7),
                1,
                "block.0",
                completion(7),
                Lease::tracked(&drops),
            )
            .unwrap();

        drop(queue);

        assert_eq!(drops.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn event_record_failure_leaks_instead_of_releasing_submitted_resources() {
        let drops = Arc::new(AtomicUsize::new(0));
        let runtime = Runtime {
            fail_record: true,
            ..Default::default()
        };
        let mut queue = CudaCompletionQueue::new(runtime);
        let failure = queue
            .record_after_submission_with_lease(
                &submission(7),
                1,
                "block.0",
                completion(7),
                Lease::tracked(&drops),
            )
            .unwrap_err();

        assert_eq!(
            failure.error,
            CudaCompletionQueueError::Runtime("record_failed".to_string())
        );
        assert!(failure.lease.is_none());
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        assert_eq!(queue.pending_count(), 0);
    }
}
