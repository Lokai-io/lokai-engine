//! Model-owned CUDA source and device lifecycle for one Qwen/Bonsai session.

use crate::Qwen35RuntimeActivation;
use lokai_backend_cuda::exact_device_source::{
    CudaExactDeviceSourceStage, CudaExactDeviceSourceView,
};
use lokai_backend_cuda::exact_source_pipeline::{
    CudaExactSourceIsland, CudaExactSourcePipeline, CudaExactSourcePipelineLimits,
    CudaExactSourceStage,
};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::ffi::c_void;

/// One physical owner for the sealed model catalog, bounded source reader,
/// packed device stages, and their event-proven retirement.
pub struct Qwen35CudaRuntimeSession {
    // Drop device stages before their source pipeline.
    in_flight: VecDeque<CudaExactDeviceSourceStage>,
    source_pipeline: CudaExactSourcePipeline,
    activation: Qwen35RuntimeActivation,
    tokens_admitted: u64,
    stages_uploaded: u64,
    stages_retired: u64,
    persistent_stages_transferred: u64,
    persistent_sources_transferred: u64,
}

unsafe impl Send for Qwen35CudaRuntimeSession {}

impl Qwen35CudaRuntimeSession {
    pub fn open(activation: Qwen35RuntimeActivation) -> Result<Self, String> {
        let config = activation.source_pipeline_config();
        let source_pipeline =
            CudaExactSourcePipeline::new_cuda_pinned(CudaExactSourcePipelineLimits {
                maximum_islands: config.maximum_islands,
                maximum_demands: config.maximum_demands,
                maximum_stage_bytes: config.maximum_stage_bytes,
                maximum_live_stages: config.maximum_live_stages,
                source_readers: config.source_readers,
                byte_balanced_readers: config.byte_balanced_readers,
                automatic_read_ahead: config.automatic_read_ahead,
            })
            .map_err(|error| format!("qwen35_runtime_source_pipeline_open:{error}"))?;
        Ok(Self {
            in_flight: VecDeque::new(),
            source_pipeline,
            activation,
            tokens_admitted: 0,
            stages_uploaded: 0,
            stages_retired: 0,
            persistent_stages_transferred: 0,
            persistent_sources_transferred: 0,
        })
    }

    pub fn activation(&self) -> &Qwen35RuntimeActivation {
        &self.activation
    }

    pub fn persistent_source_count(&self) -> u64 {
        self.persistent_sources_transferred
    }

    pub fn admit_token_sources(
        &mut self,
        islands: Vec<CudaExactSourceIsland>,
    ) -> Result<(), String> {
        self.retire_completed("admit")?;
        if !self.in_flight.is_empty() {
            return Err("qwen35_runtime_prior_token_device_sources_pending".to_string());
        }
        self.source_pipeline
            .admit_token(islands)
            .map_err(|error| format!("qwen35_runtime_source_admission:{error}"))?;
        self.source_pipeline
            .prime()
            .map_err(|error| format!("qwen35_runtime_source_prime:{error}"))?;
        self.tokens_admitted = self.tokens_admitted.saturating_add(1);
        Ok(())
    }

    /// Keep the device stage inside the model session while the caller queues
    /// the complete consumer island. The callback may launch kernels but may
    /// not retain source pointers after it returns.
    pub fn execute_next_source_stage<F>(
        &mut self,
        stream: *mut c_void,
        label: &str,
        consume: F,
    ) -> Result<bool, String>
    where
        F: FnOnce(&[CudaExactDeviceSourceView]) -> Result<(), String>,
    {
        self.retire_completed(label)?;
        let Some(stage) = self
            .source_pipeline
            .take_next()
            .map_err(|error| format!("qwen35_runtime_source_take:{label}:{error}"))?
        else {
            return Ok(false);
        };
        let mut device = CudaExactDeviceSourceStage::upload(stage, stream, label)?;
        consume(device.views())?;
        device.record_consumed(stream, label)?;
        self.in_flight.push_back(device);
        self.stages_uploaded = self.stages_uploaded.saturating_add(1);
        Ok(true)
    }

    /// Transfer one exact packed device arena into a longer-lived model body
    /// owner. Host staging is recycled after its H2D event; device storage is
    /// intentionally not marked consumed because the token body will reuse it
    /// for the complete session.
    pub fn take_next_persistent_source_stage(
        &mut self,
        stream: *mut c_void,
        label: &str,
    ) -> Result<Option<CudaExactDeviceSourceStage>, String> {
        self.take_next_persistent_source_stage_with_host(stream, label, |_| Ok(()))
            .map(|stage| stage.map(|(device, ())| device))
    }

    /// Inspect exact host payloads during activation before they are uploaded
    /// and recycled. This is used for small canonical state tensors that need
    /// one-time transforms; token execution still consumes only device state.
    pub fn take_next_persistent_source_stage_with_host<F, R>(
        &mut self,
        stream: *mut c_void,
        label: &str,
        prepare: F,
    ) -> Result<Option<(CudaExactDeviceSourceStage, R)>, String>
    where
        F: FnOnce(&CudaExactSourceStage) -> Result<R, String>,
    {
        self.retire_completed(label)?;
        let Some(stage) = self
            .source_pipeline
            .take_next()
            .map_err(|error| format!("qwen35_runtime_source_take:{label}:{error}"))?
        else {
            return Ok(None);
        };
        let prepared = prepare(&stage)
            .map_err(|error| format!("qwen35_runtime_host_state_prepare:{label}:{error}"))?;
        let mut device = CudaExactDeviceSourceStage::upload(stage, stream, label)?;
        let source_count = device.views().len() as u64;
        device
            .recycle_source_after_upload(&mut self.source_pipeline, label)
            .map_err(|error| format!("qwen35_runtime_persistent_source_recycle:{error}"))?;
        self.stages_uploaded = self.stages_uploaded.saturating_add(1);
        self.persistent_stages_transferred = self.persistent_stages_transferred.saturating_add(1);
        self.persistent_sources_transferred = self
            .persistent_sources_transferred
            .saturating_add(source_count);
        Ok(Some((device, prepared)))
    }

    pub fn retire_completed(&mut self, label: &str) -> Result<usize, String> {
        for stage in &mut self.in_flight {
            let _ = stage.recycle_source_if_ready(&mut self.source_pipeline, label)?;
        }
        let mut retired = 0usize;
        loop {
            let completed = match self.in_flight.front_mut() {
                Some(stage) => stage.poll_consumed(label)?,
                None => false,
            };
            if !completed {
                break;
            }
            let stage = self
                .in_flight
                .pop_front()
                .expect("front exists after successful completion poll");
            stage.retire(&mut self.source_pipeline, label)?;
            retired = retired.saturating_add(1);
            self.stages_retired = self.stages_retired.saturating_add(1);
        }
        Ok(retired)
    }

    pub fn receipt(&self) -> Value {
        let source = self.source_pipeline.receipt();
        json!({
            "schema_version": "lokai.qwen35.cuda_runtime_session.v1",
            "owner": "lokai_model_qwen36::runtime_session",
            "model_id": self.activation.model_id(),
            "backend_id": self.activation.backend_id(),
            "qtype": self.activation.qtype(),
            "tokens_admitted": self.tokens_admitted,
            "stages_uploaded": self.stages_uploaded,
            "stages_retired": self.stages_retired,
            "persistent_stages_transferred": self.persistent_stages_transferred,
            "persistent_sources_transferred": self.persistent_sources_transferred,
            "in_flight_device_stages": self.in_flight.len(),
            "source_stages_started": source.stages_started,
            "source_stages_completed": source.stages_completed,
            "source_stages_released": source.stages_released,
            "source_live_stage_peak": source.live_stage_peak,
            "tensor_map_lookup_in_token_loop": false,
            "monolith_callback": false,
        })
    }
}
