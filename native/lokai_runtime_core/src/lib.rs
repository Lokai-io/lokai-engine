//! Public model-independent execution lifecycle for native Lokai modules.
//!
//! The ABI describes the boundary. This crate implements admission, scheduling,
//! Warden, and receipt behavior without the ASR map-making tools.

mod action_progress;
mod activation_range;
mod admission;
mod child_tool_broker;
mod decision_transition;
mod driver;
mod predictive;
mod prompt_set;
mod receipt;
mod route;
mod scheduler;
mod source;
mod stream;
mod trace;
mod trace_extent;
pub mod token_sampling;

pub use action_progress::{
    emit_action_progress_payload, finish_action_progress, ActionTextProgress, ModelActionProgress,
    ModelPrefillProgress,
};
pub use lokai_prefill_engine::LiteralRepetitionWindow;
pub use activation_range::{
    build_activation_range_trace, emit_activation_range_trace, summarize_activation_ranges,
    ActivationCaptureConfig, ActivationRangeError, ActivationRangeEvidence, ActivationRangeTrace,
    ACTIVATION_RANGE_TRACE_MAGIC, ACTIVATION_RANGE_TRACE_RECORD_BYTES,
    ACTIVATION_RANGE_TRACE_SCHEMA_V1,
};
pub use lokai_prefill_engine::adaptive_completion::{
    context_bounded_generation_steps,
    detect_approximate_periodic_tail, detect_recurrent_span, AdaptiveCompletionContract,
    AdaptiveCompletionState, ApproximatePeriodEvidence, CompletionChannel, RecurrentSpanEvidence,
    ADAPTIVE_COMPLETION_SCHEMA_V1, QWEN35_ADAPTIVE_COMPLETION_SCHEMA_V1,
};
pub use admission::{
    admit_candidate_session, admit_execution, admit_session, AdmissionError, AdmittedExecution,
    AdmittedSession, ExecutionAdmission, SessionAdmission,
};
pub use child_tool_broker::{
    child_tool_control, validate_child_command, ChildToolControlError, LokaiJsonBufferV1,
};
pub use driver::{
    run_active_token, run_native_token_loop, DriverError, NativeExecutor, NativeTokenLoopOutcome,
    NativeTokenPlanner, NativeWarden, TokenLoopTermination, WardenInput,
};
pub use lokai_prefill_engine::{
    NoopPrefillEventSink, PrefillBlockReceipt, PrefillEngine, PrefillEvent, PrefillEventKind,
    PrefillEventSink, PrefillExecutionError, PrefillExecutionPlan, PrefillExecutionReceipt,
    PrefillFailure, PrefillProvider, PrefillProviderReceipt, PrefillSequence, PrefillTile,
    PrefillTileReceipt, PREFILL_EXECUTION_ORDER_BLOCK_MAJOR_TILES,
    PREFILL_EXECUTION_PLAN_SCHEMA_V1, PREFILL_EXECUTION_RECEIPT_SCHEMA_V1,
};
pub use predictive::{PredictiveSourceError, PredictiveSourceHint, PredictiveSourcePlan};
pub use prompt_set::{
    LogicalRowId, PhysicalSlotId, PromptSetAssignment, PromptSetRefillDecision,
    PromptSetRefillTrigger, PromptSetScheduler, PromptSetSchedulerConfig, PromptSetSchedulerError,
    PromptSetSchedulerReceipt, PROMPT_SET_SCHEDULER_SCHEMA_V1,
};
pub use receipt::{ExecutionReceipt, LifecycleAttribution, ReceiptEnvelope};
pub use route::{
    admit_loaded_runtime_module, admit_runtime_composition, admit_runtime_path,
    compose_runtime_candidate_session, compose_runtime_graph_session, compose_runtime_session,
    AdmittedRuntimeComposition, AdmittedRuntimeModule, AdmittedRuntimePath,
    ComposedRuntimeGraphSession, ComposedRuntimeSession, HardwareCapabilitySnapshot,
    LoadedRuntimeComponentIdentity, LoadedRuntimeModuleIdentity, RuntimeComponentBinding,
    RuntimeComponentEdge, RuntimeComponentRole, RuntimeCompositionBinding, RuntimePathBinding,
    RuntimePathReadiness, RuntimePathRequest, RuntimeRouteError,
};
pub use scheduler::{
    Completion, DemandAuthority, DispatchLimits, DispatchedWork, NodeId, NodeState,
    PersistentRequestScheduler, ResourceClass, SchedulerError, SourceDemand, WardenDirective,
    WorkKind, WorkNode,
};
pub use source::{
    parse_mlf_header_bytes, parse_mlf_scalar_header_bytes, MlfPayloadSlice, MlfSourceCatalog,
    MlfSourceError, MlfSourceSpec, MlfTensorCoordinate, MlfTensorHeader,
};
pub use stream::{
    live_token_stream_cancel_requested, live_token_stream_emit, live_token_stream_id,
    token_stream_cancel, token_stream_clear, token_stream_drain,
};
pub use trace::{
    emit_execution_trace_payload, emit_native_event_payload, execution_trace_file_path_raw,
    execution_trace_file_stats, flush_execution_trace_file_sink, flush_native_event_file_sink,
    native_event_file_path_raw, native_event_file_stats,
    persist_execution_trace_sidecar, write_raw_execution_trace_snapshot, ExecutionTraceSidecar,
};
