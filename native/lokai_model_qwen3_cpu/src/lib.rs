//! Mapped, monolith-free standard-Qwen3 packed-quant CPU execution.

#[cfg(all(target_arch = "x86_64", feature = "cpu-ffn-panels"))]
use lokai_model_qwen3::ffn_panels;
#[cfg(feature = "retained-session-canary")]
mod retained;
mod execution_trace;
mod runtime_module;
mod session;
#[cfg(feature = "shared-warden-canary")]
mod warden;

include!(concat!(env!("OUT_DIR"), "/module_build_identity.rs"));

#[cfg(not(qwen3_cpu_q4_variant))]
pub use runtime_module::QWEN3_Q8_CPU_RUNTIME_MODULE_IDENTITY;
pub use runtime_module::{
    lokai_runtime_module_v1, QWEN3_CPU_RUNTIME_MODEL_IDENTITY, QWEN3_CPU_RUNTIME_MODULE_IDENTITY,
    QWEN3_CPU_RUNTIME_PATH_IDENTITY, QWEN3_CPU_RUNTIME_PAYLOAD_SCHEMA,
    QWEN3_CPU_RUNTIME_QTYPE_IDENTITY,
};
pub use session::{
    cpu_attention_schedule_id, QWEN3_CPU_BLOCK_STAGE_LABELS,
    Qwen3CpuModelSession, Qwen3CpuProjectionMode, Qwen3CpuPromptExecution, Qwen3CpuTokenExecution,
    Qwen3CpuTopKRow,
};
// Retain the existing CPU API while sharing the pack reader with accelerators.
pub use lokai_model_qwen3::source_pack::{
    Qwen3BlockSources as Qwen3CpuBlockSources, Qwen3MappedPayload as Qwen3CpuMappedPayload,
    Qwen3Matrix as Qwen3CpuMatrix, Qwen3SourcePack as Qwen3CpuSourcePack,
    Qwen3SourcePackOpen as Qwen3CpuSourcePackOpen, Qwen3TerminalSources as Qwen3CpuTerminalSources,
};
