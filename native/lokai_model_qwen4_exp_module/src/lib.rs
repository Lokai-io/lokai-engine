//! Stable ABI owner for the exact Qwen3.8 Flash Next MLF lifecycle.

#![recursion_limit = "256"]

mod runtime;

include!(concat!(env!("OUT_DIR"), "/module_build_identity.rs"));

pub use runtime::{
    lokai_runtime_cancel_session_v1, lokai_runtime_module_v1,
    QWEN4_EXP_CUDA_RUNTIME_MODULE_IDENTITY,
};
