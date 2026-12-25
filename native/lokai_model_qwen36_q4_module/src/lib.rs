#![recursion_limit = "256"]

//! Independently linked, exact-model-bound Qwen Q4 whole-session runtime module.

#[cfg(all(feature = "row-set-runtime", feature = "candidate-32k-context"))]
compile_error!("row-set-runtime and candidate-32k-context are mutually exclusive");
#[cfg(all(feature = "candidate-64k-context", any(feature = "row-set-runtime", feature = "candidate-32k-context")))]
compile_error!("candidate-64k-context requires the independent resident runtime");

mod runtime;

include!(concat!(env!("OUT_DIR"), "/module_build_identity.rs"));

pub use runtime::QWEN36_Q4_CUDA_RUNTIME_MODULE_IDENTITY;
