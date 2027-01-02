//! Independently linked Gemma 4 CPU runtime module.
//!
//! The artifact owns the complete token-text session and stable runtime ABI.
//! It does not link or call `lokai_engine_rs`.

#[cfg(all(feature = "bf16", feature = "q8_0_g32"))]
compile_error!("select exactly one Gemma 4 CPU runtime qtype feature");

#[cfg(not(any(feature = "bf16", feature = "q8_0_g32")))]
compile_error!("select one Gemma 4 CPU runtime qtype feature");

mod execution_trace;
mod runtime;

include!(concat!(env!("OUT_DIR"), "/module_build_identity.rs"));

pub use runtime::GEMMA4_CPU_RUNTIME_MODULE_IDENTITY;
