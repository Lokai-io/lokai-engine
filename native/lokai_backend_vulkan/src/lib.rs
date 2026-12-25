//! Protected Vulkan backend lifecycle.
//!
//! This crate owns physical Vulkan buffers, mappings, pipelines, command
//! buffers, fences, and execution-island contracts. Model math and Phase A
//! routing remain outside this boundary.

pub mod capacity;
pub mod device_selection;
pub mod execution;
pub mod pixel_compute;
pub mod q1_compute;
pub mod q1_q8_compute;
pub mod q1_q8_ffn_compute;
pub mod q8_q8_ffn_compute;
pub mod source_queue;
