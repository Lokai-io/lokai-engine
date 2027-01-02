//! Lokai Nemotron-H Core
//!
//! This crate is **planning-only**.
//! It defines the structural contracts, dimension validation, and manifest
//! construction for the Nemotron-H model architecture.
//!
//! **Explicitly Excluded:**
//! - Token loop / inference execution
//! - Backend executor (CUDA/ROCm/Metal)
//! - Native warden / device token state
//! - Q8 quantization implementation
//! - Executable support / promotion

pub mod dimensions;
pub mod manifest;
pub mod pattern;

#[cfg(test)]
mod tests;

// Re-export key public items
pub use dimensions::{validate_dimensions, Bf16Dims, REQUIRED_FAMILIES};
pub use pattern::{parse_pattern, validate_pattern, CANONICAL_PATTERN};
