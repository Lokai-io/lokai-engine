//! A local component check, not a model speed test or release authorization.
use lokai_model_qwen3_vulkan::{check_attention, History};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for storage in [
        History::LinearF32,
        History::PagedF32,
        History::PagedF16,
        History::PagedQ8,
        History::RecentF16,
    ] {
        println!("{}", check_attention(storage)?);
    }
    Ok(())
}
