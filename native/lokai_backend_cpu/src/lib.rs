mod causal_gqa;

#[cfg(all(feature = "tiled-gqa-decode", feature = "paired-gqa-prefill"))]
pub use causal_gqa::HeadRows;

pub use causal_gqa::{causal_gqa_visible_rows, causal_gqa_prompt_rows, CpuAttentionError, CpuAttentionSchedule, GqaGeometry};
