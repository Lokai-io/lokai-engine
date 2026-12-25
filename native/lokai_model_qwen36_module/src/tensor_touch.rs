//! Compatibility import for the shared backend-free trace implementation.

pub(crate) use lokai_model_qwen36_core::{
    build_tensor_touch_plan, build_tensor_touch_trace, TensorTouchPlanEntry,
};
