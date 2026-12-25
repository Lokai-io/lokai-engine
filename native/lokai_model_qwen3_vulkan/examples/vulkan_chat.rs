//! Run a locally held Qwen3 4B MLF pack on one Vulkan card or a pair.
mod runner;
#[path = "runner/template.rs"]
mod template;
use template::prompt;

fn main() -> runner::Result<()> {
    runner::run(prompt, "qwen3_instruct_local_v1")
}
