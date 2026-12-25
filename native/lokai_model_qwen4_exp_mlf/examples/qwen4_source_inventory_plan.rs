use lokai_model_qwen4_exp_mlf::{native_text_tensor_specs, source_config::NativeTextArchitecture};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = std::env::args().nth(1).ok_or("provide source config.json")?;
    let architecture = NativeTextArchitecture::from_json(&std::fs::read(config)?)?;
    let specs = native_text_tensor_specs(
        &architecture.topology, architecture.ple_shard_count, !architecture.mtp_layer_kinds.is_empty(),
    )?;
    println!("{}", serde_json::to_string_pretty(&json!({
        "schema": "lokai.qwen4.native-source-inventory-plan.v1",
        "tensor_count": specs.len(), "tensors": specs,
        "ple_integer_controls": {
            "layer_multipliers": architecture.ple_spec.multipliers(),
            "ngram_heads_offsets": architecture.ple_spec.head_offsets(),
            "ngram_heads_vocab_sizes": architecture.ple_spec.head_vocab_sizes(),
        },
        "source_maximum_context_rows": architecture.source_maximum_context_rows,
        "config_defaulted_fields": architecture.config_defaulted_fields,
        "inference_qualified": false,
    }))?);
    Ok(())
}
