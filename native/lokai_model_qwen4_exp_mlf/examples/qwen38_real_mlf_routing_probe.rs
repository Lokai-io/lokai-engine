use lokai_model_qwen4_exp_core::executor::{
    Qwen4ExpExecutor, Qwen4ExpSequenceState, Qwen4ExpTopology,
};
use lokai_model_qwen4_exp_mlf::Qwen4ExpMlfSource;
use serde_json::json;
use std::env;
use std::error::Error;
use std::path::PathBuf;
#[cfg(target_os = "linux")]
use std::sync::Arc;
use std::time::Instant;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let pack_root = PathBuf::from(
        args.next()
            .ok_or("usage: qwen38_real_mlf_routing_probe PACK_ROOT AUTHORING_RECEIPT TOKEN_IDS")?,
    );
    let receipt = PathBuf::from(args.next().ok_or("missing authoring receipt")?);
    let token_ids = args
        .next()
        .ok_or("missing comma-delimited token IDs")?
        .to_string_lossy()
        .split(',')
        .map(|value| value.trim().parse::<u32>())
        .collect::<Result<Vec<_>, _>>()?;
    let provider = args
        .next()
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_else(|| "reference_cpu".to_string());
    if token_ids.is_empty() || args.next().is_some() {
        return Err("provide token IDs and optionally one provider name".into());
    }

    let source = Qwen4ExpMlfSource::open(&pack_root, &receipt)?;
    let topology = Qwen4ExpTopology::qwen38_flash_next();
    #[cfg(target_os = "linux")]
    let cuda_bridge = if matches!(
        provider.as_str(),
        "cuda_packed_host_bridge" | "cuda_q2_host_bridge"
    ) {
        Some(Arc::new(
            lokai_model_qwen4_exp_mlf::cuda_packed_linear_bridge::Qwen4ExpCudaPackedHostBridge::bind(
                &std::env::var("LOKAI_ENGINE_CUDA_NVRTC_ARCH")
                    .unwrap_or_else(|_| "compute_86".to_string()),
            )?,
        ))
    } else {
        None
    };
    #[cfg(target_os = "linux")]
    let executor = match cuda_bridge.as_ref() {
        Some(bridge) => {
            Qwen4ExpExecutor::with_packed_linear_provider(topology.clone(), bridge.clone())?
        }
        None if provider == "reference_cpu" => Qwen4ExpExecutor::new(topology.clone())?,
        None => return Err(format!("unsupported packed-linear provider {provider}").into()),
    };
    #[cfg(not(target_os = "linux"))]
    let executor = if provider == "reference_cpu" {
        Qwen4ExpExecutor::new(topology.clone())?
    } else {
        return Err(format!("unsupported packed-linear provider {provider}").into());
    };
    let mut state = Qwen4ExpSequenceState::new(topology.clone())?;
    let started = Instant::now();
    let (output, routing_trace) =
        executor.execute_chunk_with_routing_trace(&source, &token_ids, 1, &mut state)?;
    let execute_ms = started.elapsed().as_secs_f64() * 1000.0;
    #[cfg(target_os = "linux")]
    let cuda_packed_bridge_stats = cuda_bridge.as_ref().map(|bridge| bridge.stats());
    #[cfg(not(target_os = "linux"))]
    let cuda_packed_bridge_stats: Option<serde_json::Value> = None;
    let final_offset = token_ids.len() - 1;
    let final_routes = routing_trace
        .iter()
        .filter(|record| record.token_offset == final_offset)
        .map(|record| {
            json!({
                "layer": record.layer_index,
                "expert_ids": record.expert_indices,
                "weights": record.scores,
            })
        })
        .collect::<Vec<_>>();
    let logits = output
        .logits
        .chunks_exact(topology.vocab_size)
        .last()
        .ok_or("missing final logits row")?;
    let top_token_id = logits
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1).then_with(|| right.0.cmp(&left.0)))
        .map(|(index, _)| index)
        .ok_or("empty logits row")?;

    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema": "lokai.qwen4exp.real-mlf-routing-probe.v1",
            "status": "complete",
            "token_ids": token_ids,
            "tokens_seen": output.tokens_seen,
            "state_valid": state.valid,
            "execute_ms": execute_ms,
            "packed_linear_provider": executor.packed_linear_provider_id(),
            "cuda_packed_bridge": cuda_packed_bridge_stats,
            "top_token_id": top_token_id,
            "routing_record_count": routing_trace.len(),
            "final_token_routes": final_routes,
            "source_identity_sha256": source.admission_receipt().source_identity_sha256,
        }))?
    );
    Ok(())
}
