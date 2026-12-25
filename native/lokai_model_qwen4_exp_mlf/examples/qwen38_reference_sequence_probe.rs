//! Diagnostic bisection: accelerated projections with reference architecture bodies.

#[cfg(target_os = "linux")]
mod probe {
    use lokai_model_qwen4_exp_core::executor::{
        Qwen4ExpExecutor, Qwen4ExpSequenceState, Qwen4ExpTopology,
    };
    use lokai_model_qwen4_exp_core::PackedLinearProvider;
    use lokai_model_qwen4_exp_mlf::cuda_packed_linear_bridge::Qwen4ExpCudaPackedHostBridge;
    use lokai_model_qwen4_exp_mlf::Qwen4ExpMlfSource;
    use lokai_quant_dispatch::PackedMatrix;
    use serde_json::json;
    use std::error::Error;
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Instant;

    #[derive(Debug)]
    struct ProjectionOnly(Arc<Qwen4ExpCudaPackedHostBridge>);

    impl PackedLinearProvider for ProjectionOnly {
        fn provider_id(&self) -> &'static str {
            "lokai.qwen4exp.diagnostic.cuda-projection-reference-bodies.v1"
        }

        fn project(
            &self,
            matrix: PackedMatrix<'_>,
            input: &[f32],
            batch: usize,
        ) -> Result<Vec<f32>, String> {
            self.0.project(matrix, input, batch)
        }
    }

    pub fn run() -> Result<(), Box<dyn Error>> {
        let args = std::env::args().skip(1).collect::<Vec<_>>();
        if args.len() != 4 && args.len() != 5 {
            return Err(
                "usage: qwen38_reference_sequence_probe PACK RECEIPT TOKEN_IDS CHUNK_SIZE [TRACE_DIR]".into(),
            );
        }
        let ids = args[2]
            .split(',')
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?;
        let chunk_size = args[3].parse::<usize>()?;
        if ids.is_empty() || chunk_size == 0 {
            return Err("tokens and chunk size must be nonempty".into());
        }
        let source = Qwen4ExpMlfSource::open(&args[0], &args[1])?;
        let topology = Qwen4ExpTopology::qwen38_flash_next();
        let bridge = Arc::new(Qwen4ExpCudaPackedHostBridge::bind(
            &std::env::var("LOKAI_ENGINE_CUDA_NVRTC_ARCH").unwrap_or_else(|_| "compute_86".into()),
        )?);
        let executor = Qwen4ExpExecutor::with_packed_linear_provider(
            topology.clone(),
            Arc::new(ProjectionOnly(bridge.clone())),
        )?;
        let mut state = Qwen4ExpSequenceState::new(topology.clone())?;
        let trace_dir = args.get(4).map(PathBuf::from);
        if let Some(path) = &trace_dir {
            std::fs::create_dir(path)?;
        }
        let start = Instant::now();
        let mut predictions = Vec::new();
        for chunk in ids.chunks(chunk_size) {
            let position = state.tokens_seen;
            let mut trace_error = None;
            let mut observer = |stage: &str, layer: Option<usize>, values: &[f32]| {
                if let Some(path) = &trace_dir {
                    let name = format!(
                        "p{position}_{stage}_{}.f32",
                        layer.map_or("final".to_owned(), |i| i.to_string())
                    );
                    let result = (|| -> std::io::Result<()> {
                        let mut file = std::io::BufWriter::new(
                            std::fs::OpenOptions::new()
                                .write(true)
                                .create_new(true)
                                .open(path.join(name))?,
                        );
                        for value in values {
                            file.write_all(&value.to_le_bytes())?;
                        }
                        file.flush()
                    })();
                    if let Err(error) = result {
                        trace_error = Some(error);
                    }
                }
            };
            let output =
                executor.execute_chunk_observed(&source, chunk, 1, &mut state, &mut observer)?;
            if let Some(error) = trace_error {
                return Err(error.into());
            }
            let mut ranked = output
                .logits
                .iter()
                .copied()
                .enumerate()
                .collect::<Vec<_>>();
            ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            predictions.push(json!({"tokens_seen": output.tokens_seen, "top10": &ranked[..10]}));
            eprintln!("tokens_seen={} top1={}", output.tokens_seen, ranked[0].0);
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema": "lokai.qwen4exp.reference-body-sequence.v1",
                "provider_id": executor.packed_linear_provider_id(),
                "prompt_ids": ids, "chunk_size": chunk_size,
                "execution_ms": start.elapsed().as_secs_f64() * 1000.0,
                "state_valid": state.valid, "predictions": predictions,
                "bridge": bridge.stats(), "source": source.admission_receipt(),
                "quality_qualified": false, "promotion_allowed": false,
            }))?
        );
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    probe::run()
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("qwen38_reference_sequence_probe requires Linux CUDA");
}
