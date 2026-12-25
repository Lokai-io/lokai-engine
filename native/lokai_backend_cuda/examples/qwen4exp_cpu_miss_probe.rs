//! Component cost probe over real Q2 MLF expert banks, not model throughput.

#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use lokai_quant_q2::{project_q2_0_sparse_moe_pb1_avx2, project_q2_0_sparse_moe_pb1_q8};
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use std::time::Instant;

    fn read<const N: usize>(file: &mut File) -> std::io::Result<[u8; N]> {
        let mut bytes = [0; N];
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn bank(
        path: &str,
        ids: &[usize],
    ) -> Result<(Vec<u64>, Vec<Vec<u8>>), Box<dyn std::error::Error>> {
        let mut file = File::open(path)?;
        if read::<4>(&mut file)? != *b"MLF1"
            || u16::from_le_bytes(read(&mut file)?) != 1
            || read::<1>(&mut file)?[0] != 3
            || read::<1>(&mut file)?[0] != 0
        {
            return Err("expected unfragmented Q2 MLF v1 bank".into());
        }
        let name_len = u16::from_le_bytes(read(&mut file)?) as usize;
        let shard = u32::from_le_bytes(read(&mut file)?);
        let offset = u64::from_le_bytes(read(&mut file)?);
        let bytes = u64::from_le_bytes(read(&mut file)?);
        let rank = u16::from_le_bytes(read(&mut file)?);
        let shape = (0..rank)
            .map(|_| read(&mut file).map(u64::from_le_bytes))
            .collect::<Result<Vec<_>, _>>()?;
        let mut name = vec![0; name_len];
        file.read_exact(&mut name)?;
        if rank != 3
            || shard != 0
            || offset != 0
            || shape.contains(&0)
            || bytes % shape[0] != 0
            || ids.iter().any(|&id| id as u64 >= shape[0])
        {
            return Err("expert bank geometry".into());
        }
        let tensor_name = String::from_utf8(name)?;
        let map: serde_json::Value = serde_json::from_reader(File::open(
            std::path::Path::new(path)
                .parent()
                .ok_or("bank parent")?
                .join("tensor_map.json"),
        )?)?;
        let entry = map["tensors"]
            .as_array()
            .ok_or("tensor inventory")?
            .iter()
            .find(|t| t["name"].as_str() == Some(&tensor_name))
            .ok_or("tensor entry")?;
        if entry["mlf_storage_semantics"] != "ggml_q2_0_g64_v1"
            || entry["shape"] != json!(shape)
            || entry["n_bytes"].as_u64() != Some(bytes)
        {
            return Err("expected source-order Q2_0 G64 expert bank contract".into());
        }
        let payload = file.stream_position()?;
        if file.metadata()?.len() != payload + bytes + 8 {
            return Err("expert bank length".into());
        }
        let expert_bytes = bytes / shape[0];
        let mut experts = Vec::with_capacity(ids.len());
        for &id in ids {
            file.seek(SeekFrom::Start(payload + id as u64 * expert_bytes))?;
            let mut data = vec![0; usize::try_from(expert_bytes)?];
            file.read_exact(&mut data)?;
            experts.push(data);
        }
        Ok((shape, experts))
    }

    let args: Vec<_> = std::env::args().collect();
    if !matches!(args.len(), 6 | 7 | 8) {
        return Err(
            "usage: probe GATE_UP.mlf DOWN.mlf EXPERT_IDS_CSV ITERATIONS THREADS_CSV [native_blob]"
                .into(),
        );
    }
    let ids = args[3]
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<usize>, _>>()?;
    let iterations: usize = args[4].parse()?;
    let threads = args[5]
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<usize>, _>>()?;
    if ids.is_empty() || iterations == 0 || threads.is_empty() || threads.contains(&0) {
        return Err("positive expert/iteration/thread counts required".into());
    }
    let (gate_shape, gate_up) = bank(&args[1], &ids)?;
    let (down_shape, down) = bank(&args[2], &ids)?;
    let hidden = usize::try_from(gate_shape[2])?;
    let intermediate = usize::try_from(down_shape[2])?;
    if gate_shape[1] != 2 * intermediate as u64
        || down_shape[1] != hidden as u64
        || gate_shape[0] != down_shape[0]
        || gate_up.iter().any(|v| v.len() % 2 != 0)
    {
        return Err("gate/up/down geometry mismatch".into());
    }
    let mut payload_digest = Sha256::new();
    for bytes in gate_up.iter().chain(&down) {
        payload_digest.update(bytes);
    }
    let payload_digest = format!("{:x}", payload_digest.finalize());
    let gates: Vec<_> = gate_up.iter().map(|v| &v[..v.len() / 2]).collect();
    let ups: Vec<_> = gate_up.iter().map(|v| &v[v.len() / 2..]).collect();
    let downs: Vec<_> = down.iter().map(Vec::as_slice).collect();
    let native_mode = args.get(6).is_some_and(|value| value == "native_blob");
    let gap_us: u64 = args.get(7).map(|s| s.parse()).transpose()?.unwrap_or(0);
    if args.get(6).is_some() && !native_mode {
        return Err("unsupported probe mode".into());
    }
    let mut native_blobs = Vec::new();
    if native_mode {
        let matrix = hidden * intermediate;
        for expert in 0..ids.len() {
            let mut blob = vec![0u8; matrix / 64 * 18 * 3];
            for (payload, rows, cols, down, which) in [
                (gates[expert], intermediate, hidden, false, 0),
                (ups[expert], intermediate, hidden, false, 1),
                (downs[expert], hidden, intermediate, true, 0),
            ] {
                for row in 0..rows {
                    for block in 0..cols / 64 {
                        let src = (row * (cols / 64) + block) * 18;
                        let r = if down { row } else { row * 2 + which };
                        let code = if down { matrix / 2 } else { 0 } + r * (cols / 4) + block * 16;
                        let scale = matrix / 4 * 3
                            + if down { matrix / 64 * 4 } else { 0 }
                            + (r * (cols / 64) + block) * 2;
                        blob[code..code + 16].copy_from_slice(&payload[src + 2..src + 18]);
                        blob[scale..scale + 2].copy_from_slice(&payload[src..src + 2]);
                    }
                }
            }
            native_blobs.push(blob);
        }
    }
    let native_blobs: Vec<_> = native_blobs.iter().map(Vec::as_slice).collect();
    let input: Vec<_> = (0..hidden)
        .map(|i| (i as f32 * 0.017).sin() * 0.1)
        .collect();
    for workers in threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()?;
        for count in [1, 2, 4, 8].into_iter().filter(|&count| count <= ids.len()) {
            let weights = vec![1.0 / count as f32; count];
            let modes = if native_mode {
                vec!["q2_native_blob_linear_q8"]
            } else {
                vec!["q2_f32_avx2", "q2_q8"]
            };
            for mode in modes {
                let execute = || {
                    if native_mode {
                        lokai_quant_q2::project_q2_native_blob_experts_pb1_q8(
                            &native_blobs[..count],
                            &input,
                            hidden,
                            intermediate,
                        )
                    } else if mode == "q2_q8" {
                        project_q2_0_sparse_moe_pb1_q8(
                            &gates[..count],
                            &ups[..count],
                            &downs[..count],
                            &weights,
                            &input,
                            hidden,
                            intermediate,
                        )
                    } else {
                        project_q2_0_sparse_moe_pb1_avx2(
                            &gates[..count],
                            &ups[..count],
                            &downs[..count],
                            &weights,
                            &input,
                            hidden,
                            intermediate,
                        )
                    }
                };
                let reference = pool.install(execute)?;
                let mut samples = Vec::with_capacity(iterations);
                for _ in 0..iterations {
                    if gap_us != 0 {
                        std::thread::sleep(std::time::Duration::from_micros(gap_us));
                    }
                    let started = Instant::now();
                    let output = pool.install(execute)?;
                    samples.push(started.elapsed().as_secs_f64() * 1e6);
                    if output.len() != hidden * if native_mode { count } else { 1 }
                        || output
                            .iter()
                            .zip(&reference)
                            .any(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits())
                    {
                        return Err("nonfinite or nondeterministic component output".into());
                    }
                    std::hint::black_box(output);
                }
                samples.sort_by(f64::total_cmp);
                let mut hash = Sha256::new();
                for value in &reference {
                    hash.update(value.to_bits().to_le_bytes());
                }
                println!(
                    "{}",
                    json!({
                        "schema": "lokai.qwen4exp.cpu-miss-component-cost.v1",
                        "claim_scope": "warm_weight_component_synthetic_input_not_model_throughput",
                        "gate_up_path": args[1], "down_path": args[2],
                        "selected_payload_sha256": payload_digest, "expert_ids": &ids[..count],
                        "hidden": hidden, "intermediate": intermediate,
                        "threads": workers, "mode": mode, "iterations": iterations,
                        "inter_job_gap_us": gap_us,
                        "median_us": samples[iterations / 2],
                        "p95_us": samples[(iterations - 1) * 95 / 100],
                        "output_sha256": format!("{:x}", hash.finalize()),
                    })
                );
            }
        }
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("This probe uses the Linux CPU expert-miss backend.");
}
