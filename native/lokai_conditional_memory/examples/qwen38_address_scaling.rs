//! Compare incremental addressing with the retained history-scan algorithm.
use lokai_conditional_memory::ExactNgramSpec;
use std::{env, error::Error, fs, time::Instant};

const EOS: u32 = 248_044;

fn history_scan(spec: &ExactNgramSpec, previous: &[u32], ids: &[u32]) -> Vec<u64> {
    let mut history = vec![EOS; spec.context_len() - previous.len()];
    history.extend_from_slice(previous);
    history.extend_from_slice(ids);
    let mut rows = Vec::with_capacity(ids.len() * spec.head_count());
    for current in spec.context_len()..history.len() {
        let start = history[..current]
            .iter()
            .rposition(|id| *id == EOS)
            .map_or(0, |index| index + 1);
        for ngram in 2..=3 {
            let mut mixed = 0u64;
            for shift in 0..ngram {
                let id = if shift == 0 || current.saturating_sub(shift) >= start {
                    history[current - shift]
                } else {
                    EOS
                };
                mixed ^= u64::from(id) * spec.multipliers()[shift];
            }
            for head in (ngram - 2) * 8..(ngram - 1) * 8 {
                rows.push(spec.head_offsets()[head] + mixed % spec.head_vocab_sizes()[head]);
            }
        }
    }
    rows
}

fn main() -> Result<(), Box<dyn Error>> {
    let path = env::args_os()
        .nth(1)
        .ok_or("usage: qwen38_address_scaling TOKEN_IDS_U32_LE")?;
    let raw = fs::read(path)?;
    if raw.is_empty() || raw.len() % 4 != 0 {
        return Err("token fixture must contain complete little-endian u32 IDs".into());
    }
    let ids: Vec<u32> = raw
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
        .collect();
    let spec = ExactNgramSpec::qwen38_flash_next()?;
    let optimized_started = Instant::now();
    let optimized = spec.row_ids(&ids)?;
    let optimized_ns = optimized_started.elapsed().as_nanos();
    let reference_started = Instant::now();
    let reference = history_scan(&spec, &[], &ids);
    let reference_ns = reference_started.elapsed().as_nanos();
    if optimized.row_ids != reference {
        return Err("full-input address mismatch".into());
    }
    let chunked_started = Instant::now();
    let mut context = Vec::new();
    let mut chunked = Vec::with_capacity(reference.len());
    for chunk in ids.chunks(8192) {
        let batch = spec.row_ids_with_context(&context, chunk)?;
        context = batch.next_context;
        chunked.extend(batch.row_ids);
    }
    let chunked_ns = chunked_started.elapsed().as_nanos();
    if chunked != reference {
        return Err("8K-chunk address mismatch".into());
    }
    let reference_chunked_started = Instant::now();
    let mut context = Vec::new();
    let mut reference_chunked = Vec::with_capacity(reference.len());
    for chunk in ids.chunks(8192) {
        reference_chunked.extend(history_scan(&spec, &context, chunk));
        context.extend_from_slice(chunk);
        if context.len() > spec.context_len() {
            context.drain(..context.len() - spec.context_len());
        }
    }
    let reference_chunked_ns = reference_chunked_started.elapsed().as_nanos();
    if reference_chunked != reference {
        return Err("retained 8K-chunk reference mismatch".into());
    }
    println!("{{\"schema\":\"lokai.ple-address-scaling.v1\",\"token_count\":{},\"row_count\":{},\"reference_ns\":{},\"incremental_ns\":{},\"reference_chunk8192_ns\":{},\"incremental_chunk8192_ns\":{},\"full_exact\":true,\"chunk8192_exact\":true,\"whole_model_speedup_proven\":false}}",
        ids.len(), reference.len(), reference_ns, optimized_ns, reference_chunked_ns, chunked_ns);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eos_and_context_boundaries_equal_history_scan() {
        let spec = ExactNgramSpec::qwen38_flash_next().unwrap();
        let mut ids = vec![1, 2, EOS, EOS, 3, 4, 5, EOS, 6];
        for index in 0..211 {
            ids.push(if index % 17 == 0 {
                EOS
            } else {
                (index * 997) % 248_000
            });
        }
        for previous in [
            vec![],
            vec![7],
            vec![EOS],
            vec![8, 9],
            vec![EOS, 9],
            vec![8, EOS],
        ] {
            for length in 0..=ids.len() {
                let actual = spec
                    .row_ids_with_context(&previous, &ids[..length])
                    .unwrap();
                assert_eq!(
                    actual.row_ids,
                    history_scan(&spec, &previous, &ids[..length])
                );
            }
        }
    }
}
