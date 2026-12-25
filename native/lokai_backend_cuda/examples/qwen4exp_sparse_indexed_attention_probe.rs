#[cfg(target_os = "linux")]
use lokai_backend_cuda::cuda_session_stream::{synchronize_cuda_device, CudaSessionWorkspace};
#[cfg(target_os = "linux")]
use lokai_backend_cuda::qwen4exp_sparse_indexed_attention_runtime::{
    Qwen4ExpSparseIndexedAttentionGeometry, Qwen4ExpSparseIndexedAttentionRequest,
    Qwen4ExpSparseIndexedAttentionSession,
};

#[cfg(target_os = "linux")]
fn workspace_from<T: Copy>(label: &str, values: &[T]) -> Result<CudaSessionWorkspace, String> {
    let workspace = CudaSessionWorkspace::allocate(std::mem::size_of_val(values), label)?;
    workspace.copy_from_host(values)?;
    Ok(workspace)
}

#[cfg(target_os = "linux")]
fn run() -> Result<(), String> {
    let geometry = Qwen4ExpSparseIndexedAttentionGeometry {
        heads: 1,
        kv_heads: 1,
        head_dim: 256,
        rope_dim: 64,
        index_heads: 1,
        index_dim: 128,
        block_size: 4,
        block_top_k: 2,
    };
    geometry.validate()?;
    let cache_rows_before = 14usize;
    let cache_rows_after = cache_rows_before + 1;
    let cache_capacity_rows = 16usize;
    let selection_capacity = geometry.selection_capacity()?;

    // Zero index queries produce tied block scores. The reference contract must
    // retain the lowest block IDs and always append the incomplete tail.
    let packed_query_gate = workspace_from(
        "qsa_probe_packed_query_gate",
        &vec![0.0f32; geometry.heads * geometry.head_dim * 2],
    )?;
    let index_query = workspace_from(
        "qsa_probe_index_query",
        &vec![0.0f32; geometry.index_heads * geometry.index_dim],
    )?;
    let index_key = workspace_from("qsa_probe_index_key", &vec![0.0f32; geometry.index_dim])?;
    let query_norm = workspace_from("qsa_probe_query_norm", &vec![1.0f32; geometry.head_dim])?;
    let index_query_norm = workspace_from(
        "qsa_probe_index_query_norm",
        &vec![1.0f32; geometry.index_dim],
    )?;
    let index_key_norm = workspace_from(
        "qsa_probe_index_key_norm",
        &vec![1.0f32; geometry.index_dim],
    )?;
    let key_cache = workspace_from(
        "qsa_probe_key_cache",
        &vec![0.0f32; cache_capacity_rows * geometry.kv_heads * geometry.head_dim],
    )?;
    let value_cache = workspace_from(
        "qsa_probe_value_cache",
        &vec![0.0f32; cache_capacity_rows * geometry.kv_heads * geometry.head_dim],
    )?;
    let index_key_cache = workspace_from(
        "qsa_probe_index_key_cache",
        &vec![0.0f32; cache_capacity_rows * geometry.index_dim],
    )?;
    let step = workspace_from("qsa_probe_step", &[0u32; 4])?;
    let query_rotated = workspace_from(
        "qsa_probe_query_rotated",
        &vec![0.0f32; geometry.heads * geometry.head_dim],
    )?;
    let gate = workspace_from(
        "qsa_probe_gate",
        &vec![0.0f32; geometry.heads * geometry.head_dim],
    )?;
    let index_query_rotated = workspace_from(
        "qsa_probe_index_query_rotated",
        &vec![0.0f32; geometry.index_heads * geometry.index_dim],
    )?;
    let block_scores = workspace_from(
        "qsa_probe_block_scores",
        &vec![0.0f32; cache_capacity_rows.div_ceil(geometry.block_size)],
    )?;
    let selected_scores = workspace_from(
        "qsa_probe_selected_scores",
        &vec![0.0f32; geometry.block_top_k],
    )?;
    let selected_blocks = workspace_from(
        "qsa_probe_selected_blocks",
        &vec![0u32; geometry.block_top_k],
    )?;
    let selected_ids = workspace_from("qsa_probe_selected_ids", &vec![0u32; selection_capacity])?;
    let selected_count = workspace_from("qsa_probe_selected_count", &[0u32])?;
    let logits = workspace_from(
        "qsa_probe_logits",
        &vec![0.0f32; geometry.heads * selection_capacity],
    )?;
    let output = workspace_from(
        "qsa_probe_output",
        &vec![0.0f32; geometry.heads * geometry.head_dim],
    )?;

    let session = Qwen4ExpSparseIndexedAttentionSession::create(
        "compute_86",
        0,
        "qwen4exp_sparse_indexed_attention_probe",
    )?;
    let receipt = session.enqueue_decode_pb1(Qwen4ExpSparseIndexedAttentionRequest {
        packed_query_gate_f32_device_address: packed_query_gate.address(),
        index_query_f32_device_address: index_query.address(),
        index_key_f32_device_address: index_key.address(),
        query_norm_f32_device_address: query_norm.address(),
        index_query_norm_f32_device_address: index_query_norm.address(),
        index_key_norm_f32_device_address: index_key_norm.address(),
        key_cache_f32_device_address: key_cache.address(),
        value_cache_f32_device_address: value_cache.address(),
        index_key_cache_f32_device_address: index_key_cache.address(),
        index_key_ring_rows: 0,
        block_key_cache_f32_device_address: 0,
        cached_complete_block_count: 0,
        radix_select: false,
        position_device_address: None,
        step_u32_device_address: step.address(),
        query_rotated_f32_device_address: query_rotated.address(),
        gate_f32_device_address: gate.address(),
        index_query_rotated_f32_device_address: index_query_rotated.address(),
        block_scores_f32_device_address: block_scores.address(),
        selected_scores_f32_device_address: selected_scores.address(),
        selected_blocks_u32_device_address: selected_blocks.address(),
        selected_ids_u32_device_address: selected_ids.address(),
        selected_count_u32_device_address: selected_count.address(),
        logits_f32_device_address: logits.address(),
        output_f32_device_address: output.address(),
        cache_rows_before,
        cache_capacity_rows,
        geometry,
        rope_theta: 10_000.0,
        epsilon: 1.0e-6,
    })?;
    synchronize_cuda_device("qwen4exp_sparse_indexed_attention_probe")?;

    let mut actual_count = [0u32; 1];
    selected_count.copy_to_host(&mut actual_count)?;
    let mut actual_ids = vec![0u32; selection_capacity];
    selected_ids.copy_to_host(&mut actual_ids)?;
    actual_ids.truncate(actual_count[0] as usize);

    let mut expected_ids = (0u32..8).collect::<Vec<_>>();
    expected_ids.extend(12u32..cache_rows_after as u32);
    if actual_ids != expected_ids {
        return Err(format!(
            "qwen4exp_sparse_indexed_selection_mismatch:{actual_ids:?}:{expected_ids:?}"
        ));
    }
    if receipt.selected_token_count != expected_ids.len() as u64
        || receipt.cache_rows_after != cache_rows_after as u64
    {
        return Err(format!(
            "qwen4exp_sparse_indexed_receipt_mismatch:{receipt:?}"
        ));
    }

    println!(
        "{}",
        serde_json::json!({
            "schema_version": "lokai.qwen4exp-sparse-indexed-attention-probe.v1",
            "status": "complete",
            "reference": "cpu_tie_order_and_incomplete_tail",
            "selected_token_ids": actual_ids,
            "receipt": receipt,
        })
    );
    Ok(())
}

#[cfg(target_os = "linux")]
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("qwen4exp_sparse_indexed_attention_probe_requires_linux_cuda");
    std::process::exit(2);
}
