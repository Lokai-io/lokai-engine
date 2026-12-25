//! Experimental chunk-local delta solve with device-resident state carry.
//! Not selected by the production dispatcher until full-work qualification.

use crate::cuda_nvrtc_module::{bind_bundled_cuda_module, source_identity, CudaNvrtcMathMode,
    CudaNvrtcModule, CudaNvrtcModuleIdentity};
use crate::qwen35_block_tail_runtime::{allocate, synchronize_stream, DeviceAllocation};
use crate::qwen35_tiled_recurrent_runtime::Qwen35TiledRecurrentRowsRequest;
use libc::c_void;
use std::collections::HashMap;
use std::sync::Mutex;

const CHUNK: usize = 16;
const LABEL: &str = "qwen35_chunk_delta16_v1";

pub struct Qwen35ChunkDeltaSession {
    module: CudaNvrtcModule,
    identity: CudaNvrtcModuleIdentity,
    prepare: usize,
    carry: usize,
    tensor_carry: usize,
    tensor_carry16: usize,
    tensor_carry64: usize,
    native_tensor_columns: Option<usize>,
    output: usize,
    workspace: Mutex<HashMap<u64, DeviceAllocation>>,
}

#[derive(Clone, Debug)]
pub struct Qwen35ChunkDeltaReceipt {
    pub rows: usize,
    pub chunk_rows: usize,
    pub tensor_columns: usize,
    pub workspace_bytes: usize,
    pub launch_count: u32,
    pub source_sha256: [u8; 32],
}

fn workspace_bytes(rows: usize, heads: usize) -> Result<usize, String> {
    rows.checked_mul(heads).and_then(|n| n.checked_mul(128 * 2 + CHUNK + 2))
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "chunk_delta_workspace_overflow".into())
}

fn parse_native_tensor_columns(value: Option<&str>) -> Result<Option<usize>, String> {
    value.map(|value| value.parse::<usize>().ok().filter(|n| matches!(n, 16 | 32 | 64))
        .ok_or_else(|| "invalid_chunk_delta_tensor_columns".to_string())).transpose()
}

impl Qwen35ChunkDeltaSession {
    pub fn bind(architecture: &str) -> Result<Self, String> {
        let source = format!("{}\n{}\n{}", include_str!("../experiments/qwen3_5_linear_recurrent_rows_tiled_key_slices.cu"),
            include_str!("../experiments/qwen35_chunk_delta.cu"),
            include_str!("../experiments/qwen35_chunk_delta_tensor.cu"));
        let identity = source_identity(LABEL, architecture, &source)?;
        let module = bind_bundled_cuda_module(LABEL, "qwen35_chunk_delta.cu", architecture,
            &source, CudaNvrtcMathMode::Strict)?;
        Ok(Self {
            prepare: module.required_function("lokai_chunk_delta_prepare_f32")?,
            carry: module.required_function("lokai_chunk_delta_carry_f32")?,
            tensor_carry: module.required_function("lokai_chunk_delta_carry_tf32x3")?,
            tensor_carry16: module.required_function("lokai_chunk_delta_carry16_tf32x3")?,
            tensor_carry64: module.required_function("lokai_chunk_delta_carry64_tf32x3")?,
            native_tensor_columns: parse_native_tensor_columns(
                std::env::var("LOKAI_CUDA_CHUNK_DELTA_TENSOR_COLUMNS").ok().as_deref())?,
            output: module.required_function("lokai_qwen35_linear_recurrent_rows_output_f32")?,
            module, identity, workspace: Mutex::new(HashMap::new()),
        })
    }

    pub fn execute(&self, r: Qwen35TiledRecurrentRowsRequest<'_>) -> Result<Qwen35ChunkDeltaReceipt, String> {
        self.execute_impl(r, 0, false)
    }

    pub fn execute_tensor(&self, r: Qwen35TiledRecurrentRowsRequest<'_>) -> Result<Qwen35ChunkDeltaReceipt, String> {
        self.execute_impl(r, 32, false)
    }

    pub fn execute_tensor_wide(&self, r: Qwen35TiledRecurrentRowsRequest<'_>) -> Result<Qwen35ChunkDeltaReceipt, String> {
        self.execute_impl(r, 64, false)
    }

    pub fn execute_tensor_narrow(&self, r: Qwen35TiledRecurrentRowsRequest<'_>) -> Result<Qwen35ChunkDeltaReceipt, String> {
        self.execute_impl(r, 16, false)
    }

    pub fn execute_tensor_native_gates(&self, r: Qwen35TiledRecurrentRowsRequest<'_>, wide: bool) -> Result<Qwen35ChunkDeltaReceipt, String> {
        self.execute_impl(r, self.native_tensor_columns.unwrap_or(if wide { 64 } else { 32 }), true)
    }

    fn execute_impl(&self, r: Qwen35TiledRecurrentRowsRequest<'_>, tensor_cols: usize, native_gates: bool) -> Result<Qwen35ChunkDeltaReceipt, String> {
        r.validate_register_geometry()?;
        let bytes = workspace_bytes(r.rows, r.num_v_heads)?;
        let mut owners = self.workspace.lock().map_err(|_| "chunk_delta_workspace_poisoned")?;
        if owners.get(&r.stream_address).is_some_and(|owner| owner.bytes < bytes) {
            // A shape change can retire scratch only after its stream is done.
            synchronize_stream(r.stream_address, "chunk_delta_resize")?;
            owners.remove(&r.stream_address);
        }
        if !owners.contains_key(&r.stream_address) {
            owners.insert(r.stream_address, allocate(bytes, "chunk_delta_workspace")?);
        }
        let scratch = owners[&r.stream_address].pointer as u64;
        let mut p = [r.qkv_device_address, r.alpha_device_address, r.beta_device_address,
            r.a_state_device_address, r.dt_bias_device_address, scratch, r.rows as u64,
            r.num_k_heads as u64, r.num_v_heads as u64, u64::from(r.direct_ssm_a),
            u64::from(r.kv_head_modulo_mapping), if native_gates { r.numeric_policy & !1 } else { r.numeric_policy }];
        let mut args: [*mut c_void; 12] = std::array::from_fn(|i| (&mut p[i] as *mut u64).cast());
        unsafe { self.module.launch_function(self.prepare,
            [r.num_v_heads as u32, r.rows.div_ceil(CHUNK) as u32, 1], [128, 1, 1], 0,
            r.stream_address, &mut args)?; }
        let mut p = [r.qkv_device_address, scratch, r.recurrent_state_device_address,
            r.output_device_address, r.rows as u64, r.num_k_heads as u64,
            r.num_v_heads as u64, u64::from(r.kv_head_modulo_mapping)];
        let mut args: [*mut c_void; 8] = std::array::from_fn(|i| (&mut p[i] as *mut u64).cast());
        let (function, tiles, threads) = match tensor_cols {
            16 => (self.tensor_carry16, 8, 256),
            32 => (self.tensor_carry, 4, 256),
            64 => (self.tensor_carry64, 2, 256),
            _ => (self.carry, 32, 128),
        };
        unsafe { self.module.launch_function(function,
            [r.num_v_heads as u32, tiles, 1],
            [threads, 1, 1], 0, r.stream_address, &mut args)?; }
        let mut p = [r.qkv_device_address, r.z_device_address, r.alpha_device_address,
            r.beta_device_address, r.recurrent_state_device_address, r.a_state_device_address,
            r.dt_bias_device_address, r.linear_norm_device_address, r.output_device_address,
            r.rows as u64, r.num_k_heads as u64, r.num_v_heads as u64, 128, 128,
            u64::from(r.direct_ssm_a), u64::from(r.kv_head_modulo_mapping), 0, r.numeric_policy];
        let mut epsilon = r.epsilon;
        let mut args: [*mut c_void; 18] = std::array::from_fn(|i| (&mut p[i] as *mut u64).cast());
        args[16] = (&mut epsilon as *mut f32).cast();
        unsafe { self.module.launch_function(self.output,
            [(r.rows * r.num_v_heads) as u32, 1, 1], [128, 1, 1], 131 * 4,
            r.stream_address, &mut args)?; }
        Ok(Qwen35ChunkDeltaReceipt { rows: r.rows, chunk_rows: CHUNK,
            tensor_columns: tensor_cols, workspace_bytes: bytes,
            launch_count: 3, source_sha256: self.identity.source_sha256 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen35_block_tail_runtime::{copy_device_to_host, copy_host_to_device};
    use crate::qwen35_tiled_recurrent_runtime::Qwen35TiledRecurrentRowsSession;
    use std::time::Instant;

    #[test]
    fn bounded_workspace_geometry() {
        assert_eq!(workspace_bytes(8192, 48).unwrap(), 430_964_736);
        assert!(workspace_bytes(usize::MAX, 48).is_err());
    }

    #[test]
    fn tensor_column_selection_is_an_execution_partition_not_a_context_limit() {
        assert_eq!(parse_native_tensor_columns(None).unwrap(), None);
        for columns in [16usize, 32, 64] {
            assert_eq!(parse_native_tensor_columns(Some(&columns.to_string())).unwrap(), Some(columns));
        }
        for value in ["", "0", "1", "17", "128", "4096", "auto", "-16"] {
            assert!(parse_native_tensor_columns(Some(value)).is_err());
        }
    }

    #[test]
    #[ignore = "requires isolated CUDA/NVRTC; compares all outputs and recurrent state"]
    fn narrow_tensor_preserves_all_rows_and_carry() {
        fn upload(v: &[f32]) -> DeviceAllocation {
            let d = allocate(std::mem::size_of_val(v), "narrow_delta_test").unwrap();
            copy_host_to_device(d.pointer, v.as_ptr().cast(), d.bytes, "narrow_delta_upload").unwrap(); d
        }
        fn read(d: &DeviceAllocation) -> Vec<f32> {
            let mut v = vec![0.; d.bytes / 4];
            copy_device_to_host(v.as_mut_ptr().cast(), d.pointer, d.bytes, "narrow_delta_read").unwrap(); v
        }
        let _context = upload(&[0.]);
        let session = Qwen35ChunkDeltaSession::bind("compute_86").unwrap();
        for heads in [32usize, 48] {
            let initial = vec![0.0001; heads * 128 * 128];
            let a = upload(&vec![-0.1; heads]);
            let dt = upload(&vec![0.; heads]);
            let norm = upload(&[1.; 128]);
            for rows in [17usize, 257, 4096] {
                let qkv = upload(&(0..rows * (4096 + heads * 128))
                    .map(|i| ((i * 17 % 127) as f32 - 63.) * 0.0005).collect::<Vec<_>>());
                let z = upload(&vec![0.7; rows * heads * 128]);
                let alpha = upload(&(0..rows * heads)
                    .map(|i| if i % 113 == 0 {0.} else {0.97}).collect::<Vec<_>>());
                let beta = upload(&(0..rows * heads).map(|i| (i % 7) as f32 / 6.).collect::<Vec<_>>());
                for modulo in [false, true] {
                    for policy in [8u64, 10] {
                        let mut baseline: Option<(Vec<f32>, Vec<f32>)> = None;
                        for columns in [32, 16] {
                            let state = upload(&initial);
                            let output = upload(&vec![12345.; rows * heads * 128 + 16]);
                            let request = Qwen35TiledRecurrentRowsRequest {
                                qkv_device_address: qkv.pointer as u64, z_device_address: z.pointer as u64,
                                alpha_device_address: alpha.pointer as u64, beta_device_address: beta.pointer as u64,
                                recurrent_state_device_address: state.pointer as u64, a_state_device_address: a.pointer as u64,
                                dt_bias_device_address: dt.pointer as u64, linear_norm_device_address: norm.pointer as u64,
                                output_device_address: output.pointer as u64, rows, num_k_heads: 16, num_v_heads: heads,
                                head_k_dim: 128, head_v_dim: 128, direct_ssm_a: true, kv_head_modulo_mapping: modulo,
                                epsilon: 1e-6, numeric_policy: policy, tile_cols: 64, key_slices: 1,
                                stream_address: 0, label: "narrow_delta_test",
                            };
                            let receipt = session.execute_impl(request, columns, true).unwrap();
                            assert_eq!(receipt.tensor_columns, columns);
                            synchronize_stream(0, "narrow_delta_complete").unwrap();
                            let actual = (read(&state), read(&output));
                            assert!(actual.1[rows * heads * 128..].iter().all(|v| *v == 12345.));
                            if let Some((state, output)) = &baseline {
                                for (left, right) in [(state, &actual.0), (output, &actual.1)] {
                                    assert!(left.iter().zip(right).all(|(a, b)|
                                        b.is_finite() && (a - b).abs() <= 1e-5 * (1. + a.abs())));
                                }
                            } else { baseline = Some(actual); }
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC; run without concurrent model work"]
    fn chunk_delta_full_state_and_all_rows_gpu() {
        fn upload(v: &[f32]) -> DeviceAllocation {
            let d = allocate(std::mem::size_of_val(v), "chunk_delta_test").unwrap();
            copy_host_to_device(d.pointer, v.as_ptr().cast(), d.bytes, "chunk_delta_upload").unwrap();
            d
        }
        fn read(d: &DeviceAllocation) -> Vec<f32> {
            let mut v = vec![0.; d.bytes / 4];
            copy_device_to_host(v.as_mut_ptr().cast(), d.pointer, d.bytes, "chunk_delta_read").unwrap(); v
        }
        let _context = upload(&[0.]);
        let control = Qwen35TiledRecurrentRowsSession::bind("compute_86").unwrap();
        let candidate = Qwen35ChunkDeltaSession::bind("compute_86").unwrap();
        for heads in [32usize, 48] {
        let qstride = 4096 + heads * 128;
        let vdim = heads * 128;
        let a = upload(&vec![-0.1; heads]); let dt = upload(&vec![0.; heads]); let norm = upload(&[1.; 128]);
        let initial: Vec<f32> = (0..heads*128*128).map(|i| (i % 53) as f32 * 0.0001 - 0.0026).collect();
        for rows in [1usize, 17, 257, 4096, 8192] {
            let mut seed = 0x4690_5812_u32;
            let mut values: Vec<f32> = (0..rows*qstride).map(|_| {
                seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
                ((seed >> 8) as f32 / 16_777_216. - 0.5) * 0.3
            }).collect();
            for row in 0..rows {
                for kh in 0..16 {
                    let key = &mut values[row*qstride+2048+kh*128..row*qstride+2048+(kh+1)*128];
                    let scale = key.iter().map(|v|v*v).sum::<f32>().sqrt();
                    for v in key { *v /= scale; }
                }
            }
            let qkv = upload(&values);
            let z = upload(&vec![0.7; rows*vdim]);
            for modulo in [false, true] {
                for (policy, resets) in [(8u64, false), (8, true), (10, false), (10, true)] {
                    let alpha = upload(&(0..rows*heads).map(|i| if resets && i % 113 == 0 {0.} else {0.97}).collect::<Vec<_>>());
                    let beta = upload(&(0..rows*heads).map(|i| (i % 7) as f32 / 6.).collect::<Vec<_>>());
                    let mut results = Vec::new();
                    for variant in 0..5 {
                        let state = upload(&initial); let output = upload(&vec![0.; rows*vdim]);
                        let request = Qwen35TiledRecurrentRowsRequest {
                            qkv_device_address:qkv.pointer as u64,z_device_address:z.pointer as u64,
                            alpha_device_address:alpha.pointer as u64,beta_device_address:beta.pointer as u64,
                            recurrent_state_device_address:state.pointer as u64,a_state_device_address:a.pointer as u64,
                            dt_bias_device_address:dt.pointer as u64,linear_norm_device_address:norm.pointer as u64,
                            output_device_address:output.pointer as u64,rows,num_k_heads:16,num_v_heads:heads,
                            head_k_dim:128,head_v_dim:128,direct_ssm_a:true,kv_head_modulo_mapping:modulo,
                            epsilon:1e-6,numeric_policy:policy,tile_cols:64,key_slices:1,stream_address:0,label:"chunk_delta_test",
                        };
                        let mut times = Vec::new();
                        for _ in 0..4 {
                            copy_host_to_device(state.pointer, initial.as_ptr().cast(), state.bytes, "reset").unwrap();
                            synchronize_stream(0,"chunk_delta_before").unwrap();
                            let started=Instant::now();
                            if variant==0 {control.execute_register_warp_native_gates(request).unwrap();}
                            else {
                                let receipt = if variant == 4 { candidate.execute_tensor_narrow(request) }
                                    else if variant == 3 { candidate.execute_tensor_wide(request) }
                                    else if variant == 2 { candidate.execute_tensor(request) }
                                    else { candidate.execute(request) }.unwrap();
                                assert_eq!(receipt.rows, rows);
                                assert_eq!(receipt.chunk_rows, CHUNK);
                                assert_eq!(receipt.launch_count, 3);
                                assert_eq!(receipt.workspace_bytes, workspace_bytes(rows, heads).unwrap());
                                assert_ne!(receipt.source_sha256, [0; 32]);
                            }
                            synchronize_stream(0,"chunk_delta_after").unwrap();
                            times.push(started.elapsed().as_micros());
                        }
                        println!("chunk_delta heads={heads} rows={rows} modulo={modulo} policy={policy} resets={resets} variant={variant} warm_us={:?}", &times[1..]);
                        if variant >= 2 && rows > 17 {
                            let expected_state = read(&state);
                            let expected_output = read(&output);
                            copy_host_to_device(state.pointer, initial.as_ptr().cast(), state.bytes, "append_reset").unwrap();
                            let execute = |r| if variant == 4 { candidate.execute_tensor_narrow(r) }
                                else if variant == 2 { candidate.execute_tensor(r) }
                                else { candidate.execute_tensor_wide(r) };
                            execute(Qwen35TiledRecurrentRowsRequest { rows: 17, ..request }).unwrap();
                            execute(Qwen35TiledRecurrentRowsRequest {
                                rows: rows - 17,
                                qkv_device_address: request.qkv_device_address + (17*qstride*4) as u64,
                                z_device_address: request.z_device_address + (17*vdim*4) as u64,
                                alpha_device_address: request.alpha_device_address + (17*heads*4) as u64,
                                beta_device_address: request.beta_device_address + (17*heads*4) as u64,
                                output_device_address: request.output_device_address + (17*vdim*4) as u64,
                                ..request
                            }).unwrap();
                            synchronize_stream(0, "append_read").unwrap();
                            for (expected, actual) in [(expected_state, read(&state)), (expected_output, read(&output))] {
                                let max_abs = expected.iter().zip(&actual).map(|(a,b)|(a-b).abs()).fold(0f32,f32::max);
                                assert!(actual.iter().all(|v| v.is_finite()) && max_abs < 0.001, "append max_abs={max_abs}");
                            }
                        }
                        results.push((read(&state),read(&output)));
                    }
                    for variant in 1..5 {
                    for (name,left,right) in [("state",&results[0].0,&results[variant].0),("output",&results[0].1,&results[variant].1)] {
                        assert!(left.iter().chain(right).all(|v|v.is_finite()));
                        let max_abs=left.iter().zip(right).map(|(a,b)|(a-b).abs()).fold(0f32,f32::max);
                        let l2=(left.iter().zip(right).map(|(a,b)|(*a as f64-*b as f64).powi(2)).sum::<f64>() /
                            left.iter().map(|a|(*a as f64).powi(2)).sum::<f64>().max(1e-30)).sqrt();
                        println!("chunk_delta heads={heads} rows={rows} modulo={modulo} policy={policy} resets={resets} variant={variant} {name} max_abs={max_abs} relative_l2={l2}");
                        assert!(max_abs<0.001 && l2<0.0001,"{name} max_abs={max_abs} relative_l2={l2}");
                    }
                    }
                }
            }
        }
        }
    }
}
