//! Q1 prompt projections share the spine's non-split BF16 plans. The device
//! scratch belongs to the existing serialized state and follows its stream
//! handoffs. A matrix is reusable as soon as its GEMM has consumed it.
use super::*;
use crate::bf16_projection_runtime::CudaBf16ProjectionRequest;
use crate::bf16_prompt_plan::PromptPlans;
use std::cell::RefCell;

const K: usize = Q1_Q8_FFN_HIDDEN_SIZE;
const N: usize = Q1_Q8_FFN_INTERMEDIATE_SIZE;
const WEIGHT_VALUES: usize = K * N;
const SCRATCH_BYTES: usize = (WEIGHT_VALUES + Q1_PROMPT_PREFILL_BASE_ROWS * N) * 2;

pub(super) fn wide_bytes(rows: usize) -> Option<usize> {
    matches!(rows, 2_048 | 4_096).then(|| rows * N * 2)
}

pub(super) struct Session {
    stage: DeviceAllocation,
    // Allocated once on admission, outside the block loop. Keep the original
    // stage for small calls so the model's initial memory cost does not grow.
    wide_input: Option<DeviceAllocation>,
    expand: usize,
    convert: usize,
    add: usize,
    plans: RefCell<PromptPlans>,
    projections: std::cell::Cell<u64>,
    input_batches: std::cell::Cell<u64>,
}

pub(super) fn requested() -> bool {
    std::env::var("LOKAI_Q1_PROMPT_BF16_GEMM").as_deref() == Ok("1")
}

pub(super) fn eligible(state: &State, rows: usize) -> Option<&Session> {
    state.prompt_bf16.as_ref().filter(|_| rows > 2)
}

pub(super) fn receipt(value: Option<&Session>) -> Value {
    json!({
        "requested": requested(),
        "active": value.is_some(),
        "uses": value.map_or(0, |s| s.projections.get()),
        "input_batches": value.map_or(0, |s| s.input_batches.get()),
        "workspace_bytes": value.map_or(0, |s| s.stage.bytes + s.wide_bytes_allocated()),
        "plan_reference_rows": Q1_PROMPT_PREFILL_BASE_ROWS,
        "compute": "q1_group128_bf16_staged_nonsplit_f32_accum",
        "scope": "prompt_projections_only",
    })
}

pub(super) fn open(
    runtime: RuntimeApi,
    driver: DriverApi,
    module: CudaModule,
    major: i32,
) -> Result<Option<Session>, String> {
    if !requested() || major < 8 {
        return Ok(None);
    }
    let bind = |name: &str| -> Result<usize, String> {
        let symbol = CString::new(name).map_err(|e| e.to_string())?;
        let mut function = std::ptr::null_mut();
        let status =
            unsafe { (driver.module_get_function)(&mut function, module, symbol.as_ptr()) };
        if status != 0 || function.is_null() {
            return Err(format!("q1_prompt_function_load:{name}:{status}"));
        }
        Ok(function as usize)
    };
    Ok(Some(Session {
        expand: bind("q1_prompt_expand_bf16")?,
        convert: bind("q1_prompt_input_bf16")?,
        add: bind("q1_prompt_add_residual")?,
        stage: unsafe { allocate_device_bytes(runtime, SCRATCH_BYTES, "q1_prompt_bf16")? },
        wide_input: None,
        plans: RefCell::new(PromptPlans::for_prompt_tiles(Q1_PROMPT_PREFILL_BASE_ROWS)),
        projections: Default::default(),
        input_batches: Default::default(),
    }))
}

fn validate(batch: usize, cols: usize, offsets: &[u64], rows: &[u64]) -> Result<(), String> {
    if !(3..=Q1_PROMPT_PREFILL_MAX_ROWS).contains(&batch)
        || !(1..=4).contains(&rows.len())
        || rows.len() != offsets.len()
        || !matches!(cols, K | N) && cols != Q1_LINEAR_VALUE_DIM as usize
    {
        return Err("q1_prompt_bf16_shape".into());
    }
    let mut next = 0;
    for (&offset, &n) in offsets.iter().zip(rows) {
        if offset != next || n == 0 || n % 4 != 0 || n > (WEIGHT_VALUES / cols) as u64 {
            return Err("q1_prompt_bf16_projection_shape".into());
        }
        next += batch as u64 * n;
    }
    Ok(())
}

impl Session {
    pub(super) fn wide_bytes_allocated(&self) -> usize {
        self.wide_input.as_ref().map_or(0, |v| v.bytes)
    }

    pub(super) fn reserve_input(&mut self, runtime: RuntimeApi, rows: usize) -> Result<(), String> {
        let bytes = wide_bytes(rows).ok_or("q1_prompt_bf16_capacity")?;
        if bytes > self.wide_bytes_allocated() {
            self.wide_input = Some(unsafe {
                allocate_device_bytes(runtime, bytes, "q1_prompt_bf16_large_input")?
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn project(
        &self,
        driver: DriverApi,
        stream: CudaStream,
        weights: &[*const u8],
        offsets: &[u64],
        rows: &[u64],
        mut input: *const c_void,
        mut up: *const c_void,
        output: *mut c_void,
        batch: usize,
        cols: usize,
    ) -> Result<(), String> {
        validate(batch, cols, offsets, rows)?;
        if input.is_null()
            || output.is_null()
            || weights.len() != rows.len()
            || weights.iter().any(|p| p.is_null())
        {
            return Err("q1_prompt_bf16_address_or_count".into());
        }
        let mut plans = self.plans.borrow_mut();
        let mut weight = self.stage.pointer;
        let mut x = if batch <= Q1_PROMPT_PREFILL_BASE_ROWS {
            unsafe { weight.cast::<u16>().add(WEIGHT_VALUES) }
        } else {
            self.wide_input.as_ref()
                .filter(|v| v.bytes >= batch * cols * 2)
                .ok_or("q1_prompt_bf16_large_input_not_reserved")?
                .pointer.cast::<u16>()
        };
        let mut values = (batch * cols) as u32;
        launch_grid(
            driver,
            self.convert,
            (values as usize).div_ceil(256),
            1,
            1,
            stream,
            &mut [
                (&mut input as *mut *const c_void).cast(),
                (&mut up as *mut *const c_void).cast(),
                (&mut x as *mut *mut u16).cast(),
                (&mut values as *mut u32).cast(),
            ],
        )?;
        self.input_batches.set(self.input_batches.get() + 1);
        for ((&source, &offset), &n) in weights.iter().zip(offsets).zip(rows) {
            let mut packed = source;
            let mut groups = (cols * n as usize / 128) as u32;
            let request = CudaBf16ProjectionRequest {
                input_bf16_device_address: x as u64,
                weight_bf16_device_address: weight as u64,
                output_f32_device_address: unsafe { output.cast::<f32>().add(offset as usize) }
                    as u64,
                rows: batch,
                input_size: cols,
                output_size: n as usize,
            };
            if !plans.eligible(&request) {
                return Err("q1_prompt_bf16_plan_ineligible".into());
            }
            launch_grid(
                driver,
                self.expand,
                (groups as usize).div_ceil(16),
                1,
                1,
                stream,
                &mut [
                    (&mut packed as *mut *const u8).cast(),
                    (&mut weight as *mut *mut c_void).cast(),
                    (&mut groups as *mut u32).cast(),
                ],
            )?;
            plans.submit(request, stream as u64)?;
            SubmissionCounts::record(|counts| counts.projections += 1);
            self.projections.set(self.projections.get() + 1);
        }
        Ok(())
    }

    pub(super) fn residual(
        &self,
        driver: DriverApi,
        stream: CudaStream,
        mut output: *mut c_void,
        mut residual: *const c_void,
        mut scale: f32,
        batch: usize,
    ) -> Result<(), String> {
        if residual.is_null()
            || output.is_null()
            || std::ptr::eq(output, residual)
            || !scale.is_finite()
        {
            return Err("q1_prompt_bf16_residual".into());
        }
        if !(3..=Q1_PROMPT_PREFILL_MAX_ROWS).contains(&batch) {
            return Err("q1_prompt_bf16_residual_batch".into());
        }
        let mut count = (batch * K) as u32;
        launch_grid(
            driver,
            self.add,
            (count as usize).div_ceil(256),
            1,
            1,
            stream,
            &mut [
                (&mut output as *mut *mut c_void).cast(),
                (&mut residual as *mut *const c_void).cast(),
                (&mut scale as *mut f32).cast(),
                (&mut count as *mut u32).cast(),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_tiles_reuse_one_weight_stage_without_overlapping_activations() {
        let b = Q1_PROMPT_PREFILL_MAX_ROWS;
        assert_eq!(K % 128,0);
        assert_eq!(N % 128,0);
        assert_eq!(SCRATCH_BYTES, 2 * (K*N + 1_024*N));
        assert_eq!(wide_bytes(2_048), Some(2 * 2_048 * N));
        assert_eq!(wide_bytes(b), Some(2 * b * N));
        assert_eq!(wide_bytes(1_024), None);
        assert_eq!(wide_bytes(usize::MAX), None);
        assert!(validate(b, K, &[0,(b*N) as u64], &[N as u64;2]).is_ok());
        assert!(validate(b, N, &[0], &[K as u64]).is_ok());
        for bad in [0,1,2,b+1] {
            assert!(validate(bad, K, &[0], &[N as u64]).is_err());
        }
        assert!(validate(3, K, &[0], &[N as u64+4]).is_err());
        assert!(validate(3, N, &[0], &[K as u64+4]).is_err());
        assert!(validate(3, K, &[0,1], &[N as u64;2]).is_err());
        assert!(validate(3, K, &[0], &[N as u64;2]).is_err());
        assert!(validate(3, K, &[0], &[0]).is_err());
        assert!(validate(3, K+1, &[0], &[4]).is_err());
    }
}
