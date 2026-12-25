//! Shape-stable BF16 input / F32 output prompt projections.
//! Plan at one reference width per (K, N), then validate the same non-split
//! algorithm for each actual row count. No workspace or padding is needed.
use crate::bf16_projection_runtime::CudaBf16ProjectionRequest as Request;
use crate::qwen35_block_tail_runtime::{open_first, symbol};
use libc::{c_int, c_void};
use std::collections::HashMap;
use std::ptr::null_mut;
use std::sync::OnceLock;

type Ptr = *mut c_void;
type Op = unsafe extern "C" fn(Ptr) -> c_int;
type Create = unsafe extern "C" fn(*mut Ptr) -> c_int;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Algorithm([u64; 8]);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Heuristic {
    algorithm: Algorithm,
    workspace: usize,
    state: c_int,
    waves: f32,
    reserved: [c_int; 4],
}

#[derive(Clone, Copy)]
struct Api {
    create: Create,
    destroy: Op,
    layout: unsafe extern "C" fn(*mut Ptr, c_int, u64, u64, i64) -> c_int,
    free_layout: Op,
    desc: unsafe extern "C" fn(*mut Ptr, c_int, c_int) -> c_int,
    free_desc: Op,
    set: unsafe extern "C" fn(Ptr, c_int, *const c_void, usize) -> c_int,
    preference: Create,
    set_preference: unsafe extern "C" fn(Ptr, c_int, *const c_void, usize) -> c_int,
    free_preference: Op,
    heuristic: unsafe extern "C" fn(
        Ptr,
        Ptr,
        Ptr,
        Ptr,
        Ptr,
        Ptr,
        Ptr,
        c_int,
        *mut Heuristic,
        *mut c_int,
    ) -> c_int,
    attribute:
        unsafe extern "C" fn(*const Algorithm, c_int, *mut c_void, usize, *mut usize) -> c_int,
    check: unsafe extern "C" fn(
        Ptr,
        Ptr,
        Ptr,
        Ptr,
        Ptr,
        Ptr,
        *const Algorithm,
        *mut Heuristic,
    ) -> c_int,
    matmul: unsafe extern "C" fn(
        Ptr,
        Ptr,
        *const f32,
        Ptr,
        Ptr,
        Ptr,
        Ptr,
        *const f32,
        Ptr,
        Ptr,
        Ptr,
        Ptr,
        *const Algorithm,
        Ptr,
        usize,
        Ptr,
    ) -> c_int,
}

fn api() -> Result<Api, String> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let lib = open_first(&["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"])?;
        // Keep the library open for the process lifetime, as with the CUDA loader.
        unsafe {
            Ok(Api {
                create: symbol(lib, "cublasLtCreate")?,
                destroy: symbol(lib, "cublasLtDestroy")?,
                layout: symbol(lib, "cublasLtMatrixLayoutCreate")?,
                free_layout: symbol(lib, "cublasLtMatrixLayoutDestroy")?,
                desc: symbol(lib, "cublasLtMatmulDescCreate")?,
                free_desc: symbol(lib, "cublasLtMatmulDescDestroy")?,
                set: symbol(lib, "cublasLtMatmulDescSetAttribute")?,
                preference: symbol(lib, "cublasLtMatmulPreferenceCreate")?,
                set_preference: symbol(lib, "cublasLtMatmulPreferenceSetAttribute")?,
                free_preference: symbol(lib, "cublasLtMatmulPreferenceDestroy")?,
                heuristic: symbol(lib, "cublasLtMatmulAlgoGetHeuristic")?,
                attribute: symbol(lib, "cublasLtMatmulAlgoConfigGetAttribute")?,
                check: symbol(lib, "cublasLtMatmulAlgoCheck")?,
                matmul: symbol(lib, "cublasLtMatmul")?,
            })
        }
    })
    .clone()
}

fn checked(code: c_int, op: &str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("cuda_bf16_prompt_plan:{op}:{code}"))
    }
}

struct Owner(Ptr, Op);
impl Drop for Owner {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                (self.1)(self.0);
            }
        }
    }
}
impl Owner {
    fn create(f: Create, free: Op) -> Result<Self, String> {
        let mut p = null_mut();
        checked(unsafe { f(&mut p) }, "create")?;
        if p.is_null() {
            return Err("cuda_bf16_prompt_null_handle".into());
        }
        Ok(Owner(p, free))
    }
    fn matrix(api: Api, kind: c_int, rows: usize, columns: usize) -> Result<Self, String> {
        let mut p = null_mut();
        checked(
            unsafe { (api.layout)(&mut p, kind, rows as u64, columns as u64, rows as i64) },
            "layout",
        )?;
        Ok(Owner(p, api.free_layout))
    }
}

const BF16: c_int = 14;
const F32: c_int = 0;
const COMPUTE_F32: c_int = 68;
const TRANSA: c_int = 3;
const TRANSPOSE: c_int = 1;
const SPLIT_K: c_int = 2;
const PREF_MIN_ALIGNMENT_C_BYTES: c_int = 7;
const PREF_MIN_ALIGNMENT_D_BYTES: c_int = 8;
const MIN_OUTPUT_ALIGNMENT: u32 = 16;

struct Plan {
    weight: Owner,
    algorithm: Algorithm,
    // One active set of layouts. A long conversation does not accumulate
    // descriptors for every previous user message length.
    shape: Option<(usize, Owner, Owner)>,
}
struct Context {
    api: Api,
    operation: Owner,
    handle: Owner,
}
impl Context {
    fn new() -> Result<Self, String> {
        let a = api()?;
        let handle = Owner::create(a.create, a.destroy)?;
        let mut op = null_mut();
        checked(unsafe { (a.desc)(&mut op, COMPUTE_F32, F32) }, "desc")?;
        let operation = Owner(op, a.free_desc);
        checked(
            unsafe {
                (a.set)(
                    op,
                    TRANSA,
                    (&TRANSPOSE as *const c_int).cast(),
                    std::mem::size_of::<c_int>(),
                )
            },
            "transpose",
        )?;
        Ok(Self {
            api: a,
            operation,
            handle,
        })
    }

    fn plan(&self, k: usize, n: usize, reference: usize) -> Result<Plan, String> {
        let a = self.api;
        let w = Owner::matrix(a, BF16, k, n)?;
        let x = Owner::matrix(a, BF16, k, reference)?;
        let y = Owner::matrix(a, F32, n, reference)?;
        let pref = Owner::create(a.preference, a.free_preference)?;
        // Packed projection offsets vary with prompt length. Select the same
        // implementation even when a tail moves C/D off the allocation base.
        for attr in [PREF_MIN_ALIGNMENT_C_BYTES, PREF_MIN_ALIGNMENT_D_BYTES] {
            checked(
                unsafe {
                    (a.set_preference)(
                        pref.0,
                        attr,
                        (&MIN_OUTPUT_ALIGNMENT as *const u32).cast(),
                        std::mem::size_of::<u32>(),
                    )
                },
                "output_alignment",
            )?;
        }
        let mut items = [Heuristic::default(); 16];
        let mut count = 0;
        checked(
            unsafe {
                (a.heuristic)(
                    self.handle.0,
                    self.operation.0,
                    w.0,
                    x.0,
                    y.0,
                    y.0,
                    pref.0,
                    items.len() as c_int,
                    items.as_mut_ptr(),
                    &mut count,
                )
            },
            "heuristic",
        )?;
        for item in items.iter().take(count.max(0) as usize) {
            if item.state != 0 || item.workspace != 0 {
                continue;
            }
            let mut split = 0u32;
            let mut size = 0;
            checked(
                unsafe {
                    (a.attribute)(
                        &item.algorithm,
                        SPLIT_K,
                        (&mut split as *mut u32).cast(),
                        std::mem::size_of::<u32>(),
                        &mut size,
                    )
                },
                "split_k",
            )?;
            if size == std::mem::size_of::<u32>() && split <= 1 {
                return Ok(Plan {
                    weight: w,
                    algorithm: item.algorithm,
                    shape: None,
                });
            }
        }
        Err("cuda_bf16_prompt_no_nonsplit_algorithm".into())
    }
}

#[derive(Default)]
pub(crate) struct PromptPlans {
    plans: HashMap<(usize, usize), Plan>,
    context: Option<Context>,
    reference: usize,
    all_shapes: bool,
    diagnose: bool,
}

pub(crate) fn reference_rows(value: Option<&str>) -> Result<usize, String> {
    match value.map(str::trim) {
        None | Some("" | "0") => Ok(0),
        Some(s) => s
            .parse::<usize>()
            .ok()
            .filter(|v| (1..=i32::MAX as usize).contains(v))
            .ok_or_else(|| "cuda_bf16_invalid_prompt_reference_rows".to_owned()),
    }
}

impl PromptPlans {
    pub(crate) fn for_prompt_tiles(reference: usize) -> Self {
        Self {
            reference,
            all_shapes: true,
            ..Self::default()
        }
    }

    pub(crate) fn from_env() -> Result<Self, String> {
        let value = std::env::var("LOKAI_CUDA_BF16_PROMPT_REFERENCE_ROWS").ok();
        let reference = reference_rows(value.as_deref())?;
        let all_shapes = match std::env::var("LOKAI_CUDA_BF16_PROMPT_PLAN_SCOPE").as_deref() {
            Ok("all") if reference != 0 => true,
            Ok("narrow" | "") | Err(&std::env::VarError::NotPresent) => false,
            _ => return Err("cuda_bf16_invalid_prompt_plan_scope".into()),
        };
        Ok(Self {
            reference,
            all_shapes,
            diagnose: matches!(
                std::env::var("LOKAI_CUDA_BF16_TRACK_DISPATCH").as_deref(),
                Ok("1")
            ),
            ..Self::default()
        })
    }

    pub(crate) fn scope(&self) -> &'static str {
        if self.reference == 0 {
            "disabled"
        } else if self.all_shapes {
            "all"
        } else {
            "narrow"
        }
    }

    pub(crate) fn eligible(&self, request: &Request) -> bool {
        let admitted = self.reference > 0
            && request.rows > 2
            // Even an expanding matrix can trigger a different cuBLAS
            // reduction on the last short tile of a retained append.
            && (self.all_shapes || request.input_size > request.output_size)
            && request.output_f32_device_address % u64::from(MIN_OUTPUT_ALIGNMENT) == 0
            && request.input_bf16_device_address % 256 == 0
            && request.weight_bf16_device_address % 256 == 0;
        if self.diagnose && request.rows > 2 {
            eprintln!(
                "bf16_prompt_plan rows={} k={} n={} align={}/{}/{} planned={admitted}",
                request.rows,
                request.input_size,
                request.output_size,
                request.weight_bf16_device_address % 256,
                request.input_bf16_device_address % 256,
                request.output_f32_device_address % 256
            );
        }
        admitted
    }

    // The caller has validated contiguous input/weight/output and locked
    // the projection session. The operation is submitted on its own stream.
    pub(crate) fn submit(&mut self, request: Request, stream: u64) -> Result<(), String> {
        if self.context.is_none() {
            self.context = Some(Context::new()?);
        }
        let ctx = self
            .context
            .as_ref()
            .ok_or("cuda_bf16_prompt_context_missing")?;
        let (k, n) = (request.input_size, request.output_size);
        let plan = match self.plans.entry((k, n)) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(ctx.plan(k, n, self.reference)?)
            }
        };
        let a = ctx.api;
        if plan.shape.as_ref().map(|s| s.0) != Some(request.rows) {
            let b = Owner::matrix(a, BF16, k, request.rows)?;
            let d = Owner::matrix(a, F32, n, request.rows)?;
            let mut proof = Heuristic::default();
            checked(
                unsafe {
                    (a.check)(
                        ctx.handle.0,
                        ctx.operation.0,
                        plan.weight.0,
                        b.0,
                        d.0,
                        d.0,
                        &plan.algorithm,
                        &mut proof,
                    )
                },
                "shape",
            )?;
            checked(proof.state, "shape_status")?;
            if proof.workspace != 0 {
                return Err("cuda_bf16_prompt_unexpected_workspace".into());
            }
            plan.shape = Some((request.rows, b, d));
        }
        let (_, b, d) = plan
            .shape
            .as_ref()
            .ok_or("cuda_bf16_prompt_shape_missing")?;
        let output = request.output_f32_device_address as Ptr;
        checked(
            unsafe {
                (a.matmul)(
                    ctx.handle.0,
                    ctx.operation.0,
                    &1.0f32,
                    request.weight_bf16_device_address as Ptr,
                    plan.weight.0,
                    request.input_bf16_device_address as Ptr,
                    b.0,
                    &0.0f32,
                    output,
                    d.0,
                    output,
                    d.0,
                    &plan.algorithm,
                    null_mut(),
                    0,
                    stream as Ptr,
                )
            },
            "matmul",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lt_reference_is_not_a_context_limit_or_decode_path() {
        assert_eq!(std::mem::size_of::<Heuristic>(), 96);
        assert_eq!(reference_rows(None), Ok(0));
        assert_eq!(reference_rows(Some("0")), Ok(0));
        assert!(reference_rows(Some("-2")).is_err());
        assert!(reference_rows(Some("2147483648")).is_err());
        let plan = PromptPlans {
            reference: reference_rows(Some("4096")).unwrap(),
            ..PromptPlans::default()
        };
        let mut q = Request {
            input_bf16_device_address: 512,
            weight_bf16_device_address: 256,
            output_f32_device_address: 1024,
            input_size: 8192,
            output_size: 256,
            rows: 16384,
        };
        assert!(!PromptPlans::default().eligible(&q));
        assert!(plan.eligible(&q));
        q.rows = 1;
        assert!(!plan.eligible(&q));
        q.rows = 256;
        q.output_size = 8192;
        assert!(!plan.eligible(&q));
        let wide = PromptPlans {
            all_shapes: true,
            reference: 4096,
            ..PromptPlans::default()
        };
        assert_eq!(PromptPlans::default().scope(), "disabled");
        assert_eq!(plan.scope(), "narrow");
        assert_eq!(wide.scope(), "all");
        assert!(wide.eligible(&q));
        q.input_size = 2048;
        for rows in [1, 2, 3, 956, 1408, 5180] {
            q.rows = rows;
            assert_eq!(wide.eligible(&q), rows > 2);
        }
        q.output_f32_device_address = 1032;
        assert!(!wide.eligible(&q));
        q.output_f32_device_address = 1024;
        q.output_size = 32;
        for offset in [0, 16, 32, 64, 192] {
            q.output_f32_device_address = 1024 + offset;
            assert!(plan.eligible(&q));
        }
        q.output_f32_device_address = 1032;
        assert!(!plan.eligible(&q));
        q.output_f32_device_address = 1024;
        q.output_size = 4;
        q.weight_bf16_device_address += 2;
        assert!(!plan.eligible(&q));
    }
}
