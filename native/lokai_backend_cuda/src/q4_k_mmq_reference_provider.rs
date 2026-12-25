//! Q4_K MMQ provider ABI used by the Lokai-owned module and the reference
//! implementation retained for qualification comparisons.

use libloading::Library;
use sha2::{Digest, Sha256};
use std::ffi::c_void;
use std::fs::File;
use std::io::Read;
use std::path::Path;

const Q4_K_MMQ_ABI: i32 = 100_200;
const GGML_TYPE_Q4_K: i32 = 12;
const GGML_TYPE_Q2_0: i32 = 42;
const GGML_TYPE_IQ4_XS: i32 = 23;
const GGML_TYPE_IQ4_NL: i32 = 20;
const GGML_TYPE_Q8_0: i32 = 8;
const Q4_K_BLOCK_VALUES: usize = 256;
const Q4_K_BLOCK_BYTES: usize = 144;
const Q2_0_BLOCK_VALUES: usize = 64;
const Q2_0_BLOCK_BYTES: usize = 18;

fn pointer_group_tile_hint(maximum_rows: usize, preferred_rows: Option<usize>) -> Result<i64, String> {
    let rows = preferred_rows.unwrap_or(maximum_rows);
    if rows == 0 || rows > maximum_rows {
        return Err("pointer_group_mmq_tile_hint_outside_launch_coverage".into());
    }
    i64::try_from(rows).map_err(|_| "pointer_group_mmq_tile_hint_overflow".into())
}

type StrataKqAbi = unsafe extern "C" fn() -> i32;
type StrataKqInit = unsafe extern "C" fn(i32) -> i32;
type StrataKqRun = unsafe extern "C" fn(i32, i32, *const c_void, *mut c_void) -> i32;
type LokaiQRunTab =
    unsafe extern "C" fn(i32, i32, *const c_void, *const u64, i32, *mut c_void) -> i32;
type LokaiQPointerGroupSupports = unsafe extern "C" fn(i32) -> i32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmqWeightFormat {
    Q2_0,
    Q4K,
    Iq4Xs,
    Iq4Nl,
    Q8_0,
}

impl MmqWeightFormat {
    fn type_id(self) -> i32 {
        match self {
            Self::Q2_0 => GGML_TYPE_Q2_0,
            Self::Q4K => GGML_TYPE_Q4_K,
            Self::Iq4Xs => GGML_TYPE_IQ4_XS,
            Self::Iq4Nl => GGML_TYPE_IQ4_NL,
            Self::Q8_0 => GGML_TYPE_Q8_0,
        }
    }

    fn block_values(self) -> usize {
        match self {
            Self::Q2_0 => Q2_0_BLOCK_VALUES,
            Self::Q4K | Self::Iq4Xs => Q4_K_BLOCK_VALUES,
            Self::Iq4Nl | Self::Q8_0 => 32,
        }
    }
}
type LokaiQQuantize = unsafe extern "C" fn(
    i32,
    i32,
    *const f32,
    *const i32,
    *mut c_void,
    i64,
    i64,
    i64,
    *mut c_void,
) -> i32;
type LokaiQSwiglu = unsafe extern "C" fn(i32, *const f32, *mut f32, i64, i64, *mut c_void) -> i32;
type LokaiQQuantizeScatter = unsafe extern "C" fn(
    i32, i32, *const f32, *const i32, *mut c_void, i64, i64, i64, i32, *mut c_void,
) -> i32;
type LokaiQSwigluSplit =
    unsafe extern "C" fn(i32, *const f32, *const f32, *mut f32, i64, *mut c_void) -> i32;

#[repr(C)]
struct MmqArgs {
    x: *const i8,
    type_x: i32,
    y: *const i32,
    ids_dst: *const i32,
    expert_bounds: *const i32,
    dst: *mut f32,
    y_scale: *const f32,
    ncols_x: i64,
    nrows_x: i64,
    ncols_dst: i64,
    stride_row_x: i64,
    ncols_y: i64,
    nrows_dst: i64,
    nchannels_x: i64,
    nchannels_y: i64,
    stride_channel_x: i64,
    stride_channel_y: i64,
    stride_channel_dst: i64,
    nsamples_x: i64,
    nsamples_y: i64,
    stride_sample_x: i64,
    stride_sample_y: i64,
    stride_sample_dst: i64,
    ncols_max: i64,
    ncols_opt: i64,
}

const _: () = assert!(std::mem::size_of::<MmqArgs>() == 200);

#[derive(Clone, Copy, Debug)]
pub struct Q4KMmqReferenceRequest {
    pub weight_device_address: u64,
    pub q8_device_address: u64,
    pub ids_device_address: u64,
    pub bounds_device_address: u64,
    pub output_device_address: u64,
    pub stream_address: u64,
    pub batch: usize,
    pub input_cols: usize,
    pub output_rows: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Q2MmqReferenceRequest {
    pub weight_device_address: u64,
    pub q8_device_address: u64,
    pub ids_device_address: u64,
    pub bounds_device_address: u64,
    pub output_device_address: u64,
    pub stream_address: u64,
    pub batch: usize,
    pub input_cols: usize,
    pub output_rows: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Q2MmqGroupedReferenceRequest {
    pub weight_device_address: u64,
    pub weight_channel_stride_bytes: usize,
    pub q8_device_address: u64,
    pub ids_device_address: u64,
    pub bounds_device_address: u64,
    pub output_device_address: u64,
    pub stream_address: u64,
    pub channel_count: usize,
    pub total_rows: usize,
    pub maximum_channel_rows: usize,
    pub input_cols: usize,
    pub output_rows: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct MmqPointerGroupRequest<'a> {
    pub weight_device_addresses: &'a [u64],
    pub q8_device_address: u64,
    pub ids_device_address: u64,
    pub bounds_device_address: u64,
    pub output_device_address: u64,
    pub stream_address: u64,
    pub total_rows: usize,
    pub maximum_channel_rows: usize,
    pub input_cols: usize,
    pub output_rows: usize,
}

pub type Q2MmqPointerGroupRequest<'a> = MmqPointerGroupRequest<'a>;

#[derive(Clone, Copy, Debug)]
pub struct MmqQuantizeRequest {
    pub input_device_address: u64,
    pub source_rows_device_address: u64,
    pub q8_device_address: u64,
    pub stream_address: u64,
    pub input_cols: usize,
    pub input_stride: usize,
    pub rows: usize,
}

pub type Q2MmqQuantizeRequest = MmqQuantizeRequest;

pub struct Q4KMmqReferenceProvider {
    _library: Library,
    run: StrataKqRun,
    run_tab: Option<LokaiQRunTab>,
    pointer_group_supports: Option<LokaiQPointerGroupSupports>,
    quantize: Option<LokaiQQuantize>,
    quantize_scatter: Option<LokaiQQuantizeScatter>,
    swiglu: Option<LokaiQSwiglu>,
    swiglu_split: Option<LokaiQSwigluSplit>,
    provider_id: &'static str,
}

unsafe impl Send for Q4KMmqReferenceProvider {}
unsafe impl Sync for Q4KMmqReferenceProvider {}

impl Q4KMmqReferenceProvider {
    pub fn load(path: &Path, expected_sha256: Option<&str>) -> Result<Self, String> {
        if !path.is_file() {
            return Err(format!(
                "q4_k_mmq_reference_library_missing:{}",
                path.display()
            ));
        }
        if let Some(expected) = expected_sha256 {
            let expected = expected.trim().to_ascii_lowercase();
            if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                return Err("q4_k_mmq_provider_sha256_invalid".into());
            }
            let mut file = File::open(path).map_err(|error| {
                format!("q4_k_mmq_provider_hash_open:{}:{error}", path.display())
            })?;
            let mut digest = Sha256::new();
            let mut buffer = [0_u8; 1024 * 1024];
            loop {
                let read = file.read(&mut buffer).map_err(|error| {
                    format!("q4_k_mmq_provider_hash_read:{}:{error}", path.display())
                })?;
                if read == 0 {
                    break;
                }
                digest.update(&buffer[..read]);
            }
            let actual = format!("{:x}", digest.finalize());
            if actual != expected {
                return Err(format!(
                    "q4_k_mmq_provider_sha256_mismatch:{actual}:{expected}"
                ));
            }
        }
        let library = unsafe { Library::new(path) }.map_err(|error| {
            format!("q4_k_mmq_reference_library_open:{}:{error}", path.display())
        })?;
        let lokai_symbols = unsafe {
            (
                library.get::<StrataKqAbi>(b"lokai_q4_k_mmq_abi\0"),
                library.get::<StrataKqInit>(b"lokai_q4_k_mmq_init\0"),
                library.get::<StrataKqRun>(b"lokai_q4_k_mmq_run\0"),
                library
                    .get::<LokaiQRunTab>(b"lokai_q_mmq_run_tab\0")
                    .ok()
                    .map(|symbol| *symbol),
                library
                    .get::<LokaiQQuantize>(b"lokai_q_mmq_quantize\0")
                    .ok()
                    .map(|symbol| *symbol),
                library
                    .get::<LokaiQSwiglu>(b"lokai_q_mmq_swiglu\0")
                    .ok()
                    .map(|symbol| *symbol),
                library
                    .get::<LokaiQSwigluSplit>(b"lokai_q_mmq_swiglu_split\0")
                    .ok()
                    .map(|symbol| *symbol),
            )
        };
        let (abi, init, run, run_tab, quantize, swiglu, swiglu_split, provider_id) =
            match lokai_symbols {
                (Ok(abi), Ok(init), Ok(run), run_tab, quantize, swiglu, swiglu_split) => (
                    *abi,
                    *init,
                    *run,
                    run_tab,
                    quantize,
                    swiglu,
                    swiglu_split,
                    "lokai.q4_k_mmq.v1",
                ),
                _ => {
                    let abi = unsafe { library.get::<StrataKqAbi>(b"strata_kq_abi\0") }
                        .map(|symbol| *symbol)
                        .map_err(|error| format!("q4_k_mmq_abi_symbol:{error}"))?;
                    let init = unsafe { library.get::<StrataKqInit>(b"strata_kq_init\0") }
                        .map(|symbol| *symbol)
                        .map_err(|error| format!("q4_k_mmq_init_symbol:{error}"))?;
                    let run = unsafe { library.get::<StrataKqRun>(b"strata_kq_run\0") }
                        .map(|symbol| *symbol)
                        .map_err(|error| format!("q4_k_mmq_run_symbol:{error}"))?;
                    (
                        abi,
                        init,
                        run,
                        None,
                        None,
                        None,
                        None,
                        "strata.q4_k_mmq.reference.v1",
                    )
                }
            };
        let actual_abi = unsafe { abi() };
        if actual_abi != Q4_K_MMQ_ABI {
            return Err(format!("q4_k_mmq_abi_mismatch:{actual_abi}:{Q4_K_MMQ_ABI}"));
        }
        let status = unsafe { init(0) };
        if status != 0 {
            return Err(format!("q4_k_mmq_reference_init_failed:{status}"));
        }
        let pointer_group_supports = unsafe {
            library.get::<LokaiQPointerGroupSupports>(b"lokai_q_mmq_pointer_group_supports\0")
                .ok().map(|symbol| *symbol)
        };
        let quantize_scatter = unsafe {
            library.get::<LokaiQQuantizeScatter>(b"lokai_q_mmq_quantize_scatter\0")
                .ok().map(|symbol| *symbol)
        };
        Ok(Self {
            _library: library,
            run,
            run_tab,
            pointer_group_supports,
            quantize,
            quantize_scatter,
            swiglu,
            swiglu_split,
            provider_id,
        })
    }

    pub fn provider_id(&self) -> &'static str {
        self.provider_id
    }

    pub fn q2_provider_id(&self) -> &'static str {
        match self.provider_id {
            "lokai.q4_k_mmq.v1" => "lokai.q2_0_mmq.v1",
            _ => "reference.q2_0_mmq.v1",
        }
    }

    pub fn q2_grouped_provider_id(&self) -> &'static str {
        if self.quantize.is_some() && self.swiglu.is_some() {
            "lokai.q2_0.grouped_mmq.v1"
        } else {
            "q2_0.grouped_mmq.unavailable"
        }
    }

    pub fn q2_pointer_group_provider_id(&self) -> &'static str {
        if self.run_tab.is_some() && self.quantize.is_some() && self.swiglu_split.is_some() {
            "lokai.q2_0.pointer_group_mmq.v1"
        } else {
            "q2_0.pointer_group_mmq.unavailable"
        }
    }

    pub fn q2_pointer_group_capacity(&self) -> usize {
        if self.run_tab.is_some() {
            16
        } else {
            0
        }
    }

    pub fn pointer_group_provider_id(&self, format: MmqWeightFormat) -> &'static str {
        if format == MmqWeightFormat::Q2_0 {
            return self.q2_pointer_group_provider_id();
        }
        if self.run_tab.is_some() && self.quantize.is_some() && self.swiglu_split.is_some()
            && self.pointer_group_supports.is_some_and(|supports| unsafe { supports(format.type_id()) } == 1)
        {
            match format {
                MmqWeightFormat::Q2_0 => unreachable!(),
                MmqWeightFormat::Q4K => "lokai.q4_k.pointer_group_mmq.v1",
                MmqWeightFormat::Iq4Xs => "lokai.iq4_xs.pointer_group_mmq.v1",
                MmqWeightFormat::Iq4Nl => "lokai.iq4_nl.pointer_group_mmq.v1",
                MmqWeightFormat::Q8_0 => "lokai.q8_0.pointer_group_mmq.v1",
            }
        } else {
            "pointer_group_mmq.unavailable"
        }
    }

    pub fn supports_pointer_group(&self, format: MmqWeightFormat) -> bool {
        self.pointer_group_provider_id(format).starts_with("lokai.")
    }

    pub fn supports_quantize_scatter(&self) -> bool {
        self.quantize_scatter.is_some()
    }

    pub fn enqueue_q2_swiglu(
        &self,
        gate_up_device_address: u64,
        output_device_address: u64,
        rows: usize,
        width: usize,
        stream_address: u64,
    ) -> Result<(), String> {
        let swiglu = self
            .swiglu
            .ok_or_else(|| "q2_0_mmq_swiglu_symbol_unavailable".to_string())?;
        if gate_up_device_address == 0 || output_device_address == 0 || rows == 0 || width == 0 {
            return Err(format!("q2_0_mmq_swiglu_geometry:{rows}:{width}"));
        }
        let status = unsafe {
            swiglu(
                0,
                gate_up_device_address as usize as *const f32,
                output_device_address as usize as *mut f32,
                i64::try_from(rows).map_err(|_| "q2_0_mmq_swiglu_rows_overflow")?,
                i64::try_from(width).map_err(|_| "q2_0_mmq_swiglu_width_overflow")?,
                stream_address as usize as *mut c_void,
            )
        };
        if status != 0 {
            return Err(format!("q2_0_mmq_swiglu_launch_failed:{status}"));
        }
        Ok(())
    }

    pub fn enqueue_q2_swiglu_split(
        &self,
        gate_device_address: u64,
        up_device_address: u64,
        output_device_address: u64,
        values: usize,
        stream_address: u64,
    ) -> Result<(), String> {
        let swiglu_split = self
            .swiglu_split
            .ok_or_else(|| "q2_0_mmq_swiglu_split_symbol_unavailable".to_string())?;
        if gate_device_address == 0
            || up_device_address == 0
            || output_device_address == 0
            || values == 0
        {
            return Err(format!("q2_0_mmq_swiglu_split_geometry:{values}"));
        }
        let status = unsafe {
            swiglu_split(
                0,
                gate_device_address as usize as *const f32,
                up_device_address as usize as *const f32,
                output_device_address as usize as *mut f32,
                i64::try_from(values).map_err(|_| "q2_0_mmq_swiglu_split_values_overflow")?,
                stream_address as usize as *mut c_void,
            )
        };
        if status != 0 {
            return Err(format!("q2_0_mmq_swiglu_split_launch_failed:{status}"));
        }
        Ok(())
    }

    pub fn enqueue_q2_quantize(&self, request: Q2MmqQuantizeRequest) -> Result<(), String> {
        self.enqueue_quantize(MmqWeightFormat::Q2_0, request)
    }

    pub fn enqueue_quantize(&self, format: MmqWeightFormat, request: MmqQuantizeRequest) -> Result<(), String> {
        let quantize = self
            .quantize
            .ok_or_else(|| "q2_0_mmq_quantize_symbol_unavailable".to_string())?;
        for (label, address) in [
            ("input", request.input_device_address),
            ("q8", request.q8_device_address),
        ] {
            if address == 0 {
                return Err(format!("q2_0_mmq_quantize_null_{label}"));
            }
        }
        if request.input_cols == 0
            || request.input_cols % 4 != 0
            || request.input_stride < request.input_cols
            || request.rows == 0
        {
            return Err(format!(
                "q2_0_mmq_quantize_geometry:{}:{}:{}",
                request.rows, request.input_cols, request.input_stride
            ));
        }
        let to_i64 = |value: usize, label: &str| {
            i64::try_from(value).map_err(|_| format!("q2_0_mmq_quantize_{label}_overflow"))
        };
        let source_rows = if request.source_rows_device_address == 0 {
            std::ptr::null()
        } else {
            request.source_rows_device_address as usize as *const i32
        };
        let status = unsafe {
            quantize(
                0,
                format.type_id(),
                request.input_device_address as usize as *const f32,
                source_rows,
                request.q8_device_address as usize as *mut c_void,
                to_i64(request.input_cols, "input_cols")?,
                to_i64(request.input_stride, "input_stride")?,
                to_i64(request.rows, "rows")?,
                request.stream_address as usize as *mut c_void,
            )
        };
        if status != 0 {
            return Err(format!("q2_0_mmq_quantize_launch_failed:{status}"));
        }
        Ok(())
    }

    pub fn enqueue_quantize_scatter(
        &self, format: MmqWeightFormat, request: MmqQuantizeRequest, top_k: usize,
    ) -> Result<bool, String> {
        let Some(launch) = self.quantize_scatter else { return Ok(false); };
        if request.input_device_address == 0 || request.source_rows_device_address == 0
            || request.q8_device_address == 0 || request.input_cols == 0
            || request.input_cols % 4 != 0 || request.input_stride < request.input_cols
            || request.rows == 0 || top_k == 0
            || request.rows.saturating_mul(top_k) > i32::MAX as usize
        {
            return Err("pointer_group_mmq_quantize_scatter_geometry".into());
        }
        let signed = |value| i64::try_from(value).map_err(|_| "pointer_group_mmq_quantize_scatter_overflow");
        let status = unsafe {
            launch(0, format.type_id(),
                request.input_device_address as usize as *const f32,
                request.source_rows_device_address as usize as *const i32,
                request.q8_device_address as usize as *mut c_void,
                signed(request.input_cols)?, signed(request.input_stride)?, signed(request.rows)?,
                top_k as i32, request.stream_address as usize as *mut c_void)
        };
        if status == 0 { Ok(true) } else { Err(format!("pointer_group_mmq_quantize_scatter_launch:{status}")) }
    }

    pub fn enqueue(&self, request: Q4KMmqReferenceRequest) -> Result<(), String> {
        for (label, address) in [
            ("weight", request.weight_device_address),
            ("q8", request.q8_device_address),
            ("ids", request.ids_device_address),
            ("bounds", request.bounds_device_address),
            ("output", request.output_device_address),
        ] {
            if address == 0 {
                return Err(format!("q4_k_mmq_reference_null_{label}"));
            }
        }
        if request.batch == 0
            || request.input_cols == 0
            || request.input_cols % Q4_K_BLOCK_VALUES != 0
            || request.output_rows == 0
        {
            return Err(format!(
                "q4_k_mmq_reference_geometry:{}:{}:{}",
                request.batch, request.input_cols, request.output_rows
            ));
        }
        let to_i64 = |value: usize, label: &str| {
            i64::try_from(value).map_err(|_| format!("q4_k_mmq_reference_{label}_overflow"))
        };
        let batch = to_i64(request.batch, "batch")?;
        let input_cols = to_i64(request.input_cols, "input_cols")?;
        let output_rows = to_i64(request.output_rows, "output_rows")?;
        let weight_blocks = request
            .output_rows
            .checked_mul(request.input_cols / Q4_K_BLOCK_VALUES)
            .ok_or_else(|| "q4_k_mmq_reference_weight_blocks_overflow".to_string())?;
        let arguments = MmqArgs {
            x: request.weight_device_address as usize as *const i8,
            type_x: GGML_TYPE_Q4_K,
            y: request.q8_device_address as usize as *const i32,
            ids_dst: request.ids_device_address as usize as *const i32,
            expert_bounds: request.bounds_device_address as usize as *const i32,
            dst: request.output_device_address as usize as *mut f32,
            y_scale: std::ptr::null(),
            ncols_x: input_cols,
            nrows_x: output_rows,
            ncols_dst: batch,
            stride_row_x: input_cols / Q4_K_BLOCK_VALUES as i64,
            ncols_y: batch,
            nrows_dst: output_rows,
            nchannels_x: 1,
            nchannels_y: 1,
            stride_channel_x: to_i64(weight_blocks, "weight_blocks")?,
            stride_channel_y: 0,
            stride_channel_dst: 0,
            nsamples_x: 1,
            nsamples_y: 1,
            stride_sample_x: 0,
            stride_sample_y: 0,
            stride_sample_dst: 0,
            ncols_max: batch,
            ncols_opt: batch,
        };
        debug_assert_eq!(
            weight_blocks
                .checked_mul(Q4_K_BLOCK_BYTES)
                .expect("validated weight block bytes"),
            request.output_rows * (request.input_cols / Q4_K_BLOCK_VALUES) * Q4_K_BLOCK_BYTES
        );
        let status = unsafe {
            (self.run)(
                0,
                GGML_TYPE_Q4_K,
                (&arguments as *const MmqArgs).cast::<c_void>(),
                request.stream_address as usize as *mut c_void,
            )
        };
        if status != 0 {
            return Err(format!("q4_k_mmq_reference_launch_failed:{status}"));
        }
        Ok(())
    }

    pub fn enqueue_q2(&self, request: Q2MmqReferenceRequest) -> Result<(), String> {
        let weight_channel_stride_bytes = request
            .output_rows
            .checked_mul(request.input_cols / Q2_0_BLOCK_VALUES)
            .and_then(|blocks| blocks.checked_mul(Q2_0_BLOCK_BYTES))
            .ok_or_else(|| "q2_0_mmq_reference_weight_bytes_overflow".to_string())?;
        self.enqueue_q2_grouped(Q2MmqGroupedReferenceRequest {
            weight_device_address: request.weight_device_address,
            weight_channel_stride_bytes,
            q8_device_address: request.q8_device_address,
            ids_device_address: request.ids_device_address,
            bounds_device_address: request.bounds_device_address,
            output_device_address: request.output_device_address,
            stream_address: request.stream_address,
            channel_count: 1,
            total_rows: request.batch,
            maximum_channel_rows: request.batch,
            input_cols: request.input_cols,
            output_rows: request.output_rows,
        })
    }

    pub fn enqueue_q2_grouped(&self, request: Q2MmqGroupedReferenceRequest) -> Result<(), String> {
        for (label, address) in [
            ("weight", request.weight_device_address),
            ("q8", request.q8_device_address),
            ("ids", request.ids_device_address),
            ("bounds", request.bounds_device_address),
            ("output", request.output_device_address),
        ] {
            if address == 0 {
                return Err(format!("q2_0_mmq_reference_null_{label}"));
            }
        }
        if request.channel_count == 0
            || request.total_rows == 0
            || request.maximum_channel_rows == 0
            || request.maximum_channel_rows > request.total_rows
            || request.input_cols == 0
            || request.input_cols % Q2_0_BLOCK_VALUES != 0
            || request.output_rows == 0
            || request.weight_channel_stride_bytes == 0
            || request.weight_channel_stride_bytes % Q2_0_BLOCK_BYTES != 0
        {
            return Err(format!(
                "q2_0_mmq_grouped_geometry:{}:{}:{}:{}:{}:{}",
                request.channel_count,
                request.total_rows,
                request.maximum_channel_rows,
                request.input_cols,
                request.output_rows,
                request.weight_channel_stride_bytes,
            ));
        }
        let to_i64 = |value: usize, label: &str| {
            i64::try_from(value).map_err(|_| format!("q2_0_mmq_grouped_{label}_overflow"))
        };
        let total_rows = to_i64(request.total_rows, "total_rows")?;
        let maximum_channel_rows = to_i64(request.maximum_channel_rows, "maximum_channel_rows")?;
        let input_cols = to_i64(request.input_cols, "input_cols")?;
        let output_rows = to_i64(request.output_rows, "output_rows")?;
        let matrix_blocks = request
            .output_rows
            .checked_mul(request.input_cols / Q2_0_BLOCK_VALUES)
            .ok_or_else(|| "q2_0_mmq_grouped_weight_blocks_overflow".to_string())?;
        let minimum_matrix_bytes = matrix_blocks
            .checked_mul(Q2_0_BLOCK_BYTES)
            .ok_or_else(|| "q2_0_mmq_grouped_weight_bytes_overflow".to_string())?;
        if request.weight_channel_stride_bytes < minimum_matrix_bytes {
            return Err(format!(
                "q2_0_mmq_grouped_weight_stride_too_small:{}:{}",
                request.weight_channel_stride_bytes, minimum_matrix_bytes,
            ));
        }
        let weight_channel_stride_blocks = request.weight_channel_stride_bytes / Q2_0_BLOCK_BYTES;
        let arguments = MmqArgs {
            x: request.weight_device_address as usize as *const i8,
            type_x: GGML_TYPE_Q2_0,
            y: request.q8_device_address as usize as *const i32,
            ids_dst: request.ids_device_address as usize as *const i32,
            expert_bounds: request.bounds_device_address as usize as *const i32,
            dst: request.output_device_address as usize as *mut f32,
            y_scale: std::ptr::null(),
            ncols_x: input_cols,
            nrows_x: output_rows,
            ncols_dst: total_rows,
            stride_row_x: input_cols / Q2_0_BLOCK_VALUES as i64,
            ncols_y: total_rows,
            nrows_dst: output_rows,
            nchannels_x: to_i64(request.channel_count, "channel_count")?,
            nchannels_y: to_i64(request.channel_count, "channel_count")?,
            stride_channel_x: to_i64(weight_channel_stride_blocks, "weight_channel_stride_blocks")?,
            stride_channel_y: 0,
            stride_channel_dst: 0,
            nsamples_x: 1,
            nsamples_y: 1,
            stride_sample_x: 0,
            stride_sample_y: 0,
            stride_sample_dst: 0,
            ncols_max: maximum_channel_rows,
            ncols_opt: maximum_channel_rows,
        };
        debug_assert_eq!(
            matrix_blocks
                .checked_mul(Q2_0_BLOCK_BYTES)
                .expect("validated weight block bytes"),
            request.output_rows * (request.input_cols / Q2_0_BLOCK_VALUES) * Q2_0_BLOCK_BYTES
        );
        let status = unsafe {
            (self.run)(
                0,
                GGML_TYPE_Q2_0,
                (&arguments as *const MmqArgs).cast::<c_void>(),
                request.stream_address as usize as *mut c_void,
            )
        };
        if status != 0 {
            return Err(format!("q2_0_mmq_grouped_launch_failed:{status}"));
        }
        Ok(())
    }

    pub fn enqueue_q2_pointer_group(
        &self,
        request: Q2MmqPointerGroupRequest<'_>,
    ) -> Result<(), String> {
        self.enqueue_pointer_group(MmqWeightFormat::Q2_0, request)
    }

    pub fn enqueue_pointer_group(
        &self,
        format: MmqWeightFormat,
        request: MmqPointerGroupRequest<'_>,
    ) -> Result<(), String> {
        self.enqueue_pointer_group_with_tile_hint(format, request, None)
    }

    pub fn enqueue_pointer_group_with_tile_hint(
        &self,
        format: MmqWeightFormat,
        request: MmqPointerGroupRequest<'_>,
        preferred_channel_rows: Option<usize>,
    ) -> Result<(), String> {
        if !self.supports_pointer_group(format) {
            return Err(format!("pointer_group_mmq_capability_unavailable:{format:?}"));
        }
        let run_tab = self
            .run_tab
            .ok_or_else(|| "q2_0_pointer_group_mmq_symbol_unavailable".to_string())?;
        if request.weight_device_addresses.is_empty()
            || request.weight_device_addresses.len() > 16
            || request
                .weight_device_addresses
                .iter()
                .any(|address| *address == 0)
        {
            return Err(format!(
                "q2_0_pointer_group_mmq_weights:{}",
                request.weight_device_addresses.len()
            ));
        }
        for (label, address) in [
            ("q8", request.q8_device_address),
            ("ids", request.ids_device_address),
            ("bounds", request.bounds_device_address),
            ("output", request.output_device_address),
        ] {
            if address == 0 {
                return Err(format!("q2_0_pointer_group_mmq_null_{label}"));
            }
        }
        if request.total_rows == 0
            || request.maximum_channel_rows == 0
            || request.maximum_channel_rows > request.total_rows
            || request.input_cols == 0
            || request.input_cols % format.block_values() != 0
            || request.output_rows == 0
        {
            return Err(format!(
                "q2_0_pointer_group_mmq_geometry:{}:{}:{}:{}:{}",
                request.weight_device_addresses.len(),
                request.total_rows,
                request.maximum_channel_rows,
                request.input_cols,
                request.output_rows,
            ));
        }
        let to_i64 = |value: usize, label: &str| {
            i64::try_from(value).map_err(|_| format!("q2_0_pointer_group_mmq_{label}_overflow"))
        };
        let total_rows = to_i64(request.total_rows, "total_rows")?;
        let maximum_channel_rows = to_i64(request.maximum_channel_rows, "maximum_channel_rows")?;
        let input_cols = to_i64(request.input_cols, "input_cols")?;
        let output_rows = to_i64(request.output_rows, "output_rows")?;
        let channel_count = to_i64(request.weight_device_addresses.len(), "channel_count")?;
        let matrix_blocks = request
            .output_rows
            .checked_mul(request.input_cols / format.block_values())
            .ok_or_else(|| "q2_0_pointer_group_mmq_weight_blocks_overflow".to_string())?;
        let optimal_channel_rows = pointer_group_tile_hint(
            request.maximum_channel_rows, preferred_channel_rows)?;
        let arguments = MmqArgs {
            x: std::ptr::null(),
            type_x: format.type_id(),
            y: request.q8_device_address as usize as *const i32,
            ids_dst: request.ids_device_address as usize as *const i32,
            expert_bounds: request.bounds_device_address as usize as *const i32,
            dst: request.output_device_address as usize as *mut f32,
            y_scale: std::ptr::null(),
            ncols_x: input_cols,
            nrows_x: output_rows,
            ncols_dst: total_rows,
            stride_row_x: input_cols / format.block_values() as i64,
            ncols_y: total_rows,
            nrows_dst: output_rows,
            nchannels_x: channel_count,
            nchannels_y: channel_count,
            stride_channel_x: to_i64(matrix_blocks, "weight_channel_stride_blocks")?,
            stride_channel_y: 0,
            stride_channel_dst: 0,
            nsamples_x: 1,
            nsamples_y: 1,
            stride_sample_x: 0,
            stride_sample_y: 0,
            stride_sample_dst: 0,
            ncols_max: maximum_channel_rows,
            ncols_opt: optimal_channel_rows,
        };
        let status = unsafe {
            run_tab(
                0,
                format.type_id(),
                (&arguments as *const MmqArgs).cast::<c_void>(),
                request.weight_device_addresses.as_ptr(),
                i32::try_from(request.weight_device_addresses.len())
                    .map_err(|_| "q2_0_pointer_group_mmq_channel_count_overflow")?,
                request.stream_address as usize as *mut c_void,
            )
        };
        if status != 0 {
            return Err(format!("q2_0_pointer_group_mmq_launch_failed:{status}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argument_abi_remains_pinned() {
        assert_eq!(std::mem::size_of::<MmqArgs>(), 200);
    }

    #[test]
    fn tile_hint_is_separate_from_launch_coverage() {
        assert_eq!(pointer_group_tile_hint(257, None).unwrap(), 257);
        assert_eq!(pointer_group_tile_hint(257, Some(71)).unwrap(), 71);
        assert!(pointer_group_tile_hint(257, Some(0)).is_err());
        assert!(pointer_group_tile_hint(257, Some(258)).is_err());
        assert!(pointer_group_tile_hint(0, None).is_err());
    }

    #[test]
    #[ignore = "requires isolated CUDA, LOKAI_TEST_MMQ_PROVIDER and memcheck for bounds checking"]
    fn base_projection_respects_partial_id_tile() {
        use crate::cuda_session_stream::{CudaSessionStream, CudaSessionWorkspace};

        const ROWS: usize = 37;
        const COLS: usize = 512;
        const OUTPUTS: usize = 128;
        let path = std::env::var_os("LOKAI_TEST_MMQ_PROVIDER").expect("provider path");
        let provider = Q4KMmqReferenceProvider::load(Path::new(&path), None).unwrap();
        let stream = CudaSessionStream::borrow_default("mmq_partial_tile").unwrap();
        let alloc = |bytes| CudaSessionWorkspace::allocate(bytes, "mmq_partial_tile").unwrap();
        let mut packed = vec![0u8; OUTPUTS * (COLS / Q4_K_BLOCK_VALUES) * Q4_K_BLOCK_BYTES];
        for block in packed.chunks_exact_mut(Q4_K_BLOCK_BYTES) {
            block[..2].copy_from_slice(&0x2400u16.to_le_bytes());
            block[4..16].fill(1);
            block[16..].fill(0x33);
        }
        let weights = alloc(packed.len());
        weights.copy_from_host(&packed).unwrap();
        let input = alloc(ROWS * COLS * 4);
        let values = (0..ROWS * COLS)
            .map(|i| (i / COLS + 1) as f32 / 64.0)
            .collect::<Vec<_>>();
        input.copy_from_host(&values).unwrap();
        let q8 = alloc(ROWS * COLS * 2);
        let bounds = alloc(2 * 4);
        bounds.copy_from_host(&[0i32, ROWS as i32]).unwrap();
        // No padding after the last ID. A full-tile read can leave every
        // output correct while still tripping Compute Sanitizer.
        let ids = alloc(ROWS * 4);
        let output = alloc(ROWS * OUTPUTS * 4);
        provider
            .enqueue_quantize(
                MmqWeightFormat::Q4K,
                MmqQuantizeRequest {
                    input_device_address: input.address(),
                    source_rows_device_address: 0,
                    q8_device_address: q8.address(),
                    stream_address: stream.address(),
                    input_cols: COLS,
                    input_stride: COLS,
                    rows: ROWS,
                },
            )
            .unwrap();
        let project = |order: &[i32]| {
            ids.copy_from_host(order).unwrap();
            let mut result = vec![f32::NAN; ROWS * OUTPUTS];
            output.copy_from_host(&result).unwrap();
            provider
                .enqueue(Q4KMmqReferenceRequest {
                    weight_device_address: weights.address(),
                    q8_device_address: q8.address(),
                    ids_device_address: ids.address(),
                    bounds_device_address: bounds.address(),
                    output_device_address: output.address(),
                    stream_address: stream.address(),
                    batch: ROWS,
                    input_cols: COLS,
                    output_rows: OUTPUTS,
                })
                .unwrap();
            stream.synchronize("mmq_partial_tile_ready").unwrap();
            output.copy_to_host(&mut result).unwrap();
            assert!(result.iter().all(|x| x.is_finite()));
            result
        };
        let mut order = (0..ROWS as i32).collect::<Vec<_>>();
        let forward = project(&order);
        order.reverse();
        let reverse = project(&order);
        assert!(forward[0] < forward[(ROWS - 1) * OUTPUTS]);
        for (a, b) in forward
            .chunks_exact(OUTPUTS)
            .zip(reverse.chunks_exact(OUTPUTS).rev())
        {
            assert_eq!(a, b);
        }
    }

    #[test]
    #[ignore = "requires isolated CUDA and LOKAI_TEST_MMQ_PROVIDER"]
    fn mean_tile_hint_preserves_uneven_group_rows() {
        use crate::cuda_session_stream::{synchronize_cuda_device, CudaSessionStream, CudaSessionWorkspace};
        let library = std::env::var_os("LOKAI_TEST_MMQ_PROVIDER").expect("provider path");
        let provider = Q4KMmqReferenceProvider::load(Path::new(&library), None).unwrap();
        let upload = |values: &[u8]| {
            let memory = CudaSessionWorkspace::allocate(values.len(), "mmq_hint_upload").unwrap();
            memory.copy_from_host(values).unwrap();
            memory
        };
        const COLS: usize = 512;
        const OUTPUTS: usize = 128;
        const ROWS: usize = 284;
        let mut weights = Vec::new();
        for expert in 0..4 {
            let mut payload = vec![0u8; OUTPUTS * (COLS / 256) * 144];
            for (block_index, block) in payload.chunks_exact_mut(144).enumerate() {
                block[..2].copy_from_slice(&0x2400u16.to_le_bytes());
                block[2..4].copy_from_slice(&0x1400u16.to_le_bytes());
                for (i, value) in block[4..].iter_mut().enumerate() {
                    *value = (expert * 41 + block_index * 17 + i * 13) as u8;
                }
            }
            weights.push(upload(&payload));
        }
        let input = CudaSessionWorkspace::allocate(ROWS * COLS * 4, "mmq_hint_input").unwrap();
        let values = (0..ROWS * COLS).map(|i| ((i * 31 % 197) as f32 - 98.0) * 0.009).collect::<Vec<_>>();
        input.copy_from_host(&values).unwrap();
        let ids = CudaSessionWorkspace::allocate(ROWS * 4, "mmq_hint_ids").unwrap();
        ids.copy_from_host(&(0..ROWS as i32).rev().collect::<Vec<_>>()).unwrap();
        let bounds = CudaSessionWorkspace::allocate(5 * 4, "mmq_hint_bounds").unwrap();
        bounds.copy_from_host(&[0i32, 257, 274, 283, 284]).unwrap();
        let q8 = CudaSessionWorkspace::allocate(ROWS * COLS * 2, "mmq_hint_q8").unwrap();
        let control = CudaSessionWorkspace::allocate(ROWS * OUTPUTS * 4, "mmq_hint_control").unwrap();
        let candidate = CudaSessionWorkspace::allocate(ROWS * OUTPUTS * 4, "mmq_hint_candidate").unwrap();
        let addresses = weights.iter().map(|weight| weight.address()).collect::<Vec<_>>();
        synchronize_cuda_device("mmq_hint_uploads_ready").unwrap();
        for stream in [CudaSessionStream::borrow_default("mmq_hint_default").unwrap(),
            CudaSessionStream::create("mmq_hint_nondefault").unwrap()]
        {
            control.copy_from_host(&vec![f32::NAN; ROWS * OUTPUTS]).unwrap();
            candidate.copy_from_host(&vec![f32::NAN; ROWS * OUTPUTS]).unwrap();
            synchronize_cuda_device("mmq_hint_outputs_poisoned").unwrap();
            provider.enqueue_quantize(MmqWeightFormat::Q4K, MmqQuantizeRequest {
                input_device_address: input.address(), source_rows_device_address: 0,
                q8_device_address: q8.address(), stream_address: stream.address(),
                input_cols: COLS, input_stride: COLS, rows: ROWS,
            }).unwrap();
            let request = MmqPointerGroupRequest {
                weight_device_addresses: &addresses, q8_device_address: q8.address(),
                ids_device_address: ids.address(), bounds_device_address: bounds.address(),
                output_device_address: control.address(), stream_address: stream.address(),
                total_rows: ROWS, maximum_channel_rows: 257, input_cols: COLS, output_rows: OUTPUTS,
            };
            provider.enqueue_pointer_group(MmqWeightFormat::Q4K, request).unwrap();
            provider.enqueue_pointer_group_with_tile_hint(MmqWeightFormat::Q4K,
                MmqPointerGroupRequest { output_device_address: candidate.address(), ..request }, Some(71)).unwrap();
            stream.synchronize("mmq_hint_results_ready").unwrap();
            let mut left = vec![0.0f32; ROWS * OUTPUTS];
            let mut right = left.clone();
            control.copy_to_host(&mut left).unwrap();
            candidate.copy_to_host(&mut right).unwrap();
            assert!(left.iter().all(|value| value.is_finite()));
            assert!(left.iter().any(|&value| value != 0.0));
            assert_eq!(left.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                right.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
    }

    #[test]
    fn pointer_group_formats_keep_distinct_block_geometry() {
        assert_eq!(MmqWeightFormat::Q2_0.type_id(), 42);
        assert_eq!(MmqWeightFormat::Q4K.type_id(), 12);
        assert_eq!(2048 / MmqWeightFormat::Q2_0.block_values(), 32);
        assert_eq!(2048 / MmqWeightFormat::Q4K.block_values(), 8);
        assert_ne!(640 % MmqWeightFormat::Q4K.block_values(), 0);
        assert_eq!(512 % MmqWeightFormat::Q4K.block_values(), 0);
        assert_eq!(MmqWeightFormat::Iq4Xs.block_values(), 256);
        assert_eq!(MmqWeightFormat::Iq4Nl.block_values(), 32);
        assert_eq!(MmqWeightFormat::Q8_0.block_values(), 32);
    }

    #[test]
    #[ignore = "requires CUDA and LOKAI_TEST_MMQ_PROVIDER"]
    fn expanded_pointer_group_formats_execute_on_device() {
        use crate::cuda_session_stream::{synchronize_cuda_device, CudaSessionStream, CudaSessionWorkspace};
        use crate::graph_runtime::NativeCudaGraphCapture;
        let lib = std::env::var_os("LOKAI_TEST_MMQ_PROVIDER").expect("provider path");
        let provider = Q4KMmqReferenceProvider::load(Path::new(&lib), None).unwrap();
        let upload = |values: &[u8]| {
            let memory = CudaSessionWorkspace::allocate(values.len(), "mmq_format_probe").unwrap();
            memory.copy_from_host(values).unwrap();
            memory
        };
        const COLS: usize = 512;
        const OUTPUTS: usize = 128;
        for (format, block_bytes) in [
            (MmqWeightFormat::Iq4Xs, 136), (MmqWeightFormat::Iq4Nl, 18), (MmqWeightFormat::Q8_0, 34),
        ] {
            assert!(provider.supports_pointer_group(format), "{format:?}");
            let mut weights = vec![0u8; OUTPUTS * (COLS / format.block_values()) * block_bytes];
            for block in weights.chunks_exact_mut(block_bytes) {
                block[..2].copy_from_slice(&0x3000u16.to_le_bytes());
                if format == MmqWeightFormat::Iq4Xs {
                    block[2..4].fill(0xff);
                    block[4..8].fill(0xff);
                    block[8..].fill(0x99);
                } else if format == MmqWeightFormat::Iq4Nl {
                    block[2..].fill(0x99);
                } else {
                    block[2..].fill(3);
                }
            }
            let w0 = upload(&weights);
            for block in weights.chunks_exact_mut(block_bytes) {
                block[..2].copy_from_slice(&0x3400u16.to_le_bytes());
            }
            let w1 = upload(&weights);
            let x = CudaSessionWorkspace::allocate(4 * COLS * 4, "mmq_format_input").unwrap();
            x.copy_from_host(&vec![1.0f32; 4 * COLS]).unwrap();
            let q8 = CudaSessionWorkspace::allocate(4 * COLS * 2, "mmq_format_q8").unwrap();
            let quantize = |stream_address| provider.enqueue_quantize(format, MmqQuantizeRequest {
                input_device_address: x.address(), source_rows_device_address: 0,
                q8_device_address: q8.address(), stream_address,
                input_cols: COLS, input_stride: COLS, rows: 4,
            });
            let ids = CudaSessionWorkspace::allocate(16, "mmq_format_ids").unwrap();
            ids.copy_from_host(&[3i32, 0, 2, 1]).unwrap();
            let bounds = CudaSessionWorkspace::allocate(12, "mmq_format_bounds").unwrap();
            bounds.copy_from_host(&[0i32, 2, 4]).unwrap();
            let output = CudaSessionWorkspace::allocate(4 * OUTPUTS * 4, "mmq_format_output").unwrap();
            output.copy_from_host(&vec![f32::NAN; 4 * OUTPUTS]).unwrap();
            let project = |stream_address| provider.enqueue_pointer_group(format, MmqPointerGroupRequest {
                weight_device_addresses: &[w0.address(), w1.address()], q8_device_address: q8.address(),
                ids_device_address: ids.address(), bounds_device_address: bounds.address(),
                output_device_address: output.address(), stream_address, total_rows: 4,
                maximum_channel_rows: 2, input_cols: COLS, output_rows: OUTPUTS,
            });
            quantize(0).unwrap();
            project(0).unwrap();
            synchronize_cuda_device("mmq_format_probe").unwrap();
            let mut observed = vec![0.0f32; 4 * OUTPUTS];
            output.copy_to_host(&mut observed).unwrap();
            let v = observed[0];
            assert!(v.is_finite() && v != 0.0, "{format:?}");
            for (row, values) in observed.chunks_exact(OUTPUTS).enumerate() {
                let expected = if row == 1 || row == 2 { v * 2.0 } else { v };
                assert!(values.iter().all(|value| value.to_bits() == expected.to_bits()), "{format:?} row {row}");
            }
            if format == MmqWeightFormat::Q8_0 {
                assert!((v - 192.0).abs() < 0.1, "{v}");
            }
            let gather = CudaSessionWorkspace::allocate(16, "mmq_gather_ids").unwrap();
            let scatter = CudaSessionWorkspace::allocate(16, "mmq_scatter_ids").unwrap();
            gather.copy_from_host(&[0i32, 1, 1, 0]).unwrap();
            scatter.copy_from_host(&[3i32, 0, 1, 2]).unwrap();
            let inputs: Vec<f32> = (0..2 * COLS).map(|i| ((i * 17 % 491) as f32 - 233.0) / 127.0).collect();
            x.copy_from_host(&inputs).unwrap();
            let request = MmqQuantizeRequest {
                input_device_address: x.address(), source_rows_device_address: gather.address(),
                q8_device_address: q8.address(), stream_address: 0, input_cols: COLS,
                input_stride: COLS, rows: 4,
            };
            provider.enqueue_quantize(format, request).unwrap();
            synchronize_cuda_device("mmq_gather").unwrap();
            let mut gathered = vec![0u8; 4 * COLS / 128 * 144];
            q8.copy_to_host(&mut gathered).unwrap();
            if provider.enqueue_quantize_scatter(format, MmqQuantizeRequest {
                source_rows_device_address: scatter.address(), rows: 2, ..request
            }, 2).unwrap() {
                synchronize_cuda_device("mmq_scatter").unwrap();
                let mut scattered = vec![0u8; gathered.len()];
                q8.copy_to_host(&mut scattered).unwrap();
                assert!(gathered == scattered, "scatter changed MMQ activation bytes: {format:?}");
            }
            let stream = CudaSessionStream::create("mmq_format_graph").unwrap();
            let capture = NativeCudaGraphCapture::begin(stream.address() as usize, "mmq_format_graph").unwrap();
            quantize(stream.address()).unwrap();
            project(stream.address()).unwrap();
            let (graph, receipt) = capture.finish("mmq_format_graph").unwrap();
            assert!(receipt.node_types.kernel >= 2);
            for multiplier in [1.0, 2.0] {
                x.copy_from_host(&vec![multiplier; 4 * COLS]).unwrap();
                output.copy_from_host(&vec![f32::NAN; 4 * OUTPUTS]).unwrap();
                graph.launch(stream.address() as usize, "mmq_format_replay").unwrap();
                synchronize_cuda_device("mmq_format_replay").unwrap();
                let mut replayed = vec![0.0f32; observed.len()];
                output.copy_to_host(&mut replayed).unwrap();
                assert!(replayed.iter().zip(&observed).all(|(&actual, &baseline)|
                    actual.to_bits() == (baseline * multiplier).to_bits()));
            }
            eprintln!("mmq_pointer_group:format={format:?}:outputs_checked={}:graph_kernels={}:first={v}",
                observed.len(), receipt.node_types.kernel);
        }
    }

    #[test]
    fn grouped_request_remains_dynamic_and_byte_strided() {
        let request = Q2MmqGroupedReferenceRequest {
            weight_device_address: 1,
            weight_channel_stride_bytes: 3 * 460_800,
            q8_device_address: 2,
            ids_device_address: 3,
            bounds_device_address: 4,
            output_device_address: 5,
            stream_address: 0,
            channel_count: 13,
            total_rows: 257,
            maximum_channel_rows: 31,
            input_cols: 2_560,
            output_rows: 640,
        };
        assert_eq!(request.channel_count, 13);
        assert_eq!(request.total_rows, 257);
        assert_eq!(request.weight_channel_stride_bytes, 1_382_400);
    }

    #[test]
    fn pointer_group_request_carries_resident_weight_addresses() {
        let addresses = [11, 22, 33];
        let request = Q2MmqPointerGroupRequest {
            weight_device_addresses: &addresses,
            q8_device_address: 2,
            ids_device_address: 3,
            bounds_device_address: 4,
            output_device_address: 5,
            stream_address: 0,
            total_rows: 257,
            maximum_channel_rows: 31,
            input_cols: 2_560,
            output_rows: 640,
        };
        assert_eq!(request.weight_device_addresses, addresses);
        assert_eq!(request.total_rows, 257);
    }
}
