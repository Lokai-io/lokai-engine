//! Model-independent asynchronous native-event trace storage.
//!
//! Runtime modules and compatibility hosts share this implementation so the
//! binary sidecar format and backpressure behavior do not depend on the model.

use lokai_runtime_abi::{
    LOKAI_EXECUTION_TRACE_KIND_ACTIVATION_RANGE, LOKAI_EXECUTION_TRACE_KIND_ADAPTER_FEATURE,
    LOKAI_EXECUTION_TRACE_KIND_EXPERT_ROUTING, LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH,
    LOKAI_EXECUTION_TRACE_KIND_TOPK,
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Mutex, OnceLock};
use std::time::Duration;

static NATIVE_EVENT_FILE_WRITE_COUNT: AtomicU64 = AtomicU64::new(0);
static NATIVE_EVENT_FILE_ASYNC_ENQUEUED: AtomicU64 = AtomicU64::new(0);
static NATIVE_EVENT_FILE_ASYNC_BACKPRESSURE: AtomicU64 = AtomicU64::new(0);
static NATIVE_EVENT_FILE_ASYNC_DISCONNECTED: AtomicU64 = AtomicU64::new(0);
static EXECUTION_TRACE_FILE_WRITE_COUNT: AtomicU64 = AtomicU64::new(0);
static EXECUTION_TRACE_FILE_ASYNC_ENQUEUED: AtomicU64 = AtomicU64::new(0);
static EXECUTION_TRACE_FILE_ASYNC_BACKPRESSURE: AtomicU64 = AtomicU64::new(0);
static EXECUTION_TRACE_FILE_ASYNC_DISCONNECTED: AtomicU64 = AtomicU64::new(0);

const EXECUTION_TRACE_FILE_MAGIC: &[u8; 8] = b"LKEXTR1\0";
const EXECUTION_TRACE_INDEX_MAGIC: &[u8; 8] = b"LKEXTI1\0";
const EXECUTION_TRACE_RECORD_MAGIC: &[u8; 4] = b"EXTR";
const EXECUTION_TRACE_FORMAT_VERSION: u32 = 1;
const EXECUTION_TRACE_INDEX_RECORD_BYTES: u32 = 80;
const EXECUTION_TRACE_HEADER_BYTES: u64 = 16;
const EXECUTION_TRACE_RECORD_HEADER_BYTES: u64 = 68;
const EXECUTION_TRACE_MAX_ROWS: u32 = 4_096;
const EXECUTION_TRACE_MAX_PAYLOAD_BYTES: u64 = 256 * 1024 * 1024;

enum NativeEventFileMsg {
    Payload(Value),
    Flush(mpsc::Sender<bool>),
}

#[derive(Clone)]
struct ExecutionTracePayload {
    trace_kind: u64,
    record_count: u64,
    payload: Vec<u8>,
    payload_sha256: [u8; 32],
}

/// A persisted payload range, not a request to copy the payload through the host.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ExecutionTraceSidecar {
    pub binary_path: PathBuf,
    pub index_path: PathBuf,
    pub manifest_path: PathBuf,
    pub payload_offset: u64,
    pub payload_bytes: u64,
    pub trace_kind: u64,
    pub record_count: u64,
    pub payload_sha256: [u8; 32],
}

impl ExecutionTraceSidecar {
    pub fn verify(&self) -> std::io::Result<bool> {
        let mut file = File::open(&self.binary_path)?;
        if self.payload_offset.checked_add(self.payload_bytes) != Some(file.metadata()?.len()) {
            return Ok(false);
        }
        file.seek(SeekFrom::Start(self.payload_offset))?;
        let mut remaining = self.payload_bytes;
        let mut buffer = vec![0u8; 1024 * 1024];
        let mut hash = Sha256::new();
        while remaining > 0 {
            let length = remaining.min(buffer.len() as u64) as usize;
            file.read_exact(&mut buffer[..length])?;
            hash.update(&buffer[..length]);
            remaining -= length as u64;
        }
        Ok(<[u8; 32]>::from(hash.finalize()) == self.payload_sha256)
    }
}

/// Persist the raw-byte format used by benchmark harnesses.
pub fn write_raw_execution_trace_snapshot(
    root: &Path, path: &Path, payload: &[u8], payload_sha256: [u8; 32],
) -> std::io::Result<bool> {
    if <[u8; 32]>::from(Sha256::digest(payload)) != payload_sha256 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData, "execution_trace_payload_hash_mismatch",
        ));
    }
    crate::trace_extent::write_file(
        path, root, &format!("raw-{}", trace_digest_hex(payload_sha256)), &[payload],
    )
}

fn trace_digest_hex(hash: [u8; 32]) -> String {
    hash.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn persist_framed_trace(
    root: &Path, prefix: &str, trace_kind: u64, record_count: u64, payload: &[u8],
    payload_sha256: [u8; 32],
) -> std::io::Result<ExecutionTraceBinaryWriter> {
    let mut header = Vec::with_capacity(
        (EXECUTION_TRACE_HEADER_BYTES + EXECUTION_TRACE_RECORD_HEADER_BYTES) as usize);
    header.extend_from_slice(EXECUTION_TRACE_FILE_MAGIC);
    header.extend_from_slice(&EXECUTION_TRACE_FORMAT_VERSION.to_le_bytes());
    header.extend_from_slice(&1u32.to_le_bytes());
    header.extend_from_slice(EXECUTION_TRACE_RECORD_MAGIC);
    let payload_bytes = payload.len() as u64;
    for v in [0, trace_kind, record_count, payload_bytes] {
        header.extend_from_slice(&v.to_le_bytes());
    }
    header.extend_from_slice(&payload_sha256);
    let bin_path = format!("{prefix}.bin");
    let index_path = format!("{prefix}.index.bin");
    let key = format!("framed-v1-{trace_kind}-{record_count}-{}", trace_digest_hex(payload_sha256));
    crate::trace_extent::write_file(Path::new(&bin_path), root, &key, &[&header, payload])?;
    let mut index = open_private_trace_file(Path::new(&index_path), true)
        .ok_or_else(|| std::io::Error::other("execution_trace_index_open_failed"))?;
    index.write_all(EXECUTION_TRACE_INDEX_MAGIC)?;
    index.write_all(&EXECUTION_TRACE_FORMAT_VERSION.to_le_bytes())?;
    index.write_all(&1u32.to_le_bytes())?;
    let record_bytes = EXECUTION_TRACE_RECORD_HEADER_BYTES + payload_bytes;
    for v in [0, EXECUTION_TRACE_HEADER_BYTES, record_bytes, trace_kind, record_count, payload_bytes] {
        index.write_all(&v.to_le_bytes())?;
    }
    index.write_all(&payload_sha256)?;
    index.flush()?;
    // Construct the finalized writer state without reopening for append. In
    // particular, an isolated payload may exceed the streaming resume limit.
    Ok(ExecutionTraceBinaryWriter {
        bin: BufWriter::new(File::open(&bin_path)?),
        index: BufWriter::new(index),
        bin_path, index_path, manifest_path: format!("{prefix}.manifest.json"),
        rows: 1, bytes: record_bytes, payload_bytes,
        topk_rows: u64::from(trace_kind == LOKAI_EXECUTION_TRACE_KIND_TOPK),
        tensor_touch_rows: u64::from(trace_kind == LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH),
        adapter_feature_rows: u64::from(trace_kind == LOKAI_EXECUTION_TRACE_KIND_ADAPTER_FEATURE),
        activation_range_rows: u64::from(trace_kind == LOKAI_EXECUTION_TRACE_KIND_ACTIVATION_RANGE),
        expert_routing_rows: u64::from(trace_kind == LOKAI_EXECUTION_TRACE_KIND_EXPERT_ROUTING),
    })
}

/// Persist module-owned bytes before release, on the shared native writer.
/// The scoped worker borrows the payload: no trace-sized allocation or Python
/// copy. Joining is a completed-result boundary, never a token-loop wait.
pub fn persist_execution_trace_sidecar(
    root: &Path,
    trace_kind: u64,
    record_count: u64,
    payload: &[u8],
    payload_sha256: [u8; 32],
) -> std::io::Result<ExecutionTraceSidecar> {
    if !matches!(
        trace_kind,
        LOKAI_EXECUTION_TRACE_KIND_TOPK
            | LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH
            | LOKAI_EXECUTION_TRACE_KIND_ADAPTER_FEATURE
            | LOKAI_EXECUTION_TRACE_KIND_ACTIVATION_RANGE
            | LOKAI_EXECUTION_TRACE_KIND_EXPERT_ROUTING
    ) || payload.is_empty()
        || record_count == 0
    {
        return Err(std::io::Error::other("execution_trace_payload_invalid"));
    }
    if <[u8; 32]>::from(Sha256::digest(payload)) != payload_sha256 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData, "execution_trace_payload_hash_mismatch",
        ));
    }
    static NEXT_SIDECAR: AtomicU64 = AtomicU64::new(0);
    fs::create_dir_all(root)?;
    let root = root.canonicalize()?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(std::io::Error::other)?
        .as_nanos();
    let directory = root.join(format!(
        "trace-{}-{stamp}-{}",
        std::process::id(),
        NEXT_SIDECAR.fetch_add(1, Ordering::Relaxed)
    ));
    let builder = fs::DirBuilder::new();
    #[cfg(unix)]
    let builder = {
        use std::os::unix::fs::DirBuilderExt;
        let mut builder = builder;
        builder.mode(0o700);
        builder
    };
    builder.create(&directory)?;
    let prefix = directory.join("payload").to_string_lossy().into_owned();
    let outcome = std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("lokai-trace-sidecar-writer".into())
            .spawn_scoped(scope, || {
                let writer = persist_framed_trace(
                    &root, &prefix, trace_kind, record_count, payload, payload_sha256,
                )?;
                writer.write_manifest()?;
                Ok(ExecutionTraceSidecar {
                    binary_path: PathBuf::from(&writer.bin_path),
                    index_path: PathBuf::from(&writer.index_path),
                    manifest_path: PathBuf::from(&writer.manifest_path),
                    payload_offset: EXECUTION_TRACE_HEADER_BYTES
                        + EXECUTION_TRACE_RECORD_HEADER_BYTES,
                    payload_bytes: payload.len() as u64,
                    trace_kind,
                    record_count,
                    payload_sha256,
                })
            })?
            .join()
            .map_err(|_| std::io::Error::other("execution_trace_sidecar_writer_panicked"))?
    });
    if outcome.is_err() {
        // Only this call's exclusively created directory/files are removed.
        for suffix in [".bin", ".index.bin", ".manifest.json"] {
            let _ = fs::remove_file(format!("{prefix}{suffix}"));
        }
        let _ = fs::remove_dir(&directory);
    }
    outcome
}

enum ExecutionTraceFileMsg {
    Payload(ExecutionTracePayload),
    Flush(mpsc::Sender<bool>),
}

struct ExecutionTraceAsyncFileSink {
    tx: mpsc::SyncSender<ExecutionTraceFileMsg>,
}

#[derive(Default)]
struct ExecutionTraceFileSinkState {
    active_path: Option<String>,
    active_sink: Option<ExecutionTraceAsyncFileSink>,
}

impl ExecutionTraceFileSinkState {
    fn sink_for_path(&mut self, path_raw: &str) -> Option<&ExecutionTraceAsyncFileSink> {
        if self.active_path.as_deref() != Some(path_raw) {
            let next_sink = spawn_execution_trace_async_file_sink(path_raw.to_string())?;
            // Dropping the prior sender lets its writer drain queued records and
            // publish the final manifest before the thread exits.
            self.active_sink = Some(next_sink);
            self.active_path = Some(path_raw.to_string());
        }
        self.active_sink.as_ref()
    }
}

struct ExecutionTraceBinaryWriter {
    bin: BufWriter<File>,
    index: BufWriter<File>,
    bin_path: String,
    index_path: String,
    manifest_path: String,
    rows: u32,
    bytes: u64,
    payload_bytes: u64,
    topk_rows: u64,
    tensor_touch_rows: u64,
    adapter_feature_rows: u64,
    activation_range_rows: u64,
    expert_routing_rows: u64,
}

#[derive(Default)]
struct ExecutionTraceResumeState {
    rows: u32,
    bytes: u64,
    payload_bytes: u64,
    topk_rows: u64,
    tensor_touch_rows: u64,
    adapter_feature_rows: u64,
    activation_range_rows: u64,
    expert_routing_rows: u64,
}

struct NativeEventAsyncFileSink {
    tx: mpsc::SyncSender<NativeEventFileMsg>,
}

enum NativeEventFileSink {
    Sync(Mutex<NativeEventSinkWriter>),
    Async(NativeEventAsyncFileSink),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NativeEventFileFormat {
    Jsonl,
    Binary,
    BinaryTeeJson,
}

struct NativeEventStringTable {
    ids: HashMap<String, u16>,
    values: Vec<String>,
}

struct NativeEventBinaryWriter {
    bin: BufWriter<File>,
    index: BufWriter<File>,
    bin_path: String,
    index_path: String,
    manifest_path: String,
    source_path: Option<String>,
    rows: u32,
    bytes: u64,
    vector_values: u64,
    event_table: NativeEventStringTable,
    phase_table: NativeEventStringTable,
    trace_site_table: NativeEventStringTable,
}

enum NativeEventSinkWriter {
    Jsonl(BufWriter<File>),
    Binary(NativeEventBinaryWriter),
    BinaryTeeJson {
        jsonl: BufWriter<File>,
        binary: NativeEventBinaryWriter,
    },
}

fn env_truthy_default_true(key: &str) -> bool {
    std::env::var(key)
        .ok()
        .map(|value| {
            let clean = value.trim();
            !(clean == "0"
                || clean.eq_ignore_ascii_case("false")
                || clean.eq_ignore_ascii_case("off")
                || clean.eq_ignore_ascii_case("no"))
        })
        .unwrap_or(true)
}

fn native_event_async_queue_cap() -> usize {
    std::env::var("LOKAI_ENGINE_NATIVE_EVENT_ASYNC_QUEUE_CAP")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(131_072)
}

fn execution_trace_async_queue_cap() -> usize {
    std::env::var("LOKAI_ENGINE_EXECUTION_TRACE_ASYNC_QUEUE_CAP")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(4_096)
}

pub fn execution_trace_file_path_raw() -> Option<String> {
    std::env::var("LOKAI_ENGINE_EXECUTION_TRACE_FILE")
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn open_private_trace_file(path: &Path, truncate: bool) -> Option<File> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let mut options = fs::OpenOptions::new();
    options
        .create(true)
        .truncate(truncate)
        .write(true)
        .read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path).ok()
}

fn execution_trace_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes.get(offset..offset.checked_add(4)?)?.try_into().ok()?,
    ))
}

fn execution_trace_u64(bytes: &[u8], offset: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        bytes.get(offset..offset.checked_add(8)?)?.try_into().ok()?,
    ))
}

fn execution_trace_resume_state(
    bin_path: &Path,
    index_path: &Path,
) -> Option<(bool, ExecutionTraceResumeState)> {
    let bin_exists = bin_path.is_file();
    let index_exists = index_path.is_file();
    if !bin_exists && !index_exists {
        return Some((false, ExecutionTraceResumeState::default()));
    }
    if !bin_exists || !index_exists {
        return None;
    }

    let mut bin = File::open(bin_path).ok()?;
    let mut bin_header = [0u8; EXECUTION_TRACE_HEADER_BYTES as usize];
    bin.read_exact(&mut bin_header).ok()?;
    let index = fs::read(index_path).ok()?;
    if &bin_header[..8] != EXECUTION_TRACE_FILE_MAGIC
        || index.get(..8)? != EXECUTION_TRACE_INDEX_MAGIC
    {
        return None;
    }
    let bin_version = execution_trace_u32(&bin_header, 8)?;
    let index_version = execution_trace_u32(&index, 8)?;
    let bin_rows = execution_trace_u32(&bin_header, 12)?;
    let index_rows = execution_trace_u32(&index, 12)?;
    if bin_version != EXECUTION_TRACE_FORMAT_VERSION
        || index_version != EXECUTION_TRACE_FORMAT_VERSION
        || bin_rows != index_rows
        || bin_rows > EXECUTION_TRACE_MAX_ROWS
    {
        return None;
    }
    let expected_index_bytes = EXECUTION_TRACE_HEADER_BYTES.checked_add(
        u64::from(bin_rows).checked_mul(u64::from(EXECUTION_TRACE_INDEX_RECORD_BYTES))?,
    )?;
    if u64::try_from(index.len()).ok()? != expected_index_bytes {
        return None;
    }

    let mut state = ExecutionTraceResumeState {
        rows: bin_rows,
        ..ExecutionTraceResumeState::default()
    };
    let mut expected_binary_offset = EXECUTION_TRACE_HEADER_BYTES;
    for expected_ordinal in 0..u64::from(bin_rows) {
        let index_offset = usize::try_from(EXECUTION_TRACE_HEADER_BYTES.checked_add(
            expected_ordinal.checked_mul(u64::from(EXECUTION_TRACE_INDEX_RECORD_BYTES))?,
        )?)
        .ok()?;
        let ordinal = execution_trace_u64(&index, index_offset)?;
        let binary_offset = execution_trace_u64(&index, index_offset + 8)?;
        let binary_length = execution_trace_u64(&index, index_offset + 16)?;
        let trace_kind = execution_trace_u64(&index, index_offset + 24)?;
        let record_count = execution_trace_u64(&index, index_offset + 32)?;
        let payload_bytes = execution_trace_u64(&index, index_offset + 40)?;
        let payload_sha256 = index.get(index_offset + 48..index_offset + 80)?;
        if ordinal != expected_ordinal
            || binary_offset != expected_binary_offset
            || record_count == 0
            || payload_bytes == 0
            || binary_length != EXECUTION_TRACE_RECORD_HEADER_BYTES.checked_add(payload_bytes)?
            || !matches!(
                trace_kind,
                LOKAI_EXECUTION_TRACE_KIND_TOPK
                    | LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH
                    | LOKAI_EXECUTION_TRACE_KIND_ADAPTER_FEATURE
                    | LOKAI_EXECUTION_TRACE_KIND_ACTIVATION_RANGE
                    | LOKAI_EXECUTION_TRACE_KIND_EXPERT_ROUTING
            )
        {
            return None;
        }

        let mut record_header = [0u8; EXECUTION_TRACE_RECORD_HEADER_BYTES as usize];
        bin.seek(SeekFrom::Start(binary_offset)).ok()?;
        bin.read_exact(&mut record_header).ok()?;
        if &record_header[..4] != EXECUTION_TRACE_RECORD_MAGIC
            || execution_trace_u64(&record_header, 4)? != ordinal
            || execution_trace_u64(&record_header, 12)? != trace_kind
            || execution_trace_u64(&record_header, 20)? != record_count
            || execution_trace_u64(&record_header, 28)? != payload_bytes
            || record_header.get(36..68)? != payload_sha256
        {
            return None;
        }

        expected_binary_offset = expected_binary_offset.checked_add(binary_length)?;
        state.bytes = state.bytes.checked_add(binary_length)?;
        state.payload_bytes = state.payload_bytes.checked_add(payload_bytes)?;
        if state.payload_bytes > EXECUTION_TRACE_MAX_PAYLOAD_BYTES {
            return None;
        }
        match trace_kind {
            LOKAI_EXECUTION_TRACE_KIND_TOPK => state.topk_rows = state.topk_rows.saturating_add(1),
            LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH => {
                state.tensor_touch_rows = state.tensor_touch_rows.saturating_add(1)
            }
            LOKAI_EXECUTION_TRACE_KIND_ADAPTER_FEATURE => {
                state.adapter_feature_rows = state.adapter_feature_rows.saturating_add(1)
            }
            LOKAI_EXECUTION_TRACE_KIND_ACTIVATION_RANGE => {
                state.activation_range_rows = state.activation_range_rows.saturating_add(1)
            }
            LOKAI_EXECUTION_TRACE_KIND_EXPERT_ROUTING => {
                state.expert_routing_rows = state.expert_routing_rows.saturating_add(1)
            }
            _ => return None,
        }
    }
    if fs::metadata(bin_path).ok()?.len() != expected_binary_offset {
        return None;
    }
    Some((true, state))
}

impl ExecutionTraceBinaryWriter {
    fn open(path_raw: &str) -> Option<Self> {
        let bin_path = format!("{path_raw}.bin");
        let index_path = format!("{path_raw}.index.bin");
        let manifest_path = format!("{path_raw}.manifest.json");
        let (resume, state) =
            execution_trace_resume_state(Path::new(&bin_path), Path::new(&index_path))?;
        let mut bin_file = open_private_trace_file(Path::new(&bin_path), !resume)?;
        let mut index_file = open_private_trace_file(Path::new(&index_path), !resume)?;
        if resume {
            bin_file.seek(SeekFrom::End(0)).ok()?;
            index_file.seek(SeekFrom::End(0)).ok()?;
        }
        let mut writer = Self {
            bin: BufWriter::with_capacity(4 * 1024 * 1024, bin_file),
            index: BufWriter::with_capacity(1024 * 1024, index_file),
            bin_path,
            index_path,
            manifest_path,
            rows: state.rows,
            bytes: state.bytes,
            payload_bytes: state.payload_bytes,
            topk_rows: state.topk_rows,
            tensor_touch_rows: state.tensor_touch_rows,
            adapter_feature_rows: state.adapter_feature_rows,
            activation_range_rows: state.activation_range_rows,
            expert_routing_rows: state.expert_routing_rows,
        };
        if !resume {
            writer.write_headers().ok()?;
        }
        Some(writer)
    }

    fn write_headers(&mut self) -> std::io::Result<()> {
        self.bin.write_all(EXECUTION_TRACE_FILE_MAGIC)?;
        self.bin
            .write_all(&EXECUTION_TRACE_FORMAT_VERSION.to_le_bytes())?;
        self.bin.write_all(&0u32.to_le_bytes())?;
        self.index.write_all(EXECUTION_TRACE_INDEX_MAGIC)?;
        self.index
            .write_all(&EXECUTION_TRACE_FORMAT_VERSION.to_le_bytes())?;
        self.index.write_all(&0u32.to_le_bytes())?;
        Ok(())
    }

    fn adopt_external_append_state(&mut self) -> std::io::Result<()> {
        self.bin.flush()?;
        self.index.flush()?;
        let expected_binary_bytes = EXECUTION_TRACE_HEADER_BYTES
            .checked_add(self.bytes)
            .ok_or_else(|| std::io::Error::other("execution_trace_binary_size_overflow"))?;
        let expected_index_bytes = EXECUTION_TRACE_HEADER_BYTES
            .checked_add(
                u64::from(self.rows)
                    .checked_mul(u64::from(EXECUTION_TRACE_INDEX_RECORD_BYTES))
                    .ok_or_else(|| std::io::Error::other("execution_trace_index_size_overflow"))?,
            )
            .ok_or_else(|| std::io::Error::other("execution_trace_index_size_overflow"))?;
        let observed_binary_bytes = fs::metadata(&self.bin_path)?.len();
        let observed_index_bytes = fs::metadata(&self.index_path)?.len();
        if observed_binary_bytes == expected_binary_bytes
            && observed_index_bytes == expected_index_bytes
        {
            return Ok(());
        }

        let (existing, state) =
            execution_trace_resume_state(Path::new(&self.bin_path), Path::new(&self.index_path))
                .ok_or_else(|| std::io::Error::other("execution_trace_external_append_invalid"))?;
        if !existing
            || state.rows < self.rows
            || state.bytes < self.bytes
            || state.payload_bytes < self.payload_bytes
        {
            return Err(std::io::Error::other(
                "execution_trace_external_append_regressed",
            ));
        }
        self.rows = state.rows;
        self.bytes = state.bytes;
        self.payload_bytes = state.payload_bytes;
        self.topk_rows = state.topk_rows;
        self.tensor_touch_rows = state.tensor_touch_rows;
        self.adapter_feature_rows = state.adapter_feature_rows;
        self.activation_range_rows = state.activation_range_rows;
        self.expert_routing_rows = state.expert_routing_rows;
        self.bin.seek(SeekFrom::End(0))?;
        self.index.seek(SeekFrom::End(0))?;
        Ok(())
    }

    fn write_payload(&mut self, trace: &ExecutionTracePayload) -> std::io::Result<()> {
        self.write_payload_bytes(
            trace.trace_kind,
            trace.record_count,
            &trace.payload,
            trace.payload_sha256,
        )
    }

    fn write_payload_bytes(
        &mut self,
        trace_kind: u64,
        record_count: u64,
        payload: &[u8],
        payload_sha256: [u8; 32],
    ) -> std::io::Result<()> {
        // Runtime modules statically link this crate and therefore own separate
        // sink state. A sequential child -> parent handoff may have extended the
        // same governed sidecar since this writer last touched it.
        self.adopt_external_append_state()?;
        let ordinal = self.rows as u64;
        let payload_bytes = payload.len() as u64;
        let offset = self.bin.stream_position()?;
        self.bin.write_all(EXECUTION_TRACE_RECORD_MAGIC)?;
        self.bin.write_all(&ordinal.to_le_bytes())?;
        self.bin.write_all(&trace_kind.to_le_bytes())?;
        self.bin.write_all(&record_count.to_le_bytes())?;
        self.bin.write_all(&payload_bytes.to_le_bytes())?;
        self.bin.write_all(&payload_sha256)?;
        for chunk in payload.chunks(1024 * 1024) {
            self.bin.write_all(chunk)?;
        }
        let end = self.bin.stream_position()?;
        let length = end.saturating_sub(offset);

        for value in [
            ordinal,
            offset,
            length,
            trace_kind,
            record_count,
            payload_bytes,
        ] {
            self.index.write_all(&value.to_le_bytes())?;
        }
        self.index.write_all(&payload_sha256)?;
        self.rows = self.rows.saturating_add(1);
        self.bytes = self.bytes.saturating_add(length);
        self.payload_bytes = self.payload_bytes.saturating_add(payload_bytes);
        match trace_kind {
            LOKAI_EXECUTION_TRACE_KIND_TOPK => self.topk_rows = self.topk_rows.saturating_add(1),
            LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH => {
                self.tensor_touch_rows = self.tensor_touch_rows.saturating_add(1)
            }
            LOKAI_EXECUTION_TRACE_KIND_ADAPTER_FEATURE => {
                self.adapter_feature_rows = self.adapter_feature_rows.saturating_add(1)
            }
            LOKAI_EXECUTION_TRACE_KIND_ACTIVATION_RANGE => {
                self.activation_range_rows = self.activation_range_rows.saturating_add(1)
            }
            LOKAI_EXECUTION_TRACE_KIND_EXPERT_ROUTING => {
                self.expert_routing_rows = self.expert_routing_rows.saturating_add(1)
            }
            _ => {}
        }
        Ok(())
    }

    fn update_headers_and_manifest(&mut self) -> std::io::Result<()> {
        self.adopt_external_append_state()?;
        let count_offset = (EXECUTION_TRACE_FILE_MAGIC.len() + 4) as u64;
        self.bin.seek(SeekFrom::Start(count_offset))?;
        self.bin.write_all(&self.rows.to_le_bytes())?;
        self.bin.seek(SeekFrom::End(0))?;
        self.index.seek(SeekFrom::Start(count_offset))?;
        self.index.write_all(&self.rows.to_le_bytes())?;
        self.index.seek(SeekFrom::End(0))?;
        self.bin.flush()?;
        self.index.flush()?;
        self.write_manifest()
    }

    fn write_manifest(&self) -> std::io::Result<()> {
        let manifest = serde_json::json!({
            "schema_version": "lokai.execution_trace_binary_direct.v1",
            "format": "lokai_execution_trace_binary_v1",
            "binary_path": self.bin_path.clone(),
            "binary_size_bytes": fs::metadata(&self.bin_path).map(|value| value.len()).unwrap_or(0),
            "index_path": self.index_path.clone(),
            "index_size_bytes": fs::metadata(&self.index_path).map(|value| value.len()).unwrap_or(0),
            "rows": self.rows,
            "record_bytes": self.bytes,
            "payload_bytes": self.payload_bytes,
            "trace_kind_counts": {
                "topk": self.topk_rows,
                "tensor_touch": self.tensor_touch_rows,
                "adapter_feature": self.adapter_feature_rows,
                "activation_range": self.activation_range_rows,
                "expert_routing": self.expert_routing_rows,
            },
            "row_layout": "EXTR,u64 ordinal,u64 trace_kind,u64 record_count,u64 payload_bytes,bytes32 payload_sha256,payload",
            "index_format": "lokai_execution_trace_binary_index_v1",
            "index_layout": "LKEXTI1,u32 version,u32 row_count,repeated(u64 ordinal,u64 binary_offset,u64 binary_length,u64 trace_kind,u64 record_count,u64 payload_bytes,bytes32 payload_sha256)",
            "index_record_bytes": EXECUTION_TRACE_INDEX_RECORD_BYTES,
            "async_writer": true,
            "sequential_module_owner_append": true,
            "json_payloads": false,
        });
        fs::write(
            &self.manifest_path,
            serde_json::to_vec_pretty(&manifest).map_err(std::io::Error::other)?,
        )?;
        Ok(())
    }
}

fn spawn_execution_trace_async_file_sink(path_raw: String) -> Option<ExecutionTraceAsyncFileSink> {
    let mut writer = ExecutionTraceBinaryWriter::open(&path_raw)?;
    let (tx, rx) = mpsc::sync_channel::<ExecutionTraceFileMsg>(execution_trace_async_queue_cap());
    let spawned = std::thread::Builder::new()
        .name("lokai-execution-trace-writer".to_string())
        .spawn(move || {
            while let Ok(message) = rx.recv() {
                match message {
                    ExecutionTraceFileMsg::Payload(payload) => {
                        if writer.write_payload(&payload).is_ok() {
                            EXECUTION_TRACE_FILE_WRITE_COUNT.fetch_add(1, Ordering::Relaxed);
                            let _ = writer.update_headers_and_manifest();
                        }
                    }
                    ExecutionTraceFileMsg::Flush(reply) => {
                        let _ = reply.send(writer.update_headers_and_manifest().is_ok());
                    }
                }
            }
            let _ = writer.update_headers_and_manifest();
        })
        .is_ok();
    spawned.then_some(ExecutionTraceAsyncFileSink { tx })
}

fn execution_trace_file_sink_state() -> &'static Mutex<ExecutionTraceFileSinkState> {
    static STATE: OnceLock<Mutex<ExecutionTraceFileSinkState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(ExecutionTraceFileSinkState::default()))
}

pub fn native_event_file_path_raw() -> Option<String> {
    std::env::var("LOKAI_ENGINE_NATIVE_EVENT_FILE")
        .ok()
        .or_else(|| std::env::var("LOKAI_ENGINE_LAYER_TRACE_FILE").ok())
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn open_native_event_file(path_raw: &str) -> Option<File> {
    let path = Path::new(path_raw);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .ok()
}

fn native_event_file_format() -> NativeEventFileFormat {
    let raw = std::env::var("LOKAI_ENGINE_NATIVE_EVENT_FILE_FORMAT")
        .ok()
        .or_else(|| std::env::var("LOKAI_ENGINE_NATIVE_EVENT_FORMAT").ok())
        .unwrap_or_else(|| "jsonl".to_string())
        .trim()
        .to_ascii_lowercase();
    match raw.as_str() {
        "binary" | "bin" => NativeEventFileFormat::Binary,
        "binary_tee_json" | "tee" | "both" | "binary+jsonl" | "jsonl+binary" => {
            NativeEventFileFormat::BinaryTeeJson
        }
        _ => NativeEventFileFormat::Jsonl,
    }
}

fn native_event_value_string(payload: &Value, key: &str) -> String {
    match payload.get(key) {
        Some(Value::String(value)) => value.clone(),
        Some(value) if !value.is_null() => value.to_string(),
        _ => String::new(),
    }
}

fn native_event_value_i64(payload: &Value, key: &str, default: i64) -> i64 {
    match payload.get(key) {
        Some(Value::Number(value)) => value
            .as_i64()
            .or_else(|| value.as_u64().map(|item| item.min(i64::MAX as u64) as i64))
            .or_else(|| value.as_f64().map(|item| item as i64))
            .unwrap_or(default),
        Some(Value::String(value)) => value.trim().parse::<i64>().unwrap_or(default),
        Some(Value::Bool(value)) => i64::from(*value),
        _ => default,
    }
}

fn native_event_value_u32(payload: &Value, key: &str, default: u32) -> u32 {
    native_event_value_i64(payload, key, default as i64)
        .max(0)
        .min(u32::MAX as i64) as u32
}

fn native_event_value_f32(payload: &Value, key: &str) -> f32 {
    match payload.get(key) {
        Some(Value::Number(value)) => value.as_f64().unwrap_or(0.0) as f32,
        Some(Value::String(value)) => value.trim().parse::<f32>().unwrap_or(0.0),
        Some(Value::Bool(value)) => {
            if *value {
                1.0
            } else {
                0.0
            }
        }
        _ => 0.0,
    }
}

fn native_event_value_bool(payload: &Value, key: &str) -> bool {
    match payload.get(key) {
        Some(Value::Bool(value)) => *value,
        Some(Value::Number(value)) => value.as_i64().unwrap_or(0) != 0,
        Some(Value::String(value)) => {
            let clean = value.trim();
            clean == "1"
                || clean.eq_ignore_ascii_case("true")
                || clean.eq_ignore_ascii_case("on")
                || clean.eq_ignore_ascii_case("yes")
        }
        _ => false,
    }
}

fn native_event_f32_list(payload: &Value, key: &str) -> Vec<f32> {
    let Some(items) = payload.get(key).and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let value = match item {
            Value::Number(number) => number.as_f64().unwrap_or(0.0) as f32,
            Value::String(text) => text.trim().parse::<f32>().unwrap_or(0.0),
            Value::Bool(boolean) => {
                if *boolean {
                    1.0
                } else {
                    0.0
                }
            }
            _ => 0.0,
        };
        out.push(value);
    }
    out
}

impl NativeEventStringTable {
    fn new() -> Self {
        Self {
            ids: HashMap::new(),
            values: Vec::new(),
        }
    }

    fn id(&mut self, value: String) -> u16 {
        if let Some(existing) = self.ids.get(&value) {
            return *existing;
        }
        let index = self.values.len().min(u16::MAX as usize) as u16;
        self.ids.insert(value.clone(), index);
        self.values.push(value);
        index
    }
}

impl NativeEventBinaryWriter {
    fn open(source_path: &str, tee_json: bool) -> Option<Self> {
        let prefix = format!("{source_path}.native_events_sidecar");
        let bin_path = format!("{prefix}.bin");
        let index_path = format!("{prefix}.index.bin");
        let manifest_path = format!("{prefix}.manifest.json");
        if let Some(parent) = Path::new(&bin_path).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let bin_file = fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .read(true)
            .open(&bin_path)
            .ok()?;
        let index_file = fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .read(true)
            .open(&index_path)
            .ok()?;
        let mut writer = Self {
            bin: BufWriter::with_capacity(4 * 1024 * 1024, bin_file),
            index: BufWriter::with_capacity(1024 * 1024, index_file),
            bin_path,
            index_path,
            manifest_path,
            source_path: if tee_json {
                Some(source_path.to_string())
            } else {
                None
            },
            rows: 0,
            bytes: 0,
            vector_values: 0,
            event_table: NativeEventStringTable::new(),
            phase_table: NativeEventStringTable::new(),
            trace_site_table: NativeEventStringTable::new(),
        };
        if writer.write_headers().is_ok() {
            Some(writer)
        } else {
            None
        }
    }

    fn write_headers(&mut self) -> std::io::Result<()> {
        self.bin.write_all(b"LKNTEV1\0")?;
        self.bin.write_all(&1u32.to_le_bytes())?;
        self.bin.write_all(&0u32.to_le_bytes())?;
        self.index.write_all(b"LKNTEI1\0")?;
        self.index.write_all(&1u32.to_le_bytes())?;
        self.index.write_all(&0u32.to_le_bytes())?;
        Ok(())
    }

    fn write_payload(&mut self, payload: &Value) -> std::io::Result<()> {
        let row_index = self.rows as u64;
        let event_id = self
            .event_table
            .id(native_event_value_string(payload, "event"));
        let phase_id = self
            .phase_table
            .id(native_event_value_string(payload, "phase"));
        let trace_site_id = self
            .trace_site_table
            .id(native_event_value_string(payload, "trace_site"));
        let x_in = native_event_f32_list(payload, "x_in_head0");
        let x_attn = native_event_f32_list(payload, "x_attn_head0");
        let x_out = native_event_f32_list(payload, "x_out_head0");
        let vector_count = x_in.len() + x_attn.len() + x_out.len();

        let offset = self.bin.stream_position()?;
        self.bin.write_all(b"NEV1")?;
        self.bin.write_all(&row_index.to_le_bytes())?;
        self.bin.write_all(&event_id.to_le_bytes())?;
        self.bin.write_all(&phase_id.to_le_bytes())?;
        self.bin.write_all(&trace_site_id.to_le_bytes())?;
        for value in [
            native_event_value_i64(payload, "prompt_idx", -1),
            native_event_value_i64(payload, "prompt_idx_local", -1),
            native_event_value_i64(payload, "prompt_idx_offset", 0),
        ] {
            self.bin.write_all(&value.to_le_bytes())?;
        }
        for value in [
            native_event_value_u32(payload, "prompt_count", 0),
            native_event_value_u32(payload, "block", 0),
            native_event_value_u32(payload, "pos", 0),
        ] {
            self.bin.write_all(&value.to_le_bytes())?;
        }
        self.bin
            .write_all(&[u8::from(native_event_value_bool(payload, "vector_payload"))])?;
        for value in [
            native_event_value_f32(payload, "rms_attn"),
            native_event_value_f32(payload, "rms_out"),
            native_event_value_f32(payload, "delta_rms"),
            native_event_value_f32(payload, "mean_attn"),
            native_event_value_f32(payload, "mean_out"),
        ] {
            self.bin.write_all(&value.to_le_bytes())?;
        }
        for value in [
            native_event_value_u32(payload, "x_in_len", 0),
            native_event_value_u32(payload, "x_attn_len", 0),
            native_event_value_u32(payload, "x_out_len", 0),
            x_in.len().min(u32::MAX as usize) as u32,
            x_attn.len().min(u32::MAX as usize) as u32,
            x_out.len().min(u32::MAX as usize) as u32,
        ] {
            self.bin.write_all(&value.to_le_bytes())?;
        }
        for values in [&x_in, &x_attn, &x_out] {
            for value in values {
                self.bin.write_all(&value.to_le_bytes())?;
            }
        }
        let end = self.bin.stream_position()?;
        let length = end.saturating_sub(offset).min(u32::MAX as u64) as u32;
        self.index.write_all(&row_index.to_le_bytes())?;
        self.index.write_all(&offset.to_le_bytes())?;
        self.index.write_all(&length.to_le_bytes())?;
        self.rows = self.rows.saturating_add(1);
        self.bytes = self.bytes.saturating_add(length as u64);
        self.vector_values = self.vector_values.saturating_add(vector_count as u64);
        Ok(())
    }

    fn update_headers_and_manifest(&mut self) -> std::io::Result<()> {
        self.bin.flush()?;
        self.index.flush()?;
        self.bin
            .seek(SeekFrom::Start((b"LKNTEV1\0".len() + 4) as u64))?;
        self.bin.write_all(&self.rows.to_le_bytes())?;
        self.bin.seek(SeekFrom::End(0))?;
        self.index
            .seek(SeekFrom::Start((b"LKNTEI1\0".len() + 4) as u64))?;
        self.index.write_all(&self.rows.to_le_bytes())?;
        self.index.seek(SeekFrom::End(0))?;
        self.bin.flush()?;
        self.index.flush()?;
        let binary_size = fs::metadata(&self.bin_path)
            .map(|meta| meta.len())
            .unwrap_or(0);
        let index_size = fs::metadata(&self.index_path)
            .map(|meta| meta.len())
            .unwrap_or(0);
        let source_size = self
            .source_path
            .as_ref()
            .and_then(|path| fs::metadata(path).ok().map(|meta| meta.len()))
            .unwrap_or(0);
        let manifest = serde_json::json!({
            "schema_version": "lokai.native_events_binary_direct.v1",
            "format": "lokai_native_events_binary_v1",
            "source_path": self.source_path.clone().unwrap_or_default(),
            "source_size_bytes": source_size,
            "binary_path": self.bin_path.clone(),
            "binary_size_bytes": binary_size,
            "index_path": self.index_path.clone(),
            "index_size_bytes": index_size,
            "rows": self.rows,
            "parse_errors": 0,
            "vector_values": self.vector_values,
            "event_table": self.event_table.values.clone(),
            "phase_table": self.phase_table.values.clone(),
            "trace_site_table": self.trace_site_table.values.clone(),
            "row_layout": "NEV1,u64 row_index,u16 event_id,u16 phase_id,u16 trace_site_id,i64 prompt_idx,i64 prompt_idx_local,i64 prompt_idx_offset,u32 prompt_count,u32 block,u32 pos,u8 vector_payload,f32 rms_attn,f32 rms_out,f32 delta_rms,f32 mean_attn,f32 mean_out,u32 x_in_len,u32 x_attn_len,u32 x_out_len,u32 x_in_count,u32 x_attn_count,u32 x_out_count,f32 vectors...",
            "index_format": "lokai_native_events_binary_index_v1",
            "index_layout": "LKNTEI1,u32 version,u32 row_count,repeated(u64 source_row_index,u64 binary_offset,u32 binary_length)",
            "index_record_bytes": 20,
            "direct_writer": true,
        });
        if let Ok(bytes) = serde_json::to_vec_pretty(&manifest) {
            fs::write(&self.manifest_path, bytes)?;
        }
        Ok(())
    }
}

impl NativeEventSinkWriter {
    fn open(path_raw: &str, format: NativeEventFileFormat) -> Option<Self> {
        match format {
            NativeEventFileFormat::Jsonl => Some(Self::Jsonl(BufWriter::with_capacity(
                4 * 1024 * 1024,
                open_native_event_file(path_raw)?,
            ))),
            NativeEventFileFormat::Binary => Some(Self::Binary(NativeEventBinaryWriter::open(
                path_raw, false,
            )?)),
            NativeEventFileFormat::BinaryTeeJson => Some(Self::BinaryTeeJson {
                jsonl: BufWriter::with_capacity(4 * 1024 * 1024, open_native_event_file(path_raw)?),
                binary: NativeEventBinaryWriter::open(path_raw, true)?,
            }),
        }
    }

    fn write_payload(&mut self, payload: &Value) -> bool {
        match self {
            Self::Jsonl(writer) => serde_json::to_writer(&mut *writer, payload)
                .and_then(|_| writer.write_all(b"\n").map_err(serde_json::Error::io))
                .is_ok(),
            Self::Binary(writer) => writer.write_payload(payload).is_ok(),
            Self::BinaryTeeJson { jsonl, binary } => {
                let json_ok = serde_json::to_writer(&mut *jsonl, payload)
                    .and_then(|_| jsonl.write_all(b"\n").map_err(serde_json::Error::io))
                    .is_ok();
                let binary_ok = binary.write_payload(payload).is_ok();
                json_ok && binary_ok
            }
        }
    }

    fn flush(&mut self) -> bool {
        match self {
            Self::Jsonl(writer) => writer.flush().is_ok(),
            Self::Binary(writer) => writer.update_headers_and_manifest().is_ok(),
            Self::BinaryTeeJson { jsonl, binary } => {
                let json_ok = jsonl.flush().is_ok();
                let binary_ok = binary.update_headers_and_manifest().is_ok();
                json_ok && binary_ok
            }
        }
    }
}

fn spawn_native_event_async_file_sink(path_raw: String) -> Option<NativeEventAsyncFileSink> {
    let mut writer = NativeEventSinkWriter::open(&path_raw, native_event_file_format())?;
    let (tx, rx) = mpsc::sync_channel::<NativeEventFileMsg>(native_event_async_queue_cap());
    let spawned = std::thread::Builder::new()
        .name("lokai-native-event-writer".to_string())
        .spawn(move || {
            let mut local_count = 0u64;
            while let Ok(message) = rx.recv() {
                match message {
                    NativeEventFileMsg::Payload(payload) => {
                        if writer.write_payload(&payload) {
                            local_count = local_count.saturating_add(1);
                            NATIVE_EVENT_FILE_WRITE_COUNT.fetch_add(1, Ordering::Relaxed);
                            if local_count % 4096 == 0 {
                                let _ = writer.flush();
                            }
                        }
                    }
                    NativeEventFileMsg::Flush(reply) => {
                        let _ = reply.send(writer.flush());
                    }
                }
            }
            let _ = writer.flush();
        })
        .is_ok();
    if spawned {
        Some(NativeEventAsyncFileSink { tx })
    } else {
        None
    }
}

fn native_event_file_sink() -> Option<&'static NativeEventFileSink> {
    static SINK: OnceLock<Option<NativeEventFileSink>> = OnceLock::new();
    SINK.get_or_init(|| {
        let path_raw = native_event_file_path_raw()?;
        if env_truthy_default_true("LOKAI_ENGINE_NATIVE_EVENT_ASYNC") {
            if let Some(async_sink) = spawn_native_event_async_file_sink(path_raw.clone()) {
                return Some(NativeEventFileSink::Async(async_sink));
            }
        }
        NativeEventSinkWriter::open(&path_raw, native_event_file_format())
            .map(|writer| NativeEventFileSink::Sync(Mutex::new(writer)))
    })
    .as_ref()
}

pub fn emit_native_event_payload(payload: &Value) {
    if let Some(sink) = native_event_file_sink() {
        match sink {
            NativeEventFileSink::Sync(lock) => {
                if let Ok(mut writer) = lock.lock() {
                    if writer.write_payload(payload) {
                        let count =
                            NATIVE_EVENT_FILE_WRITE_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
                        if count % 256 == 0 {
                            let _ = writer.flush();
                        }
                        return;
                    }
                }
            }
            NativeEventFileSink::Async(async_sink) => {
                let message = NativeEventFileMsg::Payload(payload.clone());
                match async_sink.tx.try_send(message) {
                    Ok(()) => {
                        NATIVE_EVENT_FILE_ASYNC_ENQUEUED.fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                    Err(mpsc::TrySendError::Full(message)) => {
                        NATIVE_EVENT_FILE_ASYNC_BACKPRESSURE.fetch_add(1, Ordering::Relaxed);
                        if async_sink.tx.send(message).is_ok() {
                            NATIVE_EVENT_FILE_ASYNC_ENQUEUED.fetch_add(1, Ordering::Relaxed);
                            return;
                        }
                        NATIVE_EVENT_FILE_ASYNC_DISCONNECTED.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(mpsc::TrySendError::Disconnected(_)) => {
                        NATIVE_EVENT_FILE_ASYNC_DISCONNECTED.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
    }
    // Preserve the legacy diagnostic prefix while ownership moves below the host.
    eprintln!("[lokai_engine_rs] {payload}");
}

pub fn flush_native_event_file_sink() -> bool {
    if let Some(sink) = native_event_file_sink() {
        match sink {
            NativeEventFileSink::Sync(lock) => {
                if let Ok(mut writer) = lock.lock() {
                    return writer.flush();
                }
            }
            NativeEventFileSink::Async(async_sink) => {
                let (reply_tx, reply_rx) = mpsc::channel::<bool>();
                if async_sink
                    .tx
                    .send(NativeEventFileMsg::Flush(reply_tx))
                    .is_ok()
                {
                    return reply_rx
                        .recv_timeout(Duration::from_secs(120))
                        .unwrap_or(false);
                }
            }
        }
    }
    false
}

pub fn native_event_file_stats() -> (u64, u64, u64, u64) {
    (
        NATIVE_EVENT_FILE_WRITE_COUNT.load(Ordering::Relaxed),
        NATIVE_EVENT_FILE_ASYNC_ENQUEUED.load(Ordering::Relaxed),
        NATIVE_EVENT_FILE_ASYNC_BACKPRESSURE.load(Ordering::Relaxed),
        NATIVE_EVENT_FILE_ASYNC_DISCONNECTED.load(Ordering::Relaxed),
    )
}

/// Queue an ABI trace for native binary persistence without routing its dense
/// payload through Python or JSON.
pub fn emit_execution_trace_payload(
    trace_kind: u64,
    record_count: u64,
    payload: &[u8],
    payload_sha256: [u8; 32],
) -> bool {
    if !matches!(
        trace_kind,
        LOKAI_EXECUTION_TRACE_KIND_TOPK
            | LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH
            | LOKAI_EXECUTION_TRACE_KIND_ADAPTER_FEATURE
            | LOKAI_EXECUTION_TRACE_KIND_ACTIVATION_RANGE
            | LOKAI_EXECUTION_TRACE_KIND_EXPERT_ROUTING
    ) || record_count == 0
        || payload.is_empty()
        || payload_sha256 == [0; 32]
        || <[u8; 32]>::from(Sha256::digest(payload)) != payload_sha256
        || execution_trace_file_path_raw().is_none()
    {
        return false;
    }
    let Some(path_raw) = execution_trace_file_path_raw() else {
        return false;
    };
    let Ok(mut sink_state) = execution_trace_file_sink_state().lock() else {
        return false;
    };
    let Some(sink) = sink_state.sink_for_path(&path_raw) else {
        return false;
    };
    let message = ExecutionTraceFileMsg::Payload(ExecutionTracePayload {
        trace_kind,
        record_count,
        payload: payload.to_vec(),
        payload_sha256,
    });
    match sink.tx.try_send(message) {
        Ok(()) => {
            EXECUTION_TRACE_FILE_ASYNC_ENQUEUED.fetch_add(1, Ordering::Relaxed);
            true
        }
        Err(mpsc::TrySendError::Full(message)) => {
            EXECUTION_TRACE_FILE_ASYNC_BACKPRESSURE.fetch_add(1, Ordering::Relaxed);
            if sink.tx.send(message).is_ok() {
                EXECUTION_TRACE_FILE_ASYNC_ENQUEUED.fetch_add(1, Ordering::Relaxed);
                true
            } else {
                EXECUTION_TRACE_FILE_ASYNC_DISCONNECTED.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
        Err(mpsc::TrySendError::Disconnected(_)) => {
            EXECUTION_TRACE_FILE_ASYNC_DISCONNECTED.fetch_add(1, Ordering::Relaxed);
            false
        }
    }
}

pub fn flush_execution_trace_file_sink() -> bool {
    let Some(path_raw) = execution_trace_file_path_raw() else {
        return false;
    };
    let Ok(mut sink_state) = execution_trace_file_sink_state().lock() else {
        return false;
    };
    let Some(sink) = sink_state.sink_for_path(&path_raw) else {
        return false;
    };
    let (reply_tx, reply_rx) = mpsc::channel::<bool>();
    if sink
        .tx
        .send(ExecutionTraceFileMsg::Flush(reply_tx))
        .is_err()
    {
        EXECUTION_TRACE_FILE_ASYNC_DISCONNECTED.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    reply_rx
        .recv_timeout(Duration::from_secs(120))
        .unwrap_or(false)
}

pub fn execution_trace_file_stats() -> (u64, u64, u64, u64) {
    (
        EXECUTION_TRACE_FILE_WRITE_COUNT.load(Ordering::Relaxed),
        EXECUTION_TRACE_FILE_ASYNC_ENQUEUED.load(Ordering::Relaxed),
        EXECUTION_TRACE_FILE_ASYNC_BACKPRESSURE.load(Ordering::Relaxed),
        EXECUTION_TRACE_FILE_ASYNC_DISCONNECTED.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn binary_writer_preserves_existing_format_and_manifest_contract() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "lokai-runtime-core-trace-{}-{stamp}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let source = root.join("events.jsonl");
        let source_text = source.to_string_lossy().to_string();
        let mut writer = NativeEventBinaryWriter::open(&source_text, true).unwrap();
        writer
            .write_payload(&serde_json::json!({
                "event": "block",
                "phase": "cached_decode",
                "trace_site": "q4_token_body",
                "prompt_idx": 3,
                "prompt_count": 1,
                "block": 7,
                "pos": 11,
                "vector_payload": true,
                "rms_attn": 1.25,
                "rms_out": 2.5,
                "delta_rms": 1.25,
                "x_in_len": 2,
                "x_in_head0": [1.0, 2.0],
                "x_attn_head0": [3.0],
                "x_out_head0": [4.0, 5.0],
            }))
            .unwrap();
        writer.update_headers_and_manifest().unwrap();

        let prefix = format!("{source_text}.native_events_sidecar");
        let binary = fs::read(format!("{prefix}.bin")).unwrap();
        let index = fs::read(format!("{prefix}.index.bin")).unwrap();
        let manifest: Value =
            serde_json::from_slice(&fs::read(format!("{prefix}.manifest.json")).unwrap()).unwrap();
        assert_eq!(&binary[..8], b"LKNTEV1\0");
        assert_eq!(u32::from_le_bytes(binary[12..16].try_into().unwrap()), 1);
        assert_eq!(&index[..8], b"LKNTEI1\0");
        assert_eq!(u32::from_le_bytes(index[12..16].try_into().unwrap()), 1);
        assert_eq!(manifest["format"], "lokai_native_events_binary_v1");
        assert_eq!(manifest["rows"], 1);
        assert_eq!(manifest["vector_values"], 5);
        assert!(manifest.get("owner").is_none());
        assert_eq!(manifest["event_table"][0], "block");
        assert_eq!(manifest["phase_table"][0], "cached_decode");
        assert_eq!(manifest["trace_site_table"][0], "q4_token_body");
        drop(writer);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn framed_trace_reuse_keeps_legacy_bytes_and_independent_manifests() {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("lokai-framed-trace-{}-{stamp}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let payload = b"LKTOPK1\0trace-payload";
        let digest: [u8; 32] = Sha256::digest(payload).into();
        let a = persist_execution_trace_sidecar(
            &root, LOKAI_EXECUTION_TRACE_KIND_TOPK, 3, payload, digest,
        ).unwrap();
        let b = persist_execution_trace_sidecar(
            &root, LOKAI_EXECUTION_TRACE_KIND_TOPK, 3, payload, digest,
        ).unwrap();
        let mut old = ExecutionTraceBinaryWriter::open(root.join("old").to_str().unwrap()).unwrap();
        old.write_payload_bytes(LOKAI_EXECUTION_TRACE_KIND_TOPK, 3, payload, digest).unwrap();
        old.update_headers_and_manifest().unwrap();
        assert!(a.verify().unwrap() && b.verify().unwrap());
        assert_ne!(a.binary_path, b.binary_path);
        assert_eq!(fs::read(&a.binary_path).unwrap(), fs::read(&old.bin_path).unwrap());
        assert_eq!(fs::read(&b.index_path).unwrap(), fs::read(&old.index_path).unwrap());
        let b_manifest: Value = serde_json::from_slice(&fs::read(&b.manifest_path).unwrap()).unwrap();
        assert_eq!(b_manifest["binary_path"], b.binary_path.to_str().unwrap());
        drop(old);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn raw_benchmark_trace_reuse_checks_digest_before_touching_output() {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let base = std::env::var_os("LOKAI_TRACE_TEST_ROOT")
            .map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let root = base.join(format!("lokai-raw-trace-{}-{stamp}", std::process::id()));
        let run_a = root.join("run-a");
        let run_b = root.join("run-b");
        fs::create_dir_all(&run_a).unwrap();
        fs::create_dir_all(&run_b).unwrap();
        let a = run_a.join("request_01_kind_5.bin");
        let b = run_b.join("request_01_kind_5.bin");
        let payload = vec![0x71; 128 * 1024];
        let hash = Sha256::digest(&payload).into();
        assert!(!write_raw_execution_trace_snapshot(&root, &a, &payload, hash).unwrap());
        assert!(write_raw_execution_trace_snapshot(&root, &b, &payload, [0; 32]).is_err());
        assert!(!b.exists());
        let reused = write_raw_execution_trace_snapshot(&root, &b, &payload, hash).unwrap();
        if std::env::var_os("LOKAI_TRACE_TEST_REQUIRE_REFLINK").is_some() {
            assert!(reused);
        }
        fs::remove_file(&a).unwrap();
        assert_eq!(fs::read(&b).unwrap(), payload);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn execution_trace_writer_preserves_payload_hash_and_index() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "lokai-runtime-core-execution-trace-{}-{stamp}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let prefix = root.join("execution_trace");
        let prefix_text = prefix.to_string_lossy().to_string();
        let payload = b"LKTOPK1\0trace-payload";
        let payload_sha256: [u8; 32] = Sha256::digest(payload).into();
        let mut writer = ExecutionTraceBinaryWriter::open(&prefix_text).unwrap();
        writer
            .write_payload(&ExecutionTracePayload {
                trace_kind: LOKAI_EXECUTION_TRACE_KIND_TOPK,
                record_count: 3,
                payload: payload.to_vec(),
                payload_sha256,
            })
            .unwrap();
        writer.update_headers_and_manifest().unwrap();

        let binary = fs::read(format!("{prefix_text}.bin")).unwrap();
        let index = fs::read(format!("{prefix_text}.index.bin")).unwrap();
        let manifest: Value =
            serde_json::from_slice(&fs::read(format!("{prefix_text}.manifest.json")).unwrap())
                .unwrap();
        assert_eq!(&binary[..8], EXECUTION_TRACE_FILE_MAGIC);
        assert_eq!(u32::from_le_bytes(binary[12..16].try_into().unwrap()), 1);
        assert_eq!(&binary[16..20], EXECUTION_TRACE_RECORD_MAGIC);
        assert_eq!(&binary[84..84 + payload.len()], payload);
        assert_eq!(&index[..8], EXECUTION_TRACE_INDEX_MAGIC);
        assert_eq!(
            index.len(),
            16 + EXECUTION_TRACE_INDEX_RECORD_BYTES as usize
        );
        assert_eq!(&index[64..96], &payload_sha256);
        assert_eq!(manifest["rows"], 1);
        assert_eq!(manifest["payload_bytes"], payload.len());
        assert_eq!(manifest["trace_kind_counts"]["topk"], 1);
        assert_eq!(manifest["trace_kind_counts"]["tensor_touch"], 0);
        assert_eq!(manifest["trace_kind_counts"]["adapter_feature"], 0);
        assert_eq!(manifest["trace_kind_counts"]["activation_range"], 0);
        assert_eq!(manifest["json_payloads"], false);
        drop(writer);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn execution_trace_writer_resumes_sequential_module_owner_sidecar() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "lokai-runtime-core-execution-trace-resume-{}-{stamp}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let prefix_text = root.join("execution_trace").to_string_lossy().to_string();
        let child_payload = b"LKTOPK1\0child-trace-payload";
        let parent_payload = b"LKTENS1\0parent-trace-payload";

        let mut child_writer = ExecutionTraceBinaryWriter::open(&prefix_text).unwrap();
        child_writer
            .write_payload(&ExecutionTracePayload {
                trace_kind: LOKAI_EXECUTION_TRACE_KIND_TOPK,
                record_count: 4,
                payload: child_payload.to_vec(),
                payload_sha256: Sha256::digest(child_payload).into(),
            })
            .unwrap();
        child_writer.update_headers_and_manifest().unwrap();

        let mut parent_writer = ExecutionTraceBinaryWriter::open(&prefix_text).unwrap();
        assert_eq!(parent_writer.rows, 1);
        parent_writer
            .write_payload(&ExecutionTracePayload {
                trace_kind: LOKAI_EXECUTION_TRACE_KIND_TENSOR_TOUCH,
                record_count: 7,
                payload: parent_payload.to_vec(),
                payload_sha256: Sha256::digest(parent_payload).into(),
            })
            .unwrap();
        parent_writer.update_headers_and_manifest().unwrap();
        drop(parent_writer);

        let resumed_child_payload = b"LKACTR1\0resumed-child-payload";
        child_writer
            .write_payload(&ExecutionTracePayload {
                trace_kind: LOKAI_EXECUTION_TRACE_KIND_ACTIVATION_RANGE,
                record_count: 2,
                payload: resumed_child_payload.to_vec(),
                payload_sha256: Sha256::digest(resumed_child_payload).into(),
            })
            .unwrap();
        child_writer.update_headers_and_manifest().unwrap();
        drop(child_writer);

        let binary = fs::read(format!("{prefix_text}.bin")).unwrap();
        let index = fs::read(format!("{prefix_text}.index.bin")).unwrap();
        let manifest: Value =
            serde_json::from_slice(&fs::read(format!("{prefix_text}.manifest.json")).unwrap())
                .unwrap();
        assert_eq!(u32::from_le_bytes(binary[12..16].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(index[12..16].try_into().unwrap()), 3);
        assert_eq!(
            index.len(),
            16 + 3 * EXECUTION_TRACE_INDEX_RECORD_BYTES as usize
        );
        assert_eq!(u64::from_le_bytes(index[96..104].try_into().unwrap()), 1);
        assert_eq!(u64::from_le_bytes(index[176..184].try_into().unwrap()), 2);
        assert_eq!(manifest["rows"], 3);
        assert_eq!(manifest["trace_kind_counts"]["topk"], 1);
        assert_eq!(manifest["trace_kind_counts"]["tensor_touch"], 1);
        assert_eq!(manifest["trace_kind_counts"]["adapter_feature"], 0);
        assert_eq!(manifest["trace_kind_counts"]["activation_range"], 1);
        assert_eq!(manifest["sequential_module_owner_append"], true);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn execution_trace_writer_rejects_partial_existing_sidecar() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "lokai-runtime-core-execution-trace-partial-{}-{stamp}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let prefix_text = root.join("execution_trace").to_string_lossy().to_string();
        fs::write(format!("{prefix_text}.bin"), b"partial").unwrap();
        assert!(ExecutionTraceBinaryWriter::open(&prefix_text).is_none());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn execution_trace_sink_rotates_between_governed_bundle_paths() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "lokai-runtime-core-execution-trace-rotation-{}-{stamp}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        let payload = b"LKTOPK1\0rotated-trace-payload";
        let payload_sha256: [u8; 32] = Sha256::digest(payload).into();
        let trace = ExecutionTracePayload {
            trace_kind: LOKAI_EXECUTION_TRACE_KIND_TOPK,
            record_count: 1,
            payload: payload.to_vec(),
            payload_sha256,
        };
        let prefixes = [root.join("first"), root.join("second")];
        let mut state = ExecutionTraceFileSinkState::default();
        for prefix in &prefixes {
            let path_raw = prefix.to_string_lossy();
            let sink = state.sink_for_path(&path_raw).unwrap();
            sink.tx
                .send(ExecutionTraceFileMsg::Payload(trace.clone()))
                .unwrap();
            let (reply_tx, reply_rx) = mpsc::channel();
            sink.tx
                .send(ExecutionTraceFileMsg::Flush(reply_tx))
                .unwrap();
            assert!(reply_rx.recv_timeout(Duration::from_secs(5)).unwrap());
            let manifest: Value = serde_json::from_slice(
                &fs::read(format!("{}.manifest.json", prefix.to_string_lossy())).unwrap(),
            )
            .unwrap();
            assert_eq!(manifest["rows"], 1);
            assert_eq!(manifest["payload_bytes"], payload.len());
        }
        assert_eq!(
            state.active_path.as_deref(),
            Some(prefixes[1].to_string_lossy().as_ref())
        );
        drop(state);
        for _ in 0..100 {
            if fs::remove_dir_all(&root).is_ok() || !root.exists() {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("rotated trace writers did not release their files");
    }
}
