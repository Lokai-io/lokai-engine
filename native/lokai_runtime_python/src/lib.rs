//! One-call Python ingress for an admitted modular runtime execution.
//!
//! Python owns tokenization and the outer product envelope. Rust owns route
//! admission, module loading, the complete execution lifecycle, and trace
//! copying. No model math or per-block callback crosses this boundary.

use lokai_runtime_abi::{LokaiAbiHeaderV1, LokaiBytesV1, LokaiSessionCancelV1};
use lokai_runtime_host::{
    admit_candidate_packet_route, execute_candidate_packet, inspect_runtime_module_artifact,
    admit_release_packet_route, open_candidate_packet_session, open_release_packet_session, GovernedExecution,
};
use lokai_runtime_loader::RuntimeCancellationHandle;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::sync::mpsc::{self, Sender};
use std::thread::{self, JoinHandle};

fn hex_digest(value: &[u8; 32]) -> String {
    let mut result = String::with_capacity(64);
    for byte in value {
        use std::fmt::Write;
        let _ = write!(result, "{byte:02x}");
    }
    result
}

#[pyfunction]
fn cpu_runtime_features() -> Vec<String> {
    let mut features = Vec::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        for (available, feature) in [
            (std::is_x86_feature_detected!("avx2"), "cpu.avx2"),
            (std::is_x86_feature_detected!("avxvnni"), "cpu.avxvnni"),
            (std::is_x86_feature_detected!("avx512f"), "cpu.avx512f"),
            (std::is_x86_feature_detected!("fma"), "cpu.fma"),
        ] {
            if available { features.push(feature.to_string()); }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            features.push("cpu.neon".to_string());
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            features.push("cpu.dotprod".to_string());
        }
    }
    features.sort();
    features
}

#[pyfunction]
fn encode_prompt_only(tokenizer_path: &str, prompt: &str) -> PyResult<String> {
    lokai_tokenizer::encode_prompt_json(tokenizer_path, prompt).map_err(PyValueError::new_err)
}

#[pyfunction]
fn encode_prompt_segments(tokenizer_path: &str, segments_json: &str) -> PyResult<String> {
    lokai_tokenizer::encode_prompt_segments_json(tokenizer_path, segments_json).map_err(PyValueError::new_err)
}

#[pyfunction]
fn decode_token_ids_only(tokenizer_path: &str, token_ids_json: &str) -> PyResult<String> {
    lokai_tokenizer::decode_token_ids_json(tokenizer_path, token_ids_json)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn tokenizer_runtime_contract(tokenizer_path: &str) -> PyResult<String> {
    lokai_tokenizer::runtime_contract_json(tokenizer_path).map_err(PyValueError::new_err)
}

#[pyfunction]
fn inspect_runtime_module(py: Python<'_>, artifact_path: &str) -> PyResult<PyObject> {
    let artifact_path = std::path::PathBuf::from(artifact_path);
    let inspection = py
        .allow_threads(move || inspect_runtime_module_artifact(&artifact_path))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    let result = PyDict::new_bound(py);
    result.set_item("artifact_path", inspection.artifact_path)?;
    result.set_item("artifact_sha256", inspection.artifact_sha256)?;
    result.set_item("module_id", inspection.module_id)?;
    result.set_item("module_build_sha256", inspection.module_build_sha256)?;
    result.set_item("module_kind_flags", inspection.module_kind_flags)?;
    result.set_item(
        "claims_full_glass_box_capabilities",
        inspection.claims_full_glass_box_capabilities,
    )?;
    result.set_item(
        "external_opaque_executor",
        inspection.external_opaque_executor,
    )?;
    result.set_item("live_repair_claimed", inspection.live_repair_claimed)?;
    result.set_item("cancellation_supported", inspection.cancellation_supported)?;
    result.set_item("manifest", PyBytes::new_bound(py, &inspection.manifest))?;
    Ok(result.into_py(py))
}

#[pyfunction]
fn admit_candidate_route(py: Python<'_>, packet_json: &[u8]) -> PyResult<PyObject> {
    packet_receipt(py, packet_json, admit_candidate_packet_route)
}

#[pyfunction]
fn admit_release_route(py: Python<'_>, packet_json: &[u8]) -> PyResult<PyObject> {
    packet_receipt(py, packet_json, admit_release_packet_route)
}

fn packet_receipt(
    py: Python<'_>,
    packet_json: &[u8],
    admit: fn(&[u8]) -> Result<serde_json::Value, lokai_runtime_host::HostError>,
) -> PyResult<PyObject> {
    let packet_json = packet_json.to_vec();
    let receipt = py
        .allow_threads(move || admit(&packet_json))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    let encoded =
        serde_json::to_vec(&receipt).map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(PyBytes::new_bound(py, &encoded).into_py(py))
}

type PythonTraceResult = lokai_runtime_loader::OwnedExecutionTrace;

struct PythonExecutionResult {
    status: i32,
    output_token_ids: Vec<u32>,
    output_row_offsets: Vec<u64>,
    generated_token_ids_sha256: [u8; 32],
    receipt: Vec<u8>,
    receipt_sha256: [u8; 32],
    module_elapsed_ns: u64,
    requested_steps: u32,
    maximum_steps: u32,
    topk_trace_width: u32,
    execution_flags: u64,
    traces: Vec<PythonTraceResult>,
}

impl From<GovernedExecution> for PythonExecutionResult {
    fn from(output: GovernedExecution) -> Self {
        Self {
            status: output.result.status,
            output_token_ids: output.result.output_token_ids,
            output_row_offsets: output.result.output_row_offsets,
            generated_token_ids_sha256: output.result.generated_token_ids_sha256,
            receipt: output.result.receipt,
            receipt_sha256: output.result.receipt_sha256,
            module_elapsed_ns: output.result.module_elapsed_ns,
            requested_steps: output.admission.requested_steps,
            maximum_steps: output.admission.maximum_steps,
            topk_trace_width: output.admission.topk_trace_width,
            execution_flags: output.admission.execution_flags,
            traces: output.result.traces,
        }
    }
}

fn execution_result_to_python(
    py: Python<'_>,
    runtime_path_receipt_json: &[u8],
    output: PythonExecutionResult,
) -> PyResult<PyObject> {
    let result = PyDict::new_bound(py);
    result.set_item(
        "runtime_path_receipt_json",
        PyBytes::new_bound(py, runtime_path_receipt_json),
    )?;
    result.set_item("status", output.status)?;
    result.set_item("output_token_ids", output.output_token_ids)?;
    result.set_item("output_row_offsets", output.output_row_offsets)?;
    result.set_item(
        "generated_token_ids_sha256",
        hex_digest(&output.generated_token_ids_sha256),
    )?;
    result.set_item("receipt", PyBytes::new_bound(py, &output.receipt))?;
    result.set_item("receipt_sha256", hex_digest(&output.receipt_sha256))?;
    result.set_item("module_elapsed_ns", output.module_elapsed_ns)?;
    result.set_item("requested_steps", output.requested_steps)?;
    result.set_item("maximum_steps", output.maximum_steps)?;
    result.set_item("topk_trace_width", output.topk_trace_width)?;
    result.set_item("execution_flags", output.execution_flags)?;

    let traces = PyList::empty_bound(py);
    for trace in output.traces {
        let item = PyDict::new_bound(py);
        item.set_item("trace_kind", trace.trace_kind)?;
        item.set_item("record_count", trace.record_count)?;
        item.set_item("byte_count", trace.payload_bytes())?;
        if let Some(reference) = &trace.sidecar {
            let sidecar = PyDict::new_bound(py);
            sidecar.set_item("schema_version", "lokai.execution_trace_sidecar.v1")?;
            sidecar.set_item("binary_path", &reference.binary_path)?;
            sidecar.set_item("index_path", &reference.index_path)?;
            sidecar.set_item("manifest_path", &reference.manifest_path)?;
            sidecar.set_item("payload_offset", reference.payload_offset)?;
            sidecar.set_item("payload_bytes", reference.payload_bytes)?;
            sidecar.set_item("trace_kind", reference.trace_kind)?;
            sidecar.set_item("record_count", reference.record_count)?;
            sidecar.set_item("payload_sha256", hex_digest(&reference.payload_sha256))?;
            item.set_item("sidecar", sidecar)?;
        } else {
            item.set_item("payload", PyBytes::new_bound(py, &trace.payload))?;
        }
        item.set_item("payload_sha256", hex_digest(&trace.payload_sha256))?;
        traces.append(item)?;
    }
    result.set_item("traces", traces)?;
    Ok(result.into_py(py))
}

struct ExecuteCommand {
    work_unit_contract: Vec<u8>,
    token_ids: Vec<u32>,
    row_offsets: Vec<u64>,
    requested_steps: u32,
    maximum_steps: u32,
    topk_trace_width: u32,
    execution_flags: u64,
    response: mpsc::SyncSender<Result<PythonExecutionResult, String>>,
}

enum CandidateSessionCommand {
    Execute(ExecuteCommand),
    Shutdown,
}

#[pyclass]
struct ActivatedCandidateSession {
    commands: Sender<CandidateSessionCommand>,
    cancellation: Option<RuntimeCancellationHandle>,
    runtime_path_receipt_json: Vec<u8>,
    worker: Option<JoinHandle<()>>,
}

#[pymethods]
impl ActivatedCandidateSession {
    #[pyo3(signature = (
        work_unit_contract,
        token_ids,
        row_offsets,
        requested_steps,
        maximum_steps,
        topk_trace_width,
        execution_flags
    ))]
    fn execute(
        &self,
        py: Python<'_>,
        work_unit_contract: &[u8],
        token_ids: Vec<u32>,
        row_offsets: Vec<u64>,
        requested_steps: u32,
        maximum_steps: u32,
        topk_trace_width: u32,
        execution_flags: u64,
    ) -> PyResult<PyObject> {
        let (response, result) = mpsc::sync_channel(1);
        self.commands
            .send(CandidateSessionCommand::Execute(ExecuteCommand {
                work_unit_contract: work_unit_contract.to_vec(),
                token_ids,
                row_offsets,
                requested_steps,
                maximum_steps,
                topk_trace_width,
                execution_flags,
                response,
            }))
            .map_err(|_| PyRuntimeError::new_err("candidate_session_worker_unavailable"))?;
        let output = py
            .allow_threads(move || result.recv())
            .map_err(|_| PyRuntimeError::new_err("candidate_session_worker_disconnected"))?
            .map_err(PyRuntimeError::new_err)?;
        execution_result_to_python(py, &self.runtime_path_receipt_json, output)
    }

    fn runtime_path_receipt(&self, py: Python<'_>) -> PyResult<PyObject> {
        Ok(PyBytes::new_bound(py, &self.runtime_path_receipt_json).into_py(py))
    }

    fn cancel(&self, cancellation_epoch: u64, reason: &[u8]) -> PyResult<bool> {
        if cancellation_epoch == 0 {
            return Err(PyValueError::new_err(
                "candidate_session_cancellation_epoch_invalid",
            ));
        }
        let cancellation = self
            .cancellation
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("candidate_session_cancellation_unsupported"))?;
        let request = LokaiSessionCancelV1 {
            header: LokaiAbiHeaderV1::new::<LokaiSessionCancelV1>(),
            reason: LokaiBytesV1 {
                ptr: reason.as_ptr(),
                len: reason.len() as u64,
            },
            cancellation_epoch,
            flags: 0,
            reserved: [0; 4],
        };
        cancellation
            .cancel(&request)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(true)
    }
}

impl Drop for ActivatedCandidateSession {
    fn drop(&mut self) {
        let _ = self.commands.send(CandidateSessionCommand::Shutdown);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[pyfunction]
fn activate_candidate_session(
    py: Python<'_>,
    packet_json: &[u8],
    runtime_payload: &[u8],
    sealed_phase_a_contract: &[u8],
) -> PyResult<ActivatedCandidateSession> {
    activate_session(py, packet_json, runtime_payload, sealed_phase_a_contract, open_candidate_packet_session)
}

#[pyfunction]
fn activate_release_session(
    py: Python<'_>,
    packet_json: &[u8],
    runtime_payload: &[u8],
    sealed_phase_a_contract: &[u8],
) -> PyResult<ActivatedCandidateSession> {
    activate_session(py, packet_json, runtime_payload, sealed_phase_a_contract, open_release_packet_session)
}

type OpenPacket = fn(&[u8], &[u8], &[u8]) -> Result<
    lokai_runtime_host::CandidateRuntimeSession, lokai_runtime_host::HostError,
>;

fn activate_session(
    py: Python<'_>,
    packet_json: &[u8],
    runtime_payload: &[u8],
    sealed_phase_a_contract: &[u8],
    open: OpenPacket,
) -> PyResult<ActivatedCandidateSession> {
    let packet_json = packet_json.to_vec();
    let runtime_payload = runtime_payload.to_vec();
    let sealed_phase_a_contract = sealed_phase_a_contract.to_vec();
    let (commands, command_queue) = mpsc::channel();
    let (activated, activation_result) = mpsc::sync_channel(1);
    let worker = thread::Builder::new()
        .name("lokai-native-session".into())
        .spawn(move || {
            let mut session = match open(
                &packet_json,
                &runtime_payload,
                &sealed_phase_a_contract,
            ) {
                Ok(session) => session,
                Err(error) => {
                    let _ = activated.send(Err(error.to_string()));
                    return;
                }
            };
            let runtime_path_receipt_json = match serde_json::to_vec(session.runtime_path_receipt())
            {
                Ok(value) => value,
                Err(error) => {
                    let _ = activated.send(Err(error.to_string()));
                    return;
                }
            };
            let cancellation = session.cancellation_handle().ok();
            if activated
                .send(Ok((runtime_path_receipt_json, cancellation)))
                .is_err()
            {
                return;
            }
            while let Ok(command) = command_queue.recv() {
                match command {
                    CandidateSessionCommand::Execute(command) => {
                        let output = session
                            .execute_work(
                                command.requested_steps,
                                command.maximum_steps,
                                command.topk_trace_width,
                                command.execution_flags,
                                &command.work_unit_contract,
                                &command.token_ids,
                                &command.row_offsets,
                            )
                            .map(PythonExecutionResult::from)
                            .map_err(|error| error.to_string());
                        let _ = command.response.send(output);
                    }
                    CandidateSessionCommand::Shutdown => break,
                }
            }
        })
        .map_err(|error| PyRuntimeError::new_err(format!("candidate_session_spawn:{error}")))?;
    let (runtime_path_receipt_json, cancellation) = py
        .allow_threads(move || activation_result.recv())
        .map_err(|_| PyRuntimeError::new_err("candidate_session_activation_disconnected"))?
        .map_err(PyRuntimeError::new_err)?;
    Ok(ActivatedCandidateSession {
        commands,
        cancellation,
        runtime_path_receipt_json,
        worker: Some(worker),
    })
}

#[pyfunction]
#[pyo3(signature = (
    packet_json,
    runtime_payload,
    sealed_phase_a_contract,
    work_unit_contract,
    token_ids,
    row_offsets
))]
fn execute_candidate_once(
    py: Python<'_>,
    packet_json: &[u8],
    runtime_payload: &[u8],
    sealed_phase_a_contract: &[u8],
    work_unit_contract: &[u8],
    token_ids: Vec<u32>,
    row_offsets: Vec<u64>,
) -> PyResult<PyObject> {
    let packet_json = packet_json.to_vec();
    let runtime_payload = runtime_payload.to_vec();
    let sealed_phase_a_contract = sealed_phase_a_contract.to_vec();
    let work_unit_contract = work_unit_contract.to_vec();
    let output = py
        .allow_threads(move || {
            execute_candidate_packet(
                &packet_json,
                &runtime_payload,
                &sealed_phase_a_contract,
                &work_unit_contract,
                &token_ids,
                &row_offsets,
            )
        })
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;

    let runtime_path_receipt_json = serde_json::to_vec(&output.runtime_path_receipt)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    execution_result_to_python(
        py,
        &runtime_path_receipt_json,
        PythonExecutionResult::from(output.execution),
    )
}

#[pymodule]
fn lokai_runtime_spine(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(encode_prompt_only, module)?)?;
    module.add_function(wrap_pyfunction!(cpu_runtime_features, module)?)?;
    module.add_function(wrap_pyfunction!(encode_prompt_segments, module)?)?;
    module.add_function(wrap_pyfunction!(decode_token_ids_only, module)?)?;
    module.add_function(wrap_pyfunction!(tokenizer_runtime_contract, module)?)?;
    module.add_function(wrap_pyfunction!(inspect_runtime_module, module)?)?;
    module.add_function(wrap_pyfunction!(admit_candidate_route, module)?)?;
    module.add_function(wrap_pyfunction!(activate_candidate_session, module)?)?;
    module.add_function(wrap_pyfunction!(admit_release_route, module)?)?;
    module.add_function(wrap_pyfunction!(activate_release_session, module)?)?;
    module.add_function(wrap_pyfunction!(execute_candidate_once, module)?)?;
    module.add_class::<ActivatedCandidateSession>()?;
    module.add("RUNTIME_OWNERSHIP", "rust_whole_session")?;
    module.add("PYTHON_HOT_PATH_CALLBACKS", 0u32)?;
    module.add("PHASE_A_HARDWARE_SNAPSHOT_SUPPORTED", true)?;
    Ok(())
}
