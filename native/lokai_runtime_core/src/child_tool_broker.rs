use once_cell::sync::Lazy as LazyLock;
use regex::Regex;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fmt;
use std::slice;

const REQUESTS_SCHEMA: &str = "lokai.harness.child-tool-requests.v1";
const LEASE_SCHEMA: &str = "lokai.harness.child-tool-lease.v1";
const OBSERVATION_SCHEMA: &str = "lokai.harness.child-tool-observation.v1";
const DISPATCH_SCHEMA: &str = "lokai.harness.child-tool-dispatch.v1";
const CONTROL_SCHEMA: &str = "lokai.runtime-core.child-tool-control.v1";
const EVIDENCE_CONTRACT_SCHEMA: &str = "lokai.phase_a.child_evidence_contract.v1";
const POLICY_OWNER: &str = "lokai_runtime_core_rust";

static FORBIDDEN_COMMAND_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?ix)(?:^|[;&|]\s*)
        (?:sudo|su|doas|ssh|scp|sftp|curl|wget|nc|ncat|socat|telnet|
        docker|podman|systemctl|service|kill|pkill|killall|reboot|shutdown|
        rm|mv|cp|mkdir|rmdir|touch|truncate|tee|patch|apply_patch|
        pip|pip3|uv|apt|apt-get|dnf|yum|pacman|apk|brew)\b|
        \bgit\s+(?:add|am|apply|checkout|clean|commit|mv|reset|restore|rm|switch)\b|
        \bsed\s+[^\r\n;&|]*-[A-Za-z]*i[A-Za-z]*\b|
        \bpython(?:[0-9.]*)?\s+-c\b|
        \b(?:bash|sh|zsh|fish)\s+-c\b|
        \.(?:write_text|write_bytes)\s*\(|
        \bopen\s*\([^\r\n]*,\s*['"](?:[wax][+bt]*|r\+[bt]*)['"]\s*\)"#,
    )
    .expect("child command forbidden-capability regex must compile")
});

static READ_ONLY_SEGMENT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?ix)^\s*(?:[A-Za-z_][A-Za-z0-9_]*=[^\s]+\s+)*
        (?:pwd|ls|tree|cat|head|tail|rg|grep|find|wc|file|stat|
        sed\s+-n|git\s+(?:diff|status|show|log|grep|rev-parse))\b",
    )
    .expect("child command read-only regex must compile")
});

static VALIDATION_COMMAND_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?ix)^\s*(?:[A-Za-z_][A-Za-z0-9_]*=[^\s]+\s+)*
        (?:(?:[^\s;&|]*/)?python(?:[0-9.]*)?\s+-m\s+(?:pytest|unittest|django\s+test)\b|
        (?:[^\s;&|]*/)?pytest\b|(?:[^\s;&|]*/)?tests?/runtests\.py\b|
        cargo\s+(?:test|check)\b|go\s+test\b|npm\s+test\b|
        tox\b|nox\b|make\s+(?:test|check)\b|mvn\s+test\b|
        (?:gradle|\./gradlew)\s+test\b)",
    )
    .expect("child command validation regex must compile")
});

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChildToolControlError {
    InvalidInput(&'static str),
    InvalidPayload,
    InvalidLease,
    UnsupportedOperation,
}

impl fmt::Display for ChildToolControlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(reason) => write!(f, "invalid child tool control input: {reason}"),
            Self::InvalidPayload => write!(f, "child tool request payload is not validly sealed"),
            Self::InvalidLease => write!(f, "child tool lease is not validly sealed"),
            Self::UnsupportedOperation => write!(f, "unsupported child tool control operation"),
        }
    }
}

impl std::error::Error for ChildToolControlError {}

fn string_field<'a>(
    value: &'a Value,
    name: &'static str,
) -> Result<&'a str, ChildToolControlError> {
    value
        .get(name)
        .and_then(Value::as_str)
        .ok_or(ChildToolControlError::InvalidInput(name))
}

fn u64_field(value: &Value, name: &'static str) -> Result<u64, ChildToolControlError> {
    value
        .get(name)
        .and_then(Value::as_u64)
        .ok_or(ChildToolControlError::InvalidInput(name))
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn sha256_text(value: &str) -> String {
    format!("{:x}", Sha256::digest(value.as_bytes()))
}

fn push_json_string(output: &mut String, value: &str) {
    output.push('"');
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{0008}' => output.push_str("\\b"),
            '\u{000c}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            value if value <= '\u{001f}' => {
                output.push_str(&format!("\\u{:04x}", value as u32));
            }
            value if value.is_ascii() => output.push(value),
            value => {
                let scalar = value as u32;
                if scalar <= 0xffff {
                    output.push_str(&format!("\\u{scalar:04x}"));
                } else {
                    let supplementary = scalar - 0x1_0000;
                    let high = 0xd800 + (supplementary >> 10);
                    let low = 0xdc00 + (supplementary & 0x3ff);
                    output.push_str(&format!("\\u{high:04x}\\u{low:04x}"));
                }
            }
        }
    }
    output.push('"');
}

fn push_canonical_json(output: &mut String, value: &Value) {
    match value {
        Value::Null => output.push_str("null"),
        Value::Bool(value) => output.push_str(if *value { "true" } else { "false" }),
        Value::Number(value) => output.push_str(&value.to_string()),
        Value::String(value) => push_json_string(output, value),
        Value::Array(values) => {
            output.push('[');
            for (index, value) in values.iter().enumerate() {
                if index != 0 {
                    output.push(',');
                }
                push_canonical_json(output, value);
            }
            output.push(']');
        }
        Value::Object(values) => {
            output.push('{');
            let mut keys: Vec<&String> = values.keys().collect();
            keys.sort_unstable();
            for (index, key) in keys.into_iter().enumerate() {
                if index != 0 {
                    output.push(',');
                }
                push_json_string(output, key);
                output.push(':');
                push_canonical_json(output, &values[key]);
            }
            output.push('}');
        }
    }
}

pub(crate) fn canonical_sha256(value: &Value) -> String {
    let mut canonical = String::new();
    push_canonical_json(&mut canonical, value);
    sha256_text(&canonical)
}

fn has_unquoted_output_redirection(command: &str) -> bool {
    let characters: Vec<char> = command.chars().collect();
    let mut quote = None;
    let mut escaped = false;
    for (index, character) in characters.iter().copied().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        if character == '\\' && quote != Some('\'') {
            escaped = true;
            continue;
        }
        if let Some(active_quote) = quote {
            if character == active_quote {
                quote = None;
            }
            continue;
        }
        if character == '\'' || character == '"' {
            quote = Some(character);
            continue;
        }
        if character != '>' {
            continue;
        }
        let previous = index.checked_sub(1).and_then(|slot| characters.get(slot));
        if previous.is_some_and(|value| value.is_ascii_digit() || *value == '<') {
            continue;
        }
        let mut suffix: String = characters[index + 1..].iter().collect();
        if suffix.starts_with('>') {
            suffix.remove(0);
        }
        let target = suffix.trim_start();
        if target.starts_with('&') || target == "/dev/null" || target.starts_with("/dev/null ") {
            continue;
        }
        return true;
    }
    false
}

fn split_unquoted_pipelines(command: &str) -> Option<Vec<String>> {
    let mut segments = Vec::new();
    let mut current = String::new();
    let mut quote = None;
    let mut escaped = false;
    for character in command.chars() {
        if escaped {
            current.push(character);
            escaped = false;
            continue;
        }
        if character == '\\' && quote != Some('\'') {
            current.push(character);
            escaped = true;
            continue;
        }
        if let Some(active_quote) = quote {
            current.push(character);
            if character == active_quote {
                quote = None;
            }
            continue;
        }
        if character == '\'' || character == '"' {
            current.push(character);
            quote = Some(character);
        } else if character == '|' {
            segments.push(current.trim().to_owned());
            current.clear();
        } else {
            current.push(character);
        }
    }
    if quote.is_some() {
        return None;
    }
    segments.push(current.trim().to_owned());
    Some(segments)
}

pub fn validate_child_command(action_class: &str, command: &str) -> (bool, &'static str) {
    let action_class = action_class.trim();
    let command = command.trim();
    if action_class != "read_only_inspection" && action_class != "validation" {
        return (false, "action_class_not_broker_qualified");
    }
    if command.is_empty() || command.chars().count() > 2048 {
        return (false, "command_length_invalid");
    }
    if command.contains(['\0', '\r', '\n']) {
        return (false, "command_must_be_one_line");
    }
    if FORBIDDEN_COMMAND_RE.is_match(command) {
        return (false, "command_contains_forbidden_capability");
    }
    if has_unquoted_output_redirection(command) {
        return (false, "command_writes_output");
    }
    if ["&&", "||", ";", "`", "$("]
        .iter()
        .any(|operator| command.contains(operator))
    {
        return (false, "compound_or_subshell_command_not_qualified");
    }
    if action_class == "validation" {
        if command.contains('|') || !VALIDATION_COMMAND_RE.is_match(command) {
            return (false, "validation_command_not_qualified");
        }
        return (true, "qualified_validation");
    }
    let Some(segments) = split_unquoted_pipelines(command) else {
        return (false, "inspection_command_not_qualified");
    };
    if segments.is_empty()
        || segments
            .iter()
            .any(|segment| !READ_ONLY_SEGMENT_RE.is_match(segment))
    {
        return (false, "inspection_command_not_qualified");
    }
    (true, "qualified_read_only_inspection")
}

pub(crate) fn validate_seal(value: &Value, seal_name: &str) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };
    let mut clean = object.clone();
    let Some(seal) = clean
        .remove(seal_name)
        .and_then(|value| value.as_str().map(str::to_owned))
    else {
        return false;
    };
    is_sha256(&seal) && canonical_sha256(&Value::Object(clean)) == seal
}

fn default_evidence_contract() -> Value {
    let mut contract = json!({
        "schema": EVIDENCE_CONTRACT_SCHEMA,
        "usefulness_mode": "nonempty_output",
        "semantic_relevance_terms": [],
        "minimum_semantic_anchor_hits": 0,
        "validation_outcome_is_useful": true,
        "source_mutation_authority_granted": false,
    });
    let digest = canonical_sha256(&contract);
    contract
        .as_object_mut()
        .expect("evidence contract is an object")
        .insert("contract_sha256".into(), Value::String(digest));
    contract
}

fn validate_evidence_contract(value: &Value) -> bool {
    let mode = value
        .get("usefulness_mode")
        .and_then(Value::as_str)
        .unwrap_or("");
    let Some(terms) = value
        .get("semantic_relevance_terms")
        .and_then(Value::as_array)
    else {
        return false;
    };
    let minimum_hits = value
        .get("minimum_semantic_anchor_hits")
        .and_then(Value::as_u64);
    let mut normalized = std::collections::HashSet::new();
    let terms_valid = terms.len() <= 12
        && terms.iter().all(|term| {
            let Some(term) = term.as_str() else {
                return false;
            };
            if term.len() < 2 || term.len() > 64 {
                return false;
            }
            let mut bytes = term.bytes();
            let Some(first) = bytes.next() else {
                return false;
            };
            let characters_valid = (first.is_ascii_alphabetic() || first == b'_')
                && bytes.all(|byte| {
                    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b':' | b'-')
                });
            characters_valid && normalized.insert(term.to_ascii_lowercase())
        });
    let threshold_valid = match mode {
        "semantic_anchor_match" => {
            minimum_hits.is_some_and(|count| count >= 1 && count <= terms.len() as u64)
        }
        "nonempty_output" | "path_inventory_nonempty" => minimum_hits == Some(0),
        _ => false,
    };
    value.get("schema").and_then(Value::as_str) == Some(EVIDENCE_CONTRACT_SCHEMA)
        && terms_valid
        && threshold_valid
        && value
            .get("validation_outcome_is_useful")
            .and_then(Value::as_bool)
            == Some(true)
        && value
            .get("source_mutation_authority_granted")
            .and_then(Value::as_bool)
            == Some(false)
        && validate_seal(value, "contract_sha256")
}

fn validate_payload(payload: &Value) -> Result<(), ChildToolControlError> {
    if payload.get("schema").and_then(Value::as_str) != Some(REQUESTS_SCHEMA)
        || payload.get("activated").and_then(Value::as_bool) != Some(true)
        || payload.get("execution_profile").and_then(Value::as_str) != Some("swebench_action_v1")
        || payload
            .get("source_mutation_authority")
            .and_then(Value::as_bool)
            != Some(false)
        || payload.get("completion_authority").and_then(Value::as_bool) != Some(false)
        || !validate_seal(payload, "payload_sha256")
    {
        return Err(ChildToolControlError::InvalidPayload);
    }
    Ok(())
}

fn build_lease_batch(input: &Value) -> Result<Value, ChildToolControlError> {
    let payload = input
        .get("payload")
        .ok_or(ChildToolControlError::InvalidInput("payload"))?;
    validate_payload(payload)?;
    let session_id = string_field(input, "session_id")?.trim();
    let environment_id = string_field(input, "environment_id")?.trim();
    if session_id.is_empty() || environment_id.is_empty() {
        return Err(ChildToolControlError::InvalidInput("identity"));
    }
    let issued_ns = u64_field(input, "issued_ns")?;
    let timeout_ns = u64_field(input, "timeout_ns")?;
    if timeout_ns == 0 {
        return Err(ChildToolControlError::InvalidInput("timeout_ns"));
    }
    let expires_ns = issued_ns
        .checked_add(timeout_ns)
        .ok_or(ChildToolControlError::InvalidInput("timeout_ns"))?;
    let requests = payload
        .get("requests")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut leases = Vec::new();
    let mut rejections = Vec::new();
    for request in &requests {
        let Some(request) = request.as_object() else {
            rejections.push(json!({"reason": "request_not_object"}));
            continue;
        };
        let value = Value::Object(request.clone());
        let lineage_id = value
            .get("lineage_id")
            .and_then(Value::as_str)
            .unwrap_or("");
        let command_hash = value
            .get("command_sha256")
            .and_then(Value::as_str)
            .unwrap_or("");
        let reject = |reason: &'static str| {
            json!({
                "lineage_id": lineage_id,
                "command_sha256": command_hash,
                "reason": reason,
            })
        };
        if value.get("proposal_valid").and_then(Value::as_bool) != Some(true) {
            rejections.push(reject("proposal_not_valid"));
            continue;
        }
        if value.get("executed_by_child").and_then(Value::as_bool) == Some(true) {
            rejections.push(reject("child_claimed_execution"));
            continue;
        }
        if value.get("execution_owner").and_then(Value::as_str) != Some("parent_action_session") {
            rejections.push(reject("execution_owner_invalid"));
            continue;
        }
        let scope_hash = value
            .get("scope_sha256")
            .and_then(Value::as_str)
            .unwrap_or("");
        if !is_sha256(scope_hash) {
            rejections.push(reject("scope_sha256_invalid"));
            continue;
        }
        let command = value
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if value.get("command_hash_valid").and_then(Value::as_bool) != Some(true)
            || !is_sha256(command_hash)
            || sha256_text(command) != command_hash
        {
            rejections.push(reject("command_sha256_invalid"));
            continue;
        }
        let action_class = value
            .get("action_class")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let evidence_contract = value
            .get("evidence_contract")
            .cloned()
            .unwrap_or_else(default_evidence_contract);
        if !validate_evidence_contract(&evidence_contract) {
            rejections.push(reject("evidence_contract_invalid"));
            continue;
        }
        let (allowed, reason) = validate_child_command(action_class, command);
        if !allowed {
            rejections.push(reject(reason));
            continue;
        }
        let mut lease = json!({
            "schema": LEASE_SCHEMA,
            "session_id_sha256": sha256_text(session_id),
            "environment_id_sha256": sha256_text(environment_id),
            "lineage_id": lineage_id,
            "perspective_id": value.get("perspective_id").and_then(Value::as_str).unwrap_or(""),
            "scope_sha256": scope_hash,
            "action_class": action_class,
            "command": command,
            "command_sha256": command_hash,
            "issued_ns": issued_ns,
            "expires_ns": expires_ns,
            "command_count_limit": 1,
            "source_mutation_authority": false,
            "completion_authority": false,
            "execution_owner": "harness_child_tool_broker",
            "policy_owner": POLICY_OWNER,
            "evidence_contract": evidence_contract,
        });
        let digest = canonical_sha256(&lease);
        lease
            .as_object_mut()
            .expect("lease is an object")
            .insert("lease_sha256".into(), Value::String(digest));
        leases.push(lease);
    }
    Ok(json!({
        "schema": CONTROL_SCHEMA,
        "operation": "lease_batch",
        "policy_owner": POLICY_OWNER,
        "session_id_sha256": sha256_text(session_id),
        "environment_id_sha256": sha256_text(environment_id),
        "request_payload_sha256": payload.get("payload_sha256").and_then(Value::as_str).unwrap_or(""),
        "requested_count": requests.len(),
        "leases": leases,
        "rejections": rejections,
    }))
}

fn validate_lease(lease: &Value, environment_id: &str) -> Result<(), ChildToolControlError> {
    if lease.get("schema").and_then(Value::as_str) != Some(LEASE_SCHEMA)
        || lease.get("environment_id_sha256").and_then(Value::as_str)
            != Some(sha256_text(environment_id).as_str())
        || lease
            .get("source_mutation_authority")
            .and_then(Value::as_bool)
            != Some(false)
        || lease.get("completion_authority").and_then(Value::as_bool) != Some(false)
        || lease.get("command_count_limit").and_then(Value::as_u64) != Some(1)
        || lease.get("execution_owner").and_then(Value::as_str) != Some("harness_child_tool_broker")
        || lease.get("policy_owner").and_then(Value::as_str) != Some(POLICY_OWNER)
        || !lease
            .get("evidence_contract")
            .is_some_and(validate_evidence_contract)
        || !validate_seal(lease, "lease_sha256")
    {
        return Err(ChildToolControlError::InvalidLease);
    }
    let command = string_field(lease, "command")?;
    let command_hash = string_field(lease, "command_sha256")?;
    let action_class = string_field(lease, "action_class")?;
    let (allowed, _) = validate_child_command(action_class, command);
    if !allowed || !is_sha256(command_hash) || sha256_text(command) != command_hash {
        return Err(ChildToolControlError::InvalidLease);
    }
    Ok(())
}

fn truncate_chars(value: &str, limit: usize) -> (String, usize) {
    let length = value.chars().count();
    (value.chars().take(limit).collect(), length)
}

fn build_observation(input: &Value) -> Result<Value, ChildToolControlError> {
    let lease = input
        .get("lease")
        .ok_or(ChildToolControlError::InvalidInput("lease"))?;
    let environment_id = string_field(input, "environment_id")?.trim();
    validate_lease(lease, environment_id)?;
    let output = string_field(input, "output")?;
    let exception_info = string_field(input, "exception_info")?;
    let returncode = input
        .get("returncode")
        .and_then(Value::as_i64)
        .ok_or(ChildToolControlError::InvalidInput("returncode"))?;
    let elapsed_ns = u64_field(input, "elapsed_ns")?;
    let max_output_chars = usize::try_from(u64_field(input, "max_output_chars")?)
        .map_err(|_| ChildToolControlError::InvalidInput("max_output_chars"))?
        .clamp(1024, 65_536);
    let (bounded_output, output_chars) = truncate_chars(output, max_output_chars);
    let (bounded_exception, _) = truncate_chars(exception_info, 1000);
    let evidence_contract = lease
        .get("evidence_contract")
        .ok_or(ChildToolControlError::InvalidLease)?;
    let usefulness_mode = evidence_contract
        .get("usefulness_mode")
        .and_then(Value::as_str)
        .unwrap_or("nonempty_output");
    let lowered_output = bounded_output.to_ascii_lowercase();
    let semantic_anchor_hits: Vec<String> = evidence_contract
        .get("semantic_relevance_terms")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|term| lowered_output.contains(&term.to_ascii_lowercase()))
        .map(str::to_owned)
        .collect();
    let minimum_hits = evidence_contract
        .get("minimum_semantic_anchor_hits")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let action_class = lease
        .get("action_class")
        .and_then(Value::as_str)
        .unwrap_or("");
    let (useful, usefulness_reason) = if action_class == "validation" {
        (returncode != -1, "validation_outcome_observed")
    } else if usefulness_mode == "semantic_anchor_match" {
        let useful = returncode != -1
            && !bounded_output.trim().is_empty()
            && semantic_anchor_hits.len() >= minimum_hits;
        (
            useful,
            if useful {
                "semantic_anchor_threshold_met"
            } else {
                "semantic_anchor_threshold_not_met"
            },
        )
    } else if usefulness_mode == "path_inventory_nonempty" {
        let useful = returncode != -1 && !bounded_output.trim().is_empty();
        (
            useful,
            if useful {
                "bounded_path_inventory_nonempty"
            } else {
                "bounded_path_inventory_empty"
            },
        )
    } else {
        let useful =
            returncode != -1 && (!bounded_output.trim().is_empty() || !exception_info.is_empty());
        (
            useful,
            if useful {
                "legacy_nonempty_output"
            } else {
                "legacy_output_empty"
            },
        )
    };
    let elapsed_ms = ((elapsed_ns as f64 / 1_000_000.0) * 1000.0).round() / 1000.0;
    let mut observation = json!({
        "schema": OBSERVATION_SCHEMA,
        "lease_sha256": lease.get("lease_sha256").and_then(Value::as_str).unwrap_or(""),
        "lineage_id": lease.get("lineage_id").and_then(Value::as_str).unwrap_or(""),
        "perspective_id": lease.get("perspective_id").and_then(Value::as_str).unwrap_or(""),
        "scope_sha256": lease.get("scope_sha256").and_then(Value::as_str).unwrap_or(""),
        "action_class": lease.get("action_class").and_then(Value::as_str).unwrap_or(""),
        "command": lease.get("command").and_then(Value::as_str).unwrap_or(""),
        "command_sha256": lease.get("command_sha256").and_then(Value::as_str).unwrap_or(""),
        "environment_id_sha256": sha256_text(environment_id),
        "returncode": returncode,
        "output": bounded_output,
        "output_chars": output_chars,
        "output_sha256": sha256_text(output),
        "output_truncated": output_chars > max_output_chars,
        "exception_info": bounded_exception,
        "elapsed_ms": elapsed_ms,
        "source_mutation_authority": false,
        "executed_by_child": false,
        "executed_by_broker": true,
        "useful": useful,
        "usefulness_mode": usefulness_mode,
        "usefulness_reason": usefulness_reason,
        "semantic_anchor_hit_count": semantic_anchor_hits.len(),
        "semantic_anchor_hits": semantic_anchor_hits,
        "evidence_contract_sha256": evidence_contract.get("contract_sha256").and_then(Value::as_str).unwrap_or(""),
        "policy_owner": POLICY_OWNER,
    });
    let digest = canonical_sha256(&observation);
    observation
        .as_object_mut()
        .expect("observation is an object")
        .insert("observation_sha256".into(), Value::String(digest));
    Ok(observation)
}

fn validate_observation(observation: &Value, environment_id: &str) -> bool {
    observation.get("schema").and_then(Value::as_str) == Some(OBSERVATION_SCHEMA)
        && observation.get("policy_owner").and_then(Value::as_str) == Some(POLICY_OWNER)
        && observation
            .get("environment_id_sha256")
            .and_then(Value::as_str)
            == Some(sha256_text(environment_id).as_str())
        && observation
            .get("source_mutation_authority")
            .and_then(Value::as_bool)
            == Some(false)
        && observation
            .get("executed_by_child")
            .and_then(Value::as_bool)
            == Some(false)
        && observation
            .get("executed_by_broker")
            .and_then(Value::as_bool)
            == Some(true)
        && validate_seal(observation, "observation_sha256")
}

fn build_dispatch(input: &Value) -> Result<Value, ChildToolControlError> {
    let session_id = string_field(input, "session_id")?.trim();
    let environment_id = string_field(input, "environment_id")?.trim();
    let request_payload_sha256 = string_field(input, "request_payload_sha256")?;
    if session_id.is_empty() || environment_id.is_empty() || !is_sha256(request_payload_sha256) {
        return Err(ChildToolControlError::InvalidInput("dispatch identity"));
    }
    let lease_sha256s = input
        .get("lease_sha256s")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if lease_sha256s
        .iter()
        .any(|value| !value.as_str().is_some_and(is_sha256))
    {
        return Err(ChildToolControlError::InvalidInput("lease_sha256s"));
    }
    let observations = input
        .get("observations")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if observations
        .iter()
        .any(|observation| !validate_observation(observation, environment_id))
    {
        return Err(ChildToolControlError::InvalidInput("observations"));
    }
    let rejections = input
        .get("rejections")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let requested_count = u64_field(input, "requested_count")?;
    let pending_count = u64_field(input, "pending_count")?;
    let elapsed_ns = u64_field(input, "elapsed_ns")?;
    let useful_count = observations
        .iter()
        .filter(|value| value.get("useful").and_then(Value::as_bool) == Some(true))
        .count();
    let released = useful_count > 0;
    let release_reason = if released {
        "first_useful_observation"
    } else if !lease_sha256s.is_empty() && pending_count == 0 {
        "all_leases_completed_without_useful_observation"
    } else {
        "release_timeout_without_useful_observation"
    };
    let elapsed_ms = ((elapsed_ns as f64 / 1_000_000.0) * 1000.0).round() / 1000.0;
    let mut dispatch = json!({
        "schema": DISPATCH_SCHEMA,
        "session_id_sha256": sha256_text(session_id),
        "environment_id_sha256": sha256_text(environment_id),
        "request_payload_sha256": request_payload_sha256,
        "requested_count": requested_count,
        "leased_count": lease_sha256s.len(),
        "rejected_count": rejections.len(),
        "rejections": rejections,
        "lease_sha256s": lease_sha256s,
        "observations": observations,
        "completed_count_at_release": observations.len(),
        "useful_count_at_release": useful_count,
        "pending_count_at_release": pending_count,
        "released_to_parent": released,
        "release_reason": release_reason,
        "late_observations_retained": pending_count > 0,
        "source_mutation_authority": false,
        "parent_waited_for_all_rows": !lease_sha256s.is_empty() && pending_count == 0,
        "elapsed_ms_to_release": elapsed_ms,
        "policy_owner": POLICY_OWNER,
        "native_control_schema": CONTROL_SCHEMA,
    });
    let digest = canonical_sha256(&dispatch);
    dispatch
        .as_object_mut()
        .expect("dispatch is an object")
        .insert("dispatch_sha256".into(), Value::String(digest));
    Ok(dispatch)
}

pub fn child_tool_control(input: &Value) -> Result<Value, ChildToolControlError> {
    match input.get("operation").and_then(Value::as_str) {
        Some("plan_evidence_decision") => crate::decision_transition::plan(input),
        Some("resolve_evidence_decision") => crate::decision_transition::resolve(input),
        Some("lease_batch") => build_lease_batch(input),
        Some("seal_observation") => build_observation(input),
        Some("seal_dispatch") => build_dispatch(input),
        _ => Err(ChildToolControlError::UnsupportedOperation),
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LokaiJsonBufferV1 {
    pub ptr: *mut u8,
    pub len: usize,
    pub capacity: usize,
}

impl LokaiJsonBufferV1 {
    const fn empty() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
            capacity: 0,
        }
    }
}

fn ffi_payload(input: *const u8, input_len: usize) -> (i32, Vec<u8>) {
    if input.is_null() || input_len == 0 {
        return (
            -1,
            br#"{"ok":false,"error":"invalid_input_buffer"}"#.to_vec(),
        );
    }
    let bytes = unsafe { slice::from_raw_parts(input, input_len) };
    let request: Value = match serde_json::from_slice(bytes) {
        Ok(value) => value,
        Err(error) => {
            return (
                -1,
                serde_json::to_vec(&json!({"ok": false, "error": error.to_string()}))
                    .unwrap_or_else(|_| b"{\"ok\":false}".to_vec()),
            )
        }
    };
    match child_tool_control(&request) {
        Ok(value) => (
            0,
            serde_json::to_vec(&json!({"ok": true, "value": value}))
                .unwrap_or_else(|_| b"{\"ok\":false}".to_vec()),
        ),
        Err(error) => (
            -1,
            serde_json::to_vec(&json!({"ok": false, "error": error.to_string()}))
                .unwrap_or_else(|_| b"{\"ok\":false}".to_vec()),
        ),
    }
}

#[no_mangle]
pub unsafe extern "C" fn lokai_child_tool_control_json_v1(
    input: *const u8,
    input_len: usize,
    output: *mut LokaiJsonBufferV1,
) -> i32 {
    if output.is_null() {
        return -1;
    }
    output.write(LokaiJsonBufferV1::empty());
    let result = std::panic::catch_unwind(|| ffi_payload(input, input_len));
    let (status, mut payload) = match result {
        Ok(value) => value,
        Err(_) => (
            -1,
            br#"{"ok":false,"error":"native_control_panic"}"#.to_vec(),
        ),
    };
    let buffer = LokaiJsonBufferV1 {
        ptr: payload.as_mut_ptr(),
        len: payload.len(),
        capacity: payload.capacity(),
    };
    std::mem::forget(payload);
    output.write(buffer);
    status
}

#[no_mangle]
pub unsafe extern "C" fn lokai_child_tool_control_free_json_v1(buffer: LokaiJsonBufferV1) {
    if !buffer.ptr.is_null() && buffer.capacity >= buffer.len {
        drop(Vec::from_raw_parts(buffer.ptr, buffer.len, buffer.capacity));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sealed_payload(command: &str, action_class: &str) -> Value {
        let command_sha256 = sha256_text(command);
        let mut payload = json!({
            "schema": REQUESTS_SCHEMA,
            "activated": true,
            "plan_sha256": "b".repeat(64),
            "execution_profile": "swebench_action_v1",
            "release_policy": "first_useful_observation_nonblocking",
            "source_mutation_authority": false,
            "completion_authority": false,
            "requests": [{
                "lineage_id": "lineage-1",
                "perspective_id": "test_and_verify",
                "proposal_valid": true,
                "scope_sha256": "a".repeat(64),
                "action_class": action_class,
                "command": command,
                "command_sha256": command_sha256,
                "command_hash_valid": true,
                "sealed_command_map_applied": true,
                "sealed_command_allowed": true,
                "executed_by_child": false,
                "execution_owner": "parent_action_session"
            }],
            "raw_child_reasoning_exposed": false
        });
        let digest = canonical_sha256(&payload);
        payload
            .as_object_mut()
            .unwrap()
            .insert("payload_sha256".into(), Value::String(digest));
        payload
    }

    fn semantic_payload(command: &str, term: &str) -> Value {
        let mut payload = sealed_payload(command, "read_only_inspection");
        let mut contract = json!({
            "schema": EVIDENCE_CONTRACT_SCHEMA,
            "usefulness_mode": "semantic_anchor_match",
            "semantic_relevance_terms": [term],
            "minimum_semantic_anchor_hits": 1,
            "validation_outcome_is_useful": true,
            "source_mutation_authority_granted": false,
        });
        let contract_digest = canonical_sha256(&contract);
        contract
            .as_object_mut()
            .unwrap()
            .insert("contract_sha256".into(), Value::String(contract_digest));
        payload["requests"][0]["evidence_contract"] = contract;
        payload.as_object_mut().unwrap().remove("payload_sha256");
        let payload_digest = canonical_sha256(&payload);
        payload
            .as_object_mut()
            .unwrap()
            .insert("payload_sha256".into(), Value::String(payload_digest));
        payload
    }

    #[test]
    fn canonical_json_matches_python_ensure_ascii_shape() {
        let value = json!({"z": "signal 🚀", "a": [true, "\n"]});
        let mut canonical = String::new();
        push_canonical_json(&mut canonical, &value);
        assert_eq!(canonical, r#"{"a":[true,"\n"],"z":"signal \ud83d\ude80"}"#);
    }

    #[test]
    fn command_policy_accepts_bounded_lanes_and_rejects_mutation() {
        assert_eq!(
            validate_child_command(
                "read_only_inspection",
                "grep -RIn --include='*.py' -E 'sqf_list|dup' . | head -80"
            ),
            (true, "qualified_read_only_inspection")
        );
        assert_eq!(
            validate_child_command(
                "validation",
                ".venv/bin/python -m unittest tests.test_target"
            ),
            (true, "qualified_validation")
        );
        assert!(!validate_child_command("source_mutation", "sed -i 's/a/b/' source.py").0);
        assert!(!validate_child_command("read_only_inspection", "curl https://example.com").0);
    }

    #[test]
    fn native_control_owns_lease_observation_and_dispatch_seals() {
        let payload = sealed_payload("pytest -q tests/test_target.py", "validation");
        let lease_batch = child_tool_control(&json!({
            "operation": "lease_batch",
            "payload": payload,
            "session_id": "session-1",
            "environment_id": "container-1",
            "issued_ns": 1000,
            "timeout_ns": 60_000_000_000u64,
        }))
        .unwrap();
        assert_eq!(lease_batch["policy_owner"], POLICY_OWNER);
        let lease = lease_batch["leases"][0].clone();
        assert!(validate_seal(&lease, "lease_sha256"));

        let observation = child_tool_control(&json!({
            "operation": "seal_observation",
            "lease": lease,
            "environment_id": "container-1",
            "returncode": 0,
            "output": "1 test passed",
            "exception_info": "",
            "elapsed_ns": 148_266_000u64,
            "max_output_chars": 12000,
        }))
        .unwrap();
        assert_eq!(observation["useful"], true);
        assert!(validate_seal(&observation, "observation_sha256"));

        let dispatch = child_tool_control(&json!({
            "operation": "seal_dispatch",
            "session_id": "session-1",
            "environment_id": "container-1",
            "request_payload_sha256": lease_batch["request_payload_sha256"],
            "requested_count": 1,
            "lease_sha256s": [lease_batch["leases"][0]["lease_sha256"]],
            "rejections": [],
            "observations": [observation],
            "pending_count": 0,
            "elapsed_ns": 150_000_000u64,
        }))
        .unwrap();
        assert_eq!(dispatch["released_to_parent"], true);
        assert_eq!(dispatch["policy_owner"], POLICY_OWNER);
        assert!(validate_seal(&dispatch, "dispatch_sha256"));
    }

    #[test]
    fn semantic_usefulness_rejects_unrelated_output_and_accepts_anchor_evidence() {
        let payload = semantic_payload(
            "git grep -n -E 'AnnotationBbox|gid' -- '*.py' | head -80",
            "AnnotationBbox",
        );
        let lease_batch = child_tool_control(&json!({
            "operation": "lease_batch",
            "payload": payload,
            "session_id": "session-semantic",
            "environment_id": "container-1",
            "issued_ns": 1000,
            "timeout_ns": 60_000_000_000u64,
        }))
        .unwrap();
        let lease = lease_batch["leases"][0].clone();
        let unrelated = child_tool_control(&json!({
            "operation": "seal_observation",
            "lease": lease,
            "environment_id": "container-1",
            "returncode": 0,
            "output": "tutorials/plotting.py:10: import matplotlib",
            "exception_info": "",
            "elapsed_ns": 1_000_000u64,
            "max_output_chars": 12000,
        }))
        .unwrap();
        assert_eq!(unrelated["useful"], false);
        assert_eq!(
            unrelated["usefulness_reason"],
            "semantic_anchor_threshold_not_met"
        );
        let dispatch = child_tool_control(&json!({
            "operation": "seal_dispatch",
            "session_id": "session-semantic",
            "environment_id": "container-1",
            "request_payload_sha256": lease_batch["request_payload_sha256"],
            "requested_count": 1,
            "lease_sha256s": [lease_batch["leases"][0]["lease_sha256"]],
            "rejections": [],
            "observations": [unrelated],
            "pending_count": 0,
            "elapsed_ns": 2_000_000u64,
        }))
        .unwrap();
        assert_eq!(dispatch["released_to_parent"], false);
        assert_eq!(
            dispatch["release_reason"],
            "all_leases_completed_without_useful_observation"
        );

        let matched = child_tool_control(&json!({
            "operation": "seal_observation",
            "lease": lease_batch["leases"][0],
            "environment_id": "container-1",
            "returncode": 0,
            "output": "lib/matplotlib/offsetbox.py:1410:class AnnotationBbox",
            "exception_info": "",
            "elapsed_ns": 1_000_000u64,
            "max_output_chars": 12000,
        }))
        .unwrap();
        assert_eq!(matched["useful"], true);
        assert_eq!(matched["semantic_anchor_hit_count"], 1);
        assert_eq!(matched["semantic_anchor_hits"][0], "AnnotationBbox");
    }

    #[test]
    fn tampered_payload_and_lease_fail_closed() {
        let mut payload = sealed_payload("cat source.py", "read_only_inspection");
        payload["requests"][0]["command"] = Value::String("cat secrets.txt".into());
        assert_eq!(
            child_tool_control(&json!({
                "operation": "lease_batch",
                "payload": payload,
                "session_id": "session-1",
                "environment_id": "container-1",
                "issued_ns": 1,
                "timeout_ns": 1,
            })),
            Err(ChildToolControlError::InvalidPayload)
        );
    }
}
