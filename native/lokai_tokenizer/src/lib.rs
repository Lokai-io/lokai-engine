//! Compact native tokenizer ownership for modular Lokai runtimes.
//!
//! This crate intentionally owns no model execution. It provides the exact
//! prompt encode, token decode, and runtime-contract surface that used to be
//! reachable only through the compatibility engine monolith.

use aho_corasick::{AhoCorasick, MatchKind};
use fancy_regex::Regex;
use once_cell::sync::Lazy;
use serde_json::Value;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use unicode_normalization::{is_nfc_quick, IsNormalized, UnicodeNormalization};

static GPT2_REGEX: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+")
        .expect("gpt2 regex compile failed")
});

// Recognize the declared Split + ByteLevel pipeline, not the weight format.
// Do not compile arbitrary patterns from model metadata.
const QWEN3_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
static QWEN3_REGEX: Lazy<Regex> =
    Lazy::new(|| Regex::new(QWEN3_SPLIT).expect("qwen3 regex compile failed"));

fn qwen3_split(value: &Value) -> bool {
    let Some(pre) = value.get("pre_tokenizer") else {
        return false;
    };
    let Some([split, bytes]) = pre
        .get("pretokenizers")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
    else {
        return false;
    };
    pre["type"] == "Sequence"
        && split["type"] == "Split"
        && split["behavior"] == "Isolated"
        && split["invert"] == false
        && split.pointer("/pattern/Regex").and_then(Value::as_str) == Some(QWEN3_SPLIT)
        && bytes["type"] == "ByteLevel"
        && bytes["use_regex"] == false
        && bytes["add_prefix_space"] == false
}

static QWEN35_REGEX: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
        .expect("qwen35 regex compile failed")
});

static O200K_REGEX: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
        .expect("o200k regex compile failed")
});

static BYTE_MAPS: Lazy<(HashMap<u8, char>, HashMap<char, u8>)> = Lazy::new(|| {
    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend(b'!'..=b'~');
    bytes.extend(0xA1..=0xAC);
    bytes.extend(0xAE..=0xFF);
    let mut codepoints: Vec<u32> = bytes.iter().map(|&byte| byte as u32).collect();
    let mut next = 0u32;
    for byte in 0u8..=255u8 {
        if !bytes.contains(&byte) {
            bytes.push(byte);
            codepoints.push(256 + next);
            next += 1;
        }
    }
    let mut byte_to_char = HashMap::new();
    let mut char_to_byte = HashMap::new();
    for (byte, codepoint) in bytes.into_iter().zip(codepoints) {
        if let Some(character) = char::from_u32(codepoint) {
            byte_to_char.insert(byte, character);
            char_to_byte.insert(character, byte);
        }
    }
    (byte_to_char, char_to_byte)
});

#[derive(Clone)]
struct TokenizerParts {
    tokens: Vec<String>,
    token_map: HashMap<String, usize>,
    specials: Option<SpecialTokens>,
    typed_tokens: bool,
    typed_special_count: usize,
    normalize_nfc: bool,
    model: Option<String>,
    pre: Option<String>,
    bpe: Option<BytePairModel>,
    scores: Option<Vec<f32>>,
    unknown_id: usize,
    add_bos: bool,
    add_eos: bool,
    bos_id: usize,
    eos_id: usize,
    eos_declared: bool,
    add_space_prefix: bool,
}

#[derive(Clone)]
struct SpecialTokens {
    matcher: AhoCorasick,
    ids: Vec<usize>,
}

impl SpecialTokens {
    fn build(
        tokens: &[String],
        token_map: &HashMap<String, usize>,
        kinds: Option<&[u8]>,
    ) -> Result<Option<Self>, String> {
        let ids: Vec<usize> = tokens
            .iter()
            .enumerate()
            .filter(|(id, token)| {
                !token.is_empty()
                    && match kinds {
                        Some(values) => matches!(values.get(*id), Some(3 | 4)),
                        None => {
                            token.contains("<|")
                                && token.contains("|>")
                                && token_map.get(token.as_str()) == Some(id)
                        }
                    }
            })
            .map(|(id, _)| id)
            .collect();
        if ids.is_empty() {
            return Ok(None);
        }
        // IDs are in vocabulary order: equal matches still prefer the first ID.
        let matcher = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(ids.iter().map(|id| &tokens[*id]))
            .map_err(|error| format!("tokenizer controls failed: {error}"))?;
        Ok(Some(Self { matcher, ids }))
    }
}

#[derive(Clone, PartialEq, Eq)]
struct TokenizerIdentity {
    canonical_path: PathBuf,
    file_len: u64,
    modified_ns: u128,
    generation_config: Option<(u64, std::time::SystemTime)>,
    tokenizer_config: Option<(u64, std::time::SystemTime)>,
}

struct TokenizerCacheEntry {
    identity: TokenizerIdentity,
    tokenizer: Arc<TokenizerParts>,
}

static TOKENIZER_CACHE: OnceLock<Mutex<Option<TokenizerCacheEntry>>> = OnceLock::new();
static TOKENIZER_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static TOKENIZER_CACHE_LOADS: AtomicU64 = AtomicU64::new(0);
static TOKENIZER_CACHE_REPLACEMENTS: AtomicU64 = AtomicU64::new(0);

fn env_truthy(name: &str) -> Option<bool> {
    std::env::var(name)
        .ok()
        .and_then(|value| match value.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Some(true),
            "0" | "false" | "no" | "off" => Some(false),
            _ => None,
        })
}

fn cache_enabled() -> bool {
    env_truthy("LOKAI_NATIVE_TOKENIZER_CACHE").unwrap_or(true)
}

fn config_identity(path: PathBuf) -> Result<Option<(u64, std::time::SystemTime)>, String> {
    match std::fs::metadata(path) {
        Ok(meta) => Ok(Some((
            meta.len(),
            meta.modified()
                .map_err(|error| format!("tokenizer settings timestamp failed: {error}"))?,
        ))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(format!("tokenizer settings metadata failed: {error}")),
    }
}

fn tokenizer_identity(path: &str) -> Result<TokenizerIdentity, String> {
    let canonical_path = std::fs::canonicalize(path)
        .map_err(|error| format!("tokenizer canonicalize failed: {error}"))?;
    let metadata = std::fs::metadata(&canonical_path)
        .map_err(|error| format!("tokenizer metadata failed: {error}"))?;
    if !metadata.is_file() {
        return Err("tokenizer path is not a regular file".to_string());
    }
    let modified_ns = metadata
        .modified()
        .map_err(|error| format!("tokenizer modified time failed: {error}"))?
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|error| format!("tokenizer modified time predates unix epoch: {error}"))?
        .as_nanos();
    Ok(TokenizerIdentity {
        generation_config: config_identity(
            canonical_path.with_file_name("generation_config.json"),
        )?,
        tokenizer_config: config_identity(canonical_path.with_file_name("tokenizer_config.json"))?,
        canonical_path,
        file_len: metadata.len(),
        modified_ns,
    })
}

fn load_tokenizer_cached(path: &str) -> Result<Arc<TokenizerParts>, String> {
    if !cache_enabled() {
        return load_tokenizer(path).map(Arc::new);
    }
    let identity = tokenizer_identity(path)?;
    let cache = TOKENIZER_CACHE.get_or_init(|| Mutex::new(None));
    {
        let guard = cache
            .lock()
            .map_err(|_| "tokenizer cache lock poisoned".to_string())?;
        if let Some(entry) = guard.as_ref() {
            if entry.identity == identity {
                TOKENIZER_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
                return Ok(Arc::clone(&entry.tokenizer));
            }
        }
    }

    let canonical_path = identity.canonical_path.to_string_lossy().into_owned();
    let tokenizer = Arc::new(load_tokenizer(&canonical_path)?);
    if tokenizer_identity(&canonical_path)? != identity {
        return Err("tokenizer changed while it was being loaded".to_string());
    }
    let mut guard = cache
        .lock()
        .map_err(|_| "tokenizer cache lock poisoned".to_string())?;
    if let Some(entry) = guard.as_ref() {
        if entry.identity == identity {
            TOKENIZER_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
            return Ok(Arc::clone(&entry.tokenizer));
        }
        TOKENIZER_CACHE_REPLACEMENTS.fetch_add(1, Ordering::Relaxed);
    }
    TOKENIZER_CACHE_LOADS.fetch_add(1, Ordering::Relaxed);
    *guard = Some(TokenizerCacheEntry {
        identity,
        tokenizer: Arc::clone(&tokenizer),
    });
    Ok(tokenizer)
}

fn cache_receipt() -> Value {
    serde_json::json!({
        "enabled": cache_enabled(),
        "capacity": 1,
        "loads": TOKENIZER_CACHE_LOADS.load(Ordering::Relaxed),
        "hits": TOKENIZER_CACHE_HITS.load(Ordering::Relaxed),
        "replacements": TOKENIZER_CACHE_REPLACEMENTS.load(Ordering::Relaxed),
    })
}

#[derive(Clone)]
struct BytePairModel {
    bytes: [usize; 256],
    rules: HashMap<(usize, usize), (usize, usize)>,
    vocab_size: usize,
    has_merges: bool,
}

impl BytePairModel {
    fn build(rows: &[Value], vocab: &HashMap<String, usize>, vocab_size: usize) -> Self {
        // A legacy vocabulary may omit a byte or an intermediate token. Give
        // it a distinct internal ID; only a final miss becomes the unknown ID.
        let mut extra = HashMap::new();
        let mut intern = |key: &str| {
            if let Some(&id) = vocab.get(key) {
                return id;
            }
            let next = vocab_size + extra.len();
            *extra.entry(key.to_owned()).or_insert(next)
        };
        let bytes = std::array::from_fn(|i| intern(&BYTE_MAPS.0[&(i as u8)].to_string()));
        let mut rules = HashMap::with_capacity(rows.len());
        let mut combined = String::new();
        for (rank, row) in rows.iter().enumerate() {
            let (left, right) = if let Some(pair) = row.as_str() {
                let mut parts = pair.split_whitespace();
                (parts.next(), parts.next())
            } else {
                (
                    row.get(0).and_then(Value::as_str),
                    row.get(1).and_then(Value::as_str),
                )
            };
            let (Some(left), Some(right)) = (left, right) else {
                continue;
            };
            if left.is_empty() || right.is_empty() {
                continue;
            }
            combined.clear();
            combined.push_str(left);
            combined.push_str(right);
            rules.insert((intern(left), intern(right)), (rank, intern(&combined)));
        }
        Self {
            bytes,
            rules,
            vocab_size,
            has_merges: !rows.is_empty(),
        }
    }
}

fn read_sibling_json(tokenizer_path: &Path, name: &str) -> Option<Value> {
    let path = tokenizer_path.parent()?.join(name);
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn first_u64(value: Option<&Value>) -> Option<u64> {
    let value = value?;
    value
        .as_u64()
        .or_else(|| value.as_array()?.iter().find_map(Value::as_u64))
}

fn load_tokenizer(path: &str) -> Result<TokenizerParts, String> {
    let tokenizer_path = Path::new(path);
    let raw =
        std::fs::read_to_string(path).map_err(|error| format!("tokenizer read failed: {error}"))?;
    let value: Value =
        serde_json::from_str(&raw).map_err(|error| format!("tokenizer json failed: {error}"))?;
    let generation_config = read_sibling_json(tokenizer_path, "generation_config.json");
    let tokenizer_config = read_sibling_json(tokenizer_path, "tokenizer_config.json");
    let null_config = Value::Null;
    let config_sources = [
        &value,
        generation_config.as_ref().unwrap_or(&null_config),
        tokenizer_config.as_ref().unwrap_or(&null_config),
    ];
    let numeric_config = |name: &str| {
        config_sources
            .iter()
            .find_map(|source| first_u64(source.get(name)))
    };
    let tokens: Vec<String> =
        if let Some(token_values) = value.get("tokens").and_then(Value::as_array) {
            token_values
                .iter()
                .map(|token| token.as_str().unwrap_or("").to_string())
                .collect()
        } else {
            let vocab = value
                .pointer("/model/vocab")
                .and_then(Value::as_object)
                .ok_or_else(|| "tokenizer tokens missing".to_string())?;
            let added_tokens = value
                .get("added_tokens")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|entry| {
                    Some((
                        entry.get("content")?.as_str()?.to_string(),
                        usize::try_from(entry.get("id")?.as_u64()?).ok()?,
                    ))
                })
                .collect::<Vec<_>>();
            let maximum_id = vocab
                .values()
                .filter_map(Value::as_u64)
                .filter_map(|id| usize::try_from(id).ok())
                .chain(added_tokens.iter().map(|(_, id)| *id))
                .max()
                .ok_or_else(|| "tokenizer vocab is empty".to_string())?;
            let mut tokens = vec![String::new(); maximum_id.saturating_add(1)];
            for (token, id) in vocab {
                let id = id
                    .as_u64()
                    .and_then(|id| usize::try_from(id).ok())
                    .ok_or_else(|| format!("tokenizer vocab id invalid:{token}"))?;
                tokens[id] = token.clone();
            }
            for (token, id) in added_tokens {
                tokens[id] = token;
            }
            tokens
        };
    let token_map = tokens
        .iter()
        .enumerate()
        .map(|(index, token)| (token.clone(), index))
        .collect();
    let model = value
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            value
                .pointer("/model/type")
                .and_then(Value::as_str)
                .map(|kind| {
                    if kind.eq_ignore_ascii_case("bpe") {
                        "gpt2".to_string()
                    } else {
                        kind.to_lowercase()
                    }
                })
        });
    let pre = qwen3_split(&value)
        .then(|| "qwen3".to_string())
        .or_else(|| value.get("pre").and_then(Value::as_str).map(str::to_string))
        .or_else(|| {
            tokenizer_config
                .as_ref()
                .and_then(|config| config.get("pretokenize_regex"))
                .and_then(Value::as_str)
                .map(|_| "qwen35".to_string())
        });
    let bpe = value
        .get("merges")
        .or_else(|| value.pointer("/model/merges"))
        .and_then(Value::as_array)
        .map(|rows| BytePairModel::build(rows, &token_map, tokens.len()));
    let scores = value
        .get("scores")
        .and_then(Value::as_array)
        .and_then(|rows| {
            if rows.is_empty() {
                None
            } else {
                Some(
                    rows.iter()
                        .map(|score| score.as_f64().unwrap_or(0.0) as f32)
                        .collect(),
                )
            }
        });
    let token_types = value
        .get("token_type")
        .and_then(Value::as_array)
        .map(|rows| {
            rows.iter()
                .map(|kind| kind.as_u64().unwrap_or(1).min(u8::MAX as u64) as u8)
                .collect()
        })
        .or_else(|| {
            let added = value.get("added_tokens")?.as_array()?;
            if added.is_empty() {
                return None;
            }
            let mut kinds = vec![1u8; tokens.len()];
            for entry in added {
                let token_id = entry
                    .get("id")
                    .and_then(Value::as_u64)
                    .and_then(|id| usize::try_from(id).ok());
                if let Some(token_id) = token_id.filter(|id| *id < kinds.len()) {
                    kinds[token_id] = 3;
                }
            }
            Some(kinds)
        });
    let bool_or_integer = |name: &str| {
        config_sources
            .iter()
            .find_map(|source| {
                source.get(name).and_then(|item| {
                    item.as_bool()
                        .or_else(|| item.as_i64().map(|number| number != 0))
                })
            })
            .unwrap_or(false)
    };
    let bos_id = numeric_config("bos_token_id");
    let eos_id = numeric_config("eos_token_id");
    let eos_declared = eos_id.is_some();
    let specials = SpecialTokens::build(&tokens, &token_map, token_types.as_deref())?;
    let typed_special_count = token_types
        .as_ref()
        .map(|values| values.iter().filter(|value| matches!(value, 3 | 4)).count())
        .unwrap_or(0);
    Ok(TokenizerParts {
        tokens,
        token_map,
        specials,
        typed_tokens: token_types.is_some(),
        typed_special_count,
        normalize_nfc: value.pointer("/normalizer/type").and_then(Value::as_str) == Some("NFC"),
        model,
        pre,
        bpe,
        scores,
        unknown_id: value
            .get("unknown_token_id")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize,
        add_bos: bool_or_integer("add_bos_token"),
        add_eos: bool_or_integer("add_eos_token"),
        bos_id: bos_id.unwrap_or(0) as usize,
        eos_id: eos_id.unwrap_or(0) as usize,
        eos_declared,
        add_space_prefix: config_sources
            .iter()
            .find_map(|source| {
                source
                    .get("add_space_prefix")
                    .or_else(|| source.get("add_prefix_space"))
                    .and_then(Value::as_bool)
            })
            .unwrap_or(false),
    })
}

// All scratch belongs to this encode. No user text or prompt fragments
// survive in the tokenizer cache.
#[derive(Default)]
struct MergeWork {
    ids: Vec<usize>,
    links: Vec<(usize, usize)>,
    queue: BinaryHeap<Reverse<(usize, usize)>>,
}

impl MergeWork {
    fn push_edge(&mut self, model: &BytePairModel, i: usize) {
        if i == usize::MAX {
            return;
        }
        let next = self.links[i].1;
        if let Some(&right) = self.ids.get(next) {
            if let Some(&(rank, _)) = model.rules.get(&(self.ids[i], right)) {
                self.queue.push(Reverse((rank, i)));
            }
        }
    }

    fn merge_long(&mut self, model: &BytePairModel) {
        let n = self.ids.len();
        self.links.clear();
        self.links
            .extend((0..n).map(|i| (i.wrapping_sub(1), i + 1)));
        self.queue.clear();
        for i in 0..n - 1 {
            self.push_edge(model, i);
        }
        // Positions never move. A queued pair becomes stale when an endpoint
        // disappears or changes. Only the two new neighbors need a lookup.
        while let Some(Reverse((rank, i))) = self.queue.pop() {
            let (prev, next) = self.links[i];
            if next >= n {
                continue;
            }
            let Some(&(current, merged)) = model.rules.get(&(self.ids[i], self.ids[next])) else {
                continue;
            };
            if current != rank {
                continue;
            }
            self.ids[i] = merged;
            let following = self.links[next].1;
            self.links[i].1 = following;
            self.links[next].1 = n;
            self.ids[next] = usize::MAX;
            if following < n {
                self.links[following].0 = i;
            }
            self.push_edge(model, prev);
            self.push_edge(model, i);
        }
        self.ids.retain(|&id| id != usize::MAX);
    }

    fn merge_short(&mut self, model: &BytePairModel) {
        while let Some((_, i, merged)) = self
            .ids
            .windows(2)
            .enumerate()
            .filter_map(|(i, pair)| {
                let &(rank, merged) = model.rules.get(&(pair[0], pair[1]))?;
                Some((rank, i, merged))
            })
            .min()
        {
            self.ids[i] = merged;
            self.ids.remove(i + 1);
        }
    }

    fn append(
        &mut self,
        piece: &str,
        model: &BytePairModel,
        unknown: usize,
        output: &mut Vec<usize>,
    ) {
        self.ids.clear();
        self.ids
            .extend(piece.bytes().map(|b| model.bytes[b as usize]));
        if self.ids.len() > 16 {
            self.merge_long(model);
        } else {
            self.merge_short(model);
        }
        output.extend(
            self.ids
                .iter()
                .map(|&id| if id < model.vocab_size { id } else { unknown }),
        );
    }
}

fn encode_bpe(
    model: &BytePairModel,
    prompt: &str,
    unknown_id: usize,
    add_space_prefix: bool,
    regex: &Regex,
) -> Result<Vec<usize>, String> {
    let prefixed;
    let text = if add_space_prefix {
        prefixed = format!(" {prompt}");
        prefixed.as_str()
    } else {
        prompt
    };
    let mut ids = Vec::new();
    let mut work = MergeWork::default();
    let mut cursor = 0;
    for matched in regex.find_iter(text) {
        let matched = matched.map_err(|error| format!("tokenizer split failed: {error}"))?;
        if matched.start() != cursor {
            return Err(format!("tokenizer split skipped input at byte {cursor}"));
        }
        cursor = matched.end();
        work.append(matched.as_str(), model, unknown_id, &mut ids);
    }
    if cursor != text.len() {
        return Err(format!("tokenizer split ended early at byte {cursor}"));
    }
    Ok(ids)
}

fn encode_spm(
    tokens: &[String],
    token_map: &HashMap<String, usize>,
    prompt: &str,
    unknown_id: usize,
    add_space_prefix: bool,
) -> Vec<usize> {
    let text = if add_space_prefix {
        format!(" {prompt}")
    } else {
        prompt.to_string()
    };
    let uses_marker = tokens.iter().any(|token| token.contains('\u{2581}'));
    let mut text = if uses_marker {
        text.replace(' ', "\u{2581}")
    } else {
        text
    };
    if uses_marker && add_space_prefix && !text.starts_with('\u{2581}') {
        text = format!("\u{2581}{text}");
    }
    let bytes = text.as_bytes();
    let max_len = tokens.iter().map(String::len).max().unwrap_or(1);
    let mut ids = Vec::new();
    let mut index = 0usize;
    while index < bytes.len() {
        let mut found = None;
        for length in (1..=max_len.min(bytes.len() - index)).rev() {
            if let Ok(fragment) = std::str::from_utf8(&bytes[index..index + length]) {
                if let Some(token_id) = token_map.get(fragment) {
                    found = Some((*token_id, length));
                    break;
                }
            }
        }
        if let Some((token_id, length)) = found {
            ids.push(token_id);
            index += length;
        } else {
            ids.push(unknown_id);
            index += 1;
        }
    }
    ids
}

#[derive(Clone)]
struct TrieNode {
    children: HashMap<u8, usize>,
    token_id: Option<usize>,
    score: f32,
}

fn encode_spm_unigram(
    tokens: &[String],
    scores: &[f32],
    prompt: &str,
    unknown_id: usize,
    add_space_prefix: bool,
) -> Vec<usize> {
    let text = if add_space_prefix {
        format!(" {prompt}")
    } else {
        prompt.to_string()
    };
    let uses_marker = tokens.iter().any(|token| token.contains('\u{2581}'));
    let mut text = if uses_marker {
        text.replace(' ', "\u{2581}")
    } else {
        text
    };
    if uses_marker && add_space_prefix && !text.starts_with('\u{2581}') {
        text = format!("\u{2581}{text}");
    }
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return Vec::new();
    }
    let mut trie = vec![TrieNode {
        children: HashMap::new(),
        token_id: None,
        score: 0.0,
    }];
    for (token_id, token) in tokens.iter().enumerate() {
        let mut node = 0usize;
        for byte in token.as_bytes() {
            node = if let Some(next) = trie[node].children.get(byte).copied() {
                next
            } else {
                let next = trie.len();
                trie.push(TrieNode {
                    children: HashMap::new(),
                    token_id: None,
                    score: 0.0,
                });
                trie[node].children.insert(*byte, next);
                next
            };
        }
        trie[node].token_id = Some(token_id);
        trie[node].score = *scores.get(token_id).unwrap_or(&-10.0);
    }
    let length = bytes.len();
    let mut boundaries = vec![false; length + 1];
    for (index, _) in text.char_indices() {
        boundaries[index] = true;
    }
    boundaries[length] = true;
    let minimum_score = scores.iter().copied().fold(f32::INFINITY, f32::min);
    let unknown_score = if scores.is_empty() {
        -1.0e15
    } else {
        minimum_score - 10_000.0
    };
    let negative_infinity = -1.0e30;
    let mut best = vec![negative_infinity; length + 1];
    let mut back = vec![None; length + 1];
    best[0] = 0.0;
    for index in 0..=length {
        if !boundaries[index] || best[index] <= negative_infinity / 2.0 {
            continue;
        }
        let mut node = 0usize;
        let mut end = index;
        while end < length {
            let Some(next) = trie[node].children.get(&bytes[end]).copied() else {
                break;
            };
            node = next;
            end += 1;
            if boundaries[end] {
                if let Some(token_id) = trie[node].token_id {
                    let candidate = best[index] + trie[node].score;
                    if candidate > best[end] {
                        best[end] = candidate;
                        back[end] = Some((index, token_id));
                    }
                }
            }
        }
        let mut next_boundary = index + 1;
        while next_boundary <= length && !boundaries[next_boundary] {
            next_boundary += 1;
        }
        if next_boundary <= length {
            let candidate = best[index] + unknown_score;
            if candidate > best[next_boundary] {
                best[next_boundary] = candidate;
                back[next_boundary] = Some((index, unknown_id));
            }
        }
    }
    if back[length].is_none() {
        return vec![unknown_id];
    }
    let mut ids = Vec::new();
    let mut position = length;
    while position > 0 {
        let Some((previous, token_id)) = back[position] else {
            break;
        };
        ids.push(token_id);
        position = previous;
    }
    ids.reverse();
    ids
}

fn encode_segment(tokenizer: &TokenizerParts, segment: &str) -> Result<Vec<usize>, String> {
    let normalized;
    let segment = if tokenizer.normalize_nfc
        && !segment.is_ascii()
        && is_nfc_quick(segment.chars()) != IsNormalized::Yes
    {
        normalized = segment.nfc().collect::<String>();
        &normalized
    } else {
        segment
    };
    if let Some(scores) = tokenizer.scores.as_ref() {
        return Ok(encode_spm_unigram(
            &tokenizer.tokens,
            scores,
            segment,
            tokenizer.unknown_id,
            tokenizer.add_space_prefix,
        ));
    }
    if let Some(model) = tokenizer.bpe.as_ref() {
        let regex = if tokenizer.pre.as_deref() == Some("qwen3") {
            &*QWEN3_REGEX
        } else if tokenizer
            .pre
            .as_deref()
            .map(|value| value.eq_ignore_ascii_case("qwen35"))
            .unwrap_or(false)
        {
            &*QWEN35_REGEX
        } else if tokenizer
            .pre
            .as_deref()
            .map(|value| {
                value.eq_ignore_ascii_case("gpt-4o") || value.eq_ignore_ascii_case("llama-bpe")
            })
            .unwrap_or(false)
        {
            &*O200K_REGEX
        } else if tokenizer.model.as_deref().unwrap_or("").to_lowercase() != "llama" {
            &*GPT2_REGEX
        } else {
            return Ok(encode_spm(
                &tokenizer.tokens,
                &tokenizer.token_map,
                segment,
                tokenizer.unknown_id,
                tokenizer.add_space_prefix,
            ));
        };
        return encode_bpe(
            model,
            segment,
            tokenizer.unknown_id,
            tokenizer.add_space_prefix,
            regex,
        );
    }
    Ok(encode_spm(
        &tokenizer.tokens,
        &tokenizer.token_map,
        segment,
        tokenizer.unknown_id,
        tokenizer.add_space_prefix,
    ))
}

fn encode_prompt(tokenizer: &TokenizerParts, prompt: &str) -> Result<Vec<usize>, String> {
    let Some(controls) = &tokenizer.specials else {
        return encode_segment(tokenizer, prompt);
    };
    let mut ids = Vec::new();
    let mut cursor = 0;
    for matched in controls.matcher.find_iter(prompt) {
        if cursor < matched.start() {
            ids.extend(encode_segment(tokenizer, &prompt[cursor..matched.start()])?);
        }
        ids.push(controls.ids[matched.pattern().as_usize()]);
        cursor = matched.end();
    }
    if cursor < prompt.len() {
        ids.extend(encode_segment(tokenizer, &prompt[cursor..])?);
    }
    Ok(ids)
}

fn apply_bos_eos(tokenizer: &TokenizerParts, mut ids: Vec<usize>) -> Vec<usize> {
    if tokenizer.add_bos && ids.first().copied() != Some(tokenizer.bos_id) {
        ids.insert(0, tokenizer.bos_id);
    }
    if tokenizer.add_eos && ids.last().copied() != Some(tokenizer.eos_id) {
        ids.push(tokenizer.eos_id);
    }
    ids
}

fn parse_byte_token(token: &str) -> Option<u8> {
    (token.len() == 6 && token.starts_with("<0x") && token.ends_with('>'))
        .then(|| u8::from_str_radix(&token[3..5], 16).ok())
        .flatten()
}

fn decode_spm(tokens: &[String], ids: &[usize]) -> String {
    let mut bytes = Vec::new();
    for token_id in ids {
        let Some(token) = tokens.get(*token_id) else {
            continue;
        };
        if let Some(byte) = parse_byte_token(token) {
            bytes.push(byte);
        } else {
            bytes.extend_from_slice(token.as_bytes());
        }
    }
    String::from_utf8_lossy(&bytes)
        .replace('\u{2581}', " ")
        .trim_start()
        .to_string()
}

fn decode_gpt2(tokens: &[String], ids: &[usize]) -> String {
    let (_, char_to_byte) = &*BYTE_MAPS;
    let mut bytes = Vec::new();
    for token_id in ids {
        let Some(token) = tokens.get(*token_id) else {
            continue;
        };
        for character in token.chars() {
            if let Some(byte) = char_to_byte.get(&character) {
                bytes.push(*byte);
            } else {
                let mut buffer = [0u8; 4];
                bytes.extend_from_slice(character.encode_utf8(&mut buffer).as_bytes());
            }
        }
    }
    String::from_utf8_lossy(&bytes).to_string()
}

fn decode_tokens(tokenizer: &TokenizerParts, ids: &[usize]) -> String {
    let merges_nonempty = tokenizer.bpe.as_ref().is_some_and(|m| m.has_merges);
    let model = tokenizer
        .model
        .as_deref()
        .or_else(|| (merges_nonempty && tokenizer.scores.is_none()).then_some("gpt2"));
    let key = model.unwrap_or("").to_lowercase();
    let byte_level_bpe = key == "gpt2"
        || key.starts_with("qwen")
        || (key == "bpe" && merges_nonempty && tokenizer.scores.is_none());
    if byte_level_bpe {
        decode_gpt2(&tokenizer.tokens, ids)
    } else {
        decode_spm(&tokenizer.tokens, ids)
    }
}

/// Incremental output decoder used by observers, never by model selection.
pub struct StreamingTokenDecoder {
    tokenizer: Arc<TokenizerParts>,
    pending: Vec<u8>,
    at_start: bool,
}

impl StreamingTokenDecoder {
    pub fn new(path: &str) -> Result<Self, String> {
        Ok(Self {
            tokenizer: load_tokenizer_cached(path)?,
            pending: Vec::new(),
            at_start: true,
        })
    }

    pub fn push(&mut self, ids: &[u32]) -> Result<String, String> {
        let tokenizer = &self.tokenizer;
        let model = tokenizer.model.as_deref().unwrap_or("").to_lowercase();
        let byte_level = model == "gpt2"
            || model.starts_with("qwen")
            || ((model.is_empty() || model == "bpe")
                && tokenizer.bpe.as_ref().is_some_and(|m| m.has_merges)
                && tokenizer.scores.is_none());
        for &id in ids {
            let token = tokenizer
                .tokens
                .get(id as usize)
                .ok_or("stream_token_out_of_range")?;
            if byte_level {
                for character in token.chars() {
                    if let Some(byte) = BYTE_MAPS.1.get(&character) {
                        self.pending.push(*byte);
                    } else {
                        let mut buffer = [0; 4];
                        self.pending
                            .extend_from_slice(character.encode_utf8(&mut buffer).as_bytes());
                    }
                }
            } else if let Some(byte) = parse_byte_token(token) {
                self.pending.push(byte);
            } else {
                self.pending
                    .extend_from_slice(token.replace('\u{2581}', " ").as_bytes());
            }
        }
        let mut consumed = 0;
        let mut output = String::new();
        while consumed < self.pending.len() {
            match std::str::from_utf8(&self.pending[consumed..]) {
                Ok(text) => {
                    output.push_str(text);
                    consumed = self.pending.len();
                }
                Err(error) => {
                    let valid = error.valid_up_to();
                    output.push_str(
                        std::str::from_utf8(&self.pending[consumed..consumed + valid]).unwrap(),
                    );
                    consumed += valid;
                    if let Some(length) = error.error_len() {
                        output.push('\u{fffd}');
                        consumed += length;
                    } else {
                        break;
                    }
                }
            }
        }
        self.pending.drain(..consumed);
        if !byte_level && self.at_start {
            output = output.trim_start().to_string();
        }
        if !output.is_empty() {
            self.at_start = false;
        }
        Ok(output)
    }
}

/// Encode a prompt and return the compatibility JSON payload.
pub fn encode_prompt_json(tokenizer_path: &str, prompt: &str) -> Result<String, String> {
    let tokenizer = load_tokenizer_cached(tokenizer_path)?;
    let prompt_ids = apply_bos_eos(&tokenizer, encode_prompt(&tokenizer, prompt)?);
    let start_token = *prompt_ids.last().unwrap_or(&tokenizer.unknown_id);
    serde_json::to_string(&serde_json::json!({
        "prompt_ids": prompt_ids,
        "start_token": start_token,
        "token_type_contract": {
            "present": tokenizer.typed_tokens,
            "control_or_user_defined_count": tokenizer.typed_special_count,
            "atomic_types": [3, 4],
        },
    }))
    .map_err(|error| format!("serialize failed: {error}"))
}

/// Encode protocol and data segments without recognizing controls in data.
pub fn encode_prompt_segments_json(
    tokenizer_path: &str,
    segments_json: &str,
) -> Result<String, String> {
    let tokenizer = load_tokenizer_cached(tokenizer_path)?;
    let segments: Value = serde_json::from_str(segments_json)
        .map_err(|error| format!("prompt segments json failed: {error}"))?;
    let segments = segments
        .as_array()
        .ok_or("prompt segments must be an array")?;
    let mut ids = Vec::new();
    for (index, segment) in segments.iter().enumerate() {
        let text = segment
            .get("text")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("prompt segment text missing at {index}"))?;
        let allow_special = segment
            .get("allow_special")
            .and_then(Value::as_bool)
            .ok_or_else(|| format!("prompt segment allow_special missing at {index}"))?;
        ids.extend(if allow_special {
            encode_prompt(&tokenizer, text)
        } else {
            encode_segment(&tokenizer, text)
        }?);
    }
    let prompt_ids = apply_bos_eos(&tokenizer, ids);
    serde_json::to_string(&serde_json::json!({
        "start_token": prompt_ids.last().copied().unwrap_or(tokenizer.unknown_id),
        "prompt_ids": prompt_ids,
        "token_type_contract": {"segmented": true, "text_controls_are_literal": true},
    }))
    .map_err(|error| format!("serialize failed: {error}"))
}

/// Decode token IDs and return the compatibility JSON payload.
pub fn decode_token_ids_json(tokenizer_path: &str, token_ids_json: &str) -> Result<String, String> {
    let tokenizer = load_tokenizer_cached(tokenizer_path)?;
    let raw: Value = serde_json::from_str(token_ids_json)
        .map_err(|error| format!("token ids json failed: {error}"))?;
    let ids: Vec<usize> = raw
        .as_array()
        .ok_or_else(|| "token ids must be a JSON array".to_string())?
        .iter()
        .enumerate()
        .map(|(index, value)| {
            value
                .as_u64()
                .map(|token_id| token_id as usize)
                .ok_or_else(|| format!("token id invalid at index {index}"))
        })
        .collect::<Result<_, _>>()?;
    if let Some(token_id) = ids
        .iter()
        .find(|token_id| **token_id >= tokenizer.tokens.len())
    {
        return Err(format!(
            "token id out of range: {token_id}>={}",
            tokenizer.tokens.len()
        ));
    }
    serde_json::to_string(&serde_json::json!({
        "token_ids": ids,
        "text": decode_tokens(&tokenizer, &ids),
        "tokenizer_backend": "lokai_compact_native",
    }))
    .map_err(|error| format!("serialize failed: {error}"))
}

/// Return the bounded tokenizer metadata required by runtime admission.
pub fn runtime_contract_json(tokenizer_path: &str) -> Result<String, String> {
    let tokenizer = load_tokenizer_cached(tokenizer_path)?;
    let token_id = |token: &str| tokenizer.token_map.get(token).copied();
    serde_json::to_string(&serde_json::json!({
        "schema_version": "lokai.native_tokenizer_runtime_contract.v1",
        "eos_token_id": if tokenizer.eos_declared { Some(tokenizer.eos_id) } else { None },
        "bos_token_id": tokenizer.bos_id,
        "unknown_token_id": tokenizer.unknown_id,
        "think_open_token_id": token_id("<think>"),
        "think_close_token_id": token_id("</think>"),
        "end_of_text_token_id": token_id("<|endoftext|>"),
        "token_count": tokenizer.tokens.len(),
        "cache": cache_receipt(),
    }))
    .map_err(|error| format!("serialize failed: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn fixture_path() -> PathBuf {
        std::env::temp_dir().join(format!(
            "lokai-tokenizer-{}-{}.json",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ))
    }

    fn fixture_directory() -> PathBuf {
        std::env::temp_dir().join(format!(
            "lokai-tokenizer-dir-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ))
    }

    fn test_parts(data: Value) -> TokenizerParts {
        let path = fixture_path();
        std::fs::write(&path, data.to_string()).unwrap();
        let parts = load_tokenizer(path.to_str().unwrap()).unwrap();
        std::fs::remove_file(path).unwrap();
        parts
    }

    #[test]
    fn source_split_is_exact_and_overrides_the_sidecar_family_hint() {
        let mut data = serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": {"<unk>":0, ".":1, "\u{010a}":2, ".\u{010a}":3, "_":4, "a":5, "_a":6},
                "merges": [[".", "\u{010a}"], ["_", "a"]]
            },
            "pre_tokenizer": {
                "type":"Sequence",
                "pretokenizers":[
                    {"type":"Split","pattern":{"Regex":QWEN3_SPLIT},"behavior":"Isolated","invert":false},
                    {"type":"ByteLevel","use_regex":false,"add_prefix_space":false}
                ]
            }
        });
        let source = test_parts(data.clone());
        assert_eq!(encode_prompt(&source, ".\n_a").unwrap(), [3, 6]);
        data["pre"] = Value::from("qwen35");
        let sidecar = test_parts(data.clone());
        assert_eq!(sidecar.pre.as_deref(), Some("qwen3"));
        assert_eq!(encode_prompt(&sidecar, ".\n_a").unwrap(), [3, 6]);
        data["pre_tokenizer"]["pretokenizers"][1]["use_regex"] = Value::from(true);
        assert_eq!(test_parts(data.clone()).pre.as_deref(), Some("qwen35"));
        data["pre"] = Value::Null;
        assert_eq!(
            encode_prompt(&test_parts(data), ".\n_a").unwrap(),
            [1, 2, 4, 5]
        );
    }

    #[test]
    fn unicode_normalization_only_when_requested_and_controls_are_atomic() {
        let mut data = serde_json::json!({
            "model": "bpe",
            "tokens": ["<unk>", "\u{c3}", "\u{a9}", "\u{c3}\u{a9}", "<X>", "<X>more", "a"],
            "token_type": [2, 1, 1, 1, 3, 4, 1],
            "merges": ["\u{c3} \u{a9}"]
        });
        let unmodified = test_parts(data.clone());
        assert_ne!(encode_prompt(&unmodified, "e\u{301}").unwrap(), [3]);
        data["normalizer"] = serde_json::json!({"type":"NFC"});
        let normalized = test_parts(data);
        assert_eq!(
            encode_prompt(&normalized, "e\u{301}<X>more<X>a").unwrap(),
            [3, 5, 4, 6]
        );
        assert_eq!(
            encode_prompt(&normalized, "\u{e9}<X>more<X>a").unwrap(),
            [3, 5, 4, 6]
        );
        assert_eq!(encode_prompt(&normalized, "<X><X>").unwrap(), [4, 4]);
        assert!(encode_prompt(&normalized, "").unwrap().is_empty());
    }

    #[test]
    fn queued_merges_match_leftmost_rank_on_overlapping_and_stale_pairs() {
        let parts = test_parts(serde_json::json!({
            "model": "bpe",
            "tokens": ["<unk>", "a", "b", "c", "bc", "ab", "abc", "aa", "aaa", "aaaa", "aaaaaaaa"],
            "merges": ["b c", "a b", "a bc", "a a", "aa a", "aa aa", "aaaa aaaa"]
        }));
        let model = parts.bpe.as_ref().unwrap();
        let mut scratch = MergeWork::default();
        for repeat in [1, 2, 3, 4, 5, 27, 71] {
            for text in [
                "abcabc",
                "aaaaa",
                "caaababcaaac",
                "abababab",
                "zabca",
                "bac",
            ] {
                let input: Vec<_> = text
                    .repeat(repeat)
                    .bytes()
                    .map(|b| model.bytes[b as usize])
                    .collect();
                scratch.ids = input.clone();
                scratch.merge_short(model);
                let expected = scratch.ids.clone();
                scratch.ids = input;
                scratch.merge_long(model);
                assert_eq!(scratch.ids, expected, "{text} x {repeat}");
            }
        }
    }

    #[test]
    fn missing_intermediate_ids_do_not_alias_unknown_or_block_valid_merges() {
        let parts = test_parts(serde_json::json!({
            "model": "bpe", "tokens": ["<unk>", "abc", "a"],
            "merges": ["a b", "ab c"]
        }));
        assert_eq!(encode_prompt(&parts, "abca").unwrap(), [1, 2]);
        assert_eq!(encode_prompt(&parts, "axc").unwrap(), [2, 0, 0]);
        assert_eq!(encode_prompt(&parts, &"abc".repeat(100)).unwrap(), [1; 100]);
        let skip = Regex::new("a+").unwrap();
        for text in ["abc", "ca", "aba"] {
            assert!(encode_bpe(parts.bpe.as_ref().unwrap(), text, 0, false, &skip).is_err());
        }
    }

    #[test]
    fn segmented_prompts_keep_literal_controls_and_segment_boundaries() {
        let path = fixture_path();
        std::fs::write(
            &path,
            serde_json::json!({
                "model": "bpe", "pre": "qwen35",
                "tokens": ["<unk>", "<", "t", "h", "i", "n", "k", ">", "<think>", "ab", "a", "b"],
                "token_type": [2, 1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1],
                "merges": ["a b"], "unknown_token_id": 0,
                "add_bos_token": false, "add_eos_token": false,
            })
            .to_string(),
        )
        .unwrap();
        let encoded: Value = serde_json::from_str(
            &encode_prompt_segments_json(
                path.to_str().unwrap(),
                &serde_json::json!([
                    {"text": "<think>", "allow_special": true},
                    {"text": "<think>", "allow_special": false},
                    {"text": "a", "allow_special": false},
                    {"text": "b", "allow_special": false},
                ])
                .to_string(),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            encoded["prompt_ids"],
            serde_json::json!([8, 1, 2, 3, 4, 5, 6, 7, 10, 11])
        );
        assert!(encode_prompt_segments_json(path.to_str().unwrap(), r#"[{"text":"x"}]"#).is_err());
        assert!(encode_prompt_segments_json(path.to_str().unwrap(), r#"{"text":"x"}"#).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn incremental_decoder_preserves_unicode_and_word_boundaries() {
        let path = fixture_path();
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "tokens": ["<unk>", "\u{2581}hello", "\u{2581}world", "<0xD9>", "<0x85>"],
                "model": "llama", "unknown_token_id": 0
            }))
            .unwrap(),
        )
        .unwrap();
        let mut decoder = StreamingTokenDecoder::new(path.to_str().unwrap()).unwrap();
        assert_eq!(decoder.push(&[1]).unwrap(), "hello");
        assert_eq!(decoder.push(&[2, 3]).unwrap(), " world");
        assert_eq!(decoder.push(&[4]).unwrap(), "\u{0645}");
        assert!(decoder.push(&[999]).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn compact_contract_encode_and_decode_are_exact() {
        let path = fixture_path();
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "tokens": ["<unk>", "\u{2581}hello", "\u{2581}world", "<|im_end|>", "<think>", "</think>"],
                "token_type": [2, 1, 1, 3, 3, 3],
                "unknown_token_id": 0,
                "bos_token_id": 0,
                "eos_token_id": 3,
                "add_bos_token": false,
                "add_eos_token": false,
                "add_space_prefix": true
            }))
            .expect("fixture json"),
        )
        .expect("fixture write");
        let contract: Value = serde_json::from_str(
            &runtime_contract_json(path.to_str().expect("path")).expect("contract"),
        )
        .expect("contract json");
        assert_eq!(contract["token_count"], 6);
        assert_eq!(contract["eos_token_id"], 3);
        assert_eq!(contract["think_open_token_id"], 4);

        let encoded: Value = serde_json::from_str(
            &encode_prompt_json(path.to_str().expect("path"), "hello world<|im_end|>")
                .expect("encode"),
        )
        .expect("encode json");
        assert_eq!(encoded["prompt_ids"], serde_json::json!([1, 2, 3]));
        let decoded: Value = serde_json::from_str(
            &decode_token_ids_json(path.to_str().expect("path"), "[1,2]").expect("decode"),
        )
        .expect("decode json");
        assert_eq!(decoded["text"], "hello world");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn disabled_space_prefix_preserves_unprefixed_text_between_atomic_controls() {
        let path = fixture_path();
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "tokens": ["<unk>", "user", "\u{2581}user", "\n", "<|turn>", "<turn|>"],
                "token_type": [2, 1, 1, 1, 3, 3],
                "unknown_token_id": 0,
                "bos_token_id": 0,
                "eos_token_id": 5,
                "add_bos_token": false,
                "add_eos_token": false,
                "add_space_prefix": false
            }))
            .expect("fixture json"),
        )
        .expect("fixture write");

        let encoded: Value = serde_json::from_str(
            &encode_prompt_json(path.to_str().expect("path"), "<|turn>user\n<turn|>")
                .expect("encode"),
        )
        .expect("encode json");
        assert_eq!(encoded["prompt_ids"], serde_json::json!([4, 1, 3, 5]));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn byte_level_bpe_decode_restores_utf8_whitespace_and_special_tokens() {
        let path = fixture_path();
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "model": "bpe",
                "pre": "qwen35",
                "tokens": ["<|im_start|>", "user", "\u{010a}", "caf\u{00c3}\u{00a9}", "\u{0120}works"],
                "token_type": [3, 1, 1, 1, 1],
                "merges": ["c a"],
                "unknown_token_id": 0,
                "bos_token_id": 0,
                "eos_token_id": 0,
                "add_bos_token": false,
                "add_eos_token": false,
                "add_space_prefix": false
            }))
            .expect("fixture json"),
        )
        .expect("fixture write");

        let decoded: Value = serde_json::from_str(
            &decode_token_ids_json(path.to_str().expect("path"), "[0,1,2,3,4]").expect("decode"),
        )
        .expect("decode json");
        assert_eq!(decoded["text"], "<|im_start|>user\ncaf\u{00e9} works");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn hugging_face_bpe_vocab_and_added_tokens_decode_without_a_sidecar() {
        let path = fixture_path();
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "version": "1.0",
                "added_tokens": [{
                    "id": 3,
                    "content": "<|end|>",
                    "special": true
                }],
                "model": {
                    "type": "BPE",
                    "vocab": {"H": 0, "i": 1, "Ġthere": 2},
                    "merges": [["H", "i"]]
                }
            }))
            .expect("fixture json"),
        )
        .expect("fixture write");

        let decoded: Value = serde_json::from_str(
            &decode_token_ids_json(path.to_str().expect("path"), "[0,1,2,3]").expect("decode"),
        )
        .expect("decode json");
        assert_eq!(decoded["text"], "Hi there<|end|>");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn sibling_setting_changes_invalidate_the_cached_contract() {
        let dir = fixture_directory();
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tokenizer.json");
        std::fs::write(
            &path,
            r#"{"tokens":["a","b","!"],"model":"gpt2","merges":[]}"#,
        )
        .unwrap();
        let path = path.to_str().unwrap();
        let generation = dir.join("generation_config.json");
        let config = dir.join("tokenizer_config.json");
        let original = tokenizer_identity(path).unwrap();
        assert!(!load_tokenizer_cached(path).unwrap().eos_declared);
        std::fs::write(&generation, r#"{"eos_token_id":2}"#).unwrap();
        let added = tokenizer_identity(path).unwrap();
        assert!(added != original);
        assert_eq!(load_tokenizer_cached(path).unwrap().eos_id, 2);
        std::fs::write(&generation, r#"{"eos_token_id":[1,2]}"#).unwrap();
        assert!(added != tokenizer_identity(path).unwrap());
        assert_eq!(load_tokenizer_cached(path).unwrap().eos_id, 1);
        std::fs::write(&config, r#"{"add_eos_token":true}"#).unwrap();
        assert!(load_tokenizer_cached(path).unwrap().add_eos);
        std::fs::remove_file(config).unwrap();
        assert!(!load_tokenizer_cached(path).unwrap().add_eos);
        std::fs::remove_file(generation).unwrap();
        assert!(original == tokenizer_identity(path).unwrap());
        assert!(!load_tokenizer_cached(path).unwrap().eos_declared);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn hugging_face_generation_config_supplies_runtime_special_token_ids() {
        let directory = fixture_directory();
        std::fs::create_dir_all(&directory).expect("fixture directory");
        let path = directory.join("tokenizer.json");
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "version": "1.0",
                "added_tokens": [{
                    "id": 3,
                    "content": "<|im_end|>",
                    "special": true
                }],
                "model": {
                    "type": "BPE",
                    "vocab": {"H": 0, "i": 1, "Ġthere": 2},
                    "merges": [["H", "i"]]
                }
            }))
            .expect("tokenizer fixture json"),
        )
        .expect("tokenizer fixture write");
        std::fs::write(
            directory.join("generation_config.json"),
            serde_json::to_vec(&serde_json::json!({
                "bos_token_id": 0,
                "eos_token_id": [3, 0]
            }))
            .expect("generation fixture json"),
        )
        .expect("generation fixture write");

        let contract: Value = serde_json::from_str(
            &runtime_contract_json(path.to_str().expect("path")).expect("contract"),
        )
        .expect("contract json");
        assert_eq!(contract["bos_token_id"], 0);
        assert_eq!(contract["eos_token_id"], 3);
        assert_eq!(contract["token_count"], 4);
        let _ = std::fs::remove_dir_all(directory);
    }
}
