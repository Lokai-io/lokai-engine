//! Exact conditional-memory addressing and row gathering.
//!
//! Address generation is model math, not semantic search. Phase A may select
//! the provider and cache policy, but exact row demand always wins over a
//! prediction or prefetch hint.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;
use std::fs::File;
use std::path::Path;
use std::time::Instant;

const MASK64: u64 = u64::MAX;
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const QWEN4_EXP_LAYER_PRIME: u64 = 10_007;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConditionalMemoryError {
    InvalidSpec(String),
    InvalidToken {
        token_id: u32,
        vocab_size: u64,
    },
    RowOutOfRange {
        row_id: u64,
        row_count: u64,
    },
    ArithmeticOverflow(&'static str),
    SourceTooShort {
        required_bytes: u64,
        actual_bytes: u64,
    },
    Io(String),
}

impl fmt::Display for ConditionalMemoryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpec(message) => {
                write!(formatter, "invalid conditional-memory spec: {message}")
            }
            Self::InvalidToken {
                token_id,
                vocab_size,
            } => write!(
                formatter,
                "token id {token_id} is outside vocabulary size {vocab_size}"
            ),
            Self::RowOutOfRange { row_id, row_count } => {
                write!(
                    formatter,
                    "row id {row_id} is outside row count {row_count}"
                )
            }
            Self::ArithmeticOverflow(stage) => {
                write!(formatter, "integer overflow during {stage}")
            }
            Self::SourceTooShort {
                required_bytes,
                actual_bytes,
            } => write!(
                formatter,
                "source has {actual_bytes} bytes but {required_bytes} are required"
            ),
            Self::Io(message) => {
                write!(formatter, "conditional-memory source I/O failed: {message}")
            }
        }
    }
}

impl Error for ConditionalMemoryError {}

impl From<std::io::Error> for ConditionalMemoryError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error.to_string())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactNgramSpec {
    unigram_vocab_size: u64,
    ngram_size: usize,
    heads_per_ngram: usize,
    eos_token_id: u32,
    head_vocab_sizes: Vec<u64>,
    head_offsets: Vec<u64>,
    multipliers: Vec<u64>,
    logical_row_count: u64,
    padded_row_count: u64,
}

impl ExactNgramSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        unigram_vocab_size: u64,
        ngram_size: usize,
        heads_per_ngram: usize,
        eos_token_id: u32,
        head_vocab_sizes: Vec<u64>,
        multipliers: Vec<u64>,
        row_divisibility: u64,
    ) -> Result<Self, ConditionalMemoryError> {
        if unigram_vocab_size == 0 {
            return Err(ConditionalMemoryError::InvalidSpec(
                "unigram vocabulary must be nonzero".into(),
            ));
        }
        if u64::from(eos_token_id) >= unigram_vocab_size {
            return Err(ConditionalMemoryError::InvalidSpec(
                "EOS token must be inside the unigram vocabulary".into(),
            ));
        }
        if ngram_size < 2 || heads_per_ngram == 0 {
            return Err(ConditionalMemoryError::InvalidSpec(
                "N-gram size must be at least two and heads per N-gram must be nonzero".into(),
            ));
        }
        let expected_heads = (ngram_size - 1)
            .checked_mul(heads_per_ngram)
            .ok_or(ConditionalMemoryError::ArithmeticOverflow("head count"))?;
        if head_vocab_sizes.len() != expected_heads
            || head_vocab_sizes.iter().any(|size| *size == 0)
        {
            return Err(ConditionalMemoryError::InvalidSpec(format!(
                "expected {expected_heads} nonzero head vocabulary sizes"
            )));
        }
        if multipliers.len() != ngram_size {
            return Err(ConditionalMemoryError::InvalidSpec(format!(
                "expected {ngram_size} N-gram multipliers"
            )));
        }
        if row_divisibility == 0 {
            return Err(ConditionalMemoryError::InvalidSpec(
                "row divisibility must be nonzero".into(),
            ));
        }

        let mut logical_row_count = 0u64;
        let mut head_offsets = Vec::with_capacity(head_vocab_sizes.len());
        for size in &head_vocab_sizes {
            head_offsets.push(logical_row_count);
            logical_row_count = logical_row_count
                .checked_add(*size)
                .ok_or(ConditionalMemoryError::ArithmeticOverflow("head offsets"))?;
        }
        let padded_row_count = round_up(logical_row_count, row_divisibility)?;

        Ok(Self {
            unigram_vocab_size,
            ngram_size,
            heads_per_ngram,
            eos_token_id,
            head_vocab_sizes,
            head_offsets,
            multipliers,
            logical_row_count,
            padded_row_count,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qwen4_exp(
        unigram_vocab_size: u64,
        ngram_size: usize,
        heads_per_ngram: usize,
        ngram_vocab_size_base: u64,
        row_divisibility: u64,
        seed: u64,
        eos_token_id: u32,
        ple_layer_index: u64,
    ) -> Result<Self, ConditionalMemoryError> {
        if ngram_vocab_size_base < 2 {
            return Err(ConditionalMemoryError::InvalidSpec(
                "Qwen4Exp N-gram vocabulary base must be at least two".into(),
            ));
        }
        let head_count = (ngram_size.saturating_sub(1))
            .checked_mul(heads_per_ngram)
            .ok_or(ConditionalMemoryError::ArithmeticOverflow(
                "Qwen4Exp head count",
            ))?;
        if head_count == 0 {
            return Err(ConditionalMemoryError::InvalidSpec(
                "Qwen4Exp requires at least one N-gram head".into(),
            ));
        }

        let skip_heads = usize::try_from(ple_layer_index)
            .ok()
            .and_then(|layer| layer.checked_mul(head_count))
            .ok_or(ConditionalMemoryError::ArithmeticOverflow(
                "Qwen4Exp global head count",
            ))?;
        let required_primes = skip_heads.checked_add(head_count).ok_or(
            ConditionalMemoryError::ArithmeticOverflow("Qwen4Exp prime count"),
        )?;
        let mut primes = Vec::with_capacity(head_count);
        let mut candidate = ngram_vocab_size_base - 1;
        for index in 0..required_primes {
            candidate = next_prime_after(candidate)?;
            if index >= skip_heads {
                primes.push(candidate);
            }
        }

        let max_multiplier = (i64::MAX as u64) / unigram_vocab_size.max(1);
        let half_bound = (max_multiplier / 2).max(1);
        let base_seed = seed.wrapping_add(QWEN4_EXP_LAYER_PRIME.wrapping_mul(ple_layer_index));
        let multipliers = (0..ngram_size)
            .map(|index| {
                let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index as u64 + 1));
                2 * (splitmix64(value) % half_bound) + 1
            })
            .collect();

        Self::new(
            unigram_vocab_size,
            ngram_size,
            heads_per_ngram,
            eos_token_id,
            primes,
            multipliers,
            row_divisibility,
        )
    }

    pub fn qwen38_flash_next() -> Result<Self, ConditionalMemoryError> {
        Self::qwen4_exp(248_320, 3, 8, 20_000_000, 128, 1_234, 248_044, 0)
    }

    pub fn head_count(&self) -> usize {
        self.head_vocab_sizes.len()
    }

    pub fn context_len(&self) -> usize {
        self.ngram_size - 1
    }

    pub fn logical_row_count(&self) -> u64 {
        self.logical_row_count
    }

    pub fn padded_row_count(&self) -> u64 {
        self.padded_row_count
    }

    pub fn head_vocab_sizes(&self) -> &[u64] {
        &self.head_vocab_sizes
    }

    pub fn head_offsets(&self) -> &[u64] {
        &self.head_offsets
    }

    pub fn multipliers(&self) -> &[u64] {
        &self.multipliers
    }

    pub fn row_ids(&self, input_ids: &[u32]) -> Result<ExactAddressBatch, ConditionalMemoryError> {
        self.row_ids_with_context(&[], input_ids)
    }

    pub fn row_ids_with_context(
        &self,
        previous_context: &[u32],
        input_ids: &[u32],
    ) -> Result<ExactAddressBatch, ConditionalMemoryError> {
        if previous_context.len() > self.context_len() {
            return Err(ConditionalMemoryError::InvalidSpec(format!(
                "previous context has {} tokens but at most {} are allowed",
                previous_context.len(),
                self.context_len()
            )));
        }
        for &token_id in previous_context.iter().chain(input_ids) {
            if u64::from(token_id) >= self.unigram_vocab_size {
                return Err(ConditionalMemoryError::InvalidToken {
                    token_id,
                    vocab_size: self.unigram_vocab_size,
                });
            }
        }

        let prefix_pad = self.context_len() - previous_context.len();
        let mut history = Vec::with_capacity(self.context_len() + input_ids.len());
        history.extend(std::iter::repeat(self.eos_token_id).take(prefix_pad));
        history.extend_from_slice(previous_context);
        history.extend_from_slice(input_ids);

        let mut segment_start = history[..self.context_len()]
            .iter()
            .rposition(|token_id| *token_id == self.eos_token_id)
            .map_or(0, |index| index + 1);
        let mut row_ids = Vec::with_capacity(input_ids.len().saturating_mul(self.head_count()));
        for current_index in self.context_len()..history.len() {
            for ngram in 2..=self.ngram_size {
                let mut mixed = 0u64;
                for shift in 0..ngram {
                    let token_id =
                        if shift == 0 || current_index.saturating_sub(shift) >= segment_start {
                            history[current_index - shift]
                        } else {
                            self.eos_token_id
                        };
                    let product = u64::from(token_id)
                        .checked_mul(self.multipliers[shift])
                        .ok_or(ConditionalMemoryError::ArithmeticOverflow(
                            "N-gram token mixing",
                        ))?;
                    if shift == 0 {
                        mixed = product;
                    } else {
                        mixed ^= product;
                    }
                }

                let start = (ngram - 2) * self.heads_per_ngram;
                let end = start + self.heads_per_ngram;
                for head in start..end {
                    let row_id = self.head_offsets[head]
                        .checked_add(mixed % self.head_vocab_sizes[head])
                        .ok_or(ConditionalMemoryError::ArithmeticOverflow(
                            "N-gram row address",
                        ))?;
                    debug_assert!(row_id < self.logical_row_count);
                    row_ids.push(row_id);
                }
            }
            // The current EOS affects subsequent tokens, not its own address.
            if history[current_index] == self.eos_token_id {
                segment_start = current_index + 1;
            }
        }

        let next_context_start = history.len().saturating_sub(self.context_len());
        Ok(ExactAddressBatch {
            token_count: input_ids.len(),
            heads_per_token: self.head_count(),
            row_ids,
            next_context: history[next_context_start..].to_vec(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactAddressBatch {
    pub token_count: usize,
    pub heads_per_token: usize,
    pub row_ids: Vec<u64>,
    pub next_context: Vec<u32>,
}

impl ExactAddressBatch {
    pub fn rows_for_token(&self, token_index: usize) -> Option<&[u64]> {
        if token_index >= self.token_count {
            return None;
        }
        let start = token_index.checked_mul(self.heads_per_token)?;
        self.row_ids.get(start..start + self.heads_per_token)
    }
}

pub trait ExactRowSource {
    fn source_identity(&self) -> &str;
    fn source_kind(&self) -> &'static str;
    fn row_count(&self) -> u64;
    fn row_width_bytes(&self) -> usize;
    fn read_row(&self, row_id: u64, output: &mut [u8]) -> Result<(), ConditionalMemoryError>;
}

#[derive(Debug)]
pub struct MemoryRowSource<'a> {
    identity: String,
    bytes: &'a [u8],
    row_count: u64,
    row_width_bytes: usize,
}

impl<'a> MemoryRowSource<'a> {
    pub fn new(
        identity: impl Into<String>,
        bytes: &'a [u8],
        row_width_bytes: usize,
    ) -> Result<Self, ConditionalMemoryError> {
        if row_width_bytes == 0 || bytes.len() % row_width_bytes != 0 {
            return Err(ConditionalMemoryError::InvalidSpec(
                "memory source length must be an exact nonzero multiple of row width".into(),
            ));
        }
        Ok(Self {
            identity: identity.into(),
            bytes,
            row_count: (bytes.len() / row_width_bytes) as u64,
            row_width_bytes,
        })
    }
}

impl ExactRowSource for MemoryRowSource<'_> {
    fn source_identity(&self) -> &str {
        &self.identity
    }

    fn source_kind(&self) -> &'static str {
        "memory"
    }

    fn row_count(&self) -> u64 {
        self.row_count
    }

    fn row_width_bytes(&self) -> usize {
        self.row_width_bytes
    }

    fn read_row(&self, row_id: u64, output: &mut [u8]) -> Result<(), ConditionalMemoryError> {
        validate_read_shape(self, row_id, output)?;
        let start = usize::try_from(row_id)
            .ok()
            .and_then(|row| row.checked_mul(self.row_width_bytes))
            .ok_or(ConditionalMemoryError::ArithmeticOverflow(
                "memory row offset",
            ))?;
        output.copy_from_slice(&self.bytes[start..start + self.row_width_bytes]);
        Ok(())
    }
}

#[derive(Debug)]
pub struct FileRowSource {
    identity: String,
    file: File,
    base_offset: u64,
    row_count: u64,
    row_width_bytes: usize,
}

impl FileRowSource {
    pub fn open(
        path: impl AsRef<Path>,
        identity: impl Into<String>,
        base_offset: u64,
        row_count: u64,
        row_width_bytes: usize,
    ) -> Result<Self, ConditionalMemoryError> {
        if row_count == 0 || row_width_bytes == 0 {
            return Err(ConditionalMemoryError::InvalidSpec(
                "file source row count and row width must be nonzero".into(),
            ));
        }
        let payload_bytes = row_count.checked_mul(row_width_bytes as u64).ok_or(
            ConditionalMemoryError::ArithmeticOverflow("file payload size"),
        )?;
        let required_bytes = base_offset.checked_add(payload_bytes).ok_or(
            ConditionalMemoryError::ArithmeticOverflow("file source extent"),
        )?;
        let file = File::open(path)?;
        let actual_bytes = file.metadata()?.len();
        if actual_bytes < required_bytes {
            return Err(ConditionalMemoryError::SourceTooShort {
                required_bytes,
                actual_bytes,
            });
        }
        Ok(Self {
            identity: identity.into(),
            file,
            base_offset,
            row_count,
            row_width_bytes,
        })
    }
}

impl ExactRowSource for FileRowSource {
    fn source_identity(&self) -> &str {
        &self.identity
    }

    fn source_kind(&self) -> &'static str {
        "positioned_file"
    }

    fn row_count(&self) -> u64 {
        self.row_count
    }

    fn row_width_bytes(&self) -> usize {
        self.row_width_bytes
    }

    fn read_row(&self, row_id: u64, output: &mut [u8]) -> Result<(), ConditionalMemoryError> {
        validate_read_shape(self, row_id, output)?;
        let row_offset = row_id
            .checked_mul(self.row_width_bytes as u64)
            .and_then(|offset| self.base_offset.checked_add(offset))
            .ok_or(ConditionalMemoryError::ArithmeticOverflow(
                "file row offset",
            ))?;
        read_exact_at(&self.file, output, row_offset)
    }
}

#[derive(Debug)]
struct PositionedRowShard {
    file: File,
    base_offset: u64,
    first_row: u64,
    end_row: u64,
}

#[derive(Debug)]
pub struct ShardedFileRowSource {
    identity: String,
    row_count: u64,
    row_width_bytes: usize,
    shards: Vec<PositionedRowShard>,
}

impl ShardedFileRowSource {
    pub fn open<I, P>(
        identity: impl Into<String>,
        row_width_bytes: usize,
        shards: I,
    ) -> Result<Self, ConditionalMemoryError>
    where
        I: IntoIterator<Item = (P, u64, u64)>,
        P: AsRef<Path>,
    {
        if row_width_bytes == 0 {
            return Err(ConditionalMemoryError::InvalidSpec(
                "sharded file row width must be nonzero".into(),
            ));
        }
        let mut positioned = Vec::new();
        let mut first_row = 0u64;
        for (path, base_offset, row_count) in shards {
            if row_count == 0 {
                return Err(ConditionalMemoryError::InvalidSpec(
                    "sharded file row count must be nonzero".into(),
                ));
            }
            let payload_bytes = row_count.checked_mul(row_width_bytes as u64).ok_or(
                ConditionalMemoryError::ArithmeticOverflow("sharded file payload size"),
            )?;
            let required_bytes = base_offset.checked_add(payload_bytes).ok_or(
                ConditionalMemoryError::ArithmeticOverflow("sharded file source extent"),
            )?;
            let file = File::open(path)?;
            let actual_bytes = file.metadata()?.len();
            if actual_bytes < required_bytes {
                return Err(ConditionalMemoryError::SourceTooShort {
                    required_bytes,
                    actual_bytes,
                });
            }
            let end_row = first_row.checked_add(row_count).ok_or(
                ConditionalMemoryError::ArithmeticOverflow("sharded file row count"),
            )?;
            positioned.push(PositionedRowShard {
                file,
                base_offset,
                first_row,
                end_row,
            });
            first_row = end_row;
        }
        if positioned.is_empty() {
            return Err(ConditionalMemoryError::InvalidSpec(
                "sharded file source requires at least one shard".into(),
            ));
        }
        Ok(Self {
            identity: identity.into(),
            row_count: first_row,
            row_width_bytes,
            shards: positioned,
        })
    }
}

impl ExactRowSource for ShardedFileRowSource {
    fn source_identity(&self) -> &str {
        &self.identity
    }

    fn source_kind(&self) -> &'static str {
        "positioned_sharded_files"
    }

    fn row_count(&self) -> u64 {
        self.row_count
    }

    fn row_width_bytes(&self) -> usize {
        self.row_width_bytes
    }

    fn read_row(&self, row_id: u64, output: &mut [u8]) -> Result<(), ConditionalMemoryError> {
        validate_read_shape(self, row_id, output)?;
        let shard_index = self.shards.partition_point(|shard| shard.end_row <= row_id);
        let shard = self
            .shards
            .get(shard_index)
            .ok_or(ConditionalMemoryError::RowOutOfRange {
                row_id,
                row_count: self.row_count,
            })?;
        let local_row = row_id.checked_sub(shard.first_row).ok_or(
            ConditionalMemoryError::ArithmeticOverflow("sharded file local row"),
        )?;
        let row_offset = local_row
            .checked_mul(self.row_width_bytes as u64)
            .and_then(|offset| shard.base_offset.checked_add(offset))
            .ok_or(ConditionalMemoryError::ArithmeticOverflow(
                "sharded file row offset",
            ))?;
        read_exact_at(&shard.file, output, row_offset)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactGatherReceipt {
    pub source_identity: String,
    pub source_kind: String,
    pub rows_requested: usize,
    pub unique_rows_requested: usize,
    pub unique_rows_read: usize,
    pub duplicate_rows_reused: usize,
    pub cache_enabled: bool,
    pub cache_hit_rows: usize,
    pub cache_miss_rows: usize,
    pub cache_evicted_rows: usize,
    pub cache_resident_rows: usize,
    pub row_width_bytes: usize,
    pub source_bytes_read: u64,
    pub output_bytes: u64,
    pub source_read_ns: u64,
    pub scatter_ns: u64,
    pub total_ns: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatheredRows {
    pub bytes: Vec<u8>,
    pub receipt: ExactGatherReceipt,
}

#[derive(Debug, Clone)]
struct CachedExactRow {
    bytes: Vec<u8>,
    recency: u64,
}

#[derive(Debug, Clone)]
pub struct ExactRowCache {
    source_identity: String,
    source_kind: String,
    source_row_count: u64,
    row_width_bytes: usize,
    capacity_rows: usize,
    rows: BTreeMap<u64, CachedExactRow>,
    recency: BTreeSet<(u64, u64)>,
    next_recency: u64,
}

impl ExactRowCache {
    pub fn new<S: ExactRowSource>(source: &S, capacity_rows: usize) -> Self {
        Self {
            source_identity: source.source_identity().to_string(),
            source_kind: source.source_kind().to_string(),
            source_row_count: source.row_count(),
            row_width_bytes: source.row_width_bytes(),
            capacity_rows,
            rows: BTreeMap::new(),
            recency: BTreeSet::new(),
            next_recency: 0,
        }
    }

    pub fn capacity_rows(&self) -> usize {
        self.capacity_rows
    }

    pub fn resident_rows(&self) -> usize {
        self.rows.len()
    }

    fn validate_source<S: ExactRowSource>(&self, source: &S) -> Result<(), ConditionalMemoryError> {
        if self.source_identity != source.source_identity()
            || self.source_kind != source.source_kind()
            || self.source_row_count != source.row_count()
            || self.row_width_bytes != source.row_width_bytes()
        {
            return Err(ConditionalMemoryError::InvalidSpec(
                "exact row cache source identity or geometry mismatch".into(),
            ));
        }
        Ok(())
    }

    fn get(&mut self, row_id: u64) -> Option<Vec<u8>> {
        self.touch(row_id).cloned()
    }

    fn touch(&mut self, row_id: u64) -> Option<&Vec<u8>> {
        if !self.rows.contains_key(&row_id) {
            return None;
        }
        let recency = self.next_stamp();
        let row = self.rows.get_mut(&row_id).expect("checked resident row");
        self.recency.remove(&(row.recency, row_id));
        row.recency = recency;
        self.recency.insert((recency, row_id));
        Some(&row.bytes)
    }

    fn next_stamp(&mut self) -> u64 {
        if self.next_recency == u64::MAX {
            // Preserve LRU order even when a long-lived cache's clock wraps.
            for (stamp, (_, row_id)) in std::mem::take(&mut self.recency).into_iter().enumerate() {
                let stamp = stamp as u64;
                self.rows.get_mut(&row_id).expect("indexed resident row").recency = stamp;
                self.recency.insert((stamp, row_id));
            }
            self.next_recency = self.rows.len() as u64;
        }
        let stamp = self.next_recency;
        self.next_recency += 1;
        stamp
    }

    fn insert(&mut self, row_id: u64, row: Vec<u8>) -> usize {
        if self.capacity_rows == 0 {
            return 0;
        }
        if let Some(previous) = self.rows.get(&row_id) {
            self.recency.remove(&(previous.recency, row_id));
        }
        let mut evicted = 0usize;
        while self.rows.len() >= self.capacity_rows && !self.rows.contains_key(&row_id) {
            let Some((_, oldest)) = self.recency.pop_first() else {
                break;
            };
            if self.rows.remove(&oldest).is_some() {
                evicted += 1;
            }
        }
        let recency = self.next_stamp();
        self.rows.insert(row_id, CachedExactRow { bytes: row, recency });
        self.recency.insert((recency, row_id));
        evicted
    }
}

pub fn gather_exact_rows<S: ExactRowSource>(
    source: &S,
    row_ids: &[u64],
) -> Result<GatheredRows, ConditionalMemoryError> {
    gather_exact_rows_internal(source, row_ids, None)
}

pub fn gather_exact_rows_cached<S: ExactRowSource>(
    source: &S,
    row_ids: &[u64],
    cache: &mut ExactRowCache,
) -> Result<GatheredRows, ConditionalMemoryError> {
    cache.validate_source(source)?;
    gather_exact_rows_internal(source, row_ids, Some(cache))
}

/// Read independent misses concurrently, then commit the original serial LRU
/// order. Cache state is unchanged if any read or worker fails.
pub fn gather_exact_rows_cached_parallel<S: ExactRowSource + Sync>(
    source: &S,
    row_ids: &[u64],
    cache: &mut ExactRowCache,
    worker_count: usize,
) -> Result<GatheredRows, ConditionalMemoryError> {
    if worker_count <= 1 || row_ids.len() <= 1 {
        return gather_exact_rows_cached(source, row_ids, cache);
    }
    cache.validate_source(source)?;
    let total_started = Instant::now();
    let width = source.row_width_bytes();
    if width == 0 {
        return Err(ConditionalMemoryError::InvalidSpec("zero row width".into()));
    }
    let output_size = row_ids.len().checked_mul(width).ok_or(
        ConditionalMemoryError::ArithmeticOverflow("parallel gather output size"),
    )?;
    let reads_started = Instant::now();
    // Deduplicate in demand order, but read misses in physical row order.
    // Until capacity distinct requests have appeared, only untouched old
    // entries can be evicted. After that every new ID is necessarily a miss.
    let capacity = cache.capacity_rows();
    let mut recency = cache.recency.iter();
    let mut slots = std::collections::HashMap::with_capacity(row_ids.len());
    let mut scatter = Vec::with_capacity(row_ids.len());
    let mut plan = Vec::new();
    let mut misses = Vec::new();
    let mut free = capacity.saturating_sub(cache.resident_rows());
    let mut through = None;
    let mut cache_hit_rows = 0;
    for &id in row_ids {
        if id >= source.row_count() {
            return Err(ConditionalMemoryError::RowOutOfRange { row_id: id, row_count: source.row_count() });
        }
        if let Some(&index) = slots.get(&id) {
            scatter.push(index);
            continue;
        }
        let index = plan.len();
        let hit = index < capacity && cache.rows.get(&id)
            .is_some_and(|old| through.is_none_or(|stamp| old.recency > stamp));
        if hit {
            cache_hit_rows += 1;
        } else {
            misses.push(id);
            if index < capacity {
                if free > 0 {
                    free -= 1;
                } else {
                    let victim = recency.find(|(_, victim)| !slots.contains_key(victim))
                        .expect("untouched original LRU row");
                    through = Some(victim.0);
                }
            }
        }
        slots.insert(id, index);
        scatter.push(index);
        plan.push((id, None));
    }
    misses.sort_unstable();
    let miss_bytes = misses.len().checked_mul(width).ok_or(
        ConditionalMemoryError::ArithmeticOverflow("parallel gather read size"),
    )?;
    let mut fetched = vec![0u8; miss_bytes];
    let readers = worker_count.min(misses.len());
    if readers > 0 {
        let rows_per_worker = misses.len().div_ceil(readers);
        let bytes_per_worker = rows_per_worker.checked_mul(width).ok_or(
            ConditionalMemoryError::ArithmeticOverflow("parallel gather worker size"),
        )?;
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (ids, bytes) in misses.chunks(rows_per_worker)
                .zip(fetched.chunks_mut(bytes_per_worker)) {
                handles.push(scope.spawn(move || {
                    for (&id, output) in ids.iter().zip(bytes.chunks_mut(width)) {
                        source.read_row(id, output)?;
                    }
                    Ok::<_, ConditionalMemoryError>(())
                }));
            }
            let mut error = None;
            // Join every worker before publishing data or an error.
            for handle in handles {
                let result = handle.join().unwrap_or_else(|_| Err(
                    ConditionalMemoryError::Io("positioned row worker panicked".into())
                ));
                if error.is_none() {
                    error = result.err();
                }
            }
            error.map_or(Ok(()), Err)
        })?;
    }
    for (index, &id) in misses.iter().enumerate() {
        plan[slots[&id]].1 = Some(index * width);
    }
    let source_read_ns = elapsed_ns(reads_started);
    let scatter_started = Instant::now();
    let mut bytes = Vec::with_capacity(output_size);
    for index in scatter {
        let (id, offset) = plan[index];
        bytes.extend_from_slice(match offset {
            Some(start) => &fetched[start..start + width],
            None => cache.rows[&id].bytes.as_slice(),
        });
    }
    let unique_count = plan.len();
    let source_bytes_read = u64::try_from(miss_bytes).map_err(|_| {
        ConditionalMemoryError::ArithmeticOverflow("parallel source read accounting")
    })?;
    // No cache state is changed until all reads and the scatter succeed.
    let cache_enabled = capacity > 0;
    let mut cache_evicted_rows = 0;
    if cache_enabled {
        for (index, (id, offset)) in plan.into_iter().enumerate() {
            if let Some(start) = offset {
                // Only materialize rows still resident after the batch. Until
                // commit finishes, earlier entries are just recency markers.
                let value = if unique_count - index <= capacity {
                    fetched[start..start + width].to_vec()
                } else { Vec::new() };
                cache_evicted_rows += cache.insert(id, value);
            } else {
                cache.touch(id).expect("planned LRU hit");
            }
        }
    }
    let scatter_ns = elapsed_ns(scatter_started);
    let receipt = ExactGatherReceipt {
        source_identity: source.source_identity().to_owned(),
        source_kind: source.source_kind().to_owned(),
        rows_requested: row_ids.len(),
        unique_rows_requested: unique_count,
        unique_rows_read: misses.len(),
        duplicate_rows_reused: row_ids.len() - unique_count,
        cache_enabled,
        cache_hit_rows,
        cache_miss_rows: if cache_enabled { misses.len() } else { 0 },
        cache_evicted_rows,
        cache_resident_rows: cache.resident_rows(),
        row_width_bytes: width,
        source_bytes_read,
        output_bytes: output_size as u64,
        source_read_ns,
        scatter_ns,
        total_ns: elapsed_ns(total_started),
    };
    Ok(GatheredRows { bytes, receipt })
}

fn gather_exact_rows_internal<S: ExactRowSource>(
    source: &S,
    row_ids: &[u64],
    mut cache: Option<&mut ExactRowCache>,
) -> Result<GatheredRows, ConditionalMemoryError> {
    let total_started = Instant::now();
    let output_size = row_ids.len().checked_mul(source.row_width_bytes()).ok_or(
        ConditionalMemoryError::ArithmeticOverflow("gather output size"),
    )?;
    let mut unique_rows = BTreeMap::<u64, Vec<u8>>::new();
    let cache_enabled = cache
        .as_ref()
        .is_some_and(|cache| cache.capacity_rows() > 0);
    let mut cache_hit_rows = 0usize;
    let mut cache_miss_rows = 0usize;
    let mut cache_evicted_rows = 0usize;

    let reads_started = Instant::now();
    for &row_id in row_ids {
        if unique_rows.contains_key(&row_id) {
            continue;
        }
        if let Some(row) = cache.as_mut().and_then(|cache| cache.get(row_id)) {
            cache_hit_rows += 1;
            unique_rows.insert(row_id, row);
            continue;
        }
        let mut row = vec![0u8; source.row_width_bytes()];
        source.read_row(row_id, &mut row)?;
        if cache_enabled {
            cache_miss_rows += 1;
        }
        if let Some(cache) = cache.as_mut() {
            cache_evicted_rows += cache.insert(row_id, row.clone());
        }
        unique_rows.insert(row_id, row);
    }
    let source_read_ns = elapsed_ns(reads_started);

    let scatter_started = Instant::now();
    let mut bytes = Vec::with_capacity(output_size);
    for row_id in row_ids {
        bytes.extend_from_slice(
            unique_rows
                .get(row_id)
                .expect("every requested row is populated before deterministic scatter"),
        );
    }
    let scatter_ns = elapsed_ns(scatter_started);
    let unique_count = unique_rows.len();
    let source_rows_read = unique_count.saturating_sub(cache_hit_rows);
    let source_bytes_read = (source_rows_read as u64)
        .checked_mul(source.row_width_bytes() as u64)
        .ok_or(ConditionalMemoryError::ArithmeticOverflow(
            "source read accounting",
        ))?;

    Ok(GatheredRows {
        bytes,
        receipt: ExactGatherReceipt {
            source_identity: source.source_identity().to_string(),
            source_kind: source.source_kind().to_string(),
            rows_requested: row_ids.len(),
            unique_rows_requested: unique_count,
            unique_rows_read: source_rows_read,
            duplicate_rows_reused: row_ids.len() - unique_count,
            cache_enabled,
            cache_hit_rows,
            cache_miss_rows,
            cache_evicted_rows,
            cache_resident_rows: cache.as_ref().map_or(0, |cache| cache.resident_rows()),
            row_width_bytes: source.row_width_bytes(),
            source_bytes_read,
            output_bytes: output_size as u64,
            source_read_ns,
            scatter_ns,
            total_ns: elapsed_ns(total_started),
        },
    })
}

fn validate_read_shape<S: ExactRowSource + ?Sized>(
    source: &S,
    row_id: u64,
    output: &[u8],
) -> Result<(), ConditionalMemoryError> {
    if row_id >= source.row_count() {
        return Err(ConditionalMemoryError::RowOutOfRange {
            row_id,
            row_count: source.row_count(),
        });
    }
    if output.len() != source.row_width_bytes() {
        return Err(ConditionalMemoryError::InvalidSpec(format!(
            "output row has {} bytes but source rows have {}",
            output.len(),
            source.row_width_bytes()
        )));
    }
    Ok(())
}

#[cfg(unix)]
fn read_exact_at(
    file: &File,
    output: &mut [u8],
    offset: u64,
) -> Result<(), ConditionalMemoryError> {
    use std::os::unix::fs::FileExt;

    let mut filled = 0usize;
    while filled < output.len() {
        let read = file.read_at(&mut output[filled..], offset + filled as u64)?;
        if read == 0 {
            return Err(ConditionalMemoryError::Io(
                "unexpected EOF during positioned row read".into(),
            ));
        }
        filled += read;
    }
    Ok(())
}

#[cfg(windows)]
fn read_exact_at(
    file: &File,
    output: &mut [u8],
    offset: u64,
) -> Result<(), ConditionalMemoryError> {
    use std::os::windows::fs::FileExt;

    let mut filled = 0usize;
    while filled < output.len() {
        let read = file.seek_read(&mut output[filled..], offset + filled as u64)?;
        if read == 0 {
            return Err(ConditionalMemoryError::Io(
                "unexpected EOF during positioned row read".into(),
            ));
        }
        filled += read;
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn read_exact_at(
    file: &File,
    output: &mut [u8],
    offset: u64,
) -> Result<(), ConditionalMemoryError> {
    use std::io::{Read, Seek, SeekFrom};

    let mut cloned = file.try_clone()?;
    cloned.seek(SeekFrom::Start(offset))?;
    cloned.read_exact(output)?;
    Ok(())
}

fn elapsed_ns(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

fn round_up(value: u64, divisibility: u64) -> Result<u64, ConditionalMemoryError> {
    let remainder = value % divisibility;
    if remainder == 0 {
        return Ok(value);
    }
    value
        .checked_add(divisibility - remainder)
        .ok_or(ConditionalMemoryError::ArithmeticOverflow("row padding"))
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA) & MASK64;
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1) & MASK64;
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2) & MASK64;
    (value ^ (value >> 31)) & MASK64
}

fn next_prime_after(start: u64) -> Result<u64, ConditionalMemoryError> {
    let mut candidate = start
        .checked_add(1)
        .ok_or(ConditionalMemoryError::ArithmeticOverflow("prime search"))?;
    loop {
        if is_prime(candidate) {
            return Ok(candidate);
        }
        candidate = candidate
            .checked_add(1)
            .ok_or(ConditionalMemoryError::ArithmeticOverflow("prime search"))?;
    }
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value % 2 == 0 {
        return value == 2;
    }
    let mut divisor = 3u64;
    while divisor <= value / divisor {
        if value % divisor == 0 {
            return false;
        }
        divisor += 2;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    const TOKEN_ONE_ROWS: [u64; 16] = [
        16_121_432,
        28_938_500,
        59_087_997,
        73_487_090,
        81_148_277,
        104_500_129,
        120_276_032,
        149_373_875,
        176_283_436,
        184_305_849,
        216_528_839,
        231_080_079,
        257_961_536,
        266_068_568,
        289_043_455,
        305_959_965,
    ];

    const TOKEN_TWO_ROWS: [u64; 16] = [
        15_220_011,
        32_170_723,
        40_646_129,
        76_511_807,
        98_682_440,
        106_072_663,
        127_158_041,
        141_938_523,
        170_367_010,
        180_520_041,
        210_849_650,
        234_005_644,
        252_857_364,
        272_068_622,
        291_885_712,
        311_569_748,
    ];

    const TOKEN_THREE_ROWS: [u64; 16] = [
        14_605_717,
        24_410_875,
        49_313_567,
        72_177_428,
        86_060_820,
        104_022_010,
        130_963_819,
        146_886_202,
        161_523_077,
        195_939_126,
        219_424_565,
        220_811_782,
        248_020_141,
        275_228_530,
        284_297_999,
        309_645_223,
    ];

    #[test]
    fn qwen38_geometry_matches_official_reference() {
        let spec = ExactNgramSpec::qwen38_flash_next().unwrap();
        assert_eq!(spec.head_count(), 16);
        assert_eq!(spec.context_len(), 2);
        assert_eq!(spec.logical_row_count(), 320_001_446);
        assert_eq!(spec.padded_row_count(), 320_001_536);
        assert_eq!(
            spec.multipliers(),
            &[23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
        );
        assert_eq!(
            spec.head_vocab_sizes(),
            &[
                20_000_003, 20_000_023, 20_000_033, 20_000_047, 20_000_059, 20_000_063, 20_000_069,
                20_000_077, 20_000_081, 20_000_093, 20_000_107, 20_000_147, 20_000_153, 20_000_159,
                20_000_161, 20_000_171,
            ]
        );
    }

    #[test]
    fn qwen38_row_ids_match_official_reference_vectors() {
        let spec = ExactNgramSpec::qwen38_flash_next().unwrap();
        let batch = spec.row_ids(&[1, 2, 3]).unwrap();
        assert_eq!(batch.token_count, 3);
        assert_eq!(batch.heads_per_token, 16);
        assert_eq!(batch.rows_for_token(0).unwrap(), TOKEN_ONE_ROWS);
        assert_eq!(batch.rows_for_token(1).unwrap(), TOKEN_TWO_ROWS);
        assert_eq!(batch.rows_for_token(2).unwrap(), TOKEN_THREE_ROWS);
        assert_eq!(batch.next_context, vec![2, 3]);
    }

    #[test]
    fn cached_context_matches_full_sequence_addressing() {
        let spec = ExactNgramSpec::qwen38_flash_next().unwrap();
        let full = spec.row_ids(&[1, 2, 3]).unwrap();
        let cached = spec.row_ids_with_context(&[1], &[2, 3]).unwrap();
        assert_eq!(cached.rows_for_token(0), full.rows_for_token(1));
        assert_eq!(cached.rows_for_token(1), full.rows_for_token(2));
        assert_eq!(cached.next_context, vec![2, 3]);
    }

    #[test]
    fn eos_prevents_ngram_history_from_crossing_segments() {
        let spec = ExactNgramSpec::qwen38_flash_next().unwrap();
        let after_eos = spec.row_ids(&[10, 20, 248_044, 30]).unwrap();
        let fresh = spec.row_ids(&[30]).unwrap();
        assert_eq!(after_eos.rows_for_token(3), fresh.rows_for_token(0));
    }

    #[test]
    fn memory_and_positioned_file_gathers_are_byte_identical() {
        let bytes: Vec<u8> = (0u8..24).collect();
        let memory = MemoryRowSource::new("memory-oracle", &bytes, 4).unwrap();
        let row_ids = [3, 1, 3, 5];
        let memory_result = gather_exact_rows(&memory, &row_ids).unwrap();

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "lokai_conditional_memory_{}_{}.bin",
            std::process::id(),
            unique
        ));
        let mut file = File::create(&path).unwrap();
        file.write_all(&[9, 8, 7]).unwrap();
        file.write_all(&bytes).unwrap();
        file.sync_all().unwrap();
        drop(file);

        let positioned = FileRowSource::open(&path, "file-oracle", 3, 6, 4).unwrap();
        let file_result = gather_exact_rows(&positioned, &row_ids).unwrap();
        let mut cache = ExactRowCache::new(&positioned, 2);
        let parallel = gather_exact_rows_cached_parallel(&positioned, &row_ids, &mut cache, 3).unwrap();
        assert_eq!(parallel.bytes, file_result.bytes);
        assert_eq!(parallel.receipt.unique_rows_read, 3);
        std::fs::remove_file(path).unwrap();

        assert_eq!(memory_result.bytes, file_result.bytes);
        assert_eq!(
            memory_result.bytes,
            vec![12, 13, 14, 15, 4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23]
        );
        assert_eq!(file_result.receipt.rows_requested, 4);
        assert_eq!(file_result.receipt.unique_rows_requested, 3);
        assert_eq!(file_result.receipt.unique_rows_read, 3);
        assert_eq!(file_result.receipt.duplicate_rows_reused, 1);
        assert!(!file_result.receipt.cache_enabled);
        assert_eq!(file_result.receipt.cache_hit_rows, 0);
        assert_eq!(file_result.receipt.source_bytes_read, 12);
        assert_eq!(file_result.receipt.output_bytes, 16);
    }

    #[test]
    fn sharded_positioned_source_reads_across_file_boundaries() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let first_path = std::env::temp_dir().join(format!(
            "lokai_conditional_memory_shard_a_{}_{}.bin",
            std::process::id(),
            unique
        ));
        let second_path = std::env::temp_dir().join(format!(
            "lokai_conditional_memory_shard_b_{}_{}.bin",
            std::process::id(),
            unique
        ));
        std::fs::write(&first_path, [99, 0, 1, 2, 3, 4, 5, 6, 7]).unwrap();
        std::fs::write(&second_path, [88, 77, 8, 9, 10, 11, 12, 13, 14, 15]).unwrap();

        let source = ShardedFileRowSource::open(
            "sharded-oracle",
            4,
            [(&first_path, 1, 2), (&second_path, 2, 2)],
        )
        .unwrap();
        let gathered = gather_exact_rows(&source, &[3, 0, 2, 1]).unwrap();
        let mut cache = ExactRowCache::new(&source, 4);
        let parallel = gather_exact_rows_cached_parallel(&source, &[3, 0, 2, 1], &mut cache, 3).unwrap();
        assert_eq!(parallel.bytes, gathered.bytes);
        let repeated = gather_exact_rows_cached_parallel(&source, &[1, 3, 0, 2], &mut cache, 3).unwrap();
        assert_eq!(repeated.receipt.unique_rows_read, 0);
        assert_eq!(repeated.receipt.cache_hit_rows, 4);
        assert_eq!(repeated.bytes, [4,5,6,7,12,13,14,15,0,1,2,3,8,9,10,11]);

        std::fs::remove_file(first_path).unwrap();
        std::fs::remove_file(second_path).unwrap();
        assert_eq!(source.row_count(), 4);
        assert_eq!(source.source_kind(), "positioned_sharded_files");
        assert_eq!(
            gathered.bytes,
            vec![12, 13, 14, 15, 0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7]
        );
    }

    #[test]
    fn bounded_cache_reuses_exact_rows_and_fails_closed_across_sources() {
        let bytes: Vec<u8> = (0u8..32).collect();
        let source = MemoryRowSource::new("pack-a:ple", &bytes, 4).unwrap();
        let other = MemoryRowSource::new("pack-b:ple", &bytes, 4).unwrap();
        let mut cache = ExactRowCache::new(&source, 2);

        let first = gather_exact_rows_cached(&source, &[1, 2, 1], &mut cache).unwrap();
        assert_eq!(first.receipt.unique_rows_read, 2);
        assert_eq!(first.receipt.cache_hit_rows, 0);
        assert_eq!(first.receipt.cache_miss_rows, 2);
        assert_eq!(first.receipt.duplicate_rows_reused, 1);
        assert_eq!(first.receipt.source_bytes_read, 8);
        assert_eq!(first.receipt.cache_resident_rows, 2);

        let second = gather_exact_rows_cached(&source, &[2, 1, 2], &mut cache).unwrap();
        assert_eq!(second.bytes, vec![8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11]);
        assert_eq!(second.receipt.unique_rows_requested, 2);
        assert_eq!(second.receipt.unique_rows_read, 0);
        assert_eq!(second.receipt.cache_hit_rows, 2);
        assert_eq!(second.receipt.cache_miss_rows, 0);
        assert_eq!(second.receipt.source_bytes_read, 0);

        let third = gather_exact_rows_cached(&source, &[3], &mut cache).unwrap();
        assert_eq!(third.receipt.cache_miss_rows, 1);
        assert_eq!(third.receipt.cache_evicted_rows, 1);
        assert_eq!(third.receipt.cache_resident_rows, 2);

        assert!(matches!(
            gather_exact_rows_cached(&other, &[1], &mut cache),
            Err(ConditionalMemoryError::InvalidSpec(_))
        ));
    }

    #[test]
    fn earlier_demand_can_evict_a_later_requested_row_before_parallel_read() {
        let source = MemoryRowSource::new("eviction", &[0,1,2,3,4,5], 1).unwrap();
        let mut cache = ExactRowCache::new(&source, 3);
        gather_exact_rows_cached(&source, &[0,1,2], &mut cache).unwrap();
        cache.next_recency = u64::MAX - 1;
        let mut serial = cache.clone();
        let order = [0, 4, 1, 2, 2, 0, 4, 5];
        let a = gather_exact_rows_cached(&source, &order, &mut serial).unwrap();
        let b = gather_exact_rows_cached_parallel(&source, &order, &mut cache, 3).unwrap();
        assert_eq!(b.receipt.cache_hit_rows, 1);
        assert_eq!(b.bytes, a.bytes);
        assert_eq!(b.receipt.cache_evicted_rows, a.receipt.cache_evicted_rows);
        assert_eq!(cache.recency, serial.recency);
        assert_eq!(cache.next_recency, serial.next_recency);
        for (id, row) in &serial.rows { assert_eq!(row.bytes, cache.rows[id].bytes); }
    }

    #[test]
    fn parallel_gather_preserves_bytes_accounting_and_serial_lru() {
        let bytes: Vec<u8> = (0..128 * 9).map(|i| (i % 251) as u8).collect();
        let source = MemoryRowSource::new("parallel-reference", &bytes, 9).unwrap();
        for capacity in [0, 1, 7, 64] {
            for workers in [1, 2, 4] {
                let mut serial = ExactRowCache::new(&source, capacity);
                let mut parallel = serial.clone();
                let mut state = 17u64;
                for _ in 0..24 {
                    let ids: Vec<u64> = (0..37).map(|_| {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        (state >> 32) % 128
                    }).collect();
                    let mut a = gather_exact_rows_cached(&source, &ids, &mut serial).unwrap();
                    let mut b = gather_exact_rows_cached_parallel(&source, &ids, &mut parallel, workers).unwrap();
                    assert_eq!(a.bytes, b.bytes);
                    for r in [&mut a.receipt, &mut b.receipt] {
                        r.source_read_ns = 0; r.scatter_ns = 0; r.total_ns = 0;
                    }
                    assert_eq!(a.receipt, b.receipt);
                    assert_eq!(serial.recency, parallel.recency);
                    assert_eq!(serial.next_recency, parallel.next_recency);
                    assert_eq!(serial.rows.len(), parallel.rows.len());
                    for (id, row) in &serial.rows {
                        assert_eq!(row.bytes, parallel.rows[id].bytes);
                    }
                }
            }
        }
    }

    #[test]
    fn parallel_gather_failure_does_not_publish_partial_cache_state() {
        struct FailingSource;
        impl ExactRowSource for FailingSource {
            fn source_identity(&self) -> &str { "failing" }
            fn source_kind(&self) -> &'static str { "test" }
            fn row_count(&self) -> u64 { 8 }
            fn row_width_bytes(&self) -> usize { 4 }
            fn read_row(&self, id: u64, out: &mut [u8]) -> Result<(), ConditionalMemoryError> {
                if id == 6 { return Err(ConditionalMemoryError::Io("injected failure".into())); }
                out.fill(id as u8); Ok(())
            }
        }
        let source = FailingSource;
        let mut cache = ExactRowCache::new(&source, 2);
        cache.insert(1, vec![1; 4]);
        let before = format!("{cache:?}");
        assert!(gather_exact_rows_cached_parallel(&source, &[2, 1, 6, 7], &mut cache, 3).is_err());
        assert_eq!(before, format!("{cache:?}"));
        assert!(gather_exact_rows_cached_parallel(&source, &[2, 8], &mut cache, 3).is_err());
        assert_eq!(before, format!("{cache:?}"));
        let other = MemoryRowSource::new("different", &[0; 32], 4).unwrap();
        assert!(gather_exact_rows_cached_parallel(&other, &[1, 2], &mut cache, 3).is_err());
        assert_eq!(before, format!("{cache:?}"));
        let empty = gather_exact_rows_cached_parallel(&source, &[], &mut cache, 3).unwrap();
        assert!(empty.bytes.is_empty());
        assert_eq!(before, format!("{cache:?}"));
    }

    #[test]
    fn indexed_row_cache_matches_scan_lru_under_hits_replacements_and_evictions() {
        use std::collections::VecDeque;
        let bytes = vec![0u8; 128 * 4];
        let source = MemoryRowSource::new("lru-reference", &bytes, 4).unwrap();
        for capacity in [0, 1, 7, 64] {
            let mut cache = ExactRowCache::new(&source, capacity);
            let mut rows = BTreeMap::<u64, Vec<u8>>::new();
            let mut order = VecDeque::<u64>::new();
            let mut state = 17u64;
            for _ in 0..10_000 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let row_id = (state >> 32) % 128;
                if state & 3 == 0 {
                    let expected = rows.get(&row_id).cloned();
                    if expected.is_some() {
                        order.retain(|id| *id != row_id);
                        order.push_back(row_id);
                    }
                    assert_eq!(cache.get(row_id), expected);
                } else {
                    let row = (state as u32).to_le_bytes().to_vec();
                    let mut evicted = 0;
                    if capacity > 0 {
                        order.retain(|id| *id != row_id);
                        while rows.len() >= capacity && !rows.contains_key(&row_id) {
                            rows.remove(&order.pop_front().unwrap());
                            evicted += 1;
                        }
                        rows.insert(row_id, row.clone());
                        order.push_back(row_id);
                    }
                    assert_eq!(cache.insert(row_id, row), evicted);
                }
                assert_eq!(cache.resident_rows(), rows.len());
                assert_eq!(cache.recency.len(), rows.len());
                assert!(cache.rows.iter().all(|(id, row)| rows.get(id) == Some(&row.bytes)));
            }
        }
    }

    #[test]
    fn row_cache_clock_rebase_preserves_lru_and_replacement() {
        let bytes = vec![0u8; 16];
        let source = MemoryRowSource::new("lru-wrap", &bytes, 4).unwrap();
        let mut cache = ExactRowCache::new(&source, 2);
        cache.insert(1, vec![1; 4]);
        cache.insert(2, vec![2; 4]);
        cache.next_recency = u64::MAX;
        assert_eq!(cache.get(1), Some(vec![1; 4]));
        assert_eq!(cache.insert(3, vec![3; 4]), 1);
        assert_eq!(cache.get(2), None);
        cache.next_recency = u64::MAX;
        assert_eq!(cache.insert(1, vec![4; 4]), 0);
        assert_eq!(cache.insert(2, vec![2; 4]), 1);
        assert_eq!(cache.get(3), None);
        assert_eq!(cache.get(1), Some(vec![4; 4]));
        assert_eq!(cache.recency.len(), cache.resident_rows());
    }

    #[test]
    fn invalid_tokens_and_rows_fail_closed() {
        let spec = ExactNgramSpec::qwen38_flash_next().unwrap();
        assert!(matches!(
            spec.row_ids(&[248_320]),
            Err(ConditionalMemoryError::InvalidToken { .. })
        ));

        let bytes = [0u8; 8];
        let source = MemoryRowSource::new("bounds", &bytes, 4).unwrap();
        assert!(matches!(
            gather_exact_rows(&source, &[2]),
            Err(ConditionalMemoryError::RowOutOfRange { .. })
        ));
    }
}
