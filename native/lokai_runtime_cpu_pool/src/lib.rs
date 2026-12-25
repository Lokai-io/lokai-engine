//! Dynamic, work-boundary CPU pool selection shared by modular runtimes.

use rayon::ThreadPool;
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

const DEFAULT_CACHE_ENTRIES: usize = 8;
const MAX_CACHE_ENTRIES: usize = 64;
const MAX_THREADS: usize = 256;

static POOL_CACHE: OnceLock<Mutex<HashMap<usize, Arc<ThreadPool>>>> = OnceLock::new();

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuPoolReceipt {
    pub available_parallelism: usize,
    pub effective_threads: usize,
    pub thread_source: &'static str,
    pub cache_hit: bool,
}

#[derive(Debug)]
pub enum CpuPoolError {
    CachePoisoned,
    Build(String),
}

impl fmt::Display for CpuPoolError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CachePoisoned => formatter.write_str("cpu_pool_cache_poisoned"),
            Self::Build(error) => write!(formatter, "cpu_pool_build_failed:{error}"),
        }
    }
}

impl std::error::Error for CpuPoolError {}

fn positive_thread_count(value: Option<String>) -> Option<usize> {
    value?
        .trim()
        .parse::<usize>()
        .ok()
        .filter(|threads| *threads > 0)
        .map(|threads| threads.min(MAX_THREADS))
}

fn resolve_thread_count_values(
    lokai_threads: Option<String>,
    rayon_threads: Option<String>,
    available_parallelism: usize,
) -> (usize, &'static str) {
    let available = available_parallelism.max(1);
    if let Some(lokai_threads) = lokai_threads {
        let normalized = lokai_threads.trim().to_ascii_lowercase();
        if let Some(threads) = positive_thread_count(Some(normalized.clone())) {
            return (threads, "lokai_engine_threads");
        }
        if matches!(normalized.as_str(), "0" | "auto" | "adaptive") {
            return (
                available
                    .saturating_mul(3)
                    .checked_div(4)
                    .unwrap_or(1)
                    .max(1),
                "lokai_engine_auto",
            );
        }
    }
    if let Some(threads) = positive_thread_count(rayon_threads) {
        return (threads, "rayon_num_threads");
    }
    (
        available
            .saturating_mul(3)
            .checked_div(4)
            .unwrap_or(1)
            .max(1),
        "hardware_default",
    )
}

pub fn resolve_engine_thread_count() -> (usize, usize, &'static str) {
    let available = std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(1);
    let (threads, source) = resolve_thread_count_values(
        std::env::var("LOKAI_ENGINE_THREADS").ok(),
        std::env::var("RAYON_NUM_THREADS").ok(),
        available,
    );
    (threads, available, source)
}

fn pool_cache_max_entries() -> usize {
    std::env::var("LOKAI_ENGINE_POOL_CACHE_MAX")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(DEFAULT_CACHE_ENTRIES)
        .min(MAX_CACHE_ENTRIES)
}

fn trim_pool_cache(cache: &mut HashMap<usize, Arc<ThreadPool>>, keep_threads: usize) {
    if cache.len() < pool_cache_max_entries() {
        return;
    }
    let mut keys = cache.keys().copied().collect::<Vec<_>>();
    keys.sort_unstable();
    if let Some(key) = keys.into_iter().find(|key| *key != keep_threads) {
        cache.remove(&key);
    }
}

fn engine_pool(threads: usize) -> Result<(Arc<ThreadPool>, bool), CpuPoolError> {
    let cache = POOL_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut cache = cache.lock().map_err(|_| CpuPoolError::CachePoisoned)?;
    if let Some(pool) = cache.get(&threads) {
        return Ok((Arc::clone(pool), true));
    }
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("lokai-cpu-{index}"))
            .build()
            .map_err(|error| CpuPoolError::Build(error.to_string()))?,
    );
    trim_pool_cache(&mut cache, threads);
    cache.insert(threads, Arc::clone(&pool));
    Ok((pool, false))
}

/// Run one complete work unit under the current control-plane thread target.
///
/// Pool selection is refreshed at the work boundary and cached by thread
/// count. Nested Rayon operations therefore use the selected pool without
/// rebuilding it per projection, block, or token.
pub fn install_with_engine_pool<F, R>(operation: F) -> Result<(R, CpuPoolReceipt), CpuPoolError>
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    install_with_thread_hint(None, operation)
}

/// A model may supply a topology hint, but an explicit operator setting wins.
pub fn install_with_thread_hint<F, R>(
    performance_cores: Option<usize>, operation: F,
) -> Result<(R, CpuPoolReceipt), CpuPoolError>
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    let (default, available_parallelism, source) = resolve_engine_thread_count();
    let (threads, thread_source) = match performance_cores {
        Some(count) if source == "hardware_default" && count > 0 && count <= available_parallelism => {
            (count, "observed_performance_cores")
        }
        _ => (default, source),
    };
    let (pool, cache_hit) = engine_pool(threads)?;
    let result = pool.install(operation);
    Ok((
        result,
        CpuPoolReceipt {
            available_parallelism,
            effective_threads: threads,
            thread_source,
            cache_hit,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lokai_target_precedes_rayon_and_hardware_defaults() {
        assert_eq!(
            resolve_thread_count_values(Some("4".into()), Some("8".into()), 16),
            (4, "lokai_engine_threads")
        );
        assert_eq!(
            resolve_thread_count_values(Some("auto".into()), Some("8".into()), 16),
            (12, "lokai_engine_auto")
        );
        assert_eq!(
            resolve_thread_count_values(Some("0".into()), Some("8".into()), 16),
            (12, "lokai_engine_auto")
        );
        assert_eq!(
            resolve_thread_count_values(None, None, 16),
            (12, "hardware_default")
        );
    }

    #[test]
    fn hardware_default_never_resolves_zero_workers() {
        assert_eq!(
            resolve_thread_count_values(None, None, 1),
            (1, "hardware_default")
        );
    }
}
