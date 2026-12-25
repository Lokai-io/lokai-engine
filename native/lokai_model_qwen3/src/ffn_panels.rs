//! Optional FFN and attention read layouts. The MLF map and normal provider
//! remain authoritative for unsupported formats, layouts and fallbacks.
use crate::source_pack::{Qwen3BlockSources, Qwen3Matrix};
use crate::packed_ffn::Qwen3PackedFfnProvider;
use lokai_quant_dispatch::{PackedFormat, PackedMatrix};
use lokai_quant_q4_q5_q8::{
    output_panels::OutputPanels, quantize_activations_q8, ClassicQuantType,
};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

#[derive(Debug, Default)]
pub(crate) struct PanelBudget {
    limit: usize,
    wide: bool,
    attention: bool,
    grouped: bool,
    attention_hits: AtomicUsize,
    grouped_hits: AtomicUsize,
    reserved: AtomicUsize,
    prepared: AtomicUsize,
    prepare_us: AtomicUsize,
    hits: AtomicUsize,
}

impl PanelBudget {
    pub(crate) fn from_env() -> Result<Arc<Self>, String> {
        let limit = match std::env::var("LOKAI_CPU_FFN_PANEL_BYTES") {
            Ok(s) => s
                .trim()
                .parse::<usize>()
                .map_err(|_| "invalid_cpu_ffn_panel_bytes".to_owned())?,
            Err(std::env::VarError::NotPresent) => 0,
            Err(_) => return Err("invalid_cpu_ffn_panel_bytes".into()),
        };
        let flag = |name, error: &str| match std::env::var(name) {
            Ok(s) if s == "1" => Ok(true),
            Ok(s) if s == "0" => Ok(false),
            Err(std::env::VarError::NotPresent) => Ok(false),
            _ => Err(error.to_owned()),
        };
        Ok(Arc::new(Self {
            limit,
            wide: flag(
                "LOKAI_CPU_FFN_PANEL_PREFILL",
                "invalid_cpu_ffn_panel_prefill",
            )?,
            attention: flag("LOKAI_CPU_PANEL_ATTN", "invalid_cpu_panel_attn")?,
            grouped: flag("LOKAI_CPU_PANEL_GROUP", "invalid_cpu_panel_group")?,
            ..Self::default()
        }))
    }

    pub(crate) fn attention_enabled(&self) -> bool {
        self.limit > 0 && self.attention
    }

    fn admits(&self, rows: usize) -> bool {
        self.limit != 0 && rows > 0 && (rows < 8 || self.wide)
    }

    fn reserve(&self, bytes: usize) -> bool {
        self.reserved
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(bytes).filter(|n| *n <= self.limit)
            })
            .is_ok()
    }

    pub(crate) fn receipt(&self) -> Value {
        json!({"layout":"avxvnni_8_output_4_row","limit_bytes":self.limit,
            "wide_prefill_requested":self.wide,
            "attention_requested": self.attention,
            "grouped_requested": self.grouped,
            "attention_projections": self.attention_hits.load(Ordering::Relaxed),
            "grouped_dispatches": self.grouped_hits.load(Ordering::Relaxed),
            "view_bytes":self.reserved.load(Ordering::Relaxed),
            "prepared_matrices":self.prepared.load(Ordering::Relaxed),
            "preparation_us":self.prepare_us.load(Ordering::Relaxed),
            "projection_calls":self.hits.load(Ordering::Relaxed),
            "scope":"mapped_pack_lifetime"})
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct CachedPanel {
    budget: Option<Arc<PanelBudget>>,
    prepared: Arc<OnceLock<Option<OutputPanels>>>,
}

impl CachedPanel {
    pub(crate) fn assign(&mut self, budget: &Arc<PanelBudget>) {
        if budget.limit > 0 && OutputPanels::supported() {
            self.budget = Some(Arc::clone(budget));
        }
    }

    fn view(&self, m: PackedMatrix<'_>) -> Option<&OutputPanels> {
        let budget = self.budget.as_ref()?;
        self.prepared
            .get_or_init(|| {
                let kind = match m.format {
                    PackedFormat::Q4_0 => ClassicQuantType::Q4_0,
                    PackedFormat::Q8_0 => ClassicQuantType::Q8_0,
                    _ => return None,
                };
                let n = m.payload.len();
                if !budget.reserve(n) {
                    return None;
                }
                let start = Instant::now();
                let result = OutputPanels::prepare(kind, m.input_dim, m.output_dim, m.payload);
                budget
                    .prepare_us
                    .fetch_add(start.elapsed().as_micros() as usize, Ordering::Relaxed);
                if result.is_some() {
                    budget.prepared.fetch_add(1, Ordering::Relaxed);
                } else {
                    budget.reserved.fetch_sub(n, Ordering::Relaxed);
                }
                result
            })
            .as_ref()
    }

    fn hit(&self) {
        if let Some(b) = &self.budget {
            b.hits.fetch_add(1, Ordering::Relaxed);
        }
    }
}

// The original provider defines numerical compatibility. No view is allowed
// to convert a floating-point projection into a quantized one.
pub fn project_attention<const N: usize>(
    provider: &dyn Qwen3PackedFfnProvider,
    matrices: [&Qwen3Matrix; N],
    input: &[f32],
    rows: usize,
) -> Option<[Vec<f32>; N]> {
    if rows != 1 {
        return None;
    }
    let first = matrices.first()?;
    let budget = first.panel.budget.as_ref()?;
    if !budget.attention_enabled()
        || matrices.iter().any(|m| {
            m.packed().input_dim != first.packed().input_dim
                || !provider.accepts_ordered_integer_projection(m.packed(), rows)
        })
    {
        return None;
    }
    let mut views = [first.panel.view(first.packed())?; N];
    for (view, m) in views.iter_mut().zip(matrices).skip(1) {
        *view = m.panel.view(m.packed())?;
    }
    let x = quantize_activations_q8(input, rows, first.packed().input_dim).ok()?;
    let outputs = if N > 1 && budget.grouped {
        let result = OutputPanels::project_group(views, &x)?;
        budget.grouped_hits.fetch_add(1, Ordering::Relaxed);
        result
    } else {
        let mut result = std::array::from_fn(|_| Vec::new());
        for (dst, p) in result.iter_mut().zip(views) {
            *dst = p.project(&x)?;
        }
        result
    };
    budget.attention_hits.fetch_add(N, Ordering::Relaxed);
    Some(outputs)
}

#[derive(Debug)]
pub struct PanelFfn<'a> {
    pub original: &'a dyn Qwen3PackedFfnProvider,
    pub sources: &'a Qwen3BlockSources,
}

impl PanelFfn<'_> {
    fn view<'a>(
        &self,
        src: &'a Qwen3Matrix,
        m: PackedMatrix<'_>,
        rows: usize,
    ) -> Option<&'a OutputPanels> {
        let original = src.packed();
        if !src.panel.budget.as_ref()?.admits(rows)
            || !self.original.accepts_ordered_integer_projection(m, rows)
            || original.format != m.format
            || original.input_dim != m.input_dim
            || original.output_dim != m.output_dim
            || !std::ptr::eq(original.payload, m.payload)
        {
            return None;
        }
        src.panel.view(original)
    }
}
impl PanelFfn<'_> {
    pub fn select(&self, rows: usize) -> &dyn Qwen3PackedFfnProvider {
        let s = self.sources;
        if s.gate
            .panel
            .budget
            .as_ref()
            .is_some_and(|budget| budget.admits(rows))
            && [&s.gate, &s.up, &s.down].iter().all(|m| {
                self.original
                    .accepts_ordered_integer_projection(m.packed(), rows)
            })
        {
            self
        } else {
            self.original
        }
    }
}

impl Qwen3PackedFfnProvider for PanelFfn<'_> {
    fn provider_id(&self) -> &'static str {
        "lokai.qwen3.cpu.ordered-ffn-panels.v1"
    }
    fn project(&self, m: PackedMatrix<'_>, input: &[f32], rows: usize) -> Result<Vec<f32>, String> {
        if let Some(p) = self.view(&self.sources.down, m, rows) {
            let x = quantize_activations_q8(input, rows, m.input_dim).map_err(|e| e.to_string())?;
            if let Some(values) = p.project(&x) {
                self.sources.down.panel.hit();
                return Ok(values);
            }
        }
        self.original.project(m, input, rows)
    }
    fn project_pair(
        &self,
        a: PackedMatrix<'_>,
        b: PackedMatrix<'_>,
        input: &[f32],
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let gate = self.view(&self.sources.gate, a, rows);
        let up = self.view(&self.sources.up, b, rows);
        if let (Some(g), Some(u)) = (gate, up) {
            if a.input_dim == b.input_dim {
                let x =
                    quantize_activations_q8(input, rows, a.input_dim).map_err(|e| e.to_string())?;
                if rows == 1 {
                    if let Some(budget) = self
                        .sources
                        .gate
                        .panel
                        .budget
                        .as_ref()
                        .filter(|b| b.grouped)
                    {
                        if let Some([left, right]) = OutputPanels::project_group([g, u], &x) {
                            budget.grouped_hits.fetch_add(1, Ordering::Relaxed);
                            self.sources.gate.panel.hit();
                            self.sources.up.panel.hit();
                            return Ok((left, right));
                        }
                    }
                }
                if let (Some(left), Some(right)) = (g.project(&x), u.project(&x)) {
                    self.sources.gate.panel.hit();
                    self.sources.up.panel.hit();
                    return Ok((left, right));
                }
            }
        }
        self.original.project_pair(a, b, input, rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn attention_views_require_both_the_flag_and_space() {
        let mut b = PanelBudget::default();
        assert!(!b.attention_enabled());
        b.attention = true;
        assert!(!b.attention_enabled());
        b.limit = 1;
        assert!(b.attention_enabled());
        assert!(b.reserve(1));
        assert!(!b.reserve(1));
        assert_eq!(b.receipt()["attention_projections"], 0);
        assert_eq!(b.receipt()["grouped_dispatches"], 0);
    }

    #[test]
    fn wide_layout_requires_a_budget_and_explicit_opt_in() {
        let mut b = PanelBudget::default();
        assert!(!b.admits(1));
        b.limit = 96;
        assert!(b.admits(7));
        assert!(!b.admits(8));
        b.wide = true;
        assert!(!b.admits(0));
        assert!(b.admits(8));
        assert!(b.admits(382));
    }

    #[test]
    fn budget_never_wraps_or_overcommits() {
        let b = PanelBudget {
            limit: 96,
            ..PanelBudget::default()
        };
        assert!(b.reserve(64));
        assert!(!b.reserve(usize::MAX));
        assert!(!b.reserve(33));
        assert!(b.reserve(32));
        assert_eq!(b.receipt()["view_bytes"], 96);
    }
}
