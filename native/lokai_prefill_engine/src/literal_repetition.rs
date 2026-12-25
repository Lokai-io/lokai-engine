//! A literal numeric span is not evidence of repetitive natural-language reasoning.

use serde_json::Value;

#[derive(Clone, Debug, Default)]
pub struct LiteralRepetitionWindow {
    start: usize,
    numeric_observations: usize,
}

impl LiteralRepetitionWindow {
    pub fn observe_numeric(&mut self, current: usize, length: usize, numeric_ids: &[usize]) -> bool {
        if numeric_ids.binary_search(&current).is_err() {
            return false;
        }
        self.start = length;
        self.numeric_observations = self.numeric_observations.saturating_add(1);
        true
    }

    pub fn start(&self) -> usize { self.start }

    pub fn as_json(&self) -> Value {
        serde_json::json!({
            "policy": "tokenizer_numeric_literal_boundaries_v1",
            "numeric_token_observations": self.numeric_observations,
            "linguistic_window_start": self.start,
            "resource_and_control_checks_exempted": false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeric_boundaries_do_not_drop_actual_tokens_or_extend_resource_authority() {
        let mut window = LiteralRepetitionWindow::default();
        for n in 1..=64 { assert!(window.observe_numeric(15, n, &[15])); }
        assert_eq!(window.start(), 64);
        assert!(!window.observe_numeric(100, 65, &[15]));
        assert_eq!(window.as_json()["numeric_token_observations"], 64);
        assert_eq!(window.as_json()["resource_and_control_checks_exempted"], false);
    }
}
