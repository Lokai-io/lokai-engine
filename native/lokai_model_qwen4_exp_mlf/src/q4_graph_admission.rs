pub(crate) fn linear_span_probe(
    requested: bool, graph_enabled: bool, direct_selected: bool,
    mixed_indexed: bool, span: usize, router_graph: bool,
) -> bool {
    requested && graph_enabled && direct_selected && !mixed_indexed && (1..=3).contains(&span) && !router_graph
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn diagnostic_admission_is_explicit_and_linear_spans_only() {
        for span in 1..=3 { assert!(linear_span_probe(true,true,true,false,span,false)); }
        assert!(!linear_span_probe(false,true,true,false,1,false));
        assert!(!linear_span_probe(true,false,true,false,1,false));
        assert!(!linear_span_probe(true,true,false,false,1,false));
        assert!(!linear_span_probe(true,true,true,true,1,false));
        assert!(!linear_span_probe(true,true,true,false,4,false));
        assert!(!linear_span_probe(true,true,true,false,1,true));
    }
}
