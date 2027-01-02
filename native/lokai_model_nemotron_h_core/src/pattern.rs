//! 42-layer Nemotron-H pattern: one char per layer.
//! M = Mamba2, * = attention, - = MLP.

use std::fmt;

/// A single layer kind identified by its character.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerKind {
    Mamba2,
    Attention,
    Mlp,
}

impl fmt::Display for LayerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LayerKind::Mamba2 => write!(f, "M"),
            LayerKind::Attention => write!(f, "*"),
            LayerKind::Mlp => write!(f, "-"),
        }
    }
}

impl LayerKind {
    pub fn from_char(c: char) -> Option<Self> {
        match c {
            'M' => Some(LayerKind::Mamba2),
            '*' => Some(LayerKind::Attention),
            '-' => Some(LayerKind::Mlp),
            _ => None,
        }
    }
}

/// The full 42-layer pattern as a typed vector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerPattern {
    pub layers: Vec<LayerKind>,
}

impl LayerPattern {
    pub fn len(&self) -> usize {
        self.layers.len()
    }
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

/// Parse a 42-character pattern string. Each char must be M, *, or -.
pub fn parse_pattern(s: &str) -> Result<LayerPattern, String> {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() != 42 {
        return Err(format!("expected 42 chars, got {}", chars.len()));
    }
    let mut layers = Vec::with_capacity(42);
    for (i, c) in chars.iter().enumerate() {
        match LayerKind::from_char(*c) {
            Some(k) => layers.push(k),
            None => return Err(format!("invalid char {:?} at position {}", c, i)),
        }
    }
    Ok(LayerPattern { layers })
}

/// The canonical 42-layer Nemotron-H pattern.
pub const CANONICAL_PATTERN: &str = "M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-";

/// Validate that a pattern matches the canonical 42-layer shape.
pub fn validate_pattern(p: &LayerPattern) -> Result<(), String> {
    if p.len() != 42 {
        return Err(format!("expected 42 layers, got {}", p.len()));
    }
    let canonical =
        parse_pattern(CANONICAL_PATTERN).map_err(|e| format!("canonical parse failed: {}", e))?;
    if p.layers != canonical.layers {
        return Err("pattern does not match canonical 42-layer Nemotron-H shape".into());
    }
    Ok(())
}
