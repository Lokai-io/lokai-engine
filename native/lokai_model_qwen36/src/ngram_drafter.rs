#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramPromptLookupConfig {
    pub minimum_match_tokens: usize,
    pub maximum_match_tokens: usize,
    pub maximum_draft_tokens: usize,
    pub minimum_draft_tokens: usize,
}

impl NgramPromptLookupConfig {
    pub const fn conservative_depth_four() -> Self {
        Self {
            minimum_match_tokens: 16,
            maximum_match_tokens: 24,
            maximum_draft_tokens: 3,
            minimum_draft_tokens: 2,
        }
    }

    pub fn validate(self) -> Result<Self, String> {
        if self.minimum_match_tokens == 0
            || self.maximum_match_tokens < self.minimum_match_tokens
            || self.maximum_draft_tokens == 0
            || self.maximum_draft_tokens > 7
            || self.minimum_draft_tokens == 0
            || self.minimum_draft_tokens > self.maximum_draft_tokens
        {
            return Err("qwen35_ngram_prompt_lookup_config_invalid".into());
        }
        Ok(self)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramPromptLookupProposal {
    pub draft_token_ids: Vec<u32>,
    pub matched_token_count: usize,
    pub source_start: usize,
}

/// Find a continuation already observed in the prompt or generated history.
/// The pending target token participates in the suffix without being copied
/// into history, so the proposal is allocation-free until a match is found.
pub fn propose_prompt_lookup_tokens(
    history: &[u32],
    pending_token_id: u32,
    config: NgramPromptLookupConfig,
) -> Result<Option<NgramPromptLookupProposal>, String> {
    let config = config.validate()?;
    let observed_len = history.len().saturating_add(1);
    let maximum_match = config.maximum_match_tokens.min(observed_len);
    if maximum_match < config.minimum_match_tokens {
        return Ok(None);
    }

    for matched_token_count in (config.minimum_match_tokens..=maximum_match).rev() {
        let suffix_start = observed_len - matched_token_count;
        if matched_token_count > history.len() {
            continue;
        }
        let latest_source_start = history.len() - matched_token_count;
        for source_start in (0..=latest_source_start).rev() {
            let source_end = source_start + matched_token_count;
            let available = history.len().saturating_sub(source_end);
            if available < config.minimum_draft_tokens {
                continue;
            }
            let matched = (0..matched_token_count).all(|offset| {
                let suffix_index = suffix_start + offset;
                let suffix_token = if suffix_index < history.len() {
                    history[suffix_index]
                } else {
                    pending_token_id
                };
                history[source_start + offset] == suffix_token
            });
            if !matched {
                continue;
            }
            let draft_count = available.min(config.maximum_draft_tokens);
            return Ok(Some(NgramPromptLookupProposal {
                draft_token_ids: history[source_end..source_end + draft_count].to_vec(),
                matched_token_count,
                source_start,
            }));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_suffix_reuses_observed_continuation() {
        let proposal = propose_prompt_lookup_tokens(
            &[1, 2, 3, 4, 1, 2, 3],
            4,
            NgramPromptLookupConfig {
                minimum_match_tokens: 3,
                maximum_match_tokens: 16,
                maximum_draft_tokens: 3,
                minimum_draft_tokens: 2,
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(proposal.matched_token_count, 4);
        assert_eq!(proposal.source_start, 0);
        assert_eq!(proposal.draft_token_ids, [1, 2, 3]);
    }

    #[test]
    fn most_recent_source_wins_for_equal_length_matches() {
        let config = NgramPromptLookupConfig {
            minimum_match_tokens: 2,
            maximum_match_tokens: 2,
            maximum_draft_tokens: 2,
            minimum_draft_tokens: 2,
        };
        let proposal = propose_prompt_lookup_tokens(&[7, 8, 1, 2, 7, 8, 3, 4, 7], 8, config)
            .unwrap()
            .unwrap();
        assert_eq!(proposal.source_start, 4);
        assert_eq!(proposal.draft_token_ids, [3, 4]);
    }

    #[test]
    fn continuation_shorter_than_minimum_is_not_proposed() {
        let config = NgramPromptLookupConfig {
            minimum_match_tokens: 2,
            maximum_match_tokens: 4,
            maximum_draft_tokens: 3,
            minimum_draft_tokens: 2,
        };
        assert_eq!(
            propose_prompt_lookup_tokens(&[1, 2, 1], 2, config).unwrap(),
            None
        );
    }

    #[test]
    fn invalid_configuration_fails_closed() {
        let config = NgramPromptLookupConfig {
            minimum_match_tokens: 0,
            maximum_match_tokens: 8,
            maximum_draft_tokens: 3,
            minimum_draft_tokens: 1,
        };
        assert_eq!(
            propose_prompt_lookup_tokens(&[1, 2, 3], 1, config).unwrap_err(),
            "qwen35_ngram_prompt_lookup_config_invalid"
        );
    }
}
