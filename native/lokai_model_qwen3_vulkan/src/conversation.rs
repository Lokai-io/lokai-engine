//! One transaction across a prompt and its generated suffix, on either GPU layout.
use crate::{Result, Session, VOCAB};
use lokai_model_qwen36_session::{
    retained_work_input, work_session_contract, PreparedSessionTransition, Qwen35SessionLifecycle,
};
use lokai_prefill_engine::context_bounded_generation_steps;
use std::time::Instant;

pub struct Conversation {
    session: Session,
    lifecycle: Qwen35SessionLifecycle,
}

pub struct Turn {
    pub tokens: Vec<u32>,
    pub prompt: usize,
    pub prompt_tiles: usize,
    pub last_tile_rows: usize,
    pub last_graph_width: usize,
    pub rows_before: usize,
    pub rows_after: usize,
    pub committed_rows: usize,
    pub carried: bool,
    pub same_response: bool,
    pub prompt_us: u64,
    pub decode_us: u64,
    pub stopped: bool,
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub enum TokenDecision {
    Continue,
    Accept,
    Reject,
}

pub enum Progress<'a> {
    Prompt {
        completed: usize,
        total: usize,
    },
    Generated {
        ids: &'a [u32],
        terminal: bool,
        last: bool,
    },
}

struct Prepared {
    owner: Qwen35SessionLifecycle,
    transition: PreparedSessionTransition,
    input: Vec<u32>,
    same_response: bool,
}

impl Prepared {
    fn new(
        current: &Qwen35SessionLifecycle,
        physical: usize,
        contract: &[u8],
        tokens: &[u32],
    ) -> Result<Self> {
        if current.cache_rows() != physical as u64 {
            return Err("Vulkan retained rows differ from conversation".into());
        }
        let request = work_session_contract(contract)?;
        let owner = if current.owner_rearm_required(&request)? {
            Qwen35SessionLifecycle::new()
        } else {
            current.clone()
        };
        let transition = owner.prepare(&request.after_owner_rearm())?;
        let (input, same_response) = retained_work_input(contract, &transition, tokens)?;
        if input.iter().any(|&id| id as usize >= VOCAB) {
            return Err("prompt token outside vocabulary".into());
        }
        Ok(Self {
            owner,
            transition,
            input,
            same_response,
        })
    }
}

impl Conversation {
    pub fn new(session: Session) -> Result<Self> {
        if session.retained() != 0 {
            return Err("expected a fresh Vulkan session".into());
        }
        Ok(Self {
            session,
            lifecycle: Qwen35SessionLifecycle::new(),
        })
    }

    pub fn session(&self) -> &Session {
        &self.session
    }

    pub fn active(&self) -> Option<(&str, u64)> {
        self.lifecycle
            .conversation()
            .map(|s| (s.session_id.as_str(), s.iteration))
    }

    /// Reject an invalid request before touching the physical KV. After writes
    /// begin, failed appends preserve the old prefix; failed starts cannot.
    pub fn execute(
        &mut self,
        contract: &[u8],
        input: &[u32],
        maximum_steps: usize,
        adaptive: bool,
        observe: impl FnMut(Progress<'_>) -> Result<()>,
    ) -> Result<Turn> {
        self.execute_controlled(
            contract,
            input,
            maximum_steps,
            adaptive,
            observe,
            |_, terminal| {
                if terminal {
                    TokenDecision::Accept
                } else {
                    TokenDecision::Continue
                }
            },
        )
    }

    /// An accepted stop must also be a model terminator. Rejected suffixes are
    /// never installed as a new conversation parent, even when a token is valid.
    pub fn execute_controlled(
        &mut self,
        contract: &[u8],
        input: &[u32],
        maximum_steps: usize,
        adaptive: bool,
        mut observe: impl FnMut(Progress<'_>) -> Result<()>,
        mut decide: impl FnMut(u32, bool) -> TokenDecision,
    ) -> Result<Turn> {
        let mut plan = Prepared::new(&self.lifecycle, self.session.retained(), contract, input)?;
        let before = plan.transition.cache_rows_before as usize;
        let steps = context_bounded_generation_steps(
            before,
            plan.input.len(),
            self.session.capacity(),
            maximum_steps,
            adaptive,
        )?;
        self.session.retain_prefix(before)?;
        if !plan.transition.continuation_append {
            self.lifecycle = Qwen35SessionLifecycle::new();
        }
        let result = self
            .run(&plan, steps, &mut observe, &mut decide)
            .and_then(|mut turn| {
                if turn.stopped {
                    let last = *turn.tokens.last().ok_or("empty Vulkan result")?;
                    plan.owner
                        .commit(&plan.transition, turn.rows_after as u64, last)?;
                    self.lifecycle = plan.owner;
                    turn.committed_rows = turn.rows_after;
                }
                Ok(turn)
            });
        if !result.as_ref().is_ok_and(|turn| turn.stopped) {
            self.session.retain_prefix(before)?;
        }
        result
    }

    fn run(
        &mut self,
        plan: &Prepared,
        steps: usize,
        observe: &mut impl FnMut(Progress<'_>) -> Result<()>,
        decide: &mut impl FnMut(u32, bool) -> TokenDecision,
    ) -> Result<Turn> {
        let start = Instant::now();
        let chat = &mut self.session;
        let rows_before = chat.retained();
        let prompt = plan.input.len();
        let prompt_tiles = prompt.div_ceil(chat.tile());
        let last_tile_rows = prompt - (prompt_tiles - 1) * chat.tile();
        let mut token = 0;
        for (i, chunk) in plan.input.chunks(chat.tile()).enumerate() {
            if i + 1 < prompt_tiles {
                chat.append(chunk)?;
            } else {
                token = chat.predict(chunk)?;
            }
            observe(Progress::Prompt {
                completed: chat.retained() - rows_before,
                total: prompt,
            })?;
        }
        let prompt_us = start.elapsed().as_micros() as u64;
        let mut tokens = Vec::new();
        let stopped = loop {
            tokens.push(token);
            let terminal = chat.stop_tokens().contains(&token);
            let decision = decide(token, terminal);
            if decision == TokenDecision::Accept && !terminal {
                return Err("cannot commit a non-terminal Vulkan token".into());
            }
            let last = decision != TokenDecision::Continue || tokens.len() == steps;
            observe(Progress::Generated {
                ids: &tokens,
                terminal,
                last,
            })?;
            if last {
                break decision == TokenDecision::Accept;
            }
            token = chat.predict(&[token])?;
        };
        let decode_us = start.elapsed().as_micros() as u64 - prompt_us;
        let rows_after = chat.retained();
        if rows_after != rows_before + prompt + tokens.len() - 1 {
            return Err("Vulkan turn row mismatch".into());
        }
        Ok(Turn {
            tokens,
            prompt,
            prompt_tiles,
            last_tile_rows,
            last_graph_width: chat.prediction_width(last_tile_rows)?,
            rows_before,
            rows_after,
            committed_rows: rows_before,
            carried: plan.transition.pending_token.is_some(),
            same_response: plan.same_response,
            prompt_us,
            decode_us,
            stopped,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn work(id: &str, iteration: u64, scope: &str) -> Vec<u8> {
        serde_json::to_vec(&json!({"harness_session":{
            "schema_version":lokai_model_qwen36_session::QWEN35_HYBRID_SESSION_SCHEMA_V1,
            "enabled":true, "mode":if iteration==1 {"start"} else {"append"},
            "reset":iteration==1, "session_id":id, "iteration":iteration, "continuation_scope":scope
        }}))
        .unwrap()
    }

    #[test]
    fn append_requires_exact_parent_and_injects_actual_terminal_once() {
        let mut cold =
            Prepared::new(&Default::default(), 0, &work("example1", 1, ""), &[34]).unwrap();
        cold.owner.commit(&cold.transition, 3, 567).unwrap();
        let before = &cold.owner;
        assert!(Prepared::new(before, 3, &work("example2", 2, ""), &[98]).is_err());
        assert!(Prepared::new(before, 3, &work("example1", 3, ""), &[98]).is_err());
        assert!(Prepared::new(before, 1, &work("example1", 2, ""), &[98]).is_err());
        assert!(Prepared::new(before, 3, &work("example1", 2, ""), &[VOCAB as u32]).is_err());
        let next = Prepared::new(before, 3, &work("example1", 2, ""), &[98, 54]).unwrap();
        assert_eq!(next.input, [567, 98, 54]);
        let resume = Prepared::new(
            before,
            3,
            &work("example1", 2, "same_response_parent"),
            &[98],
        )
        .unwrap();
        assert_eq!(resume.input, [567]);
        let fresh = Prepared::new(before, 3, &work("example2", 1, ""), &[98]).unwrap();
        assert_eq!(fresh.input, [98]);
        assert_eq!(fresh.transition.cache_rows_before, 0);
        assert_eq!(before.pending_token(), Some(567));
    }
}
