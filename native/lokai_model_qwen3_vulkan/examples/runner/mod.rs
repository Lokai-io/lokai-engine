//! End-to-end host comparison. Never installs or admits a product route.
use lokai_model_qwen3_vulkan::{
    verified::open_pack, Conversation, History, Plan, Progress, Session,
};
use lokai_tokenizer::StreamingTokenDecoder;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::{BufRead, Write};
use std::{env, fs, path::Path, time::Instant};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Prompt = fn(&str, &str, bool) -> std::result::Result<Vec<u32>, String>;

fn emit(out: &mut impl Write, event: &Value) -> Result<()> {
    serde_json::to_writer(&mut *out, event)?;
    out.write_all(b"\n")?;
    out.flush()?;
    Ok(())
}

fn answer(
    chat: &mut Conversation,
    tokenizer: &str,
    ids: &[u32],
    fresh_id: Option<u64>,
    mut publish: impl FnMut(&str) -> Result<()>,
) -> Result<Value> {
    let (session_id, iteration) = if let Some(id) = fresh_id {
        (format!("local_turn_{id}"), 1)
    } else {
        let (id, previous) = chat.active().ok_or("missing active conversation")?;
        (
            id.to_owned(),
            previous.checked_add(1).ok_or("turn overflow")?,
        )
    };
    let contract = serde_json::to_vec(&json!({"harness_session":{
        "schema_version":lokai_model_qwen36_session::QWEN35_HYBRID_SESSION_SCHEMA_V1,
        "enabled":true,"session_id":session_id,"iteration":iteration,
        "mode":if fresh_id.is_some() {"start"} else {"append"},"reset":fresh_id.is_some()
    }}))?;
    let mut decoder = StreamingTokenDecoder::new(tokenizer)?;
    let mut text = String::new();
    let mut sent = 0;
    let mut last = Instant::now();
    let maximum_steps = chat.session().capacity();
    let turn = chat.execute(&contract, ids, maximum_steps, true, |event| {
        if let Progress::Generated {
            ids,
            terminal,
            last: done,
        } = event
        {
            if !terminal {
                text.push_str(&decoder.push(&ids[ids.len() - 1..])?);
            }
            if sent < text.len() && (done || sent == 0 || last.elapsed().as_millis() >= 80) {
                publish(&text[sent..])?;
                sent = text.len();
                last = Instant::now();
            }
        }
        Ok(())
    })?;
    let mut digest = Sha256::new();
    for token in &turn.tokens {
        digest.update(token.to_le_bytes());
    }
    let devices = if chat.session().receipt().get("second_segment").is_some() {
        2
    } else {
        1
    };
    let steps = turn.tokens.len();
    Ok(json!({
        "phase":"finished","reason":if turn.stopped {"stop_token"} else {"context_full"},
        "prompt":turn.prompt,"prompt_tiles":turn.prompt_tiles,"prompt_submits":turn.prompt_tiles * devices,
        "last_tile_rows":turn.last_tile_rows,"last_graph_width":turn.last_graph_width,
        "last_graph_splits":if turn.last_graph_width == 1 { &chat.session().receipt()["single_row_splits"] } else { &chat.session().receipt()["splits"] },
        "reused":turn.rows_before,"retained":turn.rows_after,"committed_rows":turn.committed_rows,
        "carried_terminal":turn.carried,"iteration":iteration,"last_token":turn.tokens.last(),
        "prefill_us":turn.prompt_us,"decode_us":turn.decode_us,"elapsed_us":turn.prompt_us+turn.decode_us,"steps":steps,
        "pp_tps":turn.prompt as f64 * 1e6 / turn.prompt_us.max(1) as f64,
        "decode_tps":(steps - 1) as f64 * 1e6 / turn.decode_us.max(1) as f64,
        "output_ids_sha256":format!("{:x}",digest.finalize()),"text":text
    }))
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    id: u64,
    after: u64,
    message: String,
}

#[derive(Default)]
struct Cursor {
    last_id: u64,
    active: u64,
}

impl Cursor {
    fn parse(&self, line: &str) -> std::result::Result<Request, &'static str> {
        let request: Request = serde_json::from_str(line).map_err(|_| "invalid_request")?;
        if request.id <= self.last_id {
            return Err("id_not_increasing");
        }
        if request.after != 0 && request.after != self.active {
            return Err("wrong_conversation");
        }
        if request.message.trim().is_empty() {
            return Err("empty_message");
        }
        Ok(request)
    }

    fn finish(&mut self, request: &Request, stopped: bool) {
        self.last_id = request.id;
        // A failed append can roll back. A new turn overwrote the old history.
        self.active = if stopped { request.id } else { request.after };
    }
}

fn write_text(out: &mut impl Write, text: &str) -> Result<()> {
    for c in text.chars() {
        if !c.is_control() || matches!(c, '\n' | '\t') {
            write!(out, "{c}")?;
        }
    }
    out.flush()?;
    Ok(())
}

fn console_event(out: &mut impl Write, event: &Value) -> Result<()> {
    match event["phase"].as_str() {
        Some("loaded") => {
            write!(out, "Lokai | Qwen3 4B | Vulkan on ")?;
            for (i, segment) in std::iter::once(event)
                .chain(event.get("second_segment"))
                .enumerate()
            {
                if i > 0 {
                    write!(out, " + ")?;
                }
                write_text(
                    out,
                    segment["arena"]["device"]
                        .as_str()
                        .ok_or("missing device name")?,
                )?;
            }
            writeln!(
                out,
                "\nLocal text only. Ready in {:.1}s. Room for {} tokens (model limit: {}).",
                event["ready_ms"].as_f64().ok_or("missing load time")? / 1000.0,
                event["context_rows"],
                event["model_context_rows"]
            )?;
            writeln!(
                out,
                "Ask a question, /new to start over, or /quit to close."
            )?;
        }
        Some("text") => write_text(out, event["delta"].as_str().ok_or("missing text")?)?,
        Some("finished") => {
            writeln!(out)?;
            if event["reason"] != "stop_token" {
                writeln!(out, "Incomplete: out of room. This reply was not saved. Try /new or a shorter question.")?;
            }
            writeln!(
                out,
                "Read {} at {:.1} tokens/s | Wrote {} at {:.1} steps/s | Reused {} | Kept {}",
                event["prompt"],
                event["pp_tps"].as_f64().unwrap_or_default(),
                event["steps"],
                event["decode_tps"].as_f64().unwrap_or_default(),
                event["reused"],
                event["committed_rows"]
            )?;
        }
        Some("rejected") if event["reason"] == "insufficient_context" => {
            writeln!(
                out,
                "Need {} tokens, {} available. Try /new or a shorter question.",
                event["prompt"], event["available"]
            )?;
        }
        Some("rejected") => writeln!(out, "I couldn't read that question. Try rephrasing it.")?,
        _ => return Err("unknown chat event".into()),
    }
    out.flush()?;
    Ok(())
}

fn interactive_event(out: &mut impl Write, console: bool, event: &Value) -> Result<()> {
    if console {
        console_event(out, event)
    } else {
        emit(out, event)
    }
}

fn interactive(
    chat: &mut Conversation,
    tokenizer: &str,
    encode: Prompt,
    input: impl BufRead,
    out: &mut impl Write,
    console: bool,
) -> Result<()> {
    let mut cursor = Cursor::default();
    let mut lines = input.lines();
    loop {
        if console {
            write!(out, "\nYou: ")?;
            out.flush()?;
        }
        let Some(line) = lines.next() else { break };
        let line = line?;
        let started = Instant::now();
        let request = if console {
            match line.trim() {
                "" => continue,
                "/quit" => break,
                "/new" => {
                    cursor.active = 0;
                    writeln!(out, "Next message starts a new conversation.")?;
                    continue;
                }
                _ => Request {
                    id: cursor.last_id.checked_add(1).ok_or("turn overflow")?,
                    after: cursor.active,
                    message: line,
                },
            }
        } else {
            match cursor.parse(&line) {
                Ok(request) => request,
                Err(reason) => {
                    interactive_event(
                        out,
                        console,
                        &json!({"phase":"rejected", "reason":reason, "active":cursor.active}),
                    )?;
                    continue;
                }
            }
        };
        let id = request.id;
        let base = if request.after == 0 {
            0
        } else {
            chat.session().retained()
        };
        let ids = match encode(tokenizer, &request.message, base != 0) {
            Ok(ids) if !ids.is_empty() => ids,
            _ => {
                interactive_event(
                    out,
                    console,
                    &json!({"phase":"rejected","reason":"encoding_failed","id":id,"active":cursor.active}),
                )?;
                continue;
            }
        };
        // Do not destroy the previous conversation if a new prompt cannot fit.
        let prompt = ids.len() + usize::from(base != 0);
        let available = chat.session().capacity() - base;
        if prompt > available {
            interactive_event(
                out,
                console,
                &json!({"phase":"rejected","reason":"insufficient_context","id":id,"active":cursor.active,
                "prompt":prompt,"available":available}),
            )?;
            continue;
        }
        if console {
            write!(out, "Lokai: ")?;
            out.flush()?;
        }
        let mut first_text_us = None;
        let mut result = answer(chat, tokenizer, &ids, (base == 0).then_some(id), |delta| {
            first_text_us.get_or_insert_with(|| started.elapsed().as_micros());
            interactive_event(out, console, &json!({"phase":"text","id":id,"delta":delta}))
        })?;
        let stopped = result["reason"] == "stop_token";
        cursor.finish(&request, stopped);
        result["id"] = json!(id);
        result["active"] = json!(cursor.active);
        result["first_text_us"] = json!(first_text_us);
        result["request_us"] = json!(started.elapsed().as_micros());
        interactive_event(out, console, &result)?;
    }
    Ok(())
}

fn sessions(args: &[String], input: impl std::io::Read) -> Result<Vec<Vec<String>>> {
    let groups = match args {
        [flag] if flag == "--sessions" => serde_json::from_reader(input)?,
        [flag] if flag == "--stdin" => vec![serde_json::from_reader(input)?],
        _ => vec![args.to_vec()],
    };
    if groups.is_empty()
        || groups
            .iter()
            .any(|group| group.is_empty() || group.iter().any(|q| q.trim().is_empty()))
    {
        return Err("provide at least one nonempty turn per conversation".into());
    }
    Ok(groups)
}

fn graph_option(name: &str) -> Result<Option<usize>> {
    match env::var(name) {
        Ok(s) => Ok(Some(s.parse().map_err(|_| format!("invalid {name}"))?)),
        Err(env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

pub fn run(encode: Prompt, template: &str) -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() < 7 {
        return Err("usage: vulkan_chat PACK MANIFEST LOCAL_MIB KV_ROWS AUTO_OR_DEVICE_KV_LAYERS TILE {QUESTION [FOLLOWUP ...] | --stdin | --sessions | --interactive | --chat}".into());
    }
    let root = Path::new(&args[0]).canonicalize()?;
    let console = args[6] == "--chat";
    let live = args[6] == "--interactive" || console;
    let conversations = if live {
        if args.len() != 7 {
            return Err("provide the live chat option without positional questions".into());
        }
        Vec::new()
    } else {
        sessions(&args[6..], std::io::stdin().lock())?
    };
    let budget = args[2]
        .parse::<u64>()?
        .checked_mul(1 << 20)
        .ok_or("invalid budget")?;
    let capacity = args[3].parse::<usize>()?;
    let layers = if args[4] == "auto" {
        None
    } else {
        Some(args[4].parse::<usize>()?)
    };
    let tile = args[5].parse::<usize>()?;
    let splits = graph_option("LOKAI_TEST_VK_SPLITS")?.unwrap_or(4);
    let system_mib = env::var("LOKAI_TEST_VK_SYSTEM_MIB")
        .unwrap_or_else(|_| "64".into())
        .parse::<u64>()?;
    let plan = Plan {
        local_bytes: budget,
        system_bytes: system_mib.checked_mul(1 << 20).ok_or("overflow")?,
        capacity,
        device_layers: layers,
        system_weight_layers: env::var("LOKAI_TEST_VK_SYSTEM_WEIGHT_LAYERS")
            .unwrap_or_else(|_| "0".into())
            .parse()?,
        tile,
        splits,
        tail_tile: graph_option("LOKAI_TEST_VK_TAIL_TILE")?,
        single_row_splits: graph_option("LOKAI_TEST_VK_SINGLE_ROW_SPLITS")?,
        history: match env::var("LOKAI_TEST_VK_HISTORY").as_deref() {
            Ok("f16") => History::PagedF16,
            Ok("q8") => History::PagedQ8,
            Ok("recent") => History::RecentF16,
            Ok("f32") => History::PagedF32,
            Ok("linear") => History::LinearF32,
            Err(env::VarError::NotPresent) => History::LinearF32,
            _ => {
                return Err(
                    "choose linear, f32, f16, q8 or recent for LOKAI_TEST_VK_HISTORY".into(),
                )
            }
        },
    };
    let start = Instant::now();
    let available = std::thread::available_parallelism().map_or(1, |n| n.get());
    let workers = match env::var("LOKAI_TEST_VK_VERIFY_THREADS") {
        Ok(raw) => raw.parse::<usize>()?.min(available),
        Err(env::VarError::NotPresent) => available.min(4),
        Err(e) => return Err(e.into()),
    };
    let (pack, model_id) = open_pack(&root, fs::read(&args[1])?, workers)?;
    let verified_ms = start.elapsed().as_millis();
    if env::var_os("LOKAI_TEST_VK_CHECK").is_some() {
        println!("{}", plan.check(&pack)?);
        return Ok(());
    }
    let chat = if env::var_os("LOKAI_TEST_VK_SECOND_DEVICE").is_some() {
        let second_mib = env::var("LOKAI_TEST_VK_SECOND_MIB")?.parse::<u64>()?;
        let first = env::var("LOKAI_VULKAN_DEVICE_NAME")?;
        let second = env::var("LOKAI_TEST_VK_SECOND_DEVICE")?;
        let bytes = second_mib
            .checked_mul(1 << 20)
            .ok_or("second memory budget overflow")?;
        match env::var("LOKAI_TEST_VK_CUT") {
            Err(env::VarError::NotPresent) => {
                Session::open_split_fit(&pack, plan, &first, &second, bytes, plan.system_bytes)?
            }
            Ok(cut) => Session::open_split(
                &pack,
                plan,
                &first,
                &second,
                cut.parse()?,
                bytes,
                plan.system_bytes,
            )?,
            Err(e) => return Err(e.into()),
        }
    } else {
        Session::open(&pack, plan)?
    };
    drop(pack);
    let mut receipt = chat.receipt().clone();
    receipt["model_id"] = model_id;
    receipt["prompt_template"] = json!(template);
    receipt["verified_ms"] = json!(verified_ms);
    receipt["verification_threads"] = json!(workers);
    if live {
        receipt["protocol"] = json!(if console {
            "terminal"
        } else {
            "lokai.local-chat.lines.v1"
        });
    } else {
        receipt["conversation_count"] = json!(conversations.len());
    }
    let mut chat = Conversation::new(chat)?;
    let tokenizer = root.join("tokenizer.json");
    let tokenizer = tokenizer.to_str().ok_or("tokenizer path")?;
    let mut out = std::io::stdout().lock();
    if live {
        StreamingTokenDecoder::new(tokenizer)?;
        receipt["ready_ms"] = json!(start.elapsed().as_millis());
        interactive_event(&mut out, console, &receipt)?;
        return interactive(
            &mut chat,
            tokenizer,
            encode,
            std::io::stdin().lock(),
            &mut out,
            console,
        );
    }
    emit(&mut out, &receipt)?;
    for (index, questions) in conversations.iter().enumerate() {
        for (turn, question) in questions.iter().enumerate() {
            let ids = encode(tokenizer, question, turn != 0)?;
            let start = (turn == 0).then_some(index as u64 + 1);
            let result = answer(&mut chat, tokenizer, &ids, start, |_| Ok(()))?;
            emit(&mut out, &result)?;
            if result["reason"] != "stop_token" {
                return Err("context exhausted before natural stop".into());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn human_chat_renders_only_text_and_distinguishes_uncommitted_work() {
        let mut out = Vec::new();
        console_event(
            &mut out,
            &json!({"phase":"text","delta":"a\u{1b}[2Jb\n\tc\r"}),
        )
        .unwrap();
        assert_eq!(out, b"a[2Jb\n\tc");
        out.clear();
        console_event(&mut out, &json!({"phase":"finished","reason":"context_full",
            "prompt":41, "pp_tps":34.5, "steps":28, "decode_tps":12.0, "reused":49, "committed_rows":49,
            "text":"should not be repeated"})).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("Incomplete"));
        assert!(text.contains("Reused 49 | Kept 49"));
        assert!(!text.contains("repeated"));
    }

    #[test]
    fn one_outstanding_conversation_with_explicit_reuse_and_reset() {
        let mut cursor = Cursor::default();
        let first = r#"{"id":1,"after":0,"message":"hello"}"#;
        let next = r#"{"id":2,"after":1,"message":"more\nthanks"}"#;
        assert_eq!(cursor.parse(next).err(), Some("wrong_conversation"));
        cursor.finish(&cursor.parse(first).unwrap(), true);
        assert_eq!(cursor.parse(first).err(), Some("id_not_increasing"));
        let request = cursor.parse(next).unwrap();
        assert_eq!(request.message, "more\nthanks");
        cursor.finish(&request, false);
        assert_eq!((cursor.last_id, cursor.active), (2, 1));
        assert_eq!(cursor.parse(next).err(), Some("id_not_increasing"));
        cursor.finish(
            &cursor
                .parse(r#"{"id":3,"after":1,"message":"again"}"#)
                .unwrap(),
            true,
        );
        assert_eq!(cursor.active, 3);
        let stale = r#"{"id":4,"after":1,"message":"bad"}"#;
        assert_eq!(cursor.parse(stale).err(), Some("wrong_conversation"));
        cursor.finish(
            &cursor
                .parse(r#"{"id":4,"after":0,"message":"clear"}"#)
                .unwrap(),
            false,
        );
        assert_eq!(cursor.active, 0);
    }

    #[test]
    fn bad_frames_do_not_replace_history() {
        let cursor = Cursor {
            last_id: 1,
            active: 1,
        };
        for raw in [
            r#"{}"#,
            r#"{"id":2,"after":1,"message":"   "}"#,
            r#"{"id":2,"after":1,"message":"hey","after":0}"#,
            r#"{"id":2,"after":1,"message":"hey","extra":1}"#,
            r#"{"id":2,"message":"hi"}"#,
            r#"{"id":2,"after":-1,"message":"hi"}"#,
            r#"{"id":2,"after":1,"message":"hi"}{}"#,
        ] {
            assert!(cursor.parse(raw).is_err(), "{raw}");
        }
        assert_eq!(cursor.active, 1);
        let mut buffer = Vec::new();
        emit(&mut buffer, &json!({"delta":"a\nb"})).unwrap();
        assert_eq!(buffer, b"{\"delta\":\"a\\nb\"}\n");
    }

    #[test]
    fn conversations_must_be_nonempty_and_explicitly_separated() {
        let mode = ["--sessions".to_string()];
        let groups = sessions(&mode, &br#"[["one","two"],["three"]]"#[..]).unwrap();
        assert_eq!(groups[0], ["one", "two"]);
        assert_eq!(groups[1], ["three"]);
        for invalid in ["[]", "[[]]", r#"[["one"],["  "]]"#, r#"["one","two"]"#] {
            assert!(sessions(&mode, invalid.as_bytes()).is_err());
        }
        let old = sessions(&["--stdin".into()], &br#"["one","two"]"#[..]).unwrap();
        assert_eq!(old, [groups[0].clone()]);
        assert_eq!(sessions(&old[0], std::io::empty()).unwrap(), old);
    }
}
