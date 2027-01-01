//! Standalone text sessions built on the public engine. Not a workspace binding.
mod device;
#[path = "../../native/lokai_model_qwen3_vulkan/examples/runner/template.rs"]
mod template;

use lokai_model_qwen3_cpu_module::{Qwen3CpuModelSession as Cpu, Qwen3CpuProjectionMode as Mode};
use lokai_model_qwen3_vulkan::{
    verified::{open_pack, Q4_ID, Q8_ID},
    History, Qwen3SourcePack, Session,
};
use lokai_tokenizer::StreamingTokenDecoder;
use std::{
    env, fs,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
enum Engine {
    Vulkan(Box<Session>),
    Cpu(Box<Cpu>),
}

fn cpu_mode() -> Mode {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        return Mode::Avx2ClassicInteger;
    }
    #[cfg(target_arch = "aarch64")]
    return Mode::NeonClassicInteger;
    #[allow(unreachable_code)]
    Mode::Auto
}

impl Engine {
    fn open(
        pack: Qwen3SourcePack,
        q4: bool,
        rows: usize,
        requested: &str,
        gpu_limit: Option<u64>,
        history: History,
    ) -> Result<Self> {
        if requested != "cpu" {
            let mut cards = match device::inventory() {
                Ok(c) => c,
                Err(e) if requested == "auto" => {
                    eprintln!("Vulkan unavailable: {e}");
                    vec![]
                }
                Err(e) => return Err(e),
            };
            if let Some(limit) = gpu_limit {
                for card in &mut cards {
                    card.budget = card.budget.min(limit);
                }
            }
            for route in device::routes(&cards, q4, rows, requested, history) {
                let first = &route.first.name;
                let trial = match route.second {
                    Some(b) => Session::open_split_fit(
                        &pack,
                        route.plan,
                        first,
                        &b.name,
                        b.budget,
                        route.plan.system_bytes,
                    ),
                    None => Session::open_on(&pack, route.plan, Some(first)),
                };
                match trial {
                    Ok(gpu) => {
                        eprint!("Vulkan: {first}");
                        if let Some(b) = route.second {
                            eprint!(
                                " + {} (split after layer {})",
                                b.name,
                                gpu.receipt()["split_after_layers"]
                            );
                        } else {
                            let stats = gpu.receipt();
                            if let (Some(layers), Some(device)) = (
                                stats["layer_span"][1].as_u64(),
                                stats["kv_device_layers"].as_u64(),
                            ) {
                                eprint!(" | History: {device}/{layers} layers on GPU");
                                if device < layers {
                                    eprint!(
                                        ", {} in system RAM (slower at long context)",
                                        layers - device
                                    );
                                }
                            }
                        }
                        eprintln!(
                            " | {}",
                            gpu.receipt()["kv_storage"].as_str().unwrap_or("unknown")
                        );
                        return Ok(Self::Vulkan(Box::new(gpu)));
                    }
                    Err(e) => eprintln!("Could not open Vulkan session on {first}: {e}"),
                }
            }
            if requested != "auto" {
                return Err("No matching Vulkan route fits. Try auto or cpu.".into());
            }
            eprintln!("No suitable dedicated Vulkan route opened. Using the same model on CPU.");
        }
        let mode = cpu_mode();
        let rows = if rows == 0 {
            pack.role_plan().geometry.context_length
        } else {
            rows
        };
        let cpu = Cpu::open(Arc::new(pack), mode, rows)?;
        eprintln!("CPU: {}", mode.id());
        Ok(Self::Cpu(Box::new(cpu)))
    }

    fn rows(&self) -> usize {
        match self {
            Self::Vulkan(g) => g.retained(),
            Self::Cpu(c) => c.cache_rows(),
        }
    }
    fn rewind(&mut self, n: usize) -> Result<()> {
        match self {
            Self::Vulkan(g) => g.retain_prefix(n)?,
            Self::Cpu(c) => c.retain_prefix(n)?,
        }
        Ok(())
    }
    fn predict(&mut self, ids: &[u32]) -> Result<u32> {
        match self {
            Self::Vulkan(g) => {
                let mut pieces = ids.chunks(g.tile());
                let last = pieces.next_back().ok_or("empty input")?;
                for chunk in pieces {
                    g.append(chunk)?;
                }
                g.predict(last)
            }
            Self::Cpu(c) => {
                let (result, _) = lokai_runtime_cpu_pool::install_with_engine_pool(
                    || -> std::result::Result<u32, String> {
                        let (id, bad) = if let [id] = ids {
                            let r = c.execute_token(*id, 1)?;
                            (r.selected_token_id, r.topk.nonfinite_count)
                        } else {
                            let mut pieces = ids.chunks(64);
                            let last = pieces.next_back().ok_or("empty prompt")?;
                            for chunk in pieces {
                                c.append_prompt_blockwise(chunk)?;
                            }
                            let r = c.execute_prompt_blockwise(last, 1)?;
                            (r.selected_token_id, r.topk.nonfinite_count)
                        };
                        if bad != 0 {
                            return Err("nonfinite output".into());
                        }
                        Ok(id)
                    },
                )?;
                Ok(result?)
            }
        }
    }
}

fn folder(root: &Path, id: &str) -> Option<PathBuf> {
    [
        "public_runtime/weights/packs/active",
        "weights/packs/active",
        "",
    ]
    .iter()
    .map(|s| root.join(s).join(id))
    .chain(std::iter::once(root.to_path_buf()))
    .find(|p| p.join("tensor_map.json").is_file())
}

fn identity(root: &Path, id: &str, edition: &str) -> Result<PathBuf> {
    let filename = format!("{}.mlf_pack_identity.json", id);
    let exe = env::current_exe()?;
    let home = exe.parent().ok_or("missing program folder")?;
    [
        home.join(format!("{edition}.json")),
        root.join(format!("{edition}.json")),
        root.join("public_runtime/runtime_bindings/identities")
            .join(&filename),
        root.join("runtime_bindings/identities").join(&filename),
    ]
    .into_iter()
    .find(|p| p.is_file())
    .ok_or_else(|| {
        format!("Keep {edition}.json next to the program or in the model folder.").into()
    })
}

fn ask(label: &str) -> Result<String> {
    eprint!("{label}");
    let mut answer = String::new();
    if io::stdin().read_line(&mut answer)? == 0 {
        return Err("No folder selected.".into());
    }
    Ok(answer.trim().trim_matches('"').to_owned())
}

fn run() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let folder_arg = args.next();
    let interactive = folder_arg.is_none();
    let input = match folder_arg {
        Some(arg) => arg,
        None => {
            eprintln!("Lokai | Qwen3 4B | Local text only\nExtract the model ZIP first, or use the folder where Lokai installed your model.");
            let path = ask("Model folder: ")?;
            if path.is_empty() {
                return Err("No folder selected.".into());
            }
            path.into()
        }
    };
    if input == "--help" {
        eprintln!("Usage: lokai-qwen3 FOLDER [q4|q8] [auto|cpu|vulkan|DEVICE] [CONTEXT] [GPU_MIB]\nChoose the extracted model folder or your app folder. Use --devices to list Vulkan cards.\nAn explicit context can place history in system RAM on dedicated GPUs. GPU_MIB lowers the per-card memory budget.\nExperimental Vulkan history: 8192:recent keeps recent pages at 16 bits and older pages at 8 bits. 8192:q8 uses 8 bits throughout. Either can change answers, not model files.");
        return Ok(());
    };
    if input == "--devices" {
        for c in device::inventory()? {
            println!(
                "{}: {} MiB budget, {} MiB host budget{}",
                c.name,
                c.budget >> 20,
                c.host_budget >> 20,
                if c.shared {
                    " (integrated, opt in with vulkan)"
                } else {
                    ""
                }
            );
        }
        return Ok(());
    }
    let root = PathBuf::from(input).canonicalize()?;
    let mut option = |default: &str| {
        args.next()
            .unwrap_or_else(|| default.into())
            .into_string()
            .map_err(|_| "invalid argument")
    };
    let edition = if interactive {
        let selected = ask("Press Enter for Compact Q4, or type q8 for the larger pack: ")?;
        if selected.is_empty() {
            "q4".into()
        } else {
            selected.to_ascii_lowercase()
        }
    } else {
        option("q4")?
    };
    let requested = option("auto")?;
    let rows = option("auto")?;
    let (rows, history) = match rows.split_once(':') {
        Some(_) if requested == "cpu" => return Err("Compressed history needs Vulkan.".into()),
        Some((n, "q8")) if n != "auto" => (n, History::PagedQ8),
        Some((n, "recent")) if n != "auto" => (n, History::RecentF16),
        Some(_) => return Err("Use a context size such as 8192, 8192:recent or 8192:q8.".into()),
        None => (rows.as_str(), History::PagedF16),
    };
    let gpu_limit = match args.next() {
        None => None,
        Some(_) if requested == "cpu" => return Err("GPU_MIB does not apply to CPU.".into()),
        Some(n) => Some(
            n.to_str()
                .and_then(|s| s.parse::<u64>().ok())
                .and_then(|mib| mib.checked_mul(1 << 20))
                .filter(|n| *n != 0)
                .ok_or("GPU_MIB must be a positive whole number of MiB.")?,
        ),
    };
    if args.next().is_some() {
        return Err("unexpected extra arguments".into());
    }
    let id = match edition.as_str() {
        "q4" => Q4_ID,
        "q8" => Q8_ID,
        _ => return Err("choose q4 or q8".into()),
    };
    let path = folder(&root, id).ok_or(
        "No matching model here. Extract the pack first or choose the installation folder.",
    )?;
    let identity = fs::read(identity(&root, id, &edition)?)?;
    eprintln!("Checking Qwen3 4B {edition} files. This can take a minute on a hard drive.");
    let started = Instant::now();
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(4);
    let (pack, model) = open_pack(&path, identity, workers)?;
    if model != id {
        return Err("The selected edition does not match the model.".into());
    }
    let geometry = &pack.role_plan().geometry;
    let stops = geometry.eos_token_ids.clone();
    let requested_rows = if rows == "auto" {
        0
    } else {
        rows.parse::<usize>()?
    };
    if rows != "auto" && !(2..=geometry.context_length).contains(&requested_rows) {
        return Err(format!(
            "Choose between 2 and {} context rows.",
            geometry.context_length
        )
        .into());
    }
    let tokenizer = path.join("tokenizer.json");
    let tokenizer = tokenizer.to_str().ok_or("expected UTF-8 model path")?;
    let mut engine = Engine::open(
        pack,
        id == Q4_ID,
        requested_rows,
        &requested,
        gpu_limit,
        history,
    )?;
    let capacity = match &engine {
        Engine::Cpu(c) => c.context_capacity_rows(),
        Engine::Vulkan(g) => g.capacity(),
    };
    eprintln!(
        "Ready in {:.1}s. {capacity} context rows. /new clears this chat; /quit exits.",
        started.elapsed().as_secs_f64()
    );
    let mut terminal = None;
    let mut input = io::stdin().lock().lines();
    loop {
        eprint!("You: ");
        let Some(line) = input.next() else { break };
        let line = line?;
        match line.trim() {
            "/quit" => break,
            "/new" => {
                engine.rewind(0)?;
                terminal = None;
                continue;
            }
            "" => continue,
            _ => {}
        }
        let prior = engine.rows();
        let mut ids = template::prompt(tokenizer, &line, terminal.is_some())?;
        if let Some(id) = terminal {
            ids.insert(0, id);
        }
        if ids.len() > capacity - prior {
            eprintln!("Not enough context. Your last answer is intact. Try /new or restart with a larger context.");
            continue;
        }
        let mut decoder = StreamingTokenDecoder::new(tokenizer)?;
        if let Engine::Vulkan(g) = &mut engine {
            // Keep the committed FP16 pages available if this turn runs out of room.
            g.retain_prefix(prior)?;
        }
        let start = Instant::now();
        let mut token = engine.predict(&ids)?;
        let prefill = start.elapsed().as_secs_f64();
        let decode = Instant::now();
        let mut steps = 0;
        let mut out = io::stdout().lock();
        while !stops.contains(&token) {
            let text = decoder.push(&[token])?;
            for c in text
                .chars()
                .filter(|c| !c.is_control() || matches!(c, '\t' | '\n'))
            {
                write!(out, "{c}")?;
            }
            out.flush()?;
            if engine.rows() == capacity {
                break;
            }
            token = engine.predict(&[token])?;
            steps += 1;
        }
        writeln!(out)?;
        if stops.contains(&token) {
            terminal = Some(token);
        } else {
            engine.rewind(prior)?;
            eprintln!("Context full. This unfinished answer was not saved. Try /new.");
        }
        eprintln!(
            "Prefill {:.1} tok/s | Decode {:.1} tok/s | Reused {prior} | Kept {}",
            ids.len() as f64 / prefill,
            steps as f64 / decode.elapsed().as_secs_f64(),
            engine.rows()
        );
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("Lokai: {e}");
        if env::args_os().len() == 1 {
            let _ = ask("Press Enter to close.");
        }
        std::process::exit(1);
    }
}
