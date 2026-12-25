# Start with the hardware you own

Choose a starting point, not a compatibility promise. The CPU example in
[README](README.md) needs no accelerator. The Vulkan check needs no model.
You can experiment with new devices, formats and execution strategies locally.
There is no requirement to share a change. The [license](LICENSE) governs use
and redistribution of the source. Model and device SDK licenses are separate.

## What you can run from source

| Try | What a pass means | What it does not mean |
| --- | --- | --- |
| [CPU comparison](native/lokai_backend_cpu/examples/causal_gqa_compare.rs) | Parallel and serial attention agree on the generated cases | A whole model is faster |
| [CPU conversation](cpu_callbacks.json) | A real Qwen3 4B pack produces all 16 requested records and reschedules one on two paths | The model is reliable on other tasks |
| [Vulkan check](native/lokai_model_qwen3_vulkan/examples/attention_check.rs) | The GPU wrote and read a synthetic history and matched a CPU calculation within the printed tolerances | A particular pack fits or chat is supported in the app |
| [Vulkan conversation](native/lokai_model_qwen3_vulkan/examples/vulkan_chat.rs) | A verified Qwen3 4B pack completed the supplied turns | Production support or general answer quality |
| CUDA event check in [README](README.md) | A real driver event was recorded and completed | A GPU model ran |
| [CUDA conversation](native/lokai_model_qwen36_module/src/dispatch_preview.rs) | Original Bonsai Q1 ran multi-turn tests with verified cache reuse and kernel counters | A correct delivery note or support for other Bonsai formats |

The Vulkan check ran on Linux on a Radeon Tahiti, a GeForce GTX 960 and Intel
HD Graphics 4600. It checks 45,056 output values per storage mode, including
the 128-row page boundary, incomplete tiles, reuse and replacing a suffix.
It checks both FP32 layouts, packed FP16, and signed 8-bit storage scaled
separately for each key and value head. Each uses FP32 calculations. The
[reference](native/lokai_model_qwen3_vulkan/src/attention_check.rs) applies
the corresponding storage precision. The tolerance is not an estimate of
a model's answer quality.

## Run two turns on CUDA

This optional Linux test runs the original Bonsai 27B Q1_0 G128 model
without the app, a service or a draft model. It is not the rotated, ternary
or MTP version. Use a verified `prism_bonsai_27b_q1_0_g128` MLF pack
containing `tensor_map.json`, `model_config.json`, `tokenizer.json` and the
mapped shards. Neither the pack nor its redistribution rights are included.
Point to that directory, not a GGUF file. The example uses a synthetic
test binding, not a model installer or a production authorization.

If you already have a verified installation, look for
`public_runtime/weights/packs/active/prism_bonsai_27b_q1_0_g128` under its
root. Keep the pack outside the source tree. This code cannot download,
install or authorize one. Don't have a pack? The CPU and Vulkan checks
above use generated data.

To check whether you have the **same files we measured**, run this once
from the source directory with Python 3.11 or newer:

```sh
export LOKAI_BONSAI_Q1_PACK_ROOT="/path/to/your/verified/pack"
python3 check_bonsai_pack.py "$LOKAI_BONSAI_Q1_PACK_ROOT"
```

[The check](check_bonsai_pack.py) reads all 851 shards (3,792,523,722 bytes)
and four metadata files, without loading a model or making a network request.
It can warm the OS page cache. Keep it separate from timed cold starts.
Exit 0 means both fingerprints match. Exit 1 means at least one differs;
exit 2 means the check could not run. If only `metadata_match` is false,
check the tokenizer, configuration, tensor map and provenance. Identical
weights alone do not establish identical behavior. A different pack may
still work; describe it as a different measurement. This is a local
comparison, not an integrity check against an independently trusted issuer.

We tested a 24 GiB RTX 3090 (SM86), Linux driver 580.178.04, CUDA runtime
13.2, cuBLAS 13.4 and NVRTC 12.1. These are observed versions, not required
versions. The loader must see all four. If your NVRTC is installed separately,
set `LOKAI_CUDA_LIBRARY_PATH` to its trusted library directory.
Start in the unpacked source root in a fresh shell without custom engine
settings. Run a small case first. A larger context needs more free VRAM.

```sh
export LOKAI_BONSAI_Q1_PACK_ROOT="/path/to/your/verified/pack"
cargo --config native/lokai_model_qwen36_module/dispatch-sm86.toml test --release --lib --locked --manifest-path native/lokai_model_qwen36_module/Cargo.toml retained_dispatch_on_cuda -- --ignored --nocapture --test-threads=1
```

By default expect **one passed**, an activation record and two turn records. The
[fixture](native/lokai_model_qwen36_module/src/dispatch_preview.rs) checks
an actual native loop, the stop token, top-k and tensor-touch traces,
output integrity and how many BF16 cache rows survived. It checks the
kernels that ran, not just the switches requested. The second turn must
reuse all retained rows. It appends the previous stop and the new input.

Keep the [complete recipe](native/lokai_model_qwen36_module/dispatch-sm86.toml)
together. It includes both the base settings and the workload overrides.
With only the overrides, a development build decoded about 31 steps/s;
the same binary with the base settings restored ran at about 112 steps/s
on the 3,837-token input. The output token hashes still matched. Cargo does
not load this file automatically. Existing environment settings can override
it. If you change the schedule, compare the executed paths and the answers.

For a longer run set `LOKAI_DISPATCH_RECORDS=3640` before the same command
(default 245 unrelated orders). Set `LOKAI_DISPATCH_INPUT=excerpt` to repeat
only the three relevant rows near the question. The default `raw` repeats
nothing. Neither supplies a solution. Compare `request_sha256` to pair the
original user messages. The first rendered user content hash changes with
the excerpt. The speed fields exclude activation: prompt time includes the
first output drain; decode counts subsequent steps. Report wall time too.

For repeated runs on the same machine these optional settings cache compiled
kernels, not a conversation. Use a new local directory and ABI label when
you change toolchains, device targets or kernels. Measure the first run as
well as a new process using the cache.

```sh
export LOKAI_ENGINE_NVRTC_PTX_DISK_CACHE=1
export LOKAI_ENGINE_NVRTC_PTX_DISK_CACHE_DIR="$PWD/target/dispatch-cache"
export LOKAI_ENGINE_NVRTC_PTX_DISK_CACHE_STRICT=1
export LOKAI_ENGINE_NVRTC_PTX_DISK_CACHE_ABI=dispatch_1_sm86_cuda132
```

**Read the actual answer.** The correct Thursday note is job H7-204,
Hill Farm 6 (green gate only after 3 pm), Lake View 5 and Edge Road 3.
The total is 14, split 10 and 4. After the edit Lake View needs 7 and
the total is 16, split 10 and 6. In our tests a fast, technically valid
raw run dropped a stop. A longer excerpt run got the first total right
but revised it to 15. A passing execution test does not mean a correct
answer, and this example does not include the app's source checks.

### Compare the same first prompt

These runs used the **original Q1 checkpoint** on one RTX 3090, no draft head.
The comparison is against our local PrismML llama.cpp fork build at
`38ae4abd37dece6f67bb98e1a7fca0bf1778461d`, not a vendor claim or a comparison
with every engine. Its default KV cache was F16. The GGUF SHA-256 was
`17ef842e47450caeb8eaa3ebfbbab5d2f2278b62b79be107985fb69a2f819aa0`.
Lokai used an MLF index of the same weights. The cache format differs.

1. Set the input, record count and cache layout below before running the
   same CUDA command. `assisted` includes the relevant source rows **and
   calculated quantities**. It adds a recall question before the edit.
   Use `raw` instead for an unassisted two-turn test.
2. To generate the reference file, run the export test below. This part
   needs neither a model nor an active GPU. Choose a new filename on each
   run. The extra final newline is intentional for this version of the CLI.
3. Run the reference on the same idle GPU. Compare parsed prompt IDs, not
   just prompt length. `prompt_ids_json_sha256` hashes the compact JSON array
   of unsigned decimal token IDs with no spaces or trailing newline. Compare
   the first turn only; the other turns check reuse inside Lokai.

```sh
export LOKAI_DISPATCH_RECORDS=3640
export LOKAI_DISPATCH_INPUT=assisted
export LOKAI_DISPATCH_KV=q8_page128_bf16_ring
export LOKAI_DISPATCH_EXPORT_FIRST="$PWD/first-3640.txt"
cargo test --release --lib --locked --manifest-path native/lokai_model_qwen36_module/Cargo.toml export_dispatch_prompt -- --ignored --nocapture
cargo --config native/lokai_model_qwen36_module/dispatch-sm86.toml test --release --lib --locked --manifest-path native/lokai_model_qwen36_module/Cargo.toml retained_dispatch_on_cuda -- --ignored --nocapture --test-threads=1 > lokai.log 2>&1
# Use the local paths to your separate PrismML build and original model.
"$PRISM_BIN/llama-completion" -m "$Q1_GGUF" -ngl 99 -c 65536 -n 512 -f "$LOKAI_DISPATCH_EXPORT_FIRST" -no-cnv --no-escape --no-display-prompt --temp 0 --repeat-penalty 1.0 --verbose-prompt --perf --seed 41 > reference.txt 2> reference.log
python3 compare_dispatch.py lokai.log reference.log reference.txt --prompt "$LOKAI_DISPATCH_EXPORT_FIRST"
```

Run each command to completion and check its exit code. Use fresh logs
outside your source changes. [The comparison tool](compare_dispatch.py)
reads these local files without running a model. It checks every prompt
token ID against the first native turn's digest, the prompt work counts,
the reported context allocations, all native turns and the reference end
marker. Set `-c` to the native header's `capacity_rows`, not the number of
prompt tokens. It expects this CLI's
verbose English log format. It does not verify the device, model bytes,
build or process exit codes. Check those independently. Read both replies:
`same_answer_text_after_trim` can be true for the same **wrong** answer.
If `same_step_count` is false the generation workloads differ. The
`lokai_turn_checks` array includes follow-ups even though the speed
comparison covers only the first answer. `needs_review` is not a pass.

With `--prompt`, the tool matches the exported question to the run.
For `labels`, `callbacks` and `callbacks-grouped`, it also reconstructs
the required rows from the source and checks **both** answers, plus the
Lokai-only edit. Inspect `source_checks.both_first_exact` and
`source_checks.lokai_edit.exact` separately. No prompt means no source
check. Free-form notes still require review. By default exit status zero
means the measurement was comparable, not that the work was right.

For structured rows, rerun both engines into fresh files using the same
export. Add one `--repeat` per additional pair. This example checks three:

```sh
python3 compare_dispatch.py lokai.log reference.log reference.txt \
  --prompt "$LOKAI_DISPATCH_EXPORT_FIRST" --require-exact \
  --repeat lokai2.log reference2.log reference2.txt \
  --repeat lokai3.log reference3.log reference3.txt
```

A repeat must have the same native build, prompt IDs, case, row capacity and
Lokai cache format. Identical log files are rejected. Check the reference
build, weights, GPU and settings separately. With `--require-exact`, exit 1
means a source check, answer match or step count failed or was unavailable.
The tool prints all valid measurements but withholds medians unless every
pair passed those checks, including the Lokai edit, at the same step count.
Percentages compare the two medians, not the single fastest runs.

The explicit mixed layout is for append-only sessions on this SM86 recipe.
It keeps at least the newest 8,192 rows in BF16, stores older complete
128-row pages in Q8 and still attends to every earlier row. No sparsity,
eviction or disk offload is implied. It does not support prefix forks or
checkpoint export/restore. Use `LOKAI_DISPATCH_KV=bf16` for the flat control.
The mixed cache reserves at least 65,536 rows; it is not the small default.

| Records | Prompt tokens | Context / `-c` | Lokai input tok/s | Prism input tok/s | Lokai steps/s | Prism steps/s | Steps (Lokai / Prism) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,640 | 57,727 | 65,536 | 1,423 | 1,185 | 83.31 | 74.40 | 108 / 108 |
| 8,020 | 127,807 | 131,072 | 1,154 | 893 | 64.51 | 53.16 | 140 / 129 |
| 15,930 | 260,409 | 262,144 | 857 | 614 | 45.84 | 34.41 | 48 / 48 |

Each Lokai row is one standalone run, not an average or end-to-end app
speed. The 57,727 reference rate is the median of three runs; later
reference rows are single runs. Timing boundaries differ by implementation.
On the same inputs, the earlier flat BF16 control decoded at 69.71,
48.08 and 30.57 steps/s. The mixed layout matched all nine of its output
token sequences here. This is not a guarantee of lossless quantization.
At maximum capacity, the history arena alone fell from 16,384 to 9,472 MiB.
The last mixed run peaked at 16,352 MiB of **total board memory** sampled
every 400 ms. This is not a 16 GB card compatibility claim.

The engines produced different response lengths at 127,807. At 260,409
both left the job number out of the first answer. Lokai recovered it
when asked and answered the revision correctly. Its longest prompt had
the shortest first answer: 48 steps is not a sustained decode test.
With 245 records and flat BF16, a separate short comparison (4,049 tokens,
three-run medians) measured 1,577 / 112.45 for Lokai and 1,540 / 107.93
for Prism. These are specific observations, not automatic routing defaults.

### Test a longer answer

Use `LOKAI_DISPATCH_INPUT=labels` with the same commands and new filenames.
It asks for 16 counter labels in sheet order and then one corrected
booking. The pickup sheet follows the archive, so this measures sustained
formatting and a retained edit, **not** retrieval from the distant middle.
`answer_review` checks every field and row order, not just the number
of lines. A passing native execution can still have `status: flagged`.
Do not count a reordered sheet as a correct print job.

First turn only, one run each on the same 3090 (prompt tokens/s / decode
steps/s). Both engines received the same prompt token IDs. Lokai used
`q8_page128_bf16_ring` throughout this table. No app filtering or repairs.

| Archive rows | Input tokens | Decode steps | Lokai | Prism |
| ---: | ---: | ---: | ---: | ---: |
| 245 | 4,132 | 290 | 1527.35 / 108.16 | 1506.44 / 108.84 |
| 3,640 | 57,807 | 290 | 1404.65 / 82.59 | 1184.05 / 74.82 |
| 8,020 | 127,887 | 290 | 1147.60 / 64.51 | 893.76 / 53.41 |
| 15,930 | 260,487 | 291 | 856.63 / 45.93 | 616.74 / 34.70 |

Prism was slightly faster on short decode. Lokai was faster in both
phases on the three longer inputs, with identical **answer text** to
Prism there. Neither engine passed the full first-turn task. Both
reordered otherwise correct rows on the first three inputs. At 260,487
tokens, each repeated eight rows and missed eight others. Lokai's
follow-up fixed the requested quantity but copied a different customer's
details on that last input. Repeating it with full BF16 history produced
the same first-turn token IDs and the same wrong edit.

That last shape demonstrates **capacity and throughput**, not reliable
long-context recall. When comparing a controller that selects just the
current sheet, report the actual model input separately: reading a short
excerpt is not prefilling the archive.

### Search the full log

Set `LOKAI_DISPATCH_INPUT=callbacks` for a separate retrieval test.
The same 16 customers have callback requests spread from the beginning
to the end of the log. The task asks for ID, customer and time in **any**
order. Missing, repeated, extra or changed lines fail. A second turn
changes one appointment. Neither the answer nor an excerpt is in the
prompt. Compare the complete output and the two checks; do not substitute
this order-independent task for the sheet-order benchmark above.

Use `LOKAI_DISPATCH_INPUT=callbacks-grouped` as a position control.
It moves the same 16 notices together at the end of the log, preserving
all other records, the question, the edit and the scoring. Compare each
layout separately against the same layout on the other engine. A win on
grouped input does not establish recall across scattered records.

### What worked at long context

We asked for all 16 callbacks, then changed one time. With the notices
grouped at the end of the full log, both engines returned **all 16**
correctly, with identical first answers (242 decode steps) on every run.
All Lokai edits passed. The reference was tested on the first turn only.

| Other records | Input tokens | Capacity | Lokai history | Input tok/s (Lokai / Prism) | Decode steps/s (Lokai / Prism) |
| ---: | ---: | ---: | --- | ---: | ---: |
| 245 | 4,076 | 16,384 | BF16 | 1,589.40 / 1,533.07 | 108.84 / 108.12 |
| 245 | 4,076 | 65,536 | Mixed | 1,590.97 / 1,532.71 | 106.89 / 108.17 |
| 3,640 | 57,751 | 65,536 | Mixed | 1,395.31 / 1,173.50 | 82.30 / 74.40 |
| 8,020 | 127,831 | 131,072 | Mixed | 1,129.82 / 883.19 | 63.95 / 53.17 |
| 15,930 | 260,431 | 262,144 | Mixed | 844.69 / 609.50 | 45.64 / 34.60 |

These are per-phase medians of three pairs per row, excluding load time.
Each pair used identical prompt token IDs, the original weights and the
same RTX 3090 described above. Prism used F16 history. The mixed layout
changes how Lokai stores history, not how many tokens the model reads.
At 4,076 tokens decode was close, with Prism slightly ahead against the
mixed layout. At 260,431 tokens Lokai was 38.6% faster on input and 31.9%
faster on generation. This is a developer measurement, not a product
default or a prediction for other prompts, model variants or devices.

**Moving the same notices changed the answer.** In separate single runs
with scattered notices, each engine recovered 13 of 16 at 7,901 tokens,
8 at 57,751 and just 4 at 260,431. At 127,831, Lokai recovered 3 and
Prism recovered 4. Those longer controls used an earlier Lokai build.
They failed the task. To check a new build, run both layouts and use
`--require-exact`. Never treat the ability to fit a log as proof that
the model can reliably find every record in it.

## Run a local conversation

Bring your own matching Qwen3 4B Instruct 2507 MLF directory and its separate
identity file. You can reuse the **installed** Q8 files; no conversion or
second download is needed. Set `RUNTIME` to the installed `public_runtime`
directory. Here is a shell example for a single Vulkan device with enough
space for a 4,608 MiB device budget. Choose a budget that leaves room for
the display, other programs and the driver. These are test settings.

```sh
export LOKAI_TEST_VK_HISTORY=f16
pack="$RUNTIME/weights/packs/active/qwen3_4b_instruct_2507_q8"
identity="$RUNTIME/runtime_bindings/identities/qwen3_4b_instruct_2507_q8.mlf_pack_identity.json"
cargo run --release --locked --manifest-path native/lokai_model_qwen3_vulkan/Cargo.toml --example vulkan_chat -- "$pack" "$identity" 4608 1280 auto 4 "Six crates arrive Monday and five Tuesday. How many in total?" "Two more arrived. What is the new total?"
```

The numbers are the local memory budget in MiB, history reservation in
tokens, number of device-local history layers (`auto` fits as many as it
can), and prompt rows processed per tile. A tile of four does **not** mean
a four-token prompt. The second question uses the retained conversation.
For longer inputs, replace both questions with `--stdin` and pipe in a
JSON array of strings. The output includes the answers, so review it before
sharing. No audio, hosted service or model purchase is needed by this example.

For independent tests with one load, use `--sessions` instead. Supply an
array of conversations, for example `[["What is 3 + 7?", "Double it."],
["What is 2 + 8?"]]`. Each inner array starts at zero retained rows.
Verify `conversation_count` on load, then `reused: 0` on each first turn and
positive reuse on a follow-up. Weights and device allocations remain warm.
This resets logical history for a local experiment, not a privacy boundary
between different users. Use fresh processes when testing startup.

To check that sessions really start fresh, include a two-turn request twice
with a different conversation in between. Compare each `output_ids_sha256`
against the corresponding reply in a new process on the **same** device.
The new chat should have no reused rows; each follow-up should reuse the
preceding `retained` count. We ran seven conversations (ten turns) per
configuration on the Radeon Q4, GTX Q4 and split Q8 routes described below.
All 21 starts and nine appends matched these row counts. The repeated pairs
matched the cold token hashes, even when an answer was wrong. Two of the
four additional single-turn tasks differed between the Q4 cards. Compare
outputs for meaning as well as token equality.

For **one model across two cards**, set the two exact driver device names
and a separate budget for the second card. For example, with the same
`pack`, `identity` and `LOKAI_TEST_VK_HISTORY` as above:

```sh
LOKAI_VULKAN_DEVICE_NAME="AMD Radeon R9 200 / HD 7900 Series (RADV TAHITI)" \
LOKAI_TEST_VK_SECOND_DEVICE="NVIDIA GeForce GTX 960" \
LOKAI_TEST_VK_SECOND_MIB=3650 \
cargo run --release --locked --manifest-path native/lokai_model_qwen3_vulkan/Cargo.toml --example vulkan_chat -- "$pack" "$identity" 2720 3584 auto 8 "Which is larger, 15 or 21?" "By how much?"
```

The first card takes as many whole layers as fit while leaving at least
one for the second. Choose the faster card first. Both get a copy of the
tied vocabulary. This is a capacity rule, not a benchmark or a speed
prediction. It asks the driver for padded storage sizes and checks your
budgets, not current free VRAM. Allocations can still fail. Look for
`full_layer_capacity` and `split_after_layers` on the first line, and
`kv_device_layers` matching `device_weight_layers` in **both** segments.
Check `reason` for a natural stop and `reused` on the follow-up.
The first prediction is included in prompt processing.

If both cards cannot hold all 36 layers and the requested history, automatic
splitting stops. To experiment explicitly, set `LOKAI_TEST_VK_CUT` to the
first card's layer count; a fixed cut permits system-memory history.
On a **single** card, `LOKAI_TEST_VK_SYSTEM_WEIGHT_LAYERS` explicitly places
that many layers' projection matrices in system memory. Set
`LOKAI_TEST_VK_SYSTEM_MIB` to budget for host-visible buffers and any off-card
history or weights. That may be much slower. Neither option changes the
desktop installer, rewrites the pack, or qualifies a model.

The [shared reader](native/lokai_model_qwen3_vulkan/src/verified.rs) checks
the exact Q8_0 or Q4_0 manifest, all listed files, the model geometry and
sample calculations. A file check identifies a known test pack, not a
publisher signature. The [chat template](native/lokai_model_qwen3_vulkan/examples/runner/template.rs)
is for local comparisons. The app and the original measurement host supply
different prompts; compare token counts, not just question text.

### Talk to the loaded model

Replace the questions after the tile number with `--chat` to talk without
JSON. The terminal shows the selected device(s), the reserved context, and
the model's declared limit. The reservation is what fits this session, not a
claim that the full model limit fits. The first run verifies the files and
loads the weights. Subsequent turns keep them in memory.

```sh
cargo run --release --locked --manifest-path native/lokai_model_qwen3_vulkan/Cargo.toml --example vulkan_chat -- "$pack" "$identity" 4608 1280 auto 4 --chat
```

Ask a question on one line and press Enter. Follow up normally. Type
`/new` to start a fresh conversation on the next message or `/quit` to exit.
This is a local text example, not a tool agent or a network service.
If a question is too long, ask a shorter one. A rejected question does not
discard the current conversation. If a reply runs out of room, its partial
text is visible but is not committed. A failed append keeps the previous
prefix. A new chat that has already begun writing cannot restore the old one.

For a local program, use `--interactive` instead. Read one JSON object per
line. After `loaded` with protocol `lokai.local-chat.lines.v1`, send a single
object per line and wait for `finished` or `rejected` before sending another.
For example, if the first turn completed normally:

```jsonl
{"id":1,"after":0,"message":"The sample is blue and numbered 7. What color is it?"}
{"id":2,"after":1,"message":"Which number?"}
{"id":3,"after":0,"message":"Start over. What is 4 plus 6?"}
```

Use increasing positive integer IDs. Use the returned `active` as the next
`after`, or zero to start over. Render `text.delta` events as they arrive.
The final `text` is the complete reply, not a further delta. A `stop_token`
finish commits history. Check `committed_rows`, not the attempted `retained`
count, on `context_full`. Close stdin when finished. Both modes keep one
conversation in memory. Separate users need separate processes.

## What we measured separately

December 2026 development builds. The following **whole-model** runs used
a separate host, tokenizer and Qwen3 4B Instruct 2507 pack (Q4_0 for the
matrices, tied output). They are not included in the example. Neither these
numbers nor the check enables automatic model selection or a release.

| Linux GPU, PCIe 3.0 x8 | History storage | Layers on card / total | Input tok/s | Decode steps/s | Follow-up steps/s |
| --- | --- | ---: | ---: | ---: | ---: |
| Radeon Tahiti, 3 GiB | FP32 | 18 / 36 | 33.99 | 12.05 | 11.75 |
| Radeon Tahiti, 3 GiB | FP16 | 36 / 36 | 82.98 | 34.12 | 34.05 |
| GTX 960, 4 GiB | FP32 | 36 / 36 | 36.11 | 20.65 | 20.44 |
| GTX 960, 4 GiB | FP16 | 36 / 36 | 37.44 | 21.76 | 21.48 |

Each ran the same 2,106-token handoff and a 35-token follow-up with 2,151
rows reused. The first prediction is timed in prompt processing, then 45
decode steps and 38 on the follow-up. The 3,584 rows were **reserved**, not
all read. Times exclude loading the pack, verifying it and building the graph.
These are individual runs, not averages. The four outputs for each turn
matched by token digest. They retained the correct binder ID, but missed a
pending repair on the first turn. Smaller Q8 storage changed the wording and
included that repair, but was slower than FP16 here. Do not conflate identical
tokens with a correct answer, or a different answer with lower quality.

Two independent processes on the same Linux host could also work at once,
one per card. With the GTX on the handoff and the Radeon on a 328-token
dispatch request, first-turn decode was 21.64 and 35.18 steps/s respectively.
Swapping jobs gave 23.86 on the GTX and 34.18 on the Radeon. This was not
a single model split across cards. On a Windows Intel UHD mini PC, a different
227-token test of the earlier Vulkan path showed 5.17 input tok/s and 3.29
decode steps/s. Compare against a CPU run on your machine rather than assuming the
integrated GPU wins.

On an Intel N100 with four CPU threads, a separate Qwen3 4B handoff
(174 prompt tokens) measured 20.33 input tok/s and 5.41 decode steps/s
with Q4, versus 19.26 and 3.43 with Q8 (four runs each). Reusing the
first turn cut follow-up wall time from 26.07 to 9.18 s for Q4 and
27.18 to 10.55 s for Q8. Within each format, all four warm answers
matched their full replay by token ID. The first drafts suggested a
collection deadline absent from the source. These CPU tests did not
measure the app or the Vulkan task above.

## Try a full conversation on CPU

The [callback example](cpu_callbacks.json) asks Qwen3 4B Instruct 2507
to pull 16 appointments from a mixed service log, then reschedule one.
The [runner](run_qwen3_cpu_comparison.py) sends the first question, reuses
its context for the change, then repeats the change from the full history.
All three answers are checked against the supplied lines, not just each other.
The expected lines never enter the prompt.

Use Python 3.11+ (standard library only), Rust and your own matching Lokai
MLF pack and identity JSON. Run from the root of the extracted source on
x86-64 with AVX2. The build below includes optional AVX-VNNI paths, selected
only on CPUs that support the instructions they use. Use a fresh output
path **outside** the checkout. It will contain the answer text,
token IDs, hardware timings and local paths. Keep that folder private.

```powershell
$pack = 'D:\Models\Qwen3-4B-Q8'
$identity = 'D:\Models\Qwen3-4B-Q8.identity.json'
$out = Join-Path $env:TEMP ("Lokai-cpu-" + [guid]::NewGuid().ToString('N'))
$env:LOKAI_QWEN3_CPU_VARIANT = 'q8'
$mode = 'avx2_q8_all'
$bin = 'target/release/examples'
cargo build --locked --release --manifest-path native/lokai_tokenizer/Cargo.toml --examples --target-dir target
cargo build --locked --release --manifest-path native/lokai_model_qwen3_cpu/Cargo.toml --example qwen3_cpu_abi_session_canary --features ordered-block-dot,tiled-gqa-decode,avxvnni-canary,retained-session-canary,cpu-ffn-panels --target-dir target
python -I run_qwen3_cpu_comparison.py --tokenizer-bin $bin --executable "$bin/qwen3_cpu_abi_session_canary.exe" --pack-root $pack --identity $identity --conversation cpu_callbacks.json --mode $mode --threads 3 --output $out --show-answers
```

Stop if either build fails. For a Q4_0 **all rank-two** test pack, change
both paths, set the variant to `q4` and the mode to `avx2_classic_integer`,
then rebuild and run with a new output folder. A Q4 file in another format
is not interchangeable. For Linux, use the same feature set, export the
variant in your shell and omit the executable's `.exe` suffix.

Look for 16 matching lines, two one-line corrections, a natural stop, and
identical token IDs for the last two answers. The clock includes model
execution, not compilation, model activation or a controller. On one
16 GB Intel N100, the 593-token input produced 242 decode steps; 835 rows
were reused for the follow-up. Q4 took 88.5 s for the first answer and
5.7 s for the change (59.2 s from scratch). Q8 took 121.9 s and 6.9 s
(59.0 s from scratch). These are single native trials, not sustained rates
or a promise of desktop performance. The 1 GiB optional rearranged weight
layout didn't consistently improve decode here.

### Reproduce the longer CPU comparison

Use [the longer service log](cpu_callbacks_long.json) in place of
`cpu_callbacks.json` above. It inserts 122 ordinary bookings ahead of the
same callbacks without changing the correct answers. Use a different output
directory for each run. To try the alternate attention layout, add
`head-major-kv,` at the start of the example's feature list, rebuild, and
run the same test again. This keeps keys in groups of eight positions
per head and values together per head where supported. Check the
`attention_schedule` and `module_build_sha256` fields in the result.

On one Linux Xeon Platinum 8160 socket (24 physical cores pinned, memory on
the same NUMA node, AVX2 without AVX-VNNI), we measured these Q8 builds on
the same pack and token fixture. The middle column added packed projection
and activation work, shared position rotations and head-major cache layout.
The third build also groups scale conversions, projection outputs and
attention values. These are **whole build** comparisons; toggling the cache
feature alone does not reproduce an earlier build. No draft model was used.

| 2,451 input tokens, 242 decode steps | Earlier | Intermediate | AVX2, two runs |
| --- | ---: | ---: | ---: |
| Input tokens/s | 33.17 | 60.53 | 64.87 to 65.30 |
| Decode steps/s | 6.32 | 10.10 | 12.45 |
| First answer | 112.19 s | 64.46 s | 56.98 to 57.24 s |
| Change, 2,693 rows reused | 3.87 s | 2.31 s | 1.95 to 2.02 s |
| Change, 2,727 rows replayed | 85.73 s | 46.82 s | 43.41 to 43.78 s |

The first answer matched all 16 expected lines. The change added 34 input
tokens and stopped after 14 decode steps. Token IDs matched across builds
and between the retained and replayed answers. On the third build, the
layer check also matched all 36 layers at 2,727 rows. Total attention time
during the first 242 decode steps dropped from 18.40 to 7.49 to 5.22 seconds
(first run of the AVX2 pair). These native timings exclude startup and UI.
They are not automatic selection criteria for another device or prompt.

#### Wider CPU pools

To test the next schedule, use the same long fixture and include both
`head-major-kv` and `avx512-canary` in the model example's features.
Use a Rust toolchain with the AVX-512 intrinsics. Keep the mode `avx2_q8_all`: that is the
projection family, not a guarantee that each inner loop uses AVX2. On
the Xeon above, the opt-in prompt path uses AVX-512F/BW and F16C to
process two rows at a time per pair of output columns. The existing
AVX-VNNI path takes precedence. Partial tiles retain the AVX2 fallback.

With head-major KV and four 128-wide query heads per KV head, the
single-row path uses two query heads per job if the active pool can
run two jobs per KV head; otherwise it uses four. Check `single_row_group`
and `runtime_thread_policy.effective_threads` in each result. A missing
group is not evidence that either schedule ran. This does not split
the sum for a single output or change the model on disk.

Two complete runs on the same socket at 24 threads measured **70.00 to
70.22 input tokens/s and 13.40 to 13.51 decode steps/s**. The first
answer took 52.84 to 53.10 seconds. The correction took 1.88 seconds
with the prefix, versus 39.19 to 40.43 seconds from scratch. The same
16 lines and correction matched the earlier token IDs. Both runs used
two heads per job. This is a combined build comparison, not a forecast
for a desktop or a measure of the standalone effect of AVX-512.

On a Windows Intel N100 using three threads, the **shorter** 593-token
input produced the same 16 lines with both formats. Q4_0 took 86.03 seconds
for the first answer (15.81 input tokens/s, 4.99 decode steps/s), versus
115.35 seconds for Q8 (14.01 and 3.31). The correction reused 835 rows
and took 4.92 and 6.46 seconds respectively. Both matched a full replay.
This single pair compares formats; it does not show that the latest build
is faster on the N100 than the intermediate one.

On that same Q4 test, an optional rearranged layout with wide prefill,
attention panels and grouped dispatch used **2,043,740,160 extra bytes**
and took 78.68 seconds (5.69 decode steps/s). Full replay was slower:
53.18 versus 51.00 seconds. A grouped-only trial using 1,246,740,480
extra bytes took 79.87 seconds (4.90 decode steps/s). These single
observations don't justify enabling extra memory use by default.

The **2,451-token task** changed the result. On the same Windows N100 with
three threads, we ran both formats on identical input token IDs from
`cpu_callbacks_long.json`. The times below are for one native first answer
per format, not startup, a browser request or a routing recommendation.

| Pack and projection mode | Input tokens/s | Decode steps/s | Time | Correct rows |
| --- | ---: | ---: | ---: | --- |
| Q4_0, `avx2_classic_integer` | 12.97 | 4.01 | 253.38 s | Failed: all 16 plus a duplicate |
| Q8_0, `avx2_q8_all` | 13.98 | 2.83 | 260.90 s | All 16, exactly once |

Both handled the correction. With Q8, appending to 2,693 retained rows took
8.51 seconds versus 213.87 seconds for full replay, with identical correction
token IDs. That difference applies to this short follow-up, not general
generation. These are different packs and execution paths, so the pair does
not isolate precision. The shorter task alone would have missed this error.

A mismatch leaves the raw output for inspection but no passing comparison
or speedup. In `review_0.json`, look for missing lines, extra copies of
expected lines (`repeated`), and lines outside the answer key (`unexpected`).
Reordering complete rows or changing whitespace around separators is fine.

To try your own task, work with a local copy of the JSON. Replace the
questions and update or remove `expected_lines`. Without it, the runner
still compares the retained tokens with replay but cannot judge the answer.
For a tuning comparison keep the input, pack, settings and hardware fixed.
Read `comparison.json` for binary hashes and prefill, decode and wall time.
A pass does not enable a new model or change the app's default.

For a long comparison, add `--progress` with the default Cargo features.
Open `arm_0.progress.jsonl` in the output folder to see actual completed
layers or input rows, then decoded counts. Each completed decode ends one
turn. In PowerShell, `Get-Content -Wait -Tail 1 <path>` follows it live.
The native writer records counts here, not prompts or answers. The final
check compares each turn's count with its receipt. Keep the rest of the
folder private: the answer review and raw run files **do** contain content.
Use the same progress setting on both sides of a timing comparison.

## One conversation across both GPUs

On the same 227-token task using the Q8_0 model, FP16 history and 1,280
reserved rows, single-card runs with off-card storage gave 7.44 decode
steps/s on the GTX and 3.38 on the Radeon. With the Radeon first, automatic
placement used 21 layers on it and 15 on the GTX, with all history local.
Decode reached 20.46 steps/s and both turns matched the single-card token
digests. The first answer still grouped one closed issue with open work.

With 8,192 rows reserved, the cut moved to 17 and 19. A 7,287-token request
ran at 40.44 input tokens/s and 16.73 decode steps/s; the next turn reused
7,339 rows. A 2,106-token test missed one of two remaining actions. A
32,768-row request did not fit within these two budgets. These development
runs used the earlier host template, not the shorter example template.
On a Windows Intel UHD mini PC, the standalone example ran the same Q8
files at 4.96 input tokens/s and 3.15 decode steps/s on a 175-token request.
This is why a smaller device or a different model format merits its own test.

## Try the same two turns

A quick hardware check can miss a wrong answer. This is the exact synthetic
farm handoff we used in the measured run, not a personal chat. Run from the
source root. Use the pack and identity above and set the two device names
and second budget as in the split example if needed. This command assumes
a first-card budget of 2,720 MiB and a suitable second card for Q8.
Use a budget that fits your devices.

```sh
export LOKAI_TEST_VK_HISTORY=f16 LOKAI_TEST_VK_SPLITS=4 LOKAI_TEST_VK_SYSTEM_MIB=80
export LOKAI_VULKAN_DEVICE_NAME="AMD Radeon R9 200 / HD 7900 Series (RADV TAHITI)"
export LOKAI_TEST_VK_SECOND_DEVICE="NVIDIA GeForce GTX 960" LOKAI_TEST_VK_SECOND_MIB=3650
cargo run --release --locked --manifest-path native/lokai_model_qwen3_vulkan/Cargo.toml --example vulkan_chat -- "$pack" "$identity" 2720 1280 auto 4 --stdin <<'HANDOFF'
[
  "Can you make this a short shift handoff for the next person on the farm? Separate what needs attention from what is already taken care of.\nMorning notes: Barn 2's vent alarm was caused by a door left open. We closed it and the alarm cleared. The south irrigation filter is leaking and there is a replacement in the blue cabinet. Mia is handling that repair before the next watering. Sam already collected the two samples for the lab. The east pump is still off. Lee must check it before anyone turns it back on. An old sticky note says to turn it on at noon but we cancelled that instruction. No one has booked the collection of Friday's boxes yet.",
  "Mia just texted that the filter is fixed and there's no leak. What's still open? Please keep it to a couple of sentences."
]
HANDOFF
```

For one card, leave the second device and its budget unset. For Q4, change both model paths. The GTX used a 3,650 MiB budget.
Check the result before timing it:

1. The vent alarm is cleared and the samples are collected. The filter,
   the pump check and Friday's collection are still open.
2. After Mia's update, the filter is fixed. Lee still needs to check the
   pump before restart. Friday's collection still needs booking. The old
   noon instruction must not return as a current task.

| Measured run on Linux | Input tok/s | Decode steps/s | Reused rows | Follow-up steps/s |
| --- | ---: | ---: | ---: | ---: |
| Q4, Radeon | 70.34 | 28.37 | 341 | 28.44 |
| Q4, GTX 960 | 40.31 | 23.83 | 341 | 23.65 |
| Q8, Radeon + GTX (21 + 15 layers) | 49.67 | 20.46 | 346 | 20.42 |

One run each, 175 initial tokens, 40 new rows on the follow-up, 1,280
reserved rows. Both Q4 token sequences matched across cards. The Q8 answer
used different words but preserved the changes. These numbers exclude
first use: compare `verified_ms` and `upload_and_pack_ms` separately.
## Check the answer after a change

For a different two-turn test, give the runner this input. The Q4 test
used one card, tile 4, 1,280 reserved rows, FP16 history and four splits.
The Q8 test used the pair, tile 8 and 3,584 rows.

```json
[
  "I need a short handoff for the farm driver. Thursday we have six crates for Hill Farm, five for Lake View and three for Edge Road. The truck holds ten. Hill Farm wants the green gate after 3 pm. How should we group the stops over two trips?",
  "Lake View just added eight more crates. Can the truck still handle all of this in two trips? Give me the total and the reason in one sentence."
]
```

The correct follow-up is **no**: 14 + 8 = 22, but two trips can carry at
most 20. Q4 on both cards calculated 22 and still answered yes. Split Q8
answered no but its first draft contradicted the after-3-pm instruction.
Matching token hashes across runs does not mean a correct plan.

In a separate replay we prepended the following checked facts to the
second message only. This example runner does not compute them for you.

```text
### Checked quantities from your two messages
14 + 8 = 22 crates. 2 trips at 10 each carry at most 20: short by 2.
### Current Work
```

Both Q4 cards now answered no and explained the shortfall. They reused
385 rows and decoded at 28.2 and 23.6 steps/s. Q8 reused 652 rows at
20.0 steps/s. First answers were unchanged, including their errors.
That is a single input comparison, not a general quality claim.

## Separate loading from generation

We repeated the **original**, uncorrected test above on the Radeon with
the same 2.28 GB Q4 pack, moving only the pack between two local drives.
Cold means no pack pages were present in the Linux file cache at the start.
Warm means the pack was cached. Each run started a new process and checked
all files. Output IDs matched on both turns for all fourteen runs.

| Pack and starting state | Verification workers | Verify and open | Whole command |
| --- | ---: | ---: | ---: |
| Hard drive, cold | 4 | 39.23, 39.44 s | 56.94, 57.00 s |
| Hard drive, cold | 1 | 35.98, 36.40 s | 53.84, 53.69 s |
| SATA SSD, cold | 4 | 4.25, 4.25 s | 22.48, 22.26 s |
| SATA SSD, cold | 1 | 9.19, 9.19 s | 27.32, 26.84 s |
| Hard drive, warm | 4 | 2.24, 2.25 s | 20.04, 19.42 s |
| SATA SSD, warm | 4 | 2.26 s | 20.07 s |

One partially cached SSD run and the two warm single-worker runs are not
in the table. The example uses up to four verification workers. To compare
serial reads set `LOKAI_TEST_VK_VERIFY_THREADS=1`. Check `verified_ms`
separately from `upload_and_pack_ms` and token rates. An SSD helped
cold startup on this machine, not steady-state GPU generation. A warm
filesystem cache is different from reusing model state between turns.

## What changes the time you wait

In a separate two-source library test, the user asked for Oregon's capital
and the author of *Pride and Prejudice*. Both versions received the same
two passages and identified Salem and Jane Austen with their sources.
We changed the instructions sent with the passages, not the weights.
These are two runs per version on each host with fresh model context.

| Qwen3 4B Q8, task | Earlier input | Shorter input | Earlier time | Shorter time |
| --- | ---: | ---: | ---: | ---: |
| Windows mini PC, CPU, app request | 858 tokens | 263 tokens | 83.9, 84.8 s | 37.0, 35.5 s |
| Linux, Radeon + GTX, saved prompts | 971 tokens | 350 tokens | 22.1, 22.1 s | 9.3, 9.3 s |

The CPU measurements cover the local request, not installation. The Vulkan
measurements cover prompt processing and generation only, with 21 layers
on the Radeon and 15 on the GTX. The hosts used different prompt wrappers.
Compare **across each row**, not between hosts. Vulkan decode stayed near
20 steps/s and CPU decode near 3 steps/s. Shorter input and a few fewer
output tokens made the task quicker; the hardware did not get twice as fast.
A different task may need more context. Always check the answer, sources
and the next turn before adopting a change.

## Tune prompt and decode separately

The optional `LOKAI_TEST_VK_TAIL_TILE` is the smallest additional prompt
graph to record, not a prompt length limit. With a main tile of 16 and a
tail of 4, the runner records 4, 8 and 16. A final tile with three rows
uses the 4-row graph. Only real rows advance history. A one-row final
prediction and subsequent decode use the single-row graph.
`LOKAI_TEST_VK_SINGLE_ROW_SPLITS` changes the reduction for that graph
only. It defaults to `LOKAI_TEST_VK_SPLITS`. A different reduction can
change floating-point results. Recheck the answer, not just the speed.

Example: with the two devices already set above and the Q8 files, compare
the tuned Q8 settings below to your baseline. Use a fresh shell or
clear the device and graph settings before switching experiments.

```sh
export LOKAI_TEST_VK_HISTORY=f16 LOKAI_TEST_VK_SPLITS=4 LOKAI_TEST_VK_SYSTEM_MIB=64
export LOKAI_TEST_VK_TAIL_TILE=4 LOKAI_TEST_VK_SINGLE_ROW_SPLITS=8
cargo run --release --locked --manifest-path native/lokai_model_qwen3_vulkan/Cargo.toml --example vulkan_chat -- "$pack" "$identity" 2720 3584 auto 16 --chat
```

December 2026 Linux development measurements. Each run used ten turns: a
handoff, a correction, a schedule change and two greenhouse questions,
repeated. The inputs were 174, 40, 65, 348 and 19 tokens. All used FP16
history. Rates are sums of processed rows divided by sums of execution
times; generation excludes the first prediction. File verification,
loading and graph creation are separate. These are not desktop app speeds.

| Pack and hardware | Tile / prompt splits / single splits | Tail | Read tokens/s | Decode steps/s | Ten turns (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Q8, Radeon + GTX | 8 / 4 / 4 | off | 51.68 | 20.13 | 48.35 |
| Q8, Radeon + GTX | 16 / 4 / 8 | 4 | 55.50 | 21.16 | 45.50 |
| Q4, Radeon | 8 / 8 / 8 | off | 92.14 | 35.10 | 28.04 |
| Q4, Radeon | 16 / 8 / 8 | 4 | 101.60 | 35.12 | 26.73 |
| Q4, GTX | 4 / 4 / 4 | off | 40.26 | 23.83 | 52.74 |
| Q4, GTX | 16 / 4 / 4 | 4 | 41.62 | 23.83 | 51.69 |

The single cards reserved 1,280 rows. With 3,584 rows on the two-card run,
the automatic cut was 19 + 17 layers. Each tuned run matched its reference
output IDs. A 32-row main tile dropped Radeon input throughput to 65.59,
so larger is not always better. In JSON mode inspect `prompt_widths`,
`last_tile_rows`, `last_graph_width` and `last_graph_splits` to see the
decision. Compare `verified_ms`, `check_ms`, `upload_and_pack_ms` and
`record_ms` separately, including the second device where present.

With 3,968 rows reserved, all three routes found a delivery instruction in
a 2,392-token log, applied a schedule update and recalled the previous
time. This is a narrow check. A separate arithmetic task still had the
wrong answer on both Q4 devices. Identical token IDs do not prove correctness.

## Loading from a slow drive

The Vulkan host uploads each layer only after its files pass verification.
It can check the next layer while uploading the current one. It releases
temporary source mappings after use and packs rows in batches sized to
the staging buffer. This keeps the same on-device scale and weight planes.
The CPU path still caches blocks for later tokens.

On one Linux tower, changing where the **same files** lived mattered more
for cold startup than changing the reader. These are individual development
runs with no model data pages cached at the start, not installation times.
The first two columns compare loaders on the same spinning disk. The SSD
column uses the same bounded test build as the second column.

| Model and devices | Earlier loader, HDD | Bounded loader, HDD | Bounded loader, SSD | Peak process memory on HDD, before / after |
| --- | ---: | ---: | ---: | ---: |
| Q4, Radeon Tahiti | 46.33 s | 44.65 s | 5.45 s | 2,308 / 393 MiB |
| Q8, Tahiti + GTX 960 | 103.74 s | 77.01 s | 10.34 s | 4,273 / 677 MiB |

Peak resident memory is for the host process, **not** device allocations,
the system file cache or the RAM needed by the entire computer. The SSD
copy itself took 24 s for Q4 and 65 s for Q8, excluded above. If you have
room, put frequently used packs on the SSD once rather than copying
at every startup. In this test the drive did not speed up generation once
the model was resident.

A repeat with bounded staging and per-layer error reporting measured
44.74 s (HDD) and 5.47 s (SSD) for Q4, 75.72 s and 10.57 s for Q8.
Peak host memory on the HDD was 397 and 655 MiB, respectively. The
one-time SSD copies took 46 and 74 s in that run. Across ten turns per
configuration (Q4 on each card and Q8 split), token IDs and retained
history matched the previous run. Changing one byte in a test copy
stopped loading at layer 35 before any answer was emitted.

When comparing disks, record which files were already cached. In the
host example below, look at `open_us`, then `vulkan.loader` for verification,
catalog and wait time. Read-ahead overlaps transfer, so adding those
durations to the total would count some work twice. Check the output
identities and retained history as well as timings.

## Use the whole-session host

The [module](native/lokai_model_qwen3_vulkan_module/src/lib.rs) gives the
same GPU graphs to Lokai's standard runtime host. Compare that with the
standalone runner above to tell a model problem from a host problem. Only
use a library you built from trusted source. Loading it runs native code.
This is a local developer check, not an installer or a production approval.

Linux example for the measured Q4 pack and a single Tahiti card. Set
`pack` and `identity` as above. Replace the exact device name and byte
budgets for your machine. Reserve room for the display and other programs.
The limits are per adapter, not a measurement of current free memory.

```sh
crate=native/lokai_model_qwen3_vulkan_module
cargo test --release --locked --manifest-path "$crate/Cargo.toml" --features q4 --lib
cargo build --release --locked --manifest-path "$crate/Cargo.toml" --features q4 --lib --example spine_chat
bin="${CARGO_TARGET_DIR:-target}/release"
lib="$bin/liblokai_model_qwen3_vulkan_module.so"
digest=$(sha256sum "$lib" | cut -d' ' -f1)
"$bin/examples/spine_chat" "$lib" "$digest" "$pack" "$identity" <<'STUDY'
{
  "vulkan": {
    "first": {"name": "AMD Radeon R9 200 / HD 7900 Series (RADV TAHITI)",
              "local_bytes": 2852126720, "system_bytes": 1342177280},
    "tile": 16, "splits": 8, "tail_tile": 4
  },
  "context_rows": 1280,
  "exercise_recovery": true,
  "conversations": [["The 2 pm pickup moved to 4 pm. Tell Rowan what changed.",
                     "Which time should Rowan use now?"]]
}
STUDY
```

Use the non-Q4 build (omit both `--features q4` flags) with the matching
Q8 pack. For two cards add a `second` object alongside `first`, with its
own exact name and budgets. The order matters. Run the example with
`--describe` before the library argument to inspect the candidate plan
without loading model weights. A checksum identifies bytes, not a publisher.

The [host example](native/lokai_model_qwen3_vulkan_module/examples/spine_chat.rs)
compares the compiled module, device plan, and work receipts. Each inner
list is one conversation. Check `reused`, `retained`, `output_ids_sha256`
and `text`. With recovery enabled, include at least two messages in the
first list. The host tries an unfinished reply, a rejected token, a stale
request, a wrong parent and an oversized input before retrying. A final
cancellation check deliberately retires the session. None of these checks
grant permission to run tools. This candidate provides text and token-stop
decisions, not vision, top-k logits or tensor-touch traces.

## How to improve a path

1. **Choose the work.** Start with the same prompt, follow-up, model bytes,
   tokenizer, stop rule and fresh process. Keep a reference answer. Pick one
   change you can undo. Try other prompt lengths after you reproduce it.
2. **Choose the layer to change.** For a new device look in the
   [backend](native/lokai_backend_vulkan/src/pixel_compute/resident.rs).
   For weight packing, prompt tiles, history placement or replay, start in
   the [model module](native/lokai_model_qwen3_vulkan/src/lib.rs). For
   a completely different provider start with the
   [C interface example](native/lokai_runtime_abi/primitive_c_example/lokai_f32_linear_provider.c).
3. **Measure rather than inherit.** Try a different tile or split, combine
   work across rows, place more history on the card, or try your own design.
   In this experiment the Radeon used tile 8, split 8 and 2,720 MiB; the
   GTX used 4, 4 and 3,650 MiB. These are starting points, not universal
   settings. Keep the requested history and precision explicit. Reducing
   either is a different comparison.
4. **Prove the result.** Check the chosen device, outputs, inactive rows,
   a changed follow-up and a fresh launch. Time initial load, prompt and
   generation separately. Look for errors and missing details, not just
   higher throughput. A local pass does not authorize a default.
5. **Choose whether to share.** Keep the result private or send a short,
   reproducible report as in [CONTRIBUTING.md](CONTRIBUTING.md). Use
   generated inputs. No chat transcript, personal files, account details,
   model bytes or full trace is needed.
