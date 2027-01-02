# Lokai Engine and Runtime

Local AI on hardware you own. [Download the apps](https://lokai.io/#download)
or [compare a first run](https://lokai.io/#first-run). The engine source is
Apache-2.0. [Workspace pricing and licenses](https://lokai.io/#pricing) are separate.

**418 GB of DeepSeek V4.1 Flash. One RTX 3090. 5.39 tok/s.**

How do you run a model that's bigger than your GPU and system RAM combined?
On our Linux server, two Xeon Platinum 8160s worked from files mapped on
NVMe. Lokai kept frequently used experts in a 12 GiB cache on the 3090.
The machine had 187 GiB of system RAM.

We kept expert and attention weights at source precision. Only the two
Engram lookup tables and their scales changed in the [418 GB pack](https://huggingface.co/Lokai-Sovereign/DeepSeek-V4.1-Flash-1214-MLF/blob/lookup-q4/README.md).
The [510 GB original](https://huggingface.co/Lokai-Sovereign/DeepSeek-V4.1-Flash-1214-MLF)
is a separate download.

**What we measured:** On a warm 100-token delivery prompt, Linux runner
2026.12.31.5 took 16.20 seconds to the first token, then 58.02 seconds
for 313 decode steps (including stop). Switching to a coding task dropped
decode to 2.86 tok/s. Repeating it reached 4.90 tok/s.
[See what changed on disk](https://github.com/Lokai-io/lokai.io/blob/main/benchmarks.md#deepseek-v41-flash)
or [run DeepSeek on Linux](https://github.com/Lokai-io/lokai-engine/blob/main/MODELS.md#deepseek-v41-flash).

## Start with the hardware you have

**Make an image locally.** In Lokai Studio on Linux, one RTX 3090 rendered
a 512 x 512 picture in 18.21 seconds and a second in **2.943 seconds** with
the worker already loaded. We used four steps and the mixed Q4/Q8
[FLUX.1 Schnell pack](https://huggingface.co/Lokai-Sovereign/lokai-mlf-catalog#make-images-with-flux1-schnell).

**Using the app?** Choose a model in **Models**. No Git, Cargo,
development Python or Hugging Face account needed.
[Model library](https://huggingface.co/Lokai-Sovereign/lokai-mlf-catalog)
and [model/import guide](MODELS.md).

**Try Qwen3 4B on your own hardware.** The [portable runner](https://github.com/Lokai-io/lokai-engine/releases/tag/lokai-qwen3-portable-2026.12.31.3)
uses a CPU, a Vulkan graphics card, or two cards together. It reuses the
app's Compact Q4 and Q8 packs. [Setup and hardware choices](https://github.com/Lokai-io/lokai-engine/blob/main/MODELS.md#portable-qwen3).

<details>
<summary>What changed on a 3 GB Radeon? Try a smaller test.</summary>

We asked Qwen3 4B to plan deliveries.
With 16-bit history it put six crates on one trip and eight on the other.
With 8-bit history it put **eleven crates on a ten-crate truck**. Same
weights, same question. Keeping recent history at 16 bits brought back the
original answer in this [Vulkan test](https://github.com/Lokai-io/lokai.io/blob/main/benchmarks.md#longer-chats-on-a-3-gb-radeon).
That's one short example, not an accuracy score.

Try a similar question:

> My truck holds 10 crates. I have three orders: 6, 5 and 3 crates.
> I can't split an order. What's the fewest trips? Show each load.

Two trips work: 6 and (5 + 3), or (6 + 3) and 5. The order doesn't matter.
Putting 6 and 5 together breaks the limit. For a fair comparison, use a
fresh chat for each setting and keep the model and question the same.

</details>

[Improve English voice typing on Android](https://github.com/Lokai-io/lokai-engine/blob/main/MODELS.md#voice-typing-on-android)
with an offline dictation pack.

[Tell us what happened on your machine](https://github.com/Lokai-io/lokai-engine/issues/new?template=result.md).
Didn't get to a first answer? Just tell us where you got stuck.

**Build with us.** Try the CPU example below without downloading a model
or [send a pull request](CONTRIBUTING.md). We'd especially like help bringing
up Apple silicon and Metal on Mac, tuning older GPUs, and adding model formats.
The [extension guide](EXTENDING.md) shows where your code fits.

Build and extend local inference on the hardware you have. Start with a CPU
and no weights. Then try a real conversation with your own compatible model,
write a provider in C, or change how a backend runs a prompt.

Lokai keeps the model description, the way weights are stored, and the way
a device executes them separate. The runtime connects those pieces. A model
can keep its tensor identities for inspection while a backend groups work
into fewer operations. You can check what actually ran instead of guessing
from the name of a GPU or model.

The shared execution machinery is the **Universal Stream Engine (USE)**.
The **Aether Stream Router (ASR)** is the separate routing/control plane;
the **Tensor Shard Engine (TSE)** names the experimental Phase-C sparsity path.
See the [system glossary](GLOSSARY.md) and
[public papers and evidence](https://github.com/Lokai-io/lokai.io/blob/main/papers/README.md).

The generic [Python integration](native/lokai_runtime_python/Cargo.toml) is
included too. It passes complete work requests into the Rust session host and
returns output, progress and trace references. It contains no private ASR map
builder or deployment keys. Developers can build it with Maturin and the
crate's locked dependencies; normal app users receive a compiled integration.
Building this library does not install a model or approve a runtime route.

| I want to... | Start here |
| --- | --- |
| Get my first result | Run the two CPU commands below. The first tests the backend. The second measures a calculation. |
| Try a real task | [Hardware and model guide](HARDWARE.md): find "Try a full conversation on CPU". Extract 16 appointments, change one and verify the result. |
| Add a device or format | [Extension guide](EXTENDING.md) and the C example below. |
| Ask an agent to help | Give it [AGENTS.md](AGENTS.md) and describe the outcome you want. |
| Share a fix or a result | [Open an issue or send a pull request](CONTRIBUTING.md). Keeping your changes private is fine too. |

**What's here:** the shared execution code, model modules, CPU, Vulkan and
CUDA paths, tests, and integration examples. **What's separate:** the Lokai
workspace and its tools, local app, Learning Lab, models, and private map
builder and signing services. This is not an installer for those products.
The examples below do not need those services, a Lokai account or a key.

Lokai's own code in this distribution uses [Apache-2.0](LICENSE), including
commercial use. The packaged app's terms are not extra conditions on this
code. See [NOTICE](NOTICE) and [upstream credits](THIRD_PARTY_NOTICES.txt).
Model packs and separately obtained dependencies have their own terms.

## Try it

Install stable Rust with Cargo and a native linker. Open a terminal in this
folder. Cargo may fetch locked dependencies from the registry on the first run.
Each crate has its own manifest and lockfile; there is no root workspace.

By default the crates share a single `target` folder at the top of the
repository. Build the next backend in the same checkout to reuse dependencies.
Cargo keeps debug and release output separate. Set `CARGO_TARGET_DIR` to
use another drive. Model packs are separate; never put them in `target`.
You can remove that folder when finished building without losing code,
weights or project files.

```sh
cargo test --locked --manifest-path native/lokai_backend_cpu/Cargo.toml
cargo run --locked --release --manifest-path native/lokai_backend_cpu/Cargo.toml --example causal_gqa_compare -- 3 8 64 512 2048 8192
```

The example compares serial attention with attention split across three CPU
threads. It repeats each measurement eight times for four context lengths.
Look for `exact=true` at each length. Times are **microseconds per component**,
not tokens per second or a promise that parallel execution is faster.
Try changing the thread count or the number of rows. A mismatch is a bug,
not an optimization.

## Repeat a module build on Linux

Use this optional check to compare **two clean builds** of the Qwen 3.6 /
Bonsai module, not to measure model speed. Start in a fresh extraction of a
trusted archive. You need Python 3.11+, Rust, the same linker, dependencies
and build environment for both runs. If you need to populate Cargo's cache,
run `cargo fetch --locked --manifest-path native/lokai_model_qwen36_module/Cargo.toml`
once with network access. The [rebuild script](rebuild_module.py) uses
Cargo offline. It does not load a model, install the library or authorize it.

```sh
python3 rebuild_module.py ../run-a
python3 rebuild_module.py ../run-b
cmp ../run-a/target/release/liblokai_model_qwen36_module.so ../run-b/target/release/liblokai_model_qwen36_module.so
```

Each destination must be new. The script checks the inventory for changed
files, copies the build inputs into a separate Cargo workspace and normalizes
paths in the compiled code. This release build drops local symbols, not the
module interface. It permits only the extra local development
dependencies already declared by the crates. It prints the tool versions,
lockfile and library hashes. No output from `cmp` and exit code 0 means the
two files match. This checks reproducibility on one setup, not authenticity
or compatibility across toolchains. Your usual per-crate builds are unchanged.

## Build your first extension in C

Compile a small CPU provider against the public header. The loader
will run it in the same process. Use the included source or code you have
reviewed yourself. Comparing a local hash checks that the file has not
changed; it does not make unknown native code safe.

On Linux:

```sh
provider="$PWD/liblokai_f32_linear_provider.so"
cc -std=c11 -O2 -fPIC -shared -I native/lokai_runtime_abi/include \
  native/lokai_runtime_abi/primitive_c_example/lokai_f32_linear_provider.c \
  -o "$provider"
digest=$(sha256sum "$provider" | cut -d" " -f1)
cargo run --release --locked --manifest-path native/lokai_runtime_loader/Cargo.toml \
  --example probe_primitive_module -- "$provider" "$digest" community.example.c.f32_linear.v1 cpu 2 3 1
cargo run --release --locked --manifest-path native/lokai_runtime_loader/Cargo.toml \
  --example probe_primitive_module -- "$provider" "$digest" community.example.c.f32_linear.v1 cpu 127 512 5
```

On Windows, open an x64 Developer PowerShell for Visual Studio with the C++
build tools installed. Change to the extracted source folder and run:

```powershell
cl.exe /nologo /std:c11 /O2 /LD /I native/lokai_runtime_abi/include native/lokai_runtime_abi/primitive_c_example/lokai_f32_linear_provider.c /link /OUT:lokai_f32_provider.dll
if ($LASTEXITCODE -ne 0) { throw "Provider build failed" }
$provider = (Resolve-Path .\lokai_f32_provider.dll).Path
$digest = (Get-FileHash -Algorithm SHA256 -LiteralPath $provider).Hash.ToLowerInvariant()
cargo run --release --locked --manifest-path native/lokai_runtime_loader/Cargo.toml --example probe_primitive_module -- $provider $digest community.example.c.f32_linear.v1 cpu 2 3 1
cargo run --release --locked --manifest-path native/lokai_runtime_loader/Cargo.toml --example probe_primitive_module -- $provider $digest community.example.c.f32_linear.v1 cpu 127 512 5
```

The last three numbers are rows, columns and repetitions. Check for
`exact_provider_parity`, `exact_fallback_parity` and
`strict_missing_provider_rejected`, all true. The first output sample is
`[1.5, 6]`. The second starts with `[-1, 0, 1]`. Start by changing the
loop in [the provider](native/lokai_runtime_abi/primitive_c_example/lokai_f32_linear_provider.c),
rebuild, recompute the digest and check both cases again. The generated
weights repeat every three values, so widths divisible by three can hide
errors by producing all zeros. This checks one operation, not a whole model
or automatic selection by the app.

## Optional hardware check

On Linux with an NVIDIA device, a working driver and the CUDA runtime on the
library path, run this separate check of event recording and completion:

```sh
cargo test --locked --manifest-path native/lokai_backend_cuda/Cargo.toml --lib native_event_runtime::tests::records_and_completes_a_real_default_stream_event -- --ignored --exact
```

Expect **one passed**. Zero tests is not a pass. This is a hardware check, not
an inference benchmark. It is intentionally outside the portable CPU tests.

For two complete model turns see **Run two turns on CUDA** in the
[hardware guide](HARDWARE.md). The optional Linux example uses your own
original Bonsai 27B Q1 pack. It verifies the executed kernels, output
integrity and retained context. You still need to review both answers.
See **What worked at long context** in the [hardware guide](HARDWARE.md)
for repeated measurements and a case where both engines missed records.

## Switching backends

Use the same checkout and build mode. This package builds the shared runtime
core as a Rust library, so switching backends does not continually replace
a shared dynamic library. The app build is unchanged. The core build adjustment and file digests are in `ENGINE_SOURCE.json`; all
crate lockfiles and Rust sources are unchanged.

Only if your integration needs the standalone C ABI library, build it once:

```sh
cargo rustc --locked --release --manifest-path native/lokai_runtime_core/Cargo.toml --lib --crate-type cdylib
```

## Check a Vulkan GPU

You can start on a graphics card you already own. This check runs the actual
attention kernels with generated numbers, not weights or a conversation.
Start with the portable tests, then try the device check with a Vulkan driver:

```sh
cargo test --locked --manifest-path native/lokai_backend_vulkan/Cargo.toml --features resident-graph --lib
cargo test --locked --manifest-path native/lokai_model_qwen3_vulkan/Cargo.toml --lib
cargo run --release --locked --manifest-path native/lokai_model_qwen3_vulkan/Cargo.toml --example attention_check
```

Look for four JSON lines with the expected device, four different storage modes
and `valid: true` in every attention result. Set `LOKAI_VULKAN_DEVICE_NAME` to
an exact device name to choose one card on a multi-GPU system. A device error
is not a pass. This checks numerics, not speed, memory fit or a complete chat.
[Hardware results and experiments](HARDWARE.md) explains the test, including
what helped two older GPUs and where a CPU was faster.

Already have a matching Qwen3 4B Q4 or Q8 pack? See **Try a full conversation
on CPU** in the [hardware guide](HARDWARE.md) to verify a 16-appointment
service log, edit one appointment and compare reuse with replay.

You can also [try a conversation](HARDWARE.md) on a Vulkan GPU or split it
between two different cards. This optional
example verifies local model files and uses the native graphs directly.
The guide also shows how to run them through the standard session host,
including an interrupted follow-up and a retry from the saved conversation.
It is not a way to enable graphics acceleration in the desktop app.

## Where to look next

| Question | Start here |
| --- | --- |
| What did I just run? | [CPU example](native/lokai_backend_cpu/examples/causal_gqa_compare.rs) and [attention](native/lokai_backend_cpu/src/causal_gqa.rs) |
| How is prompt work arranged? | [Prefill](native/lokai_prefill_engine/src/lib.rs) |
| How are model shapes described? | [Model configuration](native/lokai_model_qwen4_exp_mlf/src/source_config.rs) |
| How do components talk? | [Runtime ABI](native/lokai_runtime_abi/src/lib.rs) and [runtime core](native/lokai_runtime_core/src/lib.rs) |
| Where does a new backend fit? | [C example](native/lokai_runtime_abi/primitive_c_example/lokai_f32_linear_provider.c) and [CPU backend](native/lokai_backend_cpu/src/lib.rs) |

The other crates are here for inspection. Some optional tests, accelerated
backends and model examples need local fixtures, platform SDKs or model files
not in the repository. Only the commands above are the CPU quick start.

[ENGINE_SOURCE.json](ENGINE_SOURCE.json) records the size and SHA-256 of
every other file. Compare the archive itself with the separately provided
SHA-256 before unpacking. A checksum helps detect a changed copy; it is not
a publisher signature. See [CONTRIBUTING.md](CONTRIBUTING.md) to contribute.
