# Models In Lokai

## Use The App

Get the complete Lokai app from [lokai.io](https://lokai.io/#download). Open
**Models**, choose a model that fits your device, and let Lokai download and
verify it. You do not need to clone this repository, compile an engine, visit
Hugging Face, or create a cloud account for a public model download.

The app brings together chat, projects and tools, local knowledge, browser
work, Learning Lab workflows, and work across your own connected machines.
Use the download page for the packages actually published for each platform.
Native libraries must match the operating system and backend; a Windows DLL
does not become a Linux or Android library by copying it.

**First time here?** On Home, **Search the local library** works without a
model or an internet connection. For chat and tasks, choose **Choose a local
model**. Skip **Bring a model from another device** unless you already have
a copy. Pick the model for the app you're using:

- **Windows desktop:** Choose Qwen3 4B Q8 (4.30 GB download). The CPU
  check needs 5 GiB of free memory. If it reports low memory, close
  unused apps and choose **Check model** again. Don't download it twice.
  For Compact Q4 on Windows, use the separate [portable text runner](#portable-qwen3).
- **Linux desktop:** Start with Qwen3 4B Compact Q4 on a CPU. For pictures
  on a supported NVIDIA GPU, choose Qwen4.

When you see **Local answer verified**, choose **Open chat**. **Partner**
is where you talk to Lokai and follow the work.

## Update Lokai

On the computer running your workspace, open **App updates > Check for
updates** if you have it. You can read the release notes before deciding.
Daily checks are optional and run in that browser while the workspace is
visible. They never install anything. Older versions do not send alerts:
choose your platform on [Downloads](https://lokai.io/#download) instead.

**Windows or Linux**: You need the app, not a fresh copy of every model.

If the new workspace looks empty, keep the original folder. A new install
does not automatically move chats between folders. If you still have the
old workspace, reopen it on the same computer with the same account to
access saved work. Reusing model files is separate from restoring chats.

1. In the old workspace, open **Local models**. For each model, choose
   **Save model location** or **Where are my files? > Remember for future
   installs** if available.
2. Close the old app. Extract the new app into a **different folder**.
   Keep the old folder. This does not move your chats, projects or settings.
3. Under the same computer account, open **Local models** in the new app.
   Choose **Use saved model** or **Use existing files** and select the
   previous Lokai folder. Lokai checks that the files match the model.
   Keep the original files in place: the new app uses them directly.
4. Choose **Check model**. If the option to reuse files is missing, check
   the model version and platform before starting another large download.

**Android**: The separate phone download can be newer than the copy inside
the offline kit. Open the latest APK and choose **Update**. If Android
does not offer Update, keep your existing app. Uninstalling it can remove
your chats and settings.

## Start With A Goal

In the Linux workspace, type a goal on **Home**. Choose **Guide me through
setup**, then **Plan this with Lokai**. Review the draft in Partner. This asks
for advice, not permission to start using tools.

For repeated work, try **Projects > Text tools**. For example, ask Lokai
to turn a rough packing list into a checklist, remove duplicate lines and
tidy the spaces. Try it with sample text, check the result and save the
tool. Choose **Use your own wording**, enter **Pack these orders** and save
the wording. In that project, try:

```text
Use a shortcut to Pack these orders:
Pack   pears
Pack pears
Deliver to market
```

The saved steps can produce two checklist items without asking a model
to write or run new code. The wording belongs to that project.

## Find The Weights

The [Lokai MLF model library](https://huggingface.co/Lokai-Sovereign/lokai-mlf-catalog)
provides direct download links, model cards, sizes, source revisions, precision
details and manifests. Use that route for offline distribution, inspection,
or engine development. Normal app users can stay inside Lokai.

Source-precision MLF preserves the upstream tensor payloads. Mixed-precision
versions derive a different representation and record their source and recipe.
An upstream compressed representation imported into MLF is labeled as such;
it is not presented as a new Lokai quantization of the original checkpoint.

Model files, compiled execution support and a measured hardware result are
different things. The library distinguishes an installable pack from an
engineering artifact. Complete packs can be shared before an architecture is
implemented or optimized, so contributors can start from indexed weights.
Check the exact model version and device when comparing
[measured throughput and context](https://lokai.io/#performance).

### Which downloads work on Linux?

Check the [Linux pack list](https://huggingface.co/Lokai-Sovereign/lokai-mlf-catalog#which-packs-run-in-the-linux-app)
before downloading weights. It distinguishes chat and image input, image
generation, Model Workshop, and packs without a matching module in the app.

| What you want to do | In the Linux app | Choose one pack |
| --- | --- | --- |
| Chat on CPU | Chat | Qwen3 4B Compact Q4 or Q8 |
| Chat on a supported Radeon | Local models > Choose processor > Vulkan | Qwen3 4B Compact Q4 |
| Ask about text or images on NVIDIA | Chat | Qwen4 35B A3B |
| Make an image on NVIDIA | Create > Format > FLUX.1 Schnell | Mixed Q4/Q8 (20.48 GB), Q8 (22.63 GB) or Original BF16 (33.73 GB) |
| Try DeepSeek on a large machine | Linux: chat model menu > More options > DeepSeek | V4.1 Flash 1214 lookup Q4 or original, linked below |

### Switch between Radeon and CPU

In [Linux 2026.12.31.12](https://github.com/Lokai-io/lokai-engine/releases/tag/lokai-linux-2026.12.31.12),
open **Home > More tools > Local models** and install Compact Q4 once.
Select **Choose processor** on that model, then **Check model** after
switching. The choice applies to everyone using that installation.

- **CPU** is the default. Use it for tools and longer conversations
  (up to 8,192 tokens for the prompt and reply together).
- **Vulkan** is a chat-only trial for the AMD Radeon R9 200 / HD 7900
  Series (RADV TAHITI) with room for a 2,650 MiB GPU allocation and
  a 658 MiB system memory budget for the runner. Its **4,096-token**
  window keeps 16-bit history on both the card and in system RAM.
  On our tower it read 3,475 tokens at 53.2 tokens/s, retrieved a code,
  and reused 3,481 rows to answer a follow-up. A separate 104-token
  dispatch request ran at 95.6 tokens/s prefill and 32.9 tokens/s
  decode over 359 steps. If the card, driver or
  available memory doesn't match, use CPU with the same files.

These are the app's tested settings, not the model's maximum. For a
custom context or a different GPU, see [Portable Qwen3](https://github.com/Lokai-io/lokai-engine/blob/main/MODELS.md#portable-qwen3).

For FLUX, leave the [ZIP and matching manifest](https://huggingface.co/Lokai-Sovereign/lokai-mlf-catalog#make-images-with-flux1-schnell)
in Downloads and select **Install from Downloads** in Create. No chat pack is required.
The original BF16 option needs Linux app 2026.12.31.10 or newer.

On one RTX 3090, Studio reported 18.210 seconds for the first image
and 2.943 seconds for a second image with the same worker. Both used
the mixed Q4/Q8 pack at 512 x 512 and four steps. For a first comparison,
keep the model loaded and record both times, not just the faster one.
You can save the picture and open it in a vision chat for a second opinion;
the image generator does not need access to your accounts to make a draft.

Qwen3.8 **Dense** 27B and Qwen3.8 **Flash Next** are different models.
The dense download is not a substitute for a Flash Next pack.

## Portable Qwen3

[Download the portable runner](https://github.com/Lokai-io/lokai-engine/releases/tag/lokai-qwen3-portable-2026.12.31.3)
to chat in a terminal on a CPU or Vulkan graphics cards. No compiler, Python,
server or cloud account required. This is a separate local text program,
not an update to the desktop picker. Use the full app for tools, project
access, shared workspaces and governed actions.

1. Extract the runner. Keep its two small JSON file lists with the program.
2. Use your existing Lokai model folder, or extract one model ZIP:
   [Compact Q4, 2.28 GB](https://huggingface.co/Lokai-Sovereign/lokai-mlf-catalog/resolve/c583164e5158559970f46393157680c3ac91068a/packs/qwen3_4b_instruct_2507_q4_0_all_rank2_candidate/lokai-q4-test.zip?download=true)
   or [Q8, 4.30 GB](https://huggingface.co/Lokai-Sovereign/lokai-mlf-catalog/resolve/8509e028596f7dd1b1c9986162a97124523cacbc/packs/qwen3_4b_instruct_2507_q8/qwen3_4b_instruct_2507_q8.public_runtime_pack.zip?download=true).
   Keep each extracted pack in its own folder. The app still imports ZIPs.
3. Run `lokai-qwen3` from a terminal. Enter the folder you extracted into
   or the folder containing `public_runtime`. Press Enter for Q4 or type
   `q8`. File checks on a hard drive can take a couple of minutes.
4. Ask a question. Try a follow-up, then `/new` for a clean conversation.
   Type `/quit` to exit. The runner doesn't save chats or call the network.
   Your terminal can still keep scrollback.

Auto prefers a single dedicated GPU, then a pair if needed, then the CPU
with the **same weights**. It uses the driver budget and measured settings
for the Radeon Tahiti and GTX 960, not a benchmark of every possible card.
The opening line names the actual route. Integrated graphics share RAM
with the CPU and are opt-in. Start with Q4 on a 3 or 4 GB card.
We tested dedicated Vulkan cards on Linux. On a Windows N100, CPU chat
worked but forcing Intel UHD timed out before the first answer. Leave
that machine on Auto. The two driver names it reports are not two GPUs.

From the runner directory, use `./lokai-qwen3 --devices` to see the choices.
Try `./lokai-qwen3 "/path/to/folder" q4 cpu` or replace `cpu` with `vulkan`
or a quoted device name. An explicit choice won't switch to a different
backend. To request a larger window, use e.g.
`./lokai-qwen3 "/path/to/folder" q8 auto 16384`. The CPU grows history on
demand. The GPU reserves it at startup. Model limits are not promises that
a window fits in available memory. No answer moves between devices mid-turn.

**Longer conversations on a small card.** In the portable runner, ask
for a window explicitly to let a dedicated Vulkan card use system RAM
for history. Lokai tries GPU-only options first. The weights still have
to fit on the graphics card for this fallback. If the driver cannot
report a separate RAM budget, use a smaller window or CPU.

- `./lokai-qwen3 "/path/to/folder" q4 auto 8192` requests 8,192 tokens
  including the answer. The normal 16-bit history needs 1,152 MiB.
- `./lokai-qwen3 "/path/to/folder" q4 vulkan 8192:recent` keeps the current
  and preceding pages at 16 bits and reads older history at 8 bits. It needs
  **684 MiB** for history, including space to undo an unfinished answer.
  At `4096:recent` that drops to **387 MiB**.
- `./lokai-qwen3 "/path/to/folder" q4 vulkan 8192:q8` uses 8 bits throughout
  and needs 594 MiB for history. Both compressed settings are experimental.
  They can change answers, not model weights. Start without a suffix if
  accuracy matters most. Neither option requires a different model download.
- An optional last number, e.g. `8192:q8 2650`, limits each GPU to at
  most 2,650 MiB for the runner's allocations. It cannot raise the
  driver's budget. On Windows use `.\lokai-qwen3.exe` in PowerShell.

The opening line shows the selected device and where history lives.
Reading it from system RAM can be slower. If speed matters more than
length, leave the window on Auto. These switches do not change the app.

To build from this repo: `cargo build --locked --release --manifest-path portable_qwen3/Cargo.toml`.
Keep the download's `q4.json` and `q8.json` beside the binary, even with
installed weights. The engine checks the exact file lists and model files.

### What about larger models?

DeepSeek in the Linux app runs on CPU by default; see the requirements
below. Qwen4 35B chat in that app requires NVIDIA. For the original
Bonsai 27B Q1 pack, [the CUDA source example](HARDWARE.md) is separate from
the app. Earlier Bonsai tests on an Intel mini PC and an Android phone used
CPU execution and Vulkan for parts of prompt processing. They are not
Bonsai options in this runner or the current Android app.

## Voice Typing On Android

The [Lokai Android app](https://github.com/Lokai-io/lokai-engine/releases/tag/lokai-android-2026.12.30.2)
shows a draft while you talk. If you want a second check when you pause,
open **Voice > English dictation: Add Enhanced > Download**. Your browser downloads
the [English Parakeet pack](https://huggingface.co/Lokai-Sovereign/Parakeet-TDT-0.6B-v2-English-Android)
(about 662 MB). Return to the same menu and tap **Choose ZIP**. Leave it zipped.

Recognition runs on your phone. Enhanced checks English in the keyboard,
chat and voice translator. It does not change the speaking voice or Persian
recognition. The receiving app gets the text you insert.

**Translate > Conversation** lets you edit a misheard turn and update just
that translation. **One phrase** lets you review before translating. Both
work in English and Persian without a chat model.

**Translate > More languages** uses your installed Qwen3 4B model for text
outside your chat history. Search by language name and swap to translate
back. Android supplies the list of languages, not a quality guarantee.

## DeepSeek V4.1 Flash

**[Lokai for Linux 2027.01.01.1](https://github.com/Lokai-io/lokai-engine/releases/tag/lokai-linux-2027.01.01.1)
includes the DeepSeek runner.** Choose the [418 GB lookup pack](https://huggingface.co/Lokai-Sovereign/DeepSeek-V4.1-Flash-1214-MLF/tree/lookup-q4)
or [510 GB original](https://huggingface.co/Lokai-Sovereign/DeepSeek-V4.1-Flash-1214-MLF).
Leave the volumes zipped. Open **Set up DeepSeek.sh** and choose the folder
with `mlf.index.json`. After the one-time file check, refresh Models. In the
chat model menu, choose **More options > DeepSeek V4.1 Flash** to try one
question. On a paired workspace, the connected server must have the pack
set up. This shortcut opens the same test as **Model Workshop**. Each question
starts with fresh context. Within the same
session, the app can keep the weights loaded for one minute between questions
without changing your regular model. For a conversation with follow-ups,
open a terminal in the **DeepSeek** folder and run
`sh "Start DeepSeek.sh" "/path/to/model"`. CPU is the default. The app release
includes instructions for NVIDIA. No extra runner download is needed.

**Keeping the older Linux app?** [Download the optional Linux runner](https://github.com/Lokai-io/lokai-engine/releases/download/lokai-deepseek-linux-2026.12.31.9/Lokai-DeepSeek-Linux-x86_64.zip)
and extract it separately. Set `LOKAI_APP_DIR` to the absolute path of the
Linux app's **App** folder. In the new DeepSeek folder, run
`sh "Start DeepSeek.sh" "/path/to/model"` to chat locally. This reuses the
Linux app's Python and tokenizer without changing the app. It includes
CPU and NVIDIA kernels, not weights. See the [setup and GPU options](https://github.com/Lokai-io/lokai-engine/releases/tag/lokai-deepseek-linux-2026.12.31.9)
for requirements, download verification and an RTX 3090 example.
This standalone release checks volumes in parallel on detected Linux SSDs.
Its optional `--shared-fp8-prompt` flag reuses CPU work across prompt rows.
The CPU and GPU work on different experts at the same time. This version
reuses input data across four FP4 rows on AVX-512 CPUs and reuses GPU
memory when swapping experts of the same shape. No new weights are needed.
Version .9 also batches work that prepares the prompt. The default 64 rows
are a processing block, not a context limit. [See the timing comparison](https://lokai.io/benchmarks.md#deepseek-v41-flash).

For separate tasks, add `--independent-json` and send one line per request,
for example `{"id":"first","prompt":"What is 17 + 25?"}`. Each reply has
its request ID. The runner keeps weights loaded but starts each prompt
without earlier messages. Close input to release it. For follow-up questions
use normal chat instead. On compatible NVIDIA cards, `--cuda-attention` is
an optional experiment, not the default. Version .9 includes batched prompt
attention and aligns rounding when experts move between CPU and GPU.
Linux app 2026.12.31.2 includes .6. The standalone download doesn't update
Model Workshop in that app.

On the dual Xeon and RTX 3090 below, a warm dispatch run with the Q4 lookup
pack took 58.02 seconds to decode 313 steps versus 58.84 seconds on the
prior runner in the .5 comparison. Including time to first token, both took about 74 seconds.
Switching tasks made a bigger difference: generating a Python function and
tests took 101.07 seconds of decode after a switch and 59.02 on a repeat
(289 steps, 65.47 GB versus 3 MB of disk reads). Both tasks produced the
same tokens and expert routes across versions.

This separate download does not change the Workshop in an existing installation.
The latest ZIP includes the matching source and tests. On the dual Xeon
system below, the CPU-only path reduced time to first token from 31.89 to
10.83 seconds on one warm 20-token prompt with the original pack. It reads
the vocabulary directly instead of keeping a 2.47 GiB expanded copy.

The [standalone runner and converter](https://github.com/Lokai-io/lokai-engine/releases/tag/lokai-deepseek-2026.12.31.1)
can read the original 1214 safetensors or
[mapped Lokai MLF weights](https://huggingface.co/Lokai-Sovereign/DeepSeek-V4.1-Flash-1214-MLF).
The source-precision pack preserves all 96,085 tensors. Follow the model
page for the index and download instructions. Keep the 48 weight files
zipped (510 GB in total). You only need to
extract the small runner ZIP attached to the GitHub release.

Use `--stream-json` for live text. For follow-up questions, add
`--conversation` to keep one person's completed turns in memory. For
independent requests, use `--stdin-lines` instead. End input to release the model.

The runner can keep frequently selected experts and shared projections
on an NVIDIA GPU while CPU workers run other experts from mapped files.
On a repeated 64-token dispatch prompt with Q4 lookup, the new setup
finished in 24.57 seconds versus 68.04 on the previous release, with the
same answer and expert routes. That is one warm test, not cold startup.
We used two Xeon Platinum 8160 CPUs, 187 GiB RAM, NVMe and one RTX 3090.
See the release for settings and CPU-only instructions in the attached ZIP.
The runner handles text, not images or draft prediction. For a continuing
conversation, use the terminal rather than the single-question shortcut.
The [smaller pack](https://huggingface.co/Lokai-Sovereign/DeepSeek-V4.1-Flash-1214-MLF/tree/lookup-q4)
uses Q4 for two lookup tables, not the whole model. Choose it for storage
(418 GB instead of 510 GB), not a guaranteed speedup. It can change answers.
The runner and weights each include their own license.

## Bring Or Extend A Model

### Gemma and Nemotron

These are engine development starting points, not installed chat options.
The source tree does not include model weights.

| Model | Where to start | What's missing from the app |
| --- | --- | --- |
| [Gemma 4 E2B IT](https://huggingface.co/google/gemma-4-E2B-it) | `native/lokai_model_gemma4_cpu_module` builds a BF16 or Q8 CPU text module. The image encoder is in `native/lokai_model_gemma4/src/vision.rs`. | An installable pack and runtime binding. The text module does not provide image or audio chat. |
| [NVIDIA Nemotron 3 Nano 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16) | `native/lokai_model_nemotron_h_core` checks dimensions and the layer sequence. | The core is for planning. It does not generate tokens or run a conversation. |

To exercise the code without downloading model weights, run these commands
from the source root with Rust and Cargo installed:

```sh
cargo test --locked --lib --manifest-path native/lokai_model_gemma4_cpu_module/Cargo.toml
cargo test --locked --lib --manifest-path native/lokai_model_gemma4_cpu_module/Cargo.toml --no-default-features --features q8_0_g32
cargo test --locked --lib --manifest-path native/lokai_model_nemotron_h_core/Cargo.toml
```

### Import your own files

Lokai's import tools accept Safetensors, GGUF and existing MLF packs. The model
workshop connects those tools to a reviewable chat request. Describe the model
or provide the files and explain what you want it to do; you do not need to
know the engine's internal paths. Current import and compression instructions
are in the [model library guide](https://huggingface.co/Lokai-Sovereign/lokai-mlf-catalog/blob/main/docs/MODEL_IMPORT_AND_COMPRESSION.md).

Importing weights does not implement a missing architecture or kernel. To add
one, reuse the [shared engine boundaries](EXTENDING.md), implement only the
model-specific operations, and test useful output, cold and reused context,
restart, and sustained throughput. Preserve vision or other sensitive tensors
where needed and compare a compressed candidate with its source.

You can extend your own hardware or workflow support and keep it private, or
[contribute a change](CONTRIBUTING.md). The engine's Apache-2.0 license applies
to its code; model weights retain their upstream terms.

## Follow The Project

- [GitHub organization](https://github.com/Lokai-io)
- [Website and complete app downloads](https://lokai.io/)
- [X](https://x.com/lokaisovereign)
- [Video demonstrations](https://www.youtube.com/@lokaisovereign)
