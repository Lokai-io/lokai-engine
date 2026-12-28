# Compact Qwen3 and long Flash Next decode

## Run Compact on Android

Download [Qwen3 4B Compact (2.28 GB)](https://huggingface.co/Lokai-Sovereign/lokai-mlf-catalog/resolve/c583164e5158559970f46393157680c3ac91068a/packs/qwen3_4b_instruct_2507_q4_0_all_rank2_candidate/lokai-q4-test.zip?download=true).
In [Lokai for Android](https://lokai.io/#download), select Compact and choose
the downloaded ZIP. Leave the ZIP intact for import. The filename
`lokai-q4-test.zip` matches the existing Android importer. It checks 407
files, including 398 tensor shards. The ZIP also contains the license and notice.

ZIP SHA-256: `fd2dc53bd5b19f5d7b307e0c90e26d8ab4d5e830e2a92b8d337eb9577d5e4111`.

This ZIP also includes the desktop inventory. Keep the matching
[pack manifest](https://huggingface.co/Lokai-Sovereign/lokai-mlf-catalog/resolve/c583164e5158559970f46393157680c3ac91068a/packs/qwen3_4b_instruct_2507_q4_0_all_rank2_candidate/qwen3_4b_instruct_2507_q4_0_all_rank2_candidate.pack_manifest.json?download=true)
beside it for offline transfer. The earlier Android ZIP still works on the
phone. Its 407 model files are unchanged, so installed users need no update.

## Build the CPU module from this source

Compact quantizes all 253 matrices, including the tied embedding/output
matrix, to Q4_0. It retains 145 BF16 vectors. Its model ID is
`qwen3_4b_instruct_2507_q4_0_all_rank2_candidate`. This is **not** the
older `q4` variant. Keep the model identity intact. Q8 remains the default.

From the source root, select the variant before building. In PowerShell:

```powershell
$env:LOKAI_QWEN3_CPU_VARIANT = "q4_all_rank2"
```

In a POSIX shell:

```sh
export LOKAI_QWEN3_CPU_VARIANT=q4_all_rank2
```

On x86-64, use the same feature set as the Windows engine checks.
It includes the packed projection kernels, feed-forward panels and
head-major attention cache. The prompt and decode kernels still use
hardware-specific dispatch. This feature set also works with the Q8 variant.

```sh
cargo build --locked --release --manifest-path native/lokai_model_qwen3_cpu/Cargo.toml --features optimized-x86 --lib --example qwen3_cpu_abi_session_canary
```

For the baseline build, replace `optimized-x86` with `governed-cpu-trial`.
For a native test, extract the ZIP on the computer. Use the model ID
directory under `public_runtime/weights/packs/active/` as the pack root.
Download [q4.json](https://huggingface.co/Lokai-Sovereign/lokai-mlf-catalog/resolve/c583164e5158559970f46393157680c3ac91068a/packs/qwen3_4b_instruct_2507_q4_0_all_rank2_candidate/q4.json?download=true) as the identity manifest.
It is byte-identical to `assets/q4.json` inside the 2026.12.26.5 Android APK.
The example accepts
the absolute pack directory, absolute identity file, comma-separated prompt
token IDs from the included tokenizer, requested steps, maximum steps,
context rows, repeat count and optional receipt path, in that order.
This builds the native module, not a new desktop installer. A desktop
installation needs a corresponding runtime binding.

On an Intel N100 with four threads, a 49-token prompt about loading a
truck generated the same 104 token IDs with both builds. The baseline
read 7.07 tokens/s and generated 3.10 steps/s; the optimized build read
18.47 tokens/s and generated 5.82 steps/s. This is one CPU session, not
a sustained workload or an Android measurement. The comparison used
`LOKAI_QWEN3_CPU_ABI_CANARY_PREFILL_MODE=block_major_causal_canary`,
`LOKAI_QWEN3_CPU_ABI_CANARY_PROJECTION_MODE=avx2_classic_integer` and
`RAYON_NUM_THREADS=4`. Both runs used an 8,192-row allocation.

## Flash Next on the RTX 3090

Long-context decode spends time selecting which blocks of earlier text
to attend to. On SM86, the sparse radix path now splits that work across
the GPU and merges the selections once there are more than 8,192 complete
four-token blocks. That is a change of algorithm, not a context limit.
The automatic choice requires the matching Flash Next attention shape and
a runtime already using sparse radix selection. It does not enable sparse
attention for other models or change KV precision.

Setting either `LOKAI_QWEN4EXP_CUDA_QSA_WIDE_RADIX_DECODE` or
`LOKAI_QWEN4EXP_CUDA_QSA_PARTITIONED_RADIX_DECODE` explicitly overrides
automatic pairing. Set both to 0 for the original radix selection or
both to 1 to request the paired implementation on supported hardware.

To compare block IDs with the serial selector on an idle SM86 GPU under Linux:

```sh
cargo test --locked --manifest-path native/lokai_backend_cuda/Cargo.toml --features vision-rows --lib qwen4exp_sparse_indexed_attention_runtime::tests::radix_decode_selection_matches_serial_ids_on_device -- --ignored --exact
```

This checks the kernel, including ties, not end-to-end model speed. This
source update does not install Flash Next weights or change existing binaries.
