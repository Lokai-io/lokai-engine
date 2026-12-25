# Make the next device or model work

Start small enough to see what changed. A backend supplies operations. A
model module describes an architecture and its state. The runtime combines
them. A new pack for an existing architecture may only need a new format
reader, not a second engine.

## A working first extension

Run "Build your first extension in C" in [README.md](README.md). It builds
a [small provider](native/lokai_runtime_abi/primitive_c_example/lokai_f32_linear_provider.c)
against the [runtime interface](native/lokai_runtime_abi/src/lib.rs).
Make a copy for your experiment. Compare one operation with the
[CPU implementation](native/lokai_backend_cpu/src/lib.rs) on known inputs.
Include odd dimensions and an unsupported case. Report unsupported work to
the caller; a silent fallback makes both performance and correctness hard
to diagnose.

## Choose the seam

| Your change | Good starting point | What to check |
| --- | --- | --- |
| Model family | [Model configuration](native/lokai_model_qwen4_exp_mlf/src/source_config.rs) | Names, shapes, tokenizer, stop tokens, optional vision components and state layout |
| Weight representation | [Packed formats](native/lokai_quant_q4_q5_q8/src/lib.rs) | A known block, scales, row ends, precision exceptions and head output |
| Faster prompt | [Shared prefill](native/lokai_prefill_engine/src/lib.rs) | One row, short input, uneven last tile, a long prompt, and a reused prefix |
| New device | [Backend integration](native/lokai_backend_vulkan/src/lib.rs) | Device, memory available, work grouped, transfer cost, and behavior when unavailable |
| Runtime selection | [Core](native/lokai_runtime_core/src/lib.rs) | Which implementation actually loaded and what happens if its capabilities do not match |

Describe the input once and keep per-device packing or caching behind the
backend boundary. Reuse the common runtime and test the model-specific
parts separately. The optional GPU matrix provider under
`native/lokai_backend_cuda/providers/q4_k_mmq` needs an external compatible
llama.cpp tree for ggml. It is not required for the CPU start. See
[notices](THIRD_PARTY_NOTICES.txt) and the provider's CMakeLists.txt.

## What counts as a win?

Try [the callback task](cpu_callbacks.json) in [HARDWARE.md](HARDWARE.md).
The output should preserve every requested record and apply one correction.
Compare a fresh run with reuse, then restart and try again. For a timing
claim give the pack and revision, backend, prompt and output sizes, new and
reused context, time to first visible output, sustained speed, and memory
used. Include an ordinary short request and a long one. Label synthetic
and real results separately. A changed model, quantization, batch size,
or draft mode is a different comparison, not a free speedup.

Keep your implementation private or open a [pull request](CONTRIBUTING.md).
Working on your hardware is a useful result even if no one else has tried it.
