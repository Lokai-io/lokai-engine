# Qwen4 Native Top-K Trace Update

Source update, 27 December 2026. This is not a new qualified application binary.

The Qwen4 module previously returned its top-k trace as JSON bytes through the
native trace ABI. The shared learning reader expects the typed `LKTOPK1` format
already used by other modules. A byte container alone does not make its payload
a typed binary trace. The source producer now emits that shared binary format.

The payload binds its width, row count and work-contract identity. Each row
retains the selected token and captured scores. The selected token is placed
first for reader compatibility, including sampled selections; this ordering
does not change token selection, scores, model math or normal non-capture work.
Malformed, missing-selected-token and nonfinite records are rejected.

The original-checkout Windows unit suite passed 74 tests with one ignored CPU
cost probe. A Rust-emitted binary fixture was also parsed by the public Python
reader, checking width, selected token and work-contract identity. These are
format and module tests, not a new inference-speed or trained-adapter result.

The rebuilt Linux CUDA candidate has since passed actual two-turn native work,
capture-on/off token comparison, retained-context readback, rejected-state
repair and cancellation checks. A separate private Learning Lab integration
captured a 398-token response with top-64 scores and exact prompt IDs, then
passed the existing binary teacher-cache bridge. No adapter was trained or
promoted. This is measured candidate integration, not a claim that the current
download already contains the changed module or passes its installed Lab test.

The rebuilt host has now passed actual product-packet admission, invalid-packet
rejection, and native work/trace/recovery checks. A fresh repeated measurement
on this module completed two matching five-turn retained workloads, with a
minimum 936.7 tok/s prefill and 79.1 tok/s decode on the test server. The CPU
module was preserved, and the unchanged image companion passed cold, resident,
restarted and private-image work against the new host. These measurements are
not an all-context performance claim. Complete-app installation, Learning Lab,
restart and release checks remain separate from this source publication.

Build a candidate with the crate's locked manifest and test it in your own
deployment. A changed native module still needs actual model execution,
capture, ordinary work and release qualification before it replaces a shipped
application's module. The previous application's qualification and performance
measurements are not inherited by changing a source file or an inventory hash.

The Learning Lab wrapper and collector corrections are being qualified in the
complete application. Its default download is not silently replaced by this
source commit. See the [logit-adapter paper](https://lokai.io/papers/LOGIT_ADAPTER_PUBLIC.md)
for the distinction between top-k targets, full logits, capture and training.
