# Qwen4 Larger-Context Delivery

Lokai's Qwen4 text runtime now has a measured 1,048,576-row native context
scope. This extends the existing public model body, not a different checkpoint,
quantization, or speculative decoder. The source model declares that capacity.

The current module completed a 1,000,000-token synthetic equipment log and a
retained correction, reaching 1,000,316 retained rows. The first request took
657.341090 seconds of native prefill, or 1,521.28 input tokens/s. Its 135-token
answer took 2.437019 seconds of native decode, or 55.40 tokens/s. The retained
correction generated 135 tokens in 2.065287 native decode seconds, or 65.37
tokens/s. Hardware was the same RTX 3090 server used by the public Qwen4 lane.

The log repeated maintenance records and supplied the delivery excerpts at its
end. Both answers preserved the delivery facts and the second incorporated the
changed order. This establishes physical context pressure and retained-state
correction. It is not unaided million-token recall or a general reasoning score.
Native phase timings are not complete request wall time.

## What Changed

The measured large-context recipe uses 32,768-row prefill slabs. It preserves
the existing model, KV precision, completion behavior and execution machinery.
ASR chooses between the existing short-context recipe and the measured larger
recipe using the greater of the full prompt and retained context shape. A short
message appended to a large retained session must not select a small-context
recipe merely because that message is short.

The host adds one exact reviewed release identity for the extended text scope.
The prior CPU approval is preserved. Native packet admission, invalid-packet
rejection, capture-on/off token comparison, retained work, repair and
cancellation checks passed on that host. These are distinct from the complete
application's installation and user-workflow checks.

The unchanged image companion also passed against the new composed host. Its
separate measured image contract remains 65,536 rows. The million-token text
measurement must not be advertised as million-token multimodal qualification.

## Source And Installed Apps

This document accompanies the engine source update. Source publication alone
does not replace an installed binary, grant another model a larger context
scope, or establish that every input surface can ingest a million-token file.
Use the complete app and its release notes from [Lokai downloads](https://lokai.io/#download)
for the installed feature set. Model-specific token budgeting, the input
transport, attachment ingestion and runtime memory admission remain separate
parts of that path. A changed module or hardware recipe needs its own measured
work and package qualification; it does not inherit these numbers by name.
