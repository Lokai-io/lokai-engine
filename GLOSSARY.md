# Lokai System Names

Lokai is the complete intelligence fabric. These names describe different parts
of that system, not three separate apps a user has to assemble.

| Name | Full Name | What It Does |
| --- | --- | --- |
| ASR / Phase A | Aether Stream Router | Routes and composes work: relevant knowledge, capabilities, models, adapters, hardware, runtime profiles, authority and continuity. |
| USE / Phase B | Universal Stream Engine | Executes the model through the shared native spine and model/backend modules, returning output and execution evidence. |
| TSE / Phase C | Tensor Shard Engine | Experimental policy-driven sparse execution using tensor identities, touches and Phase-B evidence. |

## ASR: Decide And Support

ASR is the control plane, not just a search box. Grounding, runtime composition,
governance, escalation and progress support are separate responsibilities with
separate evidence. A routing decision is not proof that an engine consumed that
decision or skipped computation. Read the
[ASR evidence status](https://github.com/Lokai-io/lokai.io/blob/main/papers/ASR_EVIDENCE_STATUS.md)
for measured comparisons and remaining questions.

Here ASR does **not** mean automatic speech recognition. Voice transcription is
a separate capability, often called speech-to-text or STT.

## USE: Execute And Observe

The Universal Stream Engine is the shared execution machinery, not a particular
model, quantization or GPU backend. A model module supplies architecture-specific
behavior; backend and quantization components supply compatible operations.
Grouping and fusion can keep execution fast while preserving tensor identities
for inspection. Native MoE expert routing is part of the model's normal execution;
it is not by itself proof of additional learned tensor sparsity.

## TSE: Select Less Computation

The Tensor Shard Engine is the Phase-C sparsity path. Its policies may use
predictors and measurements to propose less computation. A candidate must be
tested on useful output, sustained speed, context and recovery. TSE is not a
claim that every shipped model already uses learned tensor-level sparsity.

## Other Useful Names

- **MLF:** Lokai's tensor-sharded model representation and associated metadata.
  Source-precision, mixed-precision and imported compressed packs are different origins.
- **Warden:** execution oversight and continuation/repair control at the runtime's
  supported boundaries. Its implemented surfaces vary with the execution lane.
- **Binary sidecar:** structured trace data stored alongside a run, not a model
  checkpoint or a signature by itself.
- **Receipt:** a record of a decision, action or execution result. An integrity
  hash is not the same thing as a cryptographic signature or permission.
- **Release signature:** identifies the publisher of an exact artifact. Its public
  verification key is shareable; its private signing key is not shipped.
- **Deployment authority:** the owner's local permissions and trust decisions.
  Trusting our release does not give us ownership of the user's work or keys.
  Local extension approval, hardware binding and public release admission are
  different checks; one must not be advertised as proof of all three.

The historical naming contract uses **Universal Stream Engine**, not Universal
Shard Engine, and **Tensor Shard Engine**, not Tensor Stream Engine. Internal
API keys remain `phase_a`, `phase_b` and `phase_c` for compatibility.
