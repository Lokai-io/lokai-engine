# Working with Lokai Engine and Runtime

Read [README](README.md) for the quick start, [LICENSE](LICENSE) for use
and [EXTENDING.md](EXTENDING.md) for the module boundaries.

- Start from the user's outcome and hardware. Try the generated CPU example
  first. With permission, use a matching local model pack outside the tree
  for real inference. Do not fetch a model or publish anything implicitly.
- Use the crate's own locked manifest and the shared ignored target/ folder.
  Use a separate CARGO_TARGET_DIR for an exact source inventory comparison.
  A root workspace is not required. The core cdylib build is opt-in.
- For GPU work, start with [HARDWARE.md](HARDWARE.md). Record the device
  actually selected, not just installed hardware. Preserve a working path.
- Check before/after output, changed follow-up, cold and reused context and
  restart. Report missing equipment as untested, and component time as
  component time. Include errors, not just a peak speed.
- Never assume this checkout can sign, authorize or ship a build. Keep
  model data, private traces and local paths outside contributions. Give
  the user a concise explanation of what worked, how to repeat it and
  what is still unproven. See [CONTRIBUTING.md](CONTRIBUTING.md).
