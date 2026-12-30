# Build with us

You can change this code and use it privately. No account with Lokai,
contribution, or approval from the maintainers is required to do that.
You can also distribute your changes under the terms of [Apache-2.0](LICENSE).
Retain the applicable notices, include the license and identify changed files
as the license describes. See [third-party credits](THIRD_PARTY_NOTICES.txt).

## Pick a first project

- **Test a device.** Run the small CPU example in the [README](README.md).
  A missing build step on your machine is a useful first issue.
- **Bring a Mac.** Try the CPU build on Apple silicon and report the first
  result or blocker. For Metal, start with one operation and compare its
  output to the CPU version before tackling a full model.
- **Speed up a model.** Pick a reproducible slow case on your GPU or CPU.
  Show prompt processing and generation separately, including any tradeoff
  in memory use or answer quality.

[Open an issue](https://github.com/Lokai-io/lokai-engine/issues/new) to
compare notes or [start building](EXTENDING.md) right away.

## Share a result, not your private work

An issue is enough for a question, a missing device or a result. Use a small
made-up example and include what you expected, what happened, the version,
relevant device, and how to repeat it. A correction or clearer instruction
is as useful as a code change.

For a speed comparison, report both answers and both timings on the same
hardware and model representation. Say how much context was new or reused.
Record whether the work completed after an edit and a restart. Keep the
report short. Avoid personal paths, access tokens, chats, raw traces, local
documents, device identifiers and model files. A public post is public.

## Send a pull request

1. Fork the repository on GitHub and make a branch for one change. Work
   from the public source, not a copy of an installed workspace.
2. Run the smallest example that shows the difference. Include a regression
   test or a reproducible example. Follow [the extension guide](EXTENDING.md)
   for new execution paths. Report hardware you could not test.
3. Check the diff for unrelated files, rights to the material you added,
   and upstream licenses. Attribute any adaptations and keep notices.
4. Open a pull request against the default branch with your result. A
   maintainer can reproduce it and review the change before merging.
   A merge is not a signed build or a new runtime default.

Unless explicitly stated otherwise, contributions intentionally submitted
for inclusion are under Apache-2.0, as described in section 5 of [LICENSE](LICENSE).
Submit only work you have the right to contribute on those terms. These terms
apply to this repository, not to separate products or your own private use.

GitHub and optional in-app community review are separate. A local experiment
does not submit a pull request. A pull request does not enroll your device
or share your other work. Do not use public issues for confidential reports.
