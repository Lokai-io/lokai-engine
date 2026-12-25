"""Compare complete native Qwen3 CPU runs without duplicating receipt payloads.

This is a diagnostic runner, not installed-product or live ASR authority proof.
Inputs and decoded output stay in the requested evidence directory.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def summarize(receipt, expected_ids=None, *, expected_turns=None):
    rows = []
    for execution in receipt["executions"]:
        native = execution["receipt"]
        ids = execution["generated_token_ids"]
        control = expected_ids if expected_turns is None else expected_turns[len(rows)]
        batch = native.get("prompt_batch_receipt") or {}
        times = native.get("row_wall_us") or []
        elapsed = batch.get("elapsed_us", 0)
        stages = {}
        row_receipts = native.get("row_receipts") or []
        for row in row_receipts:
            if row.get("phase") != "decode":
                continue
            for name, value in (row.get("block_stage_sums_us") or {}).items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    stages[name] = stages.get(name, 0) + value
        finite_counts = [source.get("nonfinite_count") for source in
            [native, native.get("native_warden") or {}, batch, *row_receipts]]
        finite_counts = [value for value in finite_counts if isinstance(value, int) and not isinstance(value, bool)]
        rows.append({
            "generated_tokens": len(ids),
            "natural_stop": native.get("stop_reason") == "stop_token",
            "full_depth_executed": native.get("full_depth_executed"),
            "nonfinite_count": max(finite_counts) if finite_counts else None,
            "output_sha256": execution["generated_token_ids_sha256"],
            "all_output_ids_equal_control": None if control is None else ids == control,
            "prompt_tokens": native.get("prompt_token_count"),
            "cache_rows_before": native.get("cache_rows_before"),
            "cache_rows_after": native.get("cache_rows_after"),
            "async_progress_drained": native.get("async_progress_drained"),
            "prefill_stage_sums_us": batch.get("block_stage_sums_us") or {},
            "host_wall_seconds": execution["host_wall_us"] / 1e6,
            "prefill_tokens_per_second": batch.get("row_count", 0) * 1e6 / elapsed if elapsed else None,
            "decode_steps": len(times),
            "decode_steps_per_second": len(times) * 1e6 / sum(times) if times and sum(times) else None,
            "projection_provider": native.get("projection_provider"),
            "attention_schedule": native.get("cpu_attention_schedule"),
            "single_row_group": native.get("cpu_single_row_group"),
            "runtime_thread_policy": native.get("runtime_thread_policy"),
            "decode_stage_sums_us": stages,
        })
    return rows


def retained_summary(receipt, rows, suffix_count):
    checks = receipt.get("retained_comparison") or {}
    if len(rows) != 3 or checks.get("suffix_rows") != suffix_count:
        raise RuntimeError("missing_retained_comparison")
    start, warm, cold = rows
    reused = warm["cache_rows_before"]
    if not (
        checks.get("exact_replay_match") is True
        and checks.get("invalid_appends_rejected") == 2
        and isinstance(reused, int) and reused > 0
        and reused == start["cache_rows_after"]
        and warm["prompt_tokens"] == suffix_count + 1
        and cold["prompt_tokens"] == reused + warm["prompt_tokens"]
        and cold["cache_rows_before"] == 0
        and warm["cache_rows_after"] == cold["cache_rows_after"]
        and warm["output_sha256"] == cold["output_sha256"]
        and receipt["executions"][1]["generated_token_ids"] == receipt["executions"][2]["generated_token_ids"]
    ):
        raise RuntimeError("retained_comparison_mismatch")
    valid = all(row["natural_stop"] and row["full_depth_executed"] is True
                and row["nonfinite_count"] == 0 and row["generated_tokens"] > 0
                and row["host_wall_seconds"] > 0 and row["all_output_ids_equal_control"] is not False
                for row in rows)
    return {
        **checks, "reused_rows": reused, "eligible_for_timing_comparison": valid,
        "followup_wall_speedup": cold["host_wall_seconds"] / warm["host_wall_seconds"] if valid else None,
    }


class ExampleTokenizer:
    """Run the preview's native tokenizer without putting chat text or token IDs in argv."""

    def __init__(self, directory):
        suffix = ".exe" if os.name == "nt" else ""
        self.encoder, self.decoder = [
            (directory / (name + suffix)).resolve(strict=True)
            for name in ("encode_prompt", "decode_token_ids")
        ]

    def identities(self):
        return {"encoder_sha256": digest(self.encoder), "decoder_sha256": digest(self.decoder)}

    @staticmethod
    def _invoke(program, path, text=None):
        result = subprocess.run(
            [str(program), path, "--contract" if text is None else "--stdin"],
            input=b"" if text is None else text.encode("utf-8"),
            stdout=subprocess.PIPE, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return result.stdout.decode("utf-8")

    def tokenizer_runtime_contract(self, path):
        return self._invoke(self.encoder, path)

    def encode_prompt_only(self, path, text):
        return self._invoke(self.encoder, path, text)

    def decode_token_ids_only(self, path, ids):
        return self._invoke(self.decoder, path, ids)


def render_prompt(system, text):
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{text}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def conversation_fixture(case, runtime, tokenizer, tokenizer_sha):
    """Use the product renderer; the native owner appends the first EOS itself."""
    contract = json.loads(runtime.tokenizer_runtime_contract(str(tokenizer)))
    eos, end = contract.get("eos_token_id"), contract.get("end_of_text_token_id")
    if (contract.get("schema_version") != "lokai.native_tokenizer_runtime_contract.v1"
            or type(eos) is not int or type(end) is not int):
        raise ValueError("invalid_qwen_chatml_tokenizer_contract")

    def encode(text):
        ids = json.loads(runtime.encode_prompt_only(str(tokenizer), text))["prompt_ids"]
        if not isinstance(ids, list) or not ids or not all(type(i) is int and 0 <= i < 2**32 for i in ids):
            raise ValueError("invalid_encoded_ids")
        return ids

    def content(key):
        text = case[key]
        if not isinstance(text, str) or not text.strip() or "<|" in text:
            raise ValueError("expected_plain_text_" + key)
        return text.strip()

    initial, maximum = case["requested_steps"], case["maximum_steps"]
    if type(initial) is not int or type(maximum) is not int or not 0 < initial <= maximum:
        raise ValueError("invalid_step_range")
    rendered = render_prompt(content("system_text"), content("text"))
    if encode("<|im_end|>") != [eos]:
        raise ValueError("mismatched_qwen_chatml_terminal")
    result = {
        "renderer": "qwen_chatml", "tokenizer_sha256": tokenizer_sha,
        "stop_ids": sorted({eos, end}), "prompt_token_ids": encode(rendered),
        "requested_steps": initial, "maximum_steps": maximum,
    }
    if "followup" in case:
        user = content("followup")
        result["followup_token_ids"] = encode(f"\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
    return result


def checked_tokenizer(pack, identity):
    path = pack / "tokenizer.json"
    files = json.loads(identity.read_text(encoding="utf8"))["files"]
    records = [row for row in files if row["path"] == "tokenizer.json"]
    if len(records) != 1 or records[0]["sha256"] != digest(path):
        raise ValueError("tokenizer_not_bound_to_pack")
    return path, records[0]["sha256"]


def answer_for_review(execution, runtime, tokenizer, stops):
    """Stay outside the signed receipt and the measured inference interval."""
    ids = execution["generated_token_ids"]
    encoded = b"".join(i.to_bytes(4, "little") for i in ids)
    if hashlib.sha256(encoded).hexdigest() != execution["generated_token_ids_sha256"]:
        raise ValueError("generated_token_hash_mismatch")
    terminal = bool(ids and ids[-1] in stops)
    shown = ids[:-1] if terminal else ids
    text = json.loads(runtime.decode_token_ids_only(str(tokenizer), json.dumps(shown)))["text"] if shown else ""
    return {
        "answer": text, "output_sha256": execution["generated_token_ids_sha256"],
        "natural_terminal": terminal and execution["receipt"]["stop_reason"] == "stop_token",
        "nonempty": bool(text.strip()),
    }


def check_answer_lines(case, answers):
    """Optional exact checks are local expectations, never part of the encoded prompt."""
    checks = case.get("expected_lines")
    if checks is None:
        return None
    if not isinstance(checks, dict) or set(checks) != ({"first", "followup"} if "followup" in case else {"first"}):
        raise ValueError("expected_lines_requires_one_list_per_turn")
    for values in checks.values():
        if (not isinstance(values, list) or not values
                or not all(isinstance(line, str) and line.strip() and len(line.splitlines()) == 1 for line in values)):
            raise ValueError("invalid_expected_lines")

    def normalized(lines):
        return Counter("|".join(word.strip() for word in line.split("|")) for line in lines if line.strip())

    results = []
    for i, answer in enumerate(answers):
        kind = "followup" if i and "followup" in case else "first"
        expected = normalized(checks[kind])
        actual = normalized(answer["answer"].splitlines())
        result = {"turn": kind, "expected": expected.total(), "received": actual.total(),
                  "matched": expected == actual}
        if not result["matched"]:
            surplus = actual - expected
            result["missing"] = (expected - actual).total()
            result["repeated"] = sum(n for line, n in surplus.items() if line in expected)
            result["unexpected"] = surplus.total() - result["repeated"]
        results.append(result)
    return results


def explain(record, answers, checks):
    print(f"{record['mode']} (native CPU, load {record['activation_wall_seconds']:.2f} s)")
    retained = record.get("retained_comparison")
    for i, (row, answer) in enumerate(zip(record["runs"], answers)):
        label = ("First", "Follow-up", "Full replay")[i] if retained else f"Run {i + 1}"
        print(f"{label}: {row['host_wall_seconds']:.2f} s, {row['prompt_tokens']} input,"
              f" {row['cache_rows_before']} reused, {row['decode_steps']} decode steps")
        if row["prefill_tokens_per_second"] and row["decode_steps_per_second"]:
            print(f"  {row['prefill_tokens_per_second']:.2f} input tok/s,"
                  f" {row['decode_steps_per_second']:.2f} decode steps/s")
        if checks:
            check = checks[i]
            verdict = "match" if check["matched"] else "MISMATCH"
            print(f"  {check['received']} lines, expected {check['expected']}: {verdict}")
            if "missing" in check:
                print(f"  {check['missing']} missing, {check['repeated']} repeated,"
                      f" {check['unexpected']} unexpected")
        if not retained or i != 2:
            print(json.dumps(answer["answer"], ensure_ascii=True))
    if retained:
        print("Retained and replay token IDs match.")
    if not checks:
        print("No answer key. Check the answer before drawing speed conclusions.")
    elif not all(check["matched"] for check in checks):
        print("Answer check failed. Timings are diagnostic only.")


def explain_verified_reuse(records):
    """Only compare accepted tasks after all input, build and receipt checks."""
    for record in records:
        retained = record.get("retained_comparison")
        checks = record.get("line_checks")
        if (retained and retained["eligible_for_timing_comparison"] and checks
                and len(checks) == len(record["runs"]) and all(c["matched"] for c in checks)):
            ratio = retained["followup_wall_speedup"]
            print(f"{record['mode']}: full replay took {ratio:.2f}x the time of reuse.")


def progress_environment(base, path):
    # Never attach a diagnostic process to the caller's live UI stream.
    env = {k: v for k, v in base.items()
           if k.upper() not in {"LOKAI_ACTION_MODEL_PROGRESS_FILE", "LOKAI_ACTION_MODEL_PROGRESS_EVERY",
                                "LOKAI_ACTION_MODEL_TOKENIZER", "LOKAI_ACTION_MODEL_REASONING_SEEDED"}}
    if path:
        env["LOKAI_ACTION_MODEL_PROGRESS_FILE"] = str(path)
    return env


def check_progress(path, runs):
    """Validate work boundaries once, after the native writer has closed."""
    if not path.is_file() or not runs or any(row["async_progress_drained"] is not True for row in runs):
        raise RuntimeError("native_progress_not_drained:build_with_action-progress")
    finished = []
    count = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if (not isinstance(row, dict) or row.get("schema_version") != "lokai.native.model_progress.v1"
                    or row.get("contains_token_payloads") is not False or row.get("contains_model_text") is not False
                    or row.get("stage") not in ("prefill_progress", "decode_progress")
                    or not row.keys() <= {"schema_version", "stage", "contains_token_payloads", "contains_model_text",
                                          "completed_layers", "total_layers", "prompt_rows", "elapsed_ms",
                                          "decode_tokens", "completed_rows", "active_rows", "total_rows"}):
                raise RuntimeError("unexpected_native_progress_record")
            count += 1
            if row["stage"] == "decode_progress" and row.get("completed_rows") == 1:
                finished.append(row.get("decode_tokens"))
    if any(type(n) is not int or n <= 0 for n in finished) or finished != [r["generated_tokens"] for r in runs]:
        raise RuntimeError("native_progress_incomplete")
    return {"events": count, "finished_tokens": finished, "sha256": digest(path)}


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    identity_before, executable_before = digest(args.identity), digest(args.executable)
    case_file = getattr(args, "conversation", None)
    fixture_path = args.fixture
    example_dir = getattr(args, "tokenizer_bin", None)
    native_examples = {}
    if case_file:
        if example_dir:
            runtime = ExampleTokenizer(example_dir)
            native_examples = runtime.identities()
        else:
            import lokai_runtime_spine as runtime

        case_bytes = case_file.read_bytes()
        tokenizer, tokenizer_sha = checked_tokenizer(args.pack_root, args.identity)
        case = json.loads(case_bytes)
        check_answer_lines(case, [])
        fixture = conversation_fixture(case, runtime, tokenizer, tokenizer_sha)
        fixture_path = output / "fixture.json"
        fixture_path.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf8")
    fixture_bytes = fixture_path.read_bytes()
    fixture = json.loads(fixture_bytes)
    tokens = fixture["prompt_token_ids"]
    maximum = int(fixture["maximum_steps"])
    context = max(int(fixture.get("context_capacity_rows", 1024)), len(tokens) + maximum)
    environment = {**os.environ, "LOKAI_ENGINE_THREADS": str(args.threads),
                   "LOKAI_QWEN3_CPU_ABI_CANARY_PREFILL_MODE": "block_major_causal_canary"}
    environment.pop("LOKAI_QWEN3_CPU_ABI_CANARY_FOLLOWUP_IDS", None)
    suffix = fixture.get("followup_token_ids")
    if suffix is not None:
        if not isinstance(suffix, list) or not suffix or any(
            type(t) is not int or not 0 <= t <= 0xffff_ffff for t in suffix
        ):
            raise ValueError("invalid_followup_token_ids")
        if not example_dir:
            environment["LOKAI_QWEN3_CPU_ABI_CANARY_FOLLOWUP_IDS"] = ",".join(map(str, suffix))
        context = max(context, len(tokens) + len(suffix) + 2 * maximum)
    executions = 3 if suffix else args.repeats
    prefix = []
    if args.cpus or args.numa_node is not None:
        prefix = ["numactl"]
        if args.cpus:
            prefix.append("--physcpubind=" + args.cpus)
        if args.numa_node is not None:
            prefix.append("--membind=" + str(args.numa_node))
    records, expected = [], None
    for index, mode in enumerate(args.mode):
        target = output / f"arm_{index}.json"
        progress = output / f"arm_{index}.progress.jsonl" if getattr(args, "progress", False) else None
        if progress:
            print(f"Live native counts: {progress}", file=sys.stderr, flush=True)
        command = prefix + [str(args.executable.resolve()), str(args.pack_root.resolve()),
            str(args.identity.resolve()), "--stdin" if example_dir else ",".join(map(str, tokens)),
            str(fixture["requested_steps"]), str(maximum), str(context), str(executions), str(target)]
        started = time.perf_counter()
        with (output / f"arm_{index}.stderr.log").open("xb") as stderr:
            result = subprocess.run(command,
                env=progress_environment({**environment, "LOKAI_QWEN3_CPU_ABI_CANARY_PROJECTION_MODE": mode},
                                         progress),
                input=fixture_bytes if example_dir else None,
                stdout=subprocess.DEVNULL, stderr=stderr,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            raise RuntimeError(f"native_arm_failed:{index}:{result.returncode}")
        raw = json.loads(target.read_text(encoding="utf-8"))
        if raw.get("ok") is not True:
            raise RuntimeError(f"native_receipt_failed:{index}")
        if raw.get("projection_mode") != mode or raw.get("prompt_token_ids") != tokens:
            raise RuntimeError(f"native_input_mismatch:{index}")
        if len(raw.get("executions") or []) != executions:
            raise RuntimeError(f"native_execution_count_mismatch:{index}")
        summaries = summarize(raw, expected_turns=expected) if suffix else summarize(raw, expected)
        records.append({"mode": mode, "module_build_sha256": raw["module_build_sha256"],
            "process_wall_seconds": time.perf_counter() - started,
            "activation_wall_seconds": raw["activation_wall_us"] / 1e6,
            "receipt_sha256": digest(target), "runs": summaries})
        if progress:
            records[-1]["progress"] = check_progress(progress, summaries)
        if suffix:
            records[-1]["retained_comparison"] = retained_summary(raw, summaries, len(suffix))
        if case_file:
            answers = [answer_for_review(turn, runtime, tokenizer, fixture["stop_ids"])
                       for turn in raw["executions"]]
            checks = check_answer_lines(case, answers)
            review = output / f"review_{index}.json"
            review.write_text(json.dumps({
                "schema": "lokai.cpu.conversation-review.v1",
                "input_sha256": hashlib.sha256(case_bytes).hexdigest(),
                "receipt_sha256": records[-1]["receipt_sha256"], "answers": answers,
                "quality_reviewed": False, "production_admission": False,
                **({"line_checks": checks} if checks else {}),
            }, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
            if getattr(args, "show_answers", False):
                explain(records[-1], answers, checks)
            if checks:
                records[-1]["line_checks"] = checks
                if not all(check["matched"] for check in checks):
                    raise RuntimeError(f"answer_lines_mismatch:{index}:see_{review.name}")
            if not all(r["natural_terminal"] and r["nonempty"] for r in answers):
                raise RuntimeError(f"incomplete_conversation:{index}:see_{review.name}")
            records[-1]["review_sha256"] = digest(review)
        if expected is None:
            expected = ([turn["generated_token_ids"] for turn in raw["executions"]]
                        if suffix else raw["executions"][0]["generated_token_ids"])
    if example_dir and suffix and not all(
            arm["retained_comparison"]["eligible_for_timing_comparison"] for arm in records):
        raise RuntimeError("retained_comparison_ineligible:check_arm_receipts")
    if case_file and (digest(tokenizer) != tokenizer_sha or case_file.read_bytes() != case_bytes):
        raise RuntimeError("conversation_inputs_changed_during_comparison")
    if native_examples and runtime.identities() != native_examples:
        raise RuntimeError("tokenizer_binary_changed_during_comparison")
    if fixture_path.read_bytes() != fixture_bytes:
        raise RuntimeError("fixture_changed_during_comparison")
    if (digest(args.identity), digest(args.executable)) != (identity_before, executable_before):
        raise RuntimeError("artifact_identity_changed_during_comparison")
    proof = {"schema": "lokai.complete-native-cpu-comparison.v1",
        "scope": "native_diagnostic_not_installed_product_or_live_asr_authority",
        "executable_sha256": executable_before, "pack_identity_sha256": identity_before,
        "fixture_sha256": hashlib.sha256(fixture_bytes).hexdigest(), "prompt_tokens": len(tokens),
        "context_capacity_rows": context, "placement": prefix, "threads": args.threads,
        "repeats": executions, "arms": records, "production_admission": False,
        "sequence": "start_append_cold_replay" if suffix else "independent"}
    if native_examples:
        proof["tokenizer_examples"] = native_examples
    (output / "comparison.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    if not getattr(args, "show_answers", False):
        print(json.dumps(proof))
    else:
        explain_verified_reuse(records)
        print(f"Full results: {output / 'comparison.json'}")
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixture", type=Path, help="Existing JSON token fixture.")
    source.add_argument("--conversation", type=Path,
                        help="Qwen ChatML JSON: system_text, text, optional followup, requested_steps, maximum_steps. "
                             "Stores token IDs and decoded answers in the private output directory.")
    for flag in ("executable", "pack-root", "identity", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--tokenizer-bin", type=Path,
                        help="Use the compiled encode_prompt and decode_token_ids examples and send turns on stdin.")
    parser.add_argument("--mode", action="append", required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--progress", action="store_true",
                        help="Write per-arm native counts only. Requires the default action-progress feature.")
    parser.add_argument("--repeats", type=int, default=2,
                        help="Independent runs. Fixtures with followup_token_ids run start, append and cold replay instead.")
    parser.add_argument("--show-answers", action="store_true",
                        help="Print a compact timing summary and the local answers rather than raw JSON.")
    parser.add_argument("--numa-node", type=int)
    parser.add_argument("--cpus")
    args = parser.parse_args()
    if (args.tokenizer_bin or args.show_answers) and not args.conversation:
        parser.error("--tokenizer-bin and --show-answers require --conversation")
    if args.threads <= 0 or args.repeats <= 0:
        parser.error("threads and repeats must be positive")
    run(args)
