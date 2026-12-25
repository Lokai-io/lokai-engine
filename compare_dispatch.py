"""Compare a retained_dispatch_on_cuda log with one local reference run."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _one(items, name):
    _require(len(items) == 1, f"Expected exactly one {name}. Use fresh files for each run.")
    return items[0]


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _native(log):
    meta, turns = [], []
    for line in log.splitlines():
        # With --test-threads=1 Cargo's test name can precede the first JSON object.
        if line.startswith("test ") and "retained_dispatch_on_cuda ... " in line:
            line = line.partition("retained_dispatch_on_cuda ... ")[2]
        if not line.startswith("{"):
            continue
        row = json.loads(line)
        _require(isinstance(row, dict), "Invalid native record.")
        if row.get("scope") == "developer_test_only":
            meta.append(row)
        elif "turn" in row:
            turns.append(row)
    header = _one(meta, "dispatch header")
    if "module_build_sha256" in header:
        build = header["module_build_sha256"]
        _require(isinstance(build, str) and re.fullmatch(r"[a-f0-9]{64}", build),
                 "Invalid native build identity.")
    _require(type(header["records"]) is int and header["records"] > 0,
             "Invalid record count.")
    _require(isinstance(header["request_sha256"], list)
             and all(isinstance(h, str) and re.fullmatch(r"[a-f0-9]{64}", h) for h in header["request_sha256"]),
             "Invalid request identity.")
    case = header["input"]
    _require(case in ("raw", "excerpt", "assisted", "labels", "callbacks", "callbacks-grouped"), "Unknown workload.")
    n = 3 if case == "assisted" else 2
    _require(len(turns) == n and len(header["request_sha256"]) == n,
             "Incomplete conversation. Check for a stopped or failed turn.")
    result = _one(re.findall(r"^test result: (.*)$", log, re.M), "Cargo test result")
    _require(result.startswith("ok. 1 passed; 0 failed;"), "The native test did not pass.")
    prior = 0
    for i, row in enumerate(turns, 1):
        _require(row["turn"] == i and row["stop"] == "accepted_stop_token",
                 "Expected ordered, naturally completed turns.")
        _require(row["precision"] == turns[0]["precision"] and row["precision"] in ("bf16", "q8_page128_bf16_ring"),
                 "Unknown or changing history format.")
        for key in ("input_rows", "decode_steps", "prefill_including_drain_us"):
            _require(type(row[key]) is int and row[key] > 0, "Invalid native count.")
        appended = row["input_rows"] + int(i > 1)
        _require(row["reused_rows"] == prior and row["appended_rows"] == appended,
                 "This is not one retained conversation.")
        prior += appended + row["decode_steps"]
        _require(row["retained_rows"] == prior <= header["capacity_rows"], "Inconsistent retained rows.")
        review = row["answer_review"]
        _require(review["status"] in ("flagged", "needs_review", "exact_rows")
                 and review["semantic_approval"] is False, "Missing answer review.")
        _require(isinstance(row["response"], str) and row["response"].endswith("<|im_end|>"),
                 "Missing end of reply.")
        _require(_positive(row["decode_steps_s"]) and _positive(row["prefill_rows_s"])
                 and math.isclose(row["prefill_rows_s"], appended * 1e6 / row["prefill_including_drain_us"]),
                 "Invalid native rate.")
        if "decode_step_sum_us" in row:
            micros = row["decode_step_sum_us"]
            _require(type(micros) is int and micros > 0
                     and math.isclose(row["decode_steps_s"], row["decode_steps"] * 1e6 / micros),
                     "Inconsistent native decode time.")
    return header, turns


def _reference(log, first, capacity):
    # A short prompt can fit both a small session and a much larger cache.
    # Account for both engines' reservation, not just the number of inputs.
    contexts = re.findall(r"(?m)^[^\n]*?\bgenerate: n_ctx\s*=\s*(\d+)\s*,\s*n_batch\s*=", log)
    observed = int(_one(contexts, "reference context allocation"))
    _require(type(capacity) is int and observed == capacity,
             "Context allocations differ. Match -c to capacity_rows.")
    # This format is specific to the documented verbose CLI. Verify *all* IDs
    # before comparing throughput; a different tokenizer may have the same count.
    ids = [int(x) for x in re.findall(r"\s([0-9]+) -> '", log)]
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    n = int(_one(re.findall(r"number of tokens in prompt =\s*([0-9]+)", log), "prompt count"))
    _require(len(ids) == n == first["input_rows"] and digest == first["prompt_ids_json_sha256"],
             "Prompt token IDs differ or verbose prompt output is missing.")

    def timing(name, unit):
        pattern = (r"common_perf_print:\s+" + name + r"\s*=\s*([0-9.]+) ms /\s*([0-9]+) " + unit
                   + r"\s*\(\s*[0-9.]+ ms per token,\s*([0-9.]+) tokens per second\)")
        elapsed, count, rate = _one(re.findall(pattern, log), name)
        elapsed, count, rate = float(elapsed), int(count), float(rate)
        _require(_positive(elapsed) and count > 0 and _positive(rate)
                 and math.isclose(rate, 1000 * count / elapsed, rel_tol=0.0001, abs_tol=0.01),
                 "Invalid reference rate.")
        return count, rate

    rows, prefill = timing("prompt eval time", "tokens")
    steps, decode = timing("eval time", "runs")
    _require(rows == n, "Reference prompt was partially cached or truncated.")
    _require(rows + steps <= capacity, "Reference generation exceeds the context allocation.")
    return {"prompt_tokens_s": prefill, "decode_steps_s": decode, "steps": steps}


_PREFIX = "<|im_start|>system\nAnswer accurately and concisely.<|im_end|>\n<|im_start|>user\n"
_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n\n"
_CALLBACK = re.compile(r"CALL BACK: (.+) at ([0-9]{2}:[0-9]{2}), ticket (K[0-9]{3})\.")
_LABEL = re.compile(r"(.+): collect ([0-9]+) crates at ([0-9]{2}:[0-9]{2}), booking (K[0-9]{3})\.")


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _source_checks(header, turns, answer, prompt):
    """Rebuild expected fields from the exported *request*, not from an engine reply."""
    case = header["input"]
    _require(prompt.startswith(_PREFIX) and prompt.endswith(_SUFFIX), "Expected the unmodified CLI export.")
    content = prompt[len(_PREFIX):-len(_SUFFIX)]
    _require(_digest(content) == header["first_user_content_sha256"] == header["user_content_sha256"][0],
             "Prompt export does not match this native run.")
    result = {"export_sha256": _digest(prompt)}
    if case not in ("labels", "callbacks", "callbacks-grouped"):
        return result

    ordered = case == "labels"
    expected = []
    for line in content.splitlines():
        if ordered and (m := _LABEL.fullmatch(line)):
            name, count, time, ident = m.groups()
            expected.append((ident, name, count, time))
        elif not ordered and (m := _CALLBACK.fullmatch(line)):
            name, time, ident = m.groups()
            expected.append((ident, name, time))
    _require(len(expected) == len({row[0] for row in expected}) == 16, "Expected 16 unique source IDs.")
    if ordered:
        edit = "Change K520 to 8 crates. Reprint just its corrected line in the same format."
        revised = [(i, name, "8", time) for i, name, _, time in expected if i == "K520"]
    else:
        edit = "Stone Creek moved their call to 15:05. Give me just their revised line in the same format."
        revised = [(i, name, "15:05") for i, name, _ in expected if name == "Stone Creek"]
    _require(len(revised) == 1 and header["request_sha256"] == header["user_content_sha256"]
             == [_digest(content), _digest(edit)], "The edit or the original request differs.")

    def score(reply, target):
        rows = [tuple(cell.strip() for cell in line.split("|")) for line in reply.strip().splitlines()]
        matches = len(set(rows).intersection(target))
        return {"exact": rows == target if ordered else len(rows) == len(target) == matches,
                "rows": len(rows), "missing_or_changed": len(target) - matches,
                "extra_or_changed": len(rows) - matches, "duplicates": len(rows) - len(set(rows))}

    native = [score(turn["response"].removesuffix("<|im_end|>"), target)
              for turn, target in zip(turns, (expected, revised))]
    for turn, check in zip(turns, native):
        _require(turn["answer_review"]["status"] == ("exact_rows" if check["exact"] else "flagged"),
                 "Native row check disagrees with exported records.")
    other = score(answer, expected)
    result.update({"order_required": ordered, "lokai_first": native[0], "reference_first": other,
                   "both_first_exact": native[0]["exact"] and other["exact"], "lokai_edit": native[1]})
    return result


def compare(native_log, reference_log, reference_output, *, exported_prompt=None):
    header, turns = _native(native_log)
    first = turns[0]
    reference = _reference(reference_log, first, header["capacity_rows"])
    answer, marker, tail = reference_output.partition("[end of text]")
    _require(marker and answer.strip() and not tail.strip(), "Expected one complete reference answer.")
    same = first["response"].removesuffix("<|im_end|>").strip() == answer.strip()
    return {
        "scope": "first_turn_only_not_product_qualification",
        "source_checks": (_source_checks(header, turns, answer, exported_prompt)
                          if exported_prompt is not None else None),
        "input": header["input"], "records": header["records"], "capacity_rows": header["capacity_rows"],
        "module_build_sha256": header.get("module_build_sha256", ""),
        "prompt_tokens": first["input_rows"], "prompt_ids_json_sha256": first["prompt_ids_json_sha256"],
        "lokai": {"prompt_tokens_s": round(first["prefill_rows_s"], 2),
                  "decode_steps_s": round(first["decode_steps_s"], 2),
                  "steps": first["decode_steps"], "history": first["precision"]},
        "reference": reference,
        "same_answer_text_after_trim": same,
        "same_step_count": first["decode_steps"] == reference["steps"],
        "lokai_turn_checks": [row["answer_review"]["status"] for row in turns],
        "requires_answer_review": True,
    }


def _checked_match(result):
    source = result.get("source_checks") or {}
    return bool(result["same_step_count"] and result["same_answer_text_after_trim"]
                and source.get("both_first_exact") and source.get("lokai_edit", {}).get("exact"))


def compare_series(pairs, *, exported_prompt):
    """Only compute matched speed gains on equally sized, correct work."""
    _require(exported_prompt is not None, "Repeated runs require --prompt for source checks.")
    results = []
    native_ids, reference_ids = set(), set()
    for native, log, output in pairs:
        report = compare(native, log, output, exported_prompt=exported_prompt)
        build = report.get("module_build_sha256", "")
        _require(re.fullmatch(r"[a-f0-9]{64}", build), "Missing native build identity.")
        native_ids.add(_digest(native))
        reference_ids.add(_digest(log))
        results.append(report)
        _require(len(native_ids) == len(reference_ids) == len(results),
                 "Repeated native or reference log. Supply a fresh pair per run.")
    _require(len(results) >= 2, "At least two run pairs are needed.")
    first = results[0]
    for report in results[1:]:
        for key in ("module_build_sha256", "input", "records", "capacity_rows", "prompt_ids_json_sha256"):
            _require(report[key] == first[key], f"Run mismatch: {key}.")
        _require(report["lokai"]["history"] == first["lokai"]["history"], "History formats differ.")
    matched = all(_checked_match(r) and r["lokai"]["steps"] == first["lokai"]["steps"] for r in results)
    summary = {}
    if matched:
        for metric in ("prompt_tokens_s", "decode_steps_s"):
            a, b = (median(r[name][metric] for r in results) for name in ("lokai", "reference"))
            _require(a > 0 and b > 0, "Rate is below report precision.")
            summary[metric] = {"lokai": round(a, 2), "reference": round(b, 2),
                               "change_percent": round(100 * (a / b - 1), 2)}
    return {"scope": first["scope"], "pairs": len(results), "matched_exact_work": matched,
            "medians": summary, "requires_answer_review": True, "runs": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native_log", "reference_log", "reference_output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--prompt", type=Path, help="Original export_dispatch_prompt file for source checks")
    parser.add_argument("--repeat", nargs=3, type=Path, action="append",
                        metavar=("NATIVE_LOG", "REF_LOG", "REF_OUTPUT"), help="Additional matched run")
    parser.add_argument("--require-exact", action="store_true",
                        help="Exit 1 after reporting unless answers match, work is exact and step counts agree")
    args = parser.parse_args()
    try:
        prompt = args.prompt.read_bytes().decode("utf-8") if args.prompt else None
        files = [(args.native_log, args.reference_log, args.reference_output), *(args.repeat or [])]
        pairs = (tuple(path.read_text(encoding="utf-8") for path in paths) for paths in files)
        if args.repeat:
            report = compare_series(pairs, exported_prompt=prompt)
            matched = report["matched_exact_work"]
        else:
            report = compare(*next(pairs), exported_prompt=prompt)
            matched = _checked_match(report)
    except (OSError, KeyError, IndexError, TypeError, ValueError, OverflowError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
    if args.require_exact and not matched:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
