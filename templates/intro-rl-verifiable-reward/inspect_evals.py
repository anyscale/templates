"""Steps 5 and 9: compare two eval-only runs (e.g. base vs trained) question by question.

    from inspect_evals import compare
    compare("base", "base", show={"pass": 1, "fail": 1})   # one run: pass rate, failure reasons, examples
    compare("base", "full", show={"fail->pass": 1})        # two runs: one question whose answer flipped
    compare("base", "full", n=20)                          # two runs: 20 random questions
    python inspect_evals.py --before base --after full [--show fail->pass=1] [--n 20] [--seed 0]

Reads <EXPORTS>/evals/<tag>/dumped_evals/eval_only/<data_source>.jsonl for each tag
(written by runs.eval_model; layout verified against SkyRL 94d53895). Prints pass
rate, mean response length, and failure reasons per tag (once when before == after),
the fail->pass and pass->fail flips (only when the tags differ), then examples.

Examples: with show=None, n questions sampled at random. With show, a dict of category
to count, that many questions per category, chosen with random.Random(seed) from the
category's members, so the same call prints the same questions. Categories: "pass" and
"fail" when before == after; "fail->pass", "pass->fail", "pass both", "fail both" otherwise.
Each example prints the question, the correct working (make_data.worked_answer), and each
run's answer with its score details.

It first re-scores every response with verify.py and stops if any stored score
disagrees: a mismatch means the stored numbers are not what you think they are
(wrong file, a different scorer, or text changed before scoring).
"""
import argparse
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runs import EXPORTS  # noqa: E402
from verify import verify  # noqa: E402  (the same scorer training used)
from make_data import user_message, worked_answer  # noqa: E402


def load(export_root, tag):
    """One dumped eval -> {case_id: record}."""
    d = os.path.join(export_root, "evals", tag, "dumped_evals", "eval_only")
    # One <data_source>.jsonl per data source (named by make_data.py); aggregated_results.jsonl is metrics.
    paths = sorted(p for p in glob.glob(os.path.join(d, "*.jsonl")) if not p.endswith("aggregated_results.jsonl"))
    if not paths:
        raise FileNotFoundError(f"[{tag}] no per-sample dump under {d}; check export_root and the eval tag")
    rows = []
    for path in paths:
        with open(path) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    print(f"[{tag}] {len(rows)} records from {', '.join(os.path.basename(p) for p in paths)}")
    # Key by case_id when make_data.py put one in extra_info, else by position (same eval order both runs).
    return {r["env_extras"].get("extra_info", {}).get("case_id", i): r for i, r in enumerate(rows)}


def check(tag, records):
    """Re-score each response; attach reward/details/truth; exit on any disagreement."""
    bad = []
    for case_id, r in records.items():
        r["truth"] = json.loads(r["env_extras"]["reward_spec"]["ground_truth"])
        r["reward"], r["details"] = verify(r["output_response"], r["truth"])
        if abs(r["reward"] - float(r["score"])) > 1e-6:
            bad.append(f"  {case_id}: stored={r['score']} verify={r['reward']} {r['details']}")
    if bad:
        print(f"[{tag}] {len(bad)}/{len(records)} stored scores do NOT match verify.py:", *bad[:5], sep="\n")
        raise ValueError(f"[{tag}] stored scores disagree with verify.py; resolve before trusting any number")
    print(f"[{tag}] all {len(records)} stored scores match verify.py")


def summarize(tag, records) -> dict:
    n = len(records)
    passed = sum(r["reward"] > 0 for r in records.values())
    chars = sum(len(r["output_response"]) for r in records.values()) / n
    reasons = {}
    for r in records.values():
        if r["reward"] == 0:
            why = r["details"].get("reason", "failed")
            reasons[why] = reasons.get(why, 0) + 1
    print(f"[{tag}] pass rate {passed}/{n} = {passed / n:.3f}   mean response length {chars:.0f} chars")
    print(f"[{tag}] failure reasons: {reasons}")
    return {"tag": tag, "n": n, "passed": passed, "pass_rate": passed / n, "mean_chars": chars, "reasons": reasons}


SAME_CATEGORIES = ("pass", "fail")
FLIP_CATEGORIES = ("fail->pass", "pass->fail", "pass both", "fail both")


def category(rb, ra, same):
    """The category of one question, from its before and after records."""
    pb, pa = rb["reward"] > 0, ra["reward"] > 0
    if same:
        return "pass" if pb else "fail"
    return {(False, True): "fail->pass", (True, False): "pass->fail",
            (True, True): "pass both", (False, False): "fail both"}[(pb, pa)]


def print_example(i, k, cat, runs, max_chars):
    """One question: header, the question, the correct working, then each run's answer.

    runs: [(label, record)], e.g. [("before (base)", rb), ("after (full)", ra)] or [("base", rb)].
    """
    first = runs[0][1]
    extra = first["env_extras"]["extra_info"]
    print("\n" + "=" * 100 + f"\n[{i}] {k}   {cat.upper() if '->' in cat else cat}")
    print("QUESTION:\n" + user_message(extra["ticker"], extra["lots"], extra["current_price"]))
    print(worked_answer(first["env_extras"]))
    for label, r in runs:
        text = r["output_response"].rstrip()
        text = text[: -len("<|im_end|>")].rstrip() if text.endswith("<|im_end|>") else text
        print(f"--- {label}: reward={r['reward']} {r['details']}")
        print(text if len(text) <= max_chars else "..." + text[-max_chars:])


def compare(before, after, n=20, seed=0, max_chars=1200, export_root=None, show=None) -> dict:
    """Print the report for two eval tags (or one, when before == after) and return the summary numbers."""
    export_root = str(export_root or EXPORTS)
    same = before == after
    b = load(export_root, before)
    check(before, b)
    a = b if same else load(export_root, after)
    if not same:
        check(after, a)
    print()
    sb = summarize(before, b)
    sa = sb if same else summarize(after, a)

    common = sorted(set(b) & set(a))
    cats = {k: category(b[k], a[k], same) for k in common}
    flips = None
    if not same:
        flips = {"fail_to_pass": sum(c == "fail->pass" for c in cats.values()),
                 "pass_to_fail": sum(c == "pass->fail" for c in cats.values())}
        print(f"\nflipped fail->pass: {flips['fail_to_pass']}   pass->fail: {flips['pass_to_fail']}"
              f"   (of {len(common)} common prompts)")

    if show is None:
        picks = [(k, cats[k]) for k in random.Random(seed).sample(common, min(n, len(common)))]
    else:
        allowed = SAME_CATEGORIES if same else FLIP_CATEGORIES
        picks = []
        for cat, count in show.items():
            if cat not in allowed:
                raise ValueError(f"show category {cat!r} not one of {allowed} (before {'==' if same else '!='} after)")
            members = [k for k in common if cats[k] == cat]
            chosen = random.Random(seed).sample(members, min(count, len(members)))
            if len(chosen) < count:
                print(f"\n{cat}: {len(members)} questions in this category, {count} asked for")
            picks += [(k, cat) for k in chosen]

    for i, (k, cat) in enumerate(picks, 1):
        runs = [(before, b[k])] if same else [(f"before ({before})", b[k]), (f"after ({after})", a[k])]
        print_example(i, k, cat, runs, max_chars)
    return {"before": sb, "after": sa, "flips": flips}


def parse_show(text):
    """'pass=1,fail=1' -> {"pass": 1, "fail": 1}."""
    out = {}
    for part in text.split(","):
        cat, _, count = part.strip().rpartition("=")
        out[cat.strip()] = int(count)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True, help="baseline tag, e.g. base")
    ap.add_argument("--after", required=True, help="trained tag, e.g. full_1.5B")
    ap.add_argument("--export-root", default=None, help="default: runs.EXPORTS")
    ap.add_argument("--n", type=int, default=20, help="random prompts to print side by side (when --show is absent)")
    ap.add_argument("--show", type=parse_show, default=None,
                    help="examples per category instead of --n, e.g. pass=1,fail=1 or fail->pass=1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-chars", type=int, default=1200, help="keep the last N chars of each response")
    args = ap.parse_args()
    try:
        compare(args.before, args.after, args.n, args.seed, args.max_chars, args.export_root, args.show)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
