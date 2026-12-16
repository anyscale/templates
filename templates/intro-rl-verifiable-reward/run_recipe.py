"""Run the walkthrough recipe without a notebook: the notebook's code cells, in order, each run blocking.

    python run_recipe.py                                        # full recipe
    python run_recipe.py --max-steps 1 --eval-questions 32      # short wiring run
    python run_recipe.py --out /path/results.json

Steps: setup and GPU layout, data, scorer check, environment check, baseline eval, overfit run, full run,
best export and its eval, before/after comparison. Every step is timed and recorded in results.json, which
is rewritten after each step, so a failed or interrupted recipe leaves the steps that ran on disk.
Exit status: 0 when every step passes, 2 when the scorer check fails, 1 when any other step fails.

runs.py reads ADVISOR_CALC_MAX_STEPS when it is imported and make_data.py reads ADVISOR_CALC_EVAL_QUESTIONS
when make_dataset() is called, so the flags are written to the environment before either import. A flag
overrides the variable; with no flag, a variable already set is used. ADVISOR_CALC_WAIT is set to 1 so that
every launch returns only after its job exits.
"""
import argparse
import ast
import contextlib
import io
import json
import os
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN_RUN = "full_1.5B"  # train() default name; best_export() and exports() read this run


class StepFailed(Exception):
    """A step ran but its result does not meet the step's condition."""


class _Tee(io.TextIOBase):
    """Print as usual and keep a copy, so a step's printed lines can be recorded."""
    def __init__(self, out):
        self.out, self.buf = out, io.StringIO()

    def write(self, s):
        self.out.write(s)
        self.buf.write(s)
        return len(s)

    def flush(self):
        self.out.flush()


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _jsonable(v):
    """Paths to str, tuples to lists, numpy scalars to Python numbers; everything else as is."""
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        return v.item()
    return v


def correct_answer(gt) -> str:
    """The answer line that must score 1 for the sample row (cell c17). Task-specific: a new task changes this."""
    return f"ANSWER: avg_cost={gt['avg_cost']:.2f} gain={gt['gain']:.2f}"


def _step_outputs(text):
    """The `STEP OUTPUT: {...}` lines printed by the environment check, with the reward each one carries."""
    out = []
    for line in text.splitlines():
        if not line.startswith("STEP OUTPUT:"):
            continue
        body = line[len("STEP OUTPUT:"):].strip()
        try:
            reward = float(ast.literal_eval(body)["reward"])
        except (ValueError, SyntaxError, KeyError, TypeError):
            m = re.search(r"'reward':\s*([-+]?\d*\.?\d+)", body)
            reward = float(m.group(1)) if m else None
        out.append({"line": line, "reward": reward})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--max-steps", type=int, default=None,
                    help="cap on training steps for the overfit and full runs (sets ADVISOR_CALC_MAX_STEPS)")
    ap.add_argument("--eval-questions", type=int, default=None,
                    help="held-out questions (sets ADVISOR_CALC_EVAL_QUESTIONS; 200 when unset)")
    ap.add_argument("--out", default=str(HERE / "results.json"), help="results file (default: results.json here)")
    args = ap.parse_args()

    if args.max_steps is not None:
        os.environ["ADVISOR_CALC_MAX_STEPS"] = str(args.max_steps)
    if args.eval_questions is not None:
        os.environ["ADVISOR_CALC_EVAL_QUESTIONS"] = str(args.eval_questions)
    os.environ["ADVISOR_CALC_WAIT"] = "1"
    out_path = Path(args.out).resolve()

    # Imported only now: runs.py reads ADVISOR_CALC_MAX_STEPS at import time.
    sys.path.insert(0, str(HERE))
    import runs
    from runs import (setup, detect_layout, run_python, eval_model, overfit, train, exports, best_export,
                      attach, MODEL, DATA, STORE, LOGS)
    from make_data import make_dataset
    from verify import verify, TEST_ANSWERS, TEST_TRUTH
    from inspect_evals import compare

    max_steps = os.environ.get("ADVISOR_CALC_MAX_STEPS")
    eval_q = os.environ.get("ADVISOR_CALC_EVAL_QUESTIONS")
    res = {
        "status": "running", "failed_step": None, "error": None, "started_at": _now(), "finished_at": None,
        "settings": {"max_steps": int(max_steps) if max_steps else None,
                     "eval_questions": int(eval_q) if eval_q else 200,
                     "wait": os.environ["ADVISOR_CALC_WAIT"], "store": str(STORE), "logs": str(LOGS)},
        "model": MODEL, "layout": None, "data": None, "scorer_check": None, "env_check": None, "baseline": None,
        "overfit": None, "train": None, "best_export": None, "after": None, "compare": None, "timings": {}, "traceback": None,
    }

    def save():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(_jsonable(res), indent=2) + "\n")

    def run_metrics(name):
        """metrics() of a run's log; usable after launch() raised, since the log is on disk."""
        return attach(name).metrics()

    state = {}

    def s_layout():
        setup()
        tee = _Tee(sys.stdout)
        with contextlib.redirect_stdout(tee):
            changes = detect_layout()
        line = next((l for l in tee.buf.getvalue().splitlines() if l.startswith("GPU node:")), None)
        return {"line": line, "changes": changes}

    def s_data():
        paths = make_dataset(DATA)
        state["paths"] = paths
        return paths

    def s_scorer():
        checks = []
        for label, text, expected in TEST_ANSWERS:
            reward, details = verify(text, TEST_TRUTH)
            checks.append({"label": label, "reward": reward, "expected": expected, "ok": reward == expected,
                           "reason": details.get("reason")})
        for c in checks:
            print(f"{'pass' if c['ok'] else 'FAIL':4s}  {c['label']:45s} reward {c['reward']}  "
                  f"expected {c['expected']}  {c['reason']}")
        passed = sum(c["ok"] for c in checks)
        print(f"{passed} of {len(checks)} checks pass")
        out = {"passed": passed, "total": len(checks), "checks": checks}
        res["scorer_check"] = out
        if passed != len(checks):
            raise StepFailed(f"scorer check: {passed} of {len(checks)} test answers scored as expected")
        return out

    def s_env():
        sample = state["paths"]["sample"]
        row = json.load(open(sample))[0]
        gt = row["reward_spec"]["ground_truth"]
        gt = json.loads(gt) if isinstance(gt, str) else gt
        correct = correct_answer(gt)
        text = run_python(f"""
import json
from env import AdvisorCalcEnv
row = json.load(open({str(sample)!r}))[0]
extras = {{k: v for k, v in row.items() if k not in ("prompt", "env_class")}}
for text in ({correct!r}, "roughly break-even"):
    env = AdvisorCalcEnv(env_config=None, extras=extras)
    env.init(row["prompt"])
    print("STEP OUTPUT:", env.step(text))
""")
        outs = _step_outputs(text)
        for o in outs:
            print(o["line"])
        res["env_check"] = out = {"correct_answer": correct, "lines": [o["line"] for o in outs],
                                  "rewards": [o["reward"] for o in outs]}
        if out["rewards"] != [1.0, 0.0]:
            raise StepFailed(f"environment check: rewards {out['rewards']}, expected [1.0, 0.0]")
        return out

    def s_baseline():
        try:
            eval_model(MODEL, "base")
        finally:
            m = run_metrics("eval_base")
            res["baseline"] = {"run": "eval_base", "log": str(LOGS / "eval_base.log"), "eval": m["eval"],
                               "pass_rate": m["eval"][-1] if m["eval"] else None, "errors": m["errors"]}
        if res["baseline"]["pass_rate"] is None:
            raise StepFailed(f"baseline eval printed no score; last error line: {m['errors']}")
        return res["baseline"]

    def s_overfit():
        try:
            overfit()
        finally:
            m = run_metrics("overfit32")
            steps = [{"step": s, "reward": r, "length": n} for s, r, n in m["train"]]
            res["overfit"] = {"run": "overfit32", "log": str(LOGS / "overfit32.log"), "train": steps,
                              "reward_first": steps[0]["reward"] if steps else None,
                              "reward_last": steps[-1]["reward"] if steps else None,
                              "eval": m["eval"], "errors": m["errors"]}
        if not res["overfit"]["train"]:
            raise StepFailed(f"overfit run logged no training steps; last error line: {m['errors']}")
        return res["overfit"]

    def s_train():
        # Exports already under this run name are not removed by train(); exports() lists them with the new ones.
        before = [step for step, _, _ in exports(TRAIN_RUN)]
        try:
            train()
        finally:
            m = run_metrics(TRAIN_RUN)
            res["train"] = {"run": TRAIN_RUN, "log": str(LOGS / f"{TRAIN_RUN}.log"), "exports_before_run": before,
                            "train": [{"step": s, "reward": r, "length": n} for s, r, n in m["train"]],
                            "eval": m["eval"], "errors": m["errors"]}
        if not res["train"]["train"]:
            raise StepFailed(f"full run logged no training steps; last error line: {m['errors']}")
        return res["train"]

    def s_best():
        listed = [{"step": s, "path": p, "score": sc} for s, p, sc in exports(TRAIN_RUN)]
        res["best_export"] = {"exports": listed, "best": None}
        best = best_export(TRAIN_RUN)
        res["best_export"]["best"] = best
        state["best"] = best
        return res["best_export"]

    def s_after():
        try:
            eval_model(str(state["best"]), "full")
        finally:
            m = run_metrics("eval_full")
            res["after"] = {"run": "eval_full", "model": str(state["best"]), "log": str(LOGS / "eval_full.log"),
                            "eval": m["eval"], "pass_rate": m["eval"][-1] if m["eval"] else None,
                            "errors": m["errors"]}
        if res["after"]["pass_rate"] is None:
            raise StepFailed(f"eval of the best export printed no score; last error line: {m['errors']}")
        return res["after"]

    def s_compare():
        # show={} prints the summaries and flip counts and no example questions; show=None would print n=20.
        return compare("base", "full", show={})

    steps = [("layout", s_layout), ("data", s_data), ("scorer_check", s_scorer), ("env_check", s_env),
             ("baseline", s_baseline), ("overfit", s_overfit), ("train", s_train), ("best_export", s_best),
             ("after", s_after), ("compare", s_compare)]

    print(f"RESULTS: {out_path}")
    for key, fn in steps:
        print(f"\n=== {key} ===", flush=True)
        t0 = time.monotonic()
        try:
            res[key] = fn()
        except Exception as e:  # noqa: BLE001  every failure is recorded, then the recipe stops
            res["timings"][key] = round(time.monotonic() - t0, 1)
            res.update(status="failed", failed_step=key, finished_at=_now())
            section = res.get(key) if isinstance(res.get(key), dict) else {}
            res["error"] = f"{type(e).__name__}: {e}"
            if not isinstance(e, StepFailed) and section.get("errors"):  # a launch that exited non-zero
                res["error"] += f" | last error line: {section['errors']}"
            res["traceback"] = traceback.format_exc()
            save()
            print(f"FAILED at {key}: {res['error']}")
            print(f"RESULTS: {out_path}")
            return 2 if key == "scorer_check" else 1
        res["timings"][key] = round(time.monotonic() - t0, 1)
        save()

    res.update(status="succeeded", finished_at=_now())
    save()
    print("BEFORE:", res["baseline"]["eval"], "  AFTER:", res["after"]["eval"])
    print(f"RESULTS: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
