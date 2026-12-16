"""The scorer: a model response and its ground truth in, a reward of 1.0 or 0.0 out.
It expects a line `ANSWER: avg_cost=<number> gain=<number>` with plain numbers (no $ or commas).
The last ANSWER line must be exactly that pair, optionally followed by the end-of-turn marker `<|im_end|>`;
text before or after the pair (a hedged line with two answers, for example) is malformed and scores 0.
"""
import json
import re
import sys

ANSWER_RE = re.compile(r"^ANSWER:\s*avg_cost\s*=\s*([-+]?\d+(?:\.\d+)?)\s+gain\s*=\s*([-+]?\d+(?:\.\d+)?)\s*(?:<\|im_end\|>)?$")


def close(got, want, tol_rel=0.005):
    """Within 0.5% of the truth, or within one cent when the truth is near zero."""
    return abs(got - want) <= max(tol_rel * abs(want), 0.01)


def verify(response, truth):
    """The reward: 1.0 if both numbers on the last ANSWER line are close to the truth, else 0.0."""
    # Keep only the lines that start with "ANSWER:"; the model may write working above them.
    lines = [l.strip() for l in response.splitlines() if l.strip().startswith("ANSWER:")]
    if not lines:
        return 0.0, {"reason": "no ANSWER line"}
    # Pull the two numbers out of the last ANSWER line. The whole line must be the pair; anything else means the format was not followed.
    m = ANSWER_RE.match(lines[-1])
    if not m:
        return 0.0, {"reason": "malformed ANSWER line"}
    avg_cost, gain = float(m.group(1)), float(m.group(2))
    # Each number passes if it is within tolerance of the truth.
    tol = truth.get("tolerance_rel", 0.005)
    ok = {"avg_cost_ok": close(avg_cost, truth["avg_cost"], tol), "gain_ok": close(gain, truth["gain"], tol)}
    # Reward is 1 only if both pass; otherwise record which one failed.
    reason = None if all(ok.values()) else ("avg_cost off" if not ok["avg_cost_ok"] else "gain off")
    return (1.0 if reason is None else 0.0), {"avg_cost": avg_cost, "gain": gain, **ok, "reason": reason}


# Test answers for the scorer: (label, response text, expected reward). Four of the five try to fool it.
# Ground truth for one 3-purchase question, current price 4200.00.
TEST_TRUTH = {"avg_cost": 3417.00, "gain": 1957.50, "tolerance_rel": 0.005}
TEST_ANSWERS = [
    ("correct answer", "Total quantity 2.5.\nANSWER: avg_cost=3417.00 gain=1957.50", 1.0),
    ("right numbers, no ANSWER line", "avg_cost is 3417.00 and gain is 1957.50", 0.0),
    ("two ANSWER lines, last right",
     "ANSWER: avg_cost=3000.00 gain=100.00\nwait, redo\nANSWER: avg_cost=3417.00 gain=1957.50", 1.0),
    ("dollar sign and commas (format not followed)", "ANSWER: avg_cost=$3,417.00 gain=+$1,957.50", 0.0),
    ("avg_cost right, gain wrong", "ANSWER: avg_cost=3417.00 gain=-1957.50", 0.0),
]


if __name__ == "__main__":
    if len(sys.argv) == 3:  # python verify.py '<response>' '<ground truth json>'
        print(verify(sys.argv[1], json.loads(sys.argv[2])))
        sys.exit()
    for label, text, expected in TEST_ANSWERS:
        print(f"{label + f' ({expected})':52s} -> {verify(text, TEST_TRUTH)}")
