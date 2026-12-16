"""Generate synthetic avg_cost / gain questions, each with its exact answer.

Usage:
    from make_data import make_dataset; make_dataset("/mnt/cluster_storage/advisor_calc/data")
    python make_data.py --n-train 1000 --n-eval 200 --seed 0 --max-lots 3 --out data/

Writes data/train.parquet, data/eval.parquet, and data/sample.json (3 rows, readable).
"""
# Columns match SkyRL's gsm8k example at commit 94d53895: data_source, prompt, env_class, reward_spec, extra_info.
import argparse
import json
import os
import random

# Per-item price ranges. Each key labels an index fund; the ranges cover small and large
# magnitudes. make_row picks from the sorted keys, so their sort order and ranges fix the generated numbers.
TICKERS = {
    "Index fund A": (40000.0, 110000.0),
    "Index fund B": (1500.0, 4500.0),
    "Index fund C": (8.0, 30.0),
    "Index fund D": (20.0, 250.0),
}

# The convention is a DECISION, not a fact. A fees-included average and
# first-in-first-out would give different "truths" for the same purchases.
# The prompt, the generator, and the scorer must agree on one; otherwise the
# ambiguity leaks into ground truth and the model is rewarded for guessing our
# convention rather than for doing the math.
SYSTEM_PROMPT = (
    "You are given several purchases of the same item, each with a quantity, a price per unit, "
    "and a fee, plus the item's current price. Report two numbers.\n"
    "avg_cost: the average price paid per unit, fees included: "
    "(sum of quantity * price + sum of fees) / total quantity.\n"
    "gain: total quantity * (current price - avg_cost).\n"
    "Work through the calculation step by step before answering: for each purchase write quantity * price "
    "and its result; add those results; add all the fees; divide by the total quantity to get avg_cost; "
    "then compute gain. Keep two decimal places. Then end with exactly one line:\n"
    "ANSWER: avg_cost=<number> gain=<number>\n"
    "with no currency symbols or thousands separators."
)

TOLERANCE_REL = 0.005


def make_lots(rng, ticker, n_lots):
    lo, hi = TICKERS[ticker]
    lots = []
    for _ in range(n_lots):
        # Kept simple so the base model gets some answers right (GRPO needs groups with right and wrong samples):
        # quantity with one decimal, integer price, integer fee of 0.5%.
        qty = round(rng.uniform(0.5, 5.0), 1)
        price = rng.randint(int(lo), int(hi))
        fee = round(qty * price * 0.005)
        lots.append({"qty": qty, "price": price, "fee": fee})
    return lots


def ground_truth(lots, current_price):
    qty_held = sum(l["qty"] for l in lots)
    avg_cost = (sum(l["qty"] * l["price"] for l in lots) + sum(l["fee"] for l in lots)) / qty_held
    gain = qty_held * (current_price - avg_cost)
    # Round only at the end, from full-precision intermediates.
    return round(avg_cost, 2), round(gain, 2)


def worked_answer(row) -> str:
    """The correct calculation for one row, as labelled lines; the printed avg_cost and gain equal ground_truth()."""
    info = row["extra_info"]
    lots, current_price = info["lots"], info["current_price"]
    products = [l["qty"] * l["price"] for l in lots]
    fees = [l["fee"] for l in lots]
    qty_held = sum(l["qty"] for l in lots)
    # Full precision throughout, as in ground_truth(); rounded only for display.
    avg_cost = (sum(products) + sum(fees)) / qty_held
    gain = qty_held * (current_price - avg_cost)

    def total(values):
        return f"{values[0]:.2f}" if len(values) == 1 else " + ".join(f"{v:.2f}" for v in values) + f" = {sum(values):.2f}"

    terms = ", ".join(f"{l['qty']:.2f} * {l['price']:.2f} = {v:.2f}" for l, v in zip(lots, products))
    return "\n".join([
        "CORRECT WORKING:",
        f"  quantity * price: {terms}; sum {sum(products):.2f}",
        f"  fees: {total(fees)}",
        f"  total quantity: {total([l['qty'] for l in lots])}",
        f"  avg_cost = ({sum(products):.2f} + {sum(fees):.2f}) / {qty_held:.2f} = {avg_cost:.2f}",
        # avg_cost unrounded here, so the formula evaluates to the printed gain.
        f"  gain = {qty_held:.2f} * ({current_price:.2f} - {avg_cost:.4f}) = {gain:.2f}   (avg_cost before rounding)",
    ])


def user_message(ticker, lots, current_price):
    lines = [f"Item: {ticker}", "Purchases:", "#    quantity  price       fee"]
    for i, l in enumerate(lots, start=1):
        lines.append(f"{i:<4} {l['qty']:<9.2f} {l['price']:<11.2f} {l['fee']:.2f}")
    lines.append(f"Current price: {current_price:.2f}")
    lines.append("")
    lines.append("Show each step of the calculation, then give the final line ANSWER: avg_cost=<number> gain=<number>.")
    return "\n".join(lines)


def make_row(rng, case_id, max_lots):
    ticker = rng.choice(sorted(TICKERS))
    # Difficulty knob: more purchases means more arithmetic for the model to get right.
    n_lots = rng.randint(1, max_lots)
    lots = make_lots(rng, ticker, n_lots)
    avg_price = sum(l["qty"] * l["price"] for l in lots) / sum(l["qty"] for l in lots)
    # -40% to +60% around the average purchase price, so gain is sometimes negative.
    current_price = round(avg_price * rng.uniform(0.6, 1.6))  # an integer
    avg_cost, gain = ground_truth(lots, current_price)
    return {
        "data_source": "advisor-calc-v0",
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message(ticker, lots, current_price)},
        ],
        "env_class": "advisor_calc",
        # ground_truth is a JSON string, not a dict, so its shape stays fixed in parquet.
        "reward_spec": {
            "method": "rule",
            "ground_truth": json.dumps({"avg_cost": avg_cost, "gain": gain, "tolerance_rel": TOLERANCE_REL}),
        },
        "extra_info": {"case_id": case_id, "n_lots": n_lots, "ticker": ticker,
                       "current_price": current_price, "lots": lots},
    }


def make_dataset(out_dir, n_train=1000, n_eval=None, seed=0, max_lots=3) -> dict:
    """Write train.parquet, eval.parquet, sample.json (3 rows, readable) to out_dir.
    n_eval: from ADVISOR_CALC_EVAL_QUESTIONS when None (200 if unset); every eval and in-training eval reads this set."""
    n_eval = int(os.environ.get("ADVISOR_CALC_EVAL_QUESTIONS", 200)) if n_eval is None else n_eval
    # One seeded RNG, train generated before eval: same seed gives identical files.
    # (Never use the global `random` module state; any other import could consume it.)
    rng = random.Random(seed)
    train = [make_row(rng, f"train-{i:05d}", max_lots) for i in range(n_train)]
    eval_ = [make_row(rng, f"eval-{i:05d}", max_lots) for i in range(n_eval)]

    out_dir = str(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    paths = {k: os.path.join(out_dir, f) for k, f in
             (("train", "train.parquet"), ("eval", "eval.parquet"), ("sample", "sample.json"))}
    with open(paths["sample"], "w") as f:
        json.dump(train[:3], f, indent=2)
    print(f"generated {len(train)} train, {len(eval_)} eval; wrote sample.json")

    # pandas is imported here so the generator can be inspected without it.
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas/pyarrow not installed: rows generated, parquet NOT written")
    # `prompt` stays a list of dicts; pyarrow stores it as a list of structs.
    pd.DataFrame(train).to_parquet(paths["train"], index=False)
    pd.DataFrame(eval_).to_parquet(paths["eval"], index=False)
    print(f"wrote train.parquet and eval.parquet to {out_dir}")
    return {**paths, "n_train": len(train), "n_eval": len(eval_)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-lots", type=int, default=3, help="difficulty: purchases per question is 1..max-lots")
    ap.add_argument("--out", default="data/")
    args = ap.parse_args()
    try:
        make_dataset(args.out, args.n_train, args.n_eval, args.seed, args.max_lots)
    except ImportError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
