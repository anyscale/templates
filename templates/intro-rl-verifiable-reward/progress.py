"""Step 8: the full run's scores per training step, as rows and as a two-panel figure.

    from progress import steps, plot_progress
    rows = steps("full_1.5B")          # one dict per step, step 0 = the eval before training
    fig = plot_progress("full_1.5B")   # score panel over answer-length panel, shared step axis

Reads the run's driver log, runs.LOGS / "<run_name>.log", or the file given as `log`. With
`trainer.logger=console`, SkyRL (94d53895) writes each step's metrics as a loguru line `Step N: `
followed by the metrics dict printed by `pprint`, with every float as a string with four decimals.
The trainer runs inside a Ray task, so every forwarded line starts with `(skyrl_entrypoint pid=..., ip=...)`,
and loguru adds colour codes; both are stripped. tqdm redraws its progress bar after a carriage
return with no newline, so a `Step N:` header can follow the bar on the same line; the file is split
on newlines only and the loguru timestamp is searched for anywhere in the line. Answers the model
writes during generation can also contain text such as `Step 1: Calculate the total cost`; those lines
have no loguru prefix and are not taken as headers.

Columns, one row per step:
  step       0 for the eval before training, then the training steps from 1
  reward     `loss/avg_final_rewards`: mean score over the step's answers (None on step 0)
  mean_len   `generate/avg_num_tokens`: mean answer length in tokens over the step's answers; the
             same number as `avg_response_length` in the trainer's
             `avg_final_rewards: X, avg_response_length: Y` line (None on step 0)
  held_out   `eval/all/avg_score`: mean score over the held-out questions, on steps that ran an eval
             (step 0, every `trainer.eval_interval` steps, and the last step), else None

Each step's reward appears twice in the log, once in the trainer's line and once in the step's dict,
which is why `grep -c avg_final_rewards` counts two per step. Rows are keyed by the step number in
the `Step N:` header, so each step appears once; blocks that share a step number are merged.
"""
import ast
import math
import re
from pathlib import Path

import runs

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
RAY_PREFIX = re.compile(r"^\((?P<who>[^()]*?pid=\d+[^()]*)\)\s?")
REPEATED = re.compile(r"\s*\[repeated \d+x across cluster\]\s*$")
LOGURU = re.compile(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3} \| \w+\s*\| \S+ - (?P<msg>.*)$")
STEP_HEADER = re.compile(r"^Step (?P<step>\d+):\s*$")
NP_SCALAR = re.compile(r"np\.(?:float|int)\d*\(([^()]*)\)")
COLUMNS = {"reward": "loss/avg_final_rewards", "mean_len": "generate/avg_num_tokens",
           "held_out": "eval/all/avg_score"}

TRAIN_COLOR, HELD_OUT_COLOR = "#2a78d6", "#eb6834"
INK, MUTED, GRID, SURFACE = "#52514e", "#8a8985", "#e6e5e1", "#fcfcfb"


def _blocks(path):
    """Every `Step N:` block in the log: (step, metrics dict). A block is the header plus the pprint
    lines that follow from the same Ray source; lines from other processes in between are skipped."""
    text = Path(path).read_bytes().decode(errors="replace")  # read_text would turn tqdm's bare \r into \n
    out, open_block = [], None  # [step, source, collected lines]
    for raw in text.split("\n"):
        line = ANSI.sub("", raw).rstrip("\r")
        m = RAY_PREFIX.match(line)
        who = m.group("who") if m else ""
        line = REPEATED.sub("", line[m.end():] if m else line)
        if open_block is not None and who == open_block[1]:
            open_block[2].append(line)
            body = "\n".join(open_block[2]).strip()
            if body.startswith("{") and body.endswith("}"):
                try:
                    data = ast.literal_eval(NP_SCALAR.sub(r"\1", body))
                except (ValueError, SyntaxError):
                    continue  # a value spans lines; keep collecting
                out.append((open_block[0], data))
                open_block = None
            continue
        lg = LOGURU.search(line)
        if lg and (h := STEP_HEADER.match(lg.group("msg"))):
            open_block = [int(h.group("step")), who, []]
    return out


def _number(v):
    return None if v is None else float(v)


def steps(run_name="full_1.5B", log=None) -> list:
    """One dict per step (columns in the module docstring), sorted by step, step 0 first."""
    merged = {}
    for step, data in _blocks(log or runs.LOGS / f"{run_name}.log"):
        merged.setdefault(step, {}).update(data)
    rows = []
    for step in sorted(merged):
        m = merged[step]
        row = {"step": step, **{c: _number(m.get(k)) for c, k in COLUMNS.items()}}
        if step == 0:
            row["reward"] = row["mean_len"] = None
        rows.append(row)
    return rows


def _label_y(ends, gap):
    """Push the right-end label positions apart so no two are closer than gap (data units)."""
    order = sorted(range(len(ends)), key=lambda i: ends[i])
    ys = [ends[i] for i in order]
    for k in range(1, len(ys)):
        ys[k] = max(ys[k], ys[k - 1] + gap)
    out = [0.0] * len(ends)
    for k, i in enumerate(order):
        out[i] = ys[k]
    return out


def plot_progress(run_name="full_1.5B", log=None, limit=None):
    """Draw the score panel (training reward per step, held-out score at the eval steps) over the
    answer-length panel (mean answer length, dashed line at the generation limit). Returns the figure
    and prints a one-line summary of the first and last values."""
    import matplotlib.pyplot as plt

    limit = limit or runs.TRAIN["generator.sampling_params.max_generate_length"]
    rows = steps(run_name, log)
    train = [r for r in rows if r["reward"] is not None]
    held = [r for r in rows if r["held_out"] is not None]
    last = max(r["step"] for r in rows)

    with plt.rc_context({"font.size": 10, "axes.labelsize": 10.5, "xtick.labelsize": 10,
                         "ytick.labelsize": 10, "legend.fontsize": 10}):
        fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(8.8, 5), dpi=100,
                                          gridspec_kw={"height_ratios": [1, 0.5]})
        fig.patch.set_facecolor(SURFACE)
        for ax in (top, bottom):
            ax.set_facecolor(SURFACE)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(MUTED)
            ax.tick_params(colors=INK)
            ax.yaxis.grid(True, color=GRID, linewidth=0.8)
            ax.xaxis.grid(False)
            ax.set_axisbelow(True)

        tx, ty = [r["step"] for r in train], [r["reward"] for r in train]
        hx, hy = [r["step"] for r in held], [r["held_out"] for r in held]
        top.plot(tx, ty, color=TRAIN_COLOR, linewidth=2, marker="o", markersize=6, label="training reward")
        top.plot(hx, hy, color=HELD_OUT_COLOR, linewidth=2, marker="o", markersize=8, label="held-out score")
        ymax = max(ty + hy)
        top_lim = math.ceil((ymax + 0.01) / 0.05) * 0.05  # the next multiple of 0.05 above the highest point
        top.set_ylim(0, top_lim)
        top.set_yticks([i / 10 for i in range(int(top_lim * 10 + 1e-9) + 1)])
        top.set_ylabel("Score", color=INK)
        top.legend(loc="upper left", frameon=False, labelcolor=INK)
        ly = _label_y([ty[-1], hy[-1]], gap=0.035 * top_lim / 0.4)
        for y_end, y_lab, x_end, text in [(ty[-1], ly[0], tx[-1], "training reward"),
                                          (hy[-1], ly[1], hx[-1], "held-out score")]:
            top.annotate(text, xy=(x_end, y_end), xytext=(x_end + 0.5, y_lab), color=INK,
                         va="center", ha="left", annotation_clip=False)

        lx, lyv = [r["step"] for r in train], [r["mean_len"] for r in train]
        bottom.plot(lx, lyv, color=TRAIN_COLOR, linewidth=2, marker="o", markersize=6)
        bottom.axhline(limit, color=MUTED, linewidth=1.2, linestyle="--")
        bottom.text(0, limit * 0.97, f"limit ({limit})", color=MUTED, va="top", ha="left")
        bottom.annotate("mean length", xy=(lx[-1], lyv[-1]), xytext=(lx[-1] + 0.5, lyv[-1]), color=INK,
                        va="center", ha="left", annotation_clip=False)
        bottom.set_ylim(0, limit * 1.05)
        bottom.set_yticks([0, 250, 500, 750, 1000] if limit >= 1000 else [0, limit // 2, limit])
        bottom.set_ylabel("Mean answer length\n(tokens)", color=INK)
        bottom.set_xlabel("training step", color=INK)
        bottom.set_xlim(-0.5, last + 0.5)
        bottom.set_xticks(sorted(set(range(0, last + 1, 3)) | {last}))
        fig.align_ylabels((top, bottom))
        fig.tight_layout()

    t0, t1 = train[0], train[-1]
    print(f"reward {t0['reward']:.2f} at step {t0['step']} -> {t1['reward']:.2f} at step {t1['step']}; "
          f"held-out {held[0]['held_out']:.2f} at step {held[0]['step']} -> {held[-1]['held_out']:.2f} at step {held[-1]['step']}; "
          f"mean answer length {t0['mean_len']:.0f} -> {t1['mean_len']:.0f} tokens (limit {limit})")
    return fig
