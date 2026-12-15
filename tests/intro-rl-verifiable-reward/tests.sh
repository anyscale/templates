#!/usr/bin/env bash
set -euo pipefail

echo "=== intro-rl-verifiable-reward template test ==="

# Short settings for CI, read by runs.py and make_data.py: one training step per run, 32 held-out
# questions, and every launch cell blocks until its job exits (papermill runs each cell once). The test
# checks that every cell runs through, not that the reward moves; one step is enough for that, and SkyRL
# evaluates and exports at the last step whatever the cap. The notebook's setup cell detects the GPU
# node's shape, so CI and a reader get the same sizing.
export ADVISOR_CALC_MAX_STEPS=1 ADVISOR_CALC_EVAL_QUESTIONS=32 ADVISOR_CALC_WAIT=1

# The image ships matplotlib, pandas and pyarrow; setup() in the notebook installs SkyRL into its own uv
# project. Only the runner is installed here.
uv pip install -q --system papermill ipykernel

OUT=/tmp/intro-rl-verifiable-reward.out.ipynb
papermill README.ipynb "$OUT" --log-output --kernel python3 --cwd .

# A notebook that runs to the end can still have skipped the work (a launch that returned at once, an eval
# that printed no score). Check the two lines that show the run did what the notebook says.
python3 - "$OUT" <<'EOF'
import json
import sys

nb = json.load(open(sys.argv[1]))


def stdout(cell):
    return "".join("".join(o.get("text", "")) for o in cell.get("outputs", []) if o.get("output_type") == "stream")


code = [c for c in nb["cells"] if c["cell_type"] == "code"]
setup = [c for c in code if "setup()" in "".join(c["source"])]
step8 = [c for c in code if 'print("BEFORE:"' in "".join(c["source"])]
if not setup or "imports ok" not in stdout(setup[0]).splitlines():
    sys.exit("FAILED: the setup cell did not print 'imports ok'")
lines = [l for l in stdout(step8[0]).splitlines() if l.startswith("BEFORE:")] if step8 else []
if not lines or "AFTER:" not in lines[-1]:
    sys.exit("FAILED: the step 8 cell printed no 'BEFORE: ... AFTER: ...' line")
print("setup:", "imports ok")
print("step 8:", lines[-1])
EOF

echo "=== intro-rl-verifiable-reward template test PASSED ==="
