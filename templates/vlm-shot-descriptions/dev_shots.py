"""DEV ONLY (delete before the demo): run notebook 01's setup + PySceneDetect cells (CPU only)."""

import time

import nbformat

nb = nbformat.read("01_batch_baseline.ipynb", as_version=4)
code = [c.source for c in nb.cells if c.cell_type == "code"]
assert "def detect_shots" in code[1]
ns = {}
start = time.time()
for src in (code[0], code[1] + "\nprint(detected.select_columns(['id', 'start', 'end']).to_pandas().to_string())"):
    exec(src, ns)
print(f"DEV SHOTS DONE in {time.time() - start:.0f}s")
