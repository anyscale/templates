"""DEV ONLY (delete before the demo): run notebook 02's describer + 'before' cells (Ray Data LLM, base model, 3 shots)."""

import time

import nbformat

nb = nbformat.read("02_finetune.ipynb", as_version=4)
code = [c.source for c in nb.cells if c.cell_type == "code"]
assert "build_processor(" in code[1] and "before = describe(" in code[2]
ns = {"display": lambda x: print("[display]", type(x).__name__)}
start = time.time()
for src in (code[0], code[1], code[2] + "\nprint(before[['id', 'description']].to_string())"):
    exec(src, ns)
print(f"DEV BEFORE DONE in {time.time() - start:.0f}s")
