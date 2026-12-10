"""DEV ONLY (delete before the demo): run notebook 02's real training cells on 2 workers,
small data, and crash worker 1 once at step 15 to prove FailureConfig + mid-epoch resume."""

import sys
import time

import nbformat

nb = nbformat.read("02_finetune.ipynb", as_version=4)
code = [c.source for c in nb.cells if c.cell_type == "code"]
imports, to_inputs, train_loop, trainer = code[0], code[3], code[4], code[5]
assert "class ToInputs" in to_inputs and "def train_func" in train_loop and "TorchTrainer(" in trainer

to_inputs = to_inputs.replace('split=train")', f'split=train").limit({int(sys.argv[1])})')
train_loop = train_loop.replace(
    "            step += 1\n",
    "            step += 1\n"
    "            if step == 15 and rank == 1 and not ray.train.get_checkpoint():\n"
    "                print('DEV: simulating a crash on rank 1 at step 15'); __import__('os')._exit(1)\n",
)
trainer = trainer.replace('"epochs": 2, "checkpoint_every": 100', '"epochs": 1, "checkpoint_every": 10')
trainer = trainer.replace('name="shots-lora"', f'name="dev-ddp-{time.strftime("%H%M%S")}"')

ns = {}
start = time.time()
for src in (imports, to_inputs, train_loop, trainer + "\nprint('RESULT', result.metrics, result.checkpoint)"):
    exec(src, ns)
print(f"DEV DONE in {time.time() - start:.0f}s")
