"""DEV ONLY (optional, after the core): Qwen3.5-9B with flash-linear-attention.
Runs notebook 02's real training cells with the model swapped, a separate run name and paths,
then base vs LoRA on the same 50 held-out scenes with plain vLLM. The 8B demo outputs are untouched.
Run from the template dir: python _dev_checks/dev_qwen35.py"""

import json
import sys
import time

sys.path.insert(0, ".")
import nbformat
import pandas as pd

MODEL = "Qwen/Qwen3.5-9B"
NAME = f"qwen35-lora-{time.strftime('%H%M%S')}"

nb = nbformat.read("02_finetune.ipynb", as_version=4)
code = [c.source for c in nb.cells if c.cell_type == "code"]
imports, to_inputs, train_loop, trainer = code[0], code[3], code[4], code[5]
assert "class ToInputs" in to_inputs and "def train_func" in train_loop and "TorchTrainer(" in trainer
swap = lambda src: src.replace("shots.MODEL_ID", repr(MODEL))
final = "    with tempfile.TemporaryDirectory() as d:  # the final adapter"
assert final in train_loop
train_loop = swap(train_loop).replace(final, "    print(f'PEAK GPU MEMORY rank {rank}: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB', flush=True)\n" + final)
trainer = trainer.replace('name="shots-lora"', f'name="{NAME}"')

ns = {}
start = time.time()
for src in (imports, swap(to_inputs), train_loop, trainer):
    exec(src, ns)
result = ns["result"]
print(f"TRAIN DONE in {time.time() - start:.0f}s: {result.metrics} {result.checkpoint.path}", flush=True)

ray, shots = ns["ray"], ns["shots"]


@ray.remote(num_gpus=1)
def evaluate(adapter_dir, rows):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(MODEL, max_model_len=8192, limit_mm_per_prompt={"video": 1, "image": 0}, enable_lora=True, max_lora_rank=16)
    params, kw = SamplingParams(**shots.SAMPLING), {"chat_template_kwargs": {"enable_thinking": False}}
    messages = [shots.messages(r["clip"]) for r in rows]
    base = [o.outputs[0].text for o in llm.chat(messages, params, **kw)]
    lora = [o.outputs[0].text for o in llm.chat(messages, params, lora_request=LoRARequest("q35", 1, adapter_dir), **kw)]
    return base, lora


rows = ray.data.read_parquet(f"{shots.STORAGE}/scenes/split=test").sort("id").limit(50).take_all()
base, lora = ray.get(evaluate.remote(result.checkpoint.path, rows))
results = pd.DataFrame(
    [{"model": "base", "id": r["id"], "target": r["target"], "description": d} for r, d in zip(rows, base)]
    + [{"model": "fine-tuned", "id": r["id"], "target": r["target"], "description": d} for r, d in zip(rows, lora)]
)
results.to_parquet(f"{shots.STORAGE}/eval_qwen35_{NAME}.parquet")
scores = results.join(pd.DataFrame([shots.score(d, t) for d, t in zip(results.description, results.target)]))
table = scores.groupby("model")[["json_valid", *shots.FIELDS, "list_items"]].mean()
print("QWEN35 SCORES\n" + table.round(2).to_string(), flush=True)
for r, b, f in list(zip(rows, base, lora))[:3]:
    print(f"SHOWCASE {r['id']}\n  BASE: {b}\n  FINE-TUNED: {f}", flush=True)
print(f"DEV QWEN35 DONE in {time.time() - start:.0f}s")
