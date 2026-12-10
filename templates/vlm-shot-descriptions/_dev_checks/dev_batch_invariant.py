"""DEV ONLY: with VLLM_BATCH_INVARIANT=1 in both engines, is the served answer byte-identical to the batch answer?
Run from the template dir: python _dev_checks/dev_batch_invariant.py"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, ".")
import ray
from openai import OpenAI
from ray import serve
from ray.data.llm import build_processor, vLLMEngineProcessorConfig
from ray.serve.llm import LLMConfig, build_openai_app

import shots

ENV = {"env_vars": {"VLLM_BATCH_INVARIANT": "1"}}
ray.init(runtime_env={"working_dir": "."})
heldout = ray.data.read_parquet(f"{shots.STORAGE}/scenes/split=test").sort("id").limit(8).materialize()

config = vLLMEngineProcessorConfig(
    model_source=shots.MODEL_ID,
    engine_kwargs={"max_model_len": 8192, "limit_mm_per_prompt": {"video": 1, "image": 0}, "enable_lora": True, "max_lora_rank": 16},
    dynamic_lora_loading_path=shots.ADAPTERS,
    chat_template_stage={"chat_template_kwargs": {"enable_thinking": False}},
    prepare_multimodal_stage={"enabled": True},
    batch_size=8,
    concurrency=2,
    runtime_env=ENV,
)
describe = build_processor(
    config,
    preprocess=lambda row: {"model": row["model"], "messages": shots.messages(row["clip"]), "sampling_params": shots.SAMPLING},
    postprocess=lambda row: {"id": row["id"], "model": row["model"], "clip": row["clip"], "description": row["generated_text"]},
)
start = time.time()
batch = describe(heldout.flat_map(lambda r: [r | {"model": shots.MODEL_ID}, r | {"model": shots.ADAPTER_NAME}])).take_all()
print(f"BATCH done in {time.time() - start:.0f}s ({len(batch)} answers)", flush=True)

serve.run(build_openai_app({"llm_configs": [LLMConfig(
    model_loading_config={"model_id": "shots", "model_source": shots.MODEL_ID},
    lora_config={"dynamic_lora_loading_path": shots.ADAPTERS, "max_num_adapters_per_replica": 1},
    engine_kwargs={"max_model_len": 8192, "limit_mm_per_prompt": {"video": 1, "image": 0}, "enable_lora": True, "max_lora_rank": 16},
    deployment_config={"autoscaling_config": {"min_replicas": 2, "max_replicas": 2}},
    runtime_env=ENV,
)]}))
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
SAMPLING = shots.SAMPLING | {"chat_template_kwargs": {"enable_thinking": False}}
served_model = {shots.MODEL_ID: "shots", shots.ADAPTER_NAME: f"shots:{shots.ADAPTER_NAME}"}
ask = lambda row: client.chat.completions.create(model=served_model[row["model"]], messages=shots.messages(row["clip"]), extra_body=SAMPLING).choices[0].message.content

one_at_a_time = [ask(row) for row in batch]
with ThreadPoolExecutor(16) as pool:
    concurrent = list(pool.map(ask, batch))
for name, answers in [("one at a time", one_at_a_time), ("16 concurrent", concurrent)]:
    same = [a == row["description"] for a, row in zip(answers, batch)]
    by_model = {m: sum(s for s, r in zip(same, batch) if r["model"] == m) for m in served_model}
    print(f"SERVED {name}: identical {sum(same)}/{len(same)} | by model {by_model}", flush=True)
serve.shutdown()
print("DEV BATCH-INVARIANT DONE")
