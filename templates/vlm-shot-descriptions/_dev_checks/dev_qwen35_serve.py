"""DEV ONLY (optional): Ray Serve LLM with Qwen3.5-9B + its LoRA adapter (qwen35-lora), 2 replicas like notebook 03.
Run from the template dir: python _dev_checks/dev_qwen35_serve.py"""

import sys
import time

sys.path.insert(0, ".")
import ray
from openai import OpenAI
from ray import serve
from ray.serve.llm import LLMConfig, build_openai_app

import shots

ray.init(runtime_env={"working_dir": "."})
clip = ray.data.read_parquet(f"{shots.STORAGE}/scenes/split=test").sort("id").limit(1).take(1)[0]["clip"]
start = time.time()
serve.run(build_openai_app({"llm_configs": [LLMConfig(
    model_loading_config={"model_id": "q35", "model_source": "Qwen/Qwen3.5-9B"},
    lora_config={"dynamic_lora_loading_path": shots.ADAPTERS, "max_num_adapters_per_replica": 1},
    engine_kwargs={"max_model_len": 8192, "limit_mm_per_prompt": {"video": 1, "image": 0}, "enable_lora": True, "max_lora_rank": 16},
    deployment_config={"autoscaling_config": {"min_replicas": 2, "max_replicas": 2}},
)]}))
print(f"SERVE UP in {time.time() - start:.0f}s", flush=True)
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
for model in ["q35", "q35:qwen35-lora"]:
    reply = client.chat.completions.create(model=model, messages=shots.messages(clip), extra_body=shots.SAMPLING | {"chat_template_kwargs": {"enable_thinking": False}})
    print("SERVE", model, "|", reply.choices[0].message.content[:200].replace("\n", " "), flush=True)
print(f"RAY SERVE LLM OK in {time.time() - start:.0f}s", flush=True)
serve.shutdown()
