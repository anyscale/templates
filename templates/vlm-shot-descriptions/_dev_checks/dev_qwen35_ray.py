"""DEV ONLY (optional): do Ray Data LLM and Ray Serve LLM run Qwen3.5-9B with its LoRA adapter? 3 shots.
Uses a separate adapter name (qwen35-lora); the demo's shots-lora is untouched. Run from the template dir."""

import glob
import sys
import time

sys.path.insert(0, ".")
import pyarrow.fs
import ray
from openai import OpenAI
from ray import serve
from ray.data.llm import build_processor, vLLMEngineProcessorConfig
from ray.serve.llm import LLMConfig, build_openai_app

import shots

MODEL, ADAPTER = "Qwen/Qwen3.5-9B", "qwen35-lora"
ENGINE = {"max_model_len": 8192, "limit_mm_per_prompt": {"video": 1, "image": 0}, "enable_lora": True, "max_lora_rank": 16}
ray.init(runtime_env={"working_dir": "."})
checkpoint = sorted(glob.glob(f"{shots.STORAGE}/runs/qwen35-lora-*/checkpoint_20*"))[-1]  # not checkpoint_manager_snapshot.json
pyarrow.fs.copy_files(checkpoint, f"{shots.ADAPTERS}/{ADAPTER}", source_filesystem=pyarrow.fs.LocalFileSystem())
rows = ray.data.read_parquet(f"{shots.STORAGE}/scenes/split=test").sort("id").limit(3).materialize()

start = time.time()
config = vLLMEngineProcessorConfig(
    model_source=MODEL,
    engine_kwargs=ENGINE,
    dynamic_lora_loading_path=shots.ADAPTERS,
    chat_template_stage={"chat_template_kwargs": {"enable_thinking": False}},
    prepare_multimodal_stage={"enabled": True},
    batch_size=8,
    concurrency=1,
)
describe = build_processor(
    config,
    preprocess=lambda row: {"model": row["model"], "messages": shots.messages(row["clip"]), "sampling_params": shots.SAMPLING},
    postprocess=lambda row: {"model": row["model"], "description": row["generated_text"]},
)
out = describe(rows.flat_map(lambda r: [r | {"model": MODEL}, r | {"model": ADAPTER}])).take_all()
print(f"RAY DATA LLM OK in {time.time() - start:.0f}s", flush=True)
for o in out:
    print("  DATA", o["model"], "|", o["description"][:160].replace("\n", " "), flush=True)

start = time.time()
serve.run(build_openai_app({"llm_configs": [LLMConfig(
    model_loading_config={"model_id": "q35", "model_source": MODEL},
    lora_config={"dynamic_lora_loading_path": shots.ADAPTERS, "max_num_adapters_per_replica": 1},
    engine_kwargs=ENGINE,
    deployment_config={"autoscaling_config": {"min_replicas": 1, "max_replicas": 1}},
)]}))
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
clip = rows.take(1)[0]["clip"]
for model in ["q35", f"q35:{ADAPTER}"]:
    reply = client.chat.completions.create(model=model, messages=shots.messages(clip), extra_body=shots.SAMPLING | {"chat_template_kwargs": {"enable_thinking": False}})
    print("  SERVE", model, "|", reply.choices[0].message.content[:160].replace("\n", " "), flush=True)
print(f"RAY SERVE LLM OK in {time.time() - start:.0f}s", flush=True)
serve.shutdown()
