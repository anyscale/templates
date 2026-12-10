"""DEV ONLY: same fine-tuned adapter, 50 held-out scenes, repetition_penalty 1.0 vs 1.05. Run from the template dir."""

import sys

sys.path.insert(0, ".")
import pandas as pd
import ray
from ray.data.llm import build_processor, vLLMEngineProcessorConfig

import shots

ray.init(runtime_env={"working_dir": "."})
config = vLLMEngineProcessorConfig(
    model_source=shots.MODEL_ID,
    engine_kwargs={"max_model_len": 8192, "limit_mm_per_prompt": {"video": 1, "image": 0}, "enable_lora": True, "max_lora_rank": 16},
    dynamic_lora_loading_path=shots.ADAPTERS,
    chat_template_stage={"chat_template_kwargs": {"enable_thinking": False}},
    prepare_multimodal_stage={"enabled": True},
    batch_size=8,
    concurrency=2,
)
describe = build_processor(
    config,
    preprocess=lambda row: {"model": shots.ADAPTER_NAME, "messages": shots.messages(row["clip"]), "sampling_params": shots.SAMPLING | {"repetition_penalty": row["rp"]}},
    postprocess=lambda row: {"rp": row["rp"], "target": row["target"], "description": row["generated_text"]},
)
heldout = ray.data.read_parquet(f"{shots.STORAGE}/scenes/split=test").sort("id").limit(50)
r = describe(heldout.flat_map(lambda row: [row | {"rp": 1.0}, row | {"rp": 1.05}])).to_pandas()
s = r.join(pd.DataFrame([shots.score(d, t) for d, t in zip(r.description, r.target)]))
s["scene_n_title"] = r.description.str.contains(r'"title": "Scene \d', regex=True)
print(s.groupby("rp")[["json_valid", *shots.FIELDS, "list_items", "scene_n_title"]].mean().round(2).to_string())
