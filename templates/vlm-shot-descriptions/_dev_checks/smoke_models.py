"""DEV ONLY (delete before the demo): go/no-go for Qwen3.5-9B vs Qwen3-VL-8B.

For each model, on its own L40S:
  (a) transformers: one training example from a real clip, label-mask check, LoRA forward+backward, save adapter
  (b) vLLM: base generation on the same clip, then the same request through the LoRA adapter
"""

import json

import pyarrow.parquet as pq
import ray
from huggingface_hub import snapshot_download

import shots

MODELS = ["Qwen/Qwen3.5-9B", "Qwen/Qwen3-VL-8B-Instruct"]
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@ray.remote(num_gpus=1)
def train_step(model_id, clip, target):
    import peft
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    frames = shots.read_clip(clip)
    user = {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": shots.PROMPT}]}
    answer = {"role": "assistant", "content": [{"type": "text", "text": target}]}
    full = proc.apply_chat_template([user, answer], tokenize=False, enable_thinking=False)
    prompt = proc.apply_chat_template([user], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    meta = [{"fps": shots.FPS, "total_num_frames": len(frames), "frames_indices": list(range(len(frames)))}]
    kw = dict(videos=[frames], video_metadata=meta, do_sample_frames=False, return_tensors="pt")
    enc, enc_prompt = proc(text=[full], **kw), proc(text=[prompt], **kw)
    n_prompt = enc_prompt["input_ids"].shape[1]
    labels = enc["input_ids"].clone()
    labels[:, :n_prompt] = -100
    prefix_ok = bool(torch.equal(enc["input_ids"][0, :n_prompt], enc_prompt["input_ids"][0]))

    model = peft.get_peft_model(model, peft.LoraConfig(r=16, lora_alpha=32, target_modules=LORA_TARGETS))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    loss = model(**enc.to("cuda"), labels=labels.cuda()).loss
    loss.backward()
    adapter_dir = f"{shots.STORAGE}/smoke/{model_id.replace('/', '__')}"
    model.save_pretrained(adapter_dir)
    lora_modules = sorted({n.split(".lora_A")[0].split(".layers.")[0] for n, _ in model.named_parameters() if "lora_A" in n})
    return {
        "frames": list(frames.shape),
        "input_keys": sorted(enc.keys()),
        "tokens_full": enc["input_ids"].shape[1],
        "tokens_prompt": n_prompt,
        "tokens_answer": int((labels != -100).sum()),
        "prefix_ok": prefix_ok,
        "answer_decoded_tail": proc.tokenizer.decode(enc["input_ids"][0, n_prompt:].cpu())[-80:],
        "loss": round(loss.item(), 4),
        "lora_module_roots": lora_modules,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
        "adapter_dir": adapter_dir,
    }


@ray.remote(num_gpus=1)
def vllm_check(model_id, clip, trained):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(model_id, max_model_len=8192, limit_mm_per_prompt={"video": 1, "image": 0}, enable_lora=True, max_lora_rank=16)
    params = SamplingParams(temperature=0, max_tokens=400)
    kw = dict(chat_template_kwargs={"enable_thinking": False})
    base = llm.chat(shots.messages(clip), params, **kw)[0]
    lora = llm.chat(shots.messages(clip), params, lora_request=LoRARequest("smoke", 1, trained["adapter_dir"]), **kw)[0]
    return {
        "vllm_prompt_tokens": len(base.prompt_token_ids),
        "base_output": base.outputs[0].text,
        "lora_output": lora.outputs[0].text,
    }


if __name__ == "__main__":
    ray.init(runtime_env={"working_dir": "."})
    shard = "data/train-00000-of-01357.parquet"
    snapshot_download("HuggingFaceFV/finevideo", repo_type="dataset", allow_patterns=[shard], local_dir=f"{shots.STORAGE}/finevideo")
    video = pq.read_table(f"{shots.STORAGE}/finevideo/{shard}").slice(0, 1).to_pylist()[0]
    open("/tmp/smoke.mp4", "wb").write(video["mp4"])
    scene = video["json"]["content_metadata"]["scenes"][0]
    clip = shots.make_clip("/tmp/smoke.mp4", shots.seconds(scene["timestamps"]["start_timestamp"]), shots.seconds(scene["timestamps"]["end_timestamp"]))
    target = shots.scene_target(scene)
    print("clip bytes:", len(clip), "| target:", target[:200], flush=True)

    trained = {m: train_step.remote(m, clip, target) for m in MODELS}
    checked = {m: vllm_check.remote(m, clip, trained[m]) for m in MODELS}
    for m in MODELS:
        for name, ref in [("transformers", trained[m]), ("vllm", checked[m])]:
            try:
                print(f"=== {m} {name} ===\n" + json.dumps(ray.get(ref), indent=1), flush=True)
            except Exception as e:
                print(f"=== {m} {name} FAILED ===\n{type(e).__name__}: {str(e)[-3000:]}", flush=True)
