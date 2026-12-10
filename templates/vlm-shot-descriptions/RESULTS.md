# RESULTS: vlm-shot-descriptions overnight run (2026-12-10)

Status: IN PROGRESS. This file is updated as each step finishes.

## What ran

| Step | Notebook | Status | Notes |
|---|---|---|---|
| Data prep | `00_prepare_data.ipynb` | done, outputs saved | 7 FineVideo shards; 198 videos → 947 scenes (726 train / 107 val / 114 test), split by video |
| Model go/no-go | (dev smoke test) | done | Qwen3.5-9B passed all 3 gates; chosen |
| Fine-tune | `02_finetune.ipynb` | running | |
| Serve | `03_serve.ipynb` | pending | |
| Shot detection + batch | `01_batch_baseline.ipynb` | pending | |

## Model choice: Qwen/Qwen3.5-9B

The plan: try Qwen3.5-9B first, and fall back to Qwen3-VL-8B-Instruct if any gate fails within 30 min. Both models were tested in parallel, one L40S each (dev smoke test, about 10 min).

| Gate | Qwen3.5-9B | Qwen3-VL-8B-Instruct |
|---|---|---|
| (a) transformers forward + backward on 16 video frames, LoRA | pass (loss 1.47) | pass (loss 1.83) |
| label mask = answer only (`prefix_ok`) | pass | pass |
| prompt tokens, transformers vs vLLM (same clip) | 1032 = 1032 | 1028 = 1028 |
| (b) vLLM 0.29.0 generates from the clip | pass | pass |
| (c) vLLM loads the LoRA adapter | pass | pass |
| peak GPU memory, 1 training example | 41.2 GB | 32.6 GB |

Notes:
- Qwen3.5 has a thinking mode that is on by default. Every path turns it off with `enable_thinking=False` (training chat template, `chat_template_stage` in Ray Data LLM, `chat_template_kwargs` in Serve requests).
- transformers runs the Qwen3.5 linear-attention layers with its reference PyTorch kernels (`flash-linear-attention` and `causal-conv1d` are not installed). That is correct but slower and uses more memory. We did not add those packages, to keep the stack to the stock `ray-llm` image plus `peft`.
- One example is 16 frames at 448×252 → about 1,030 prompt tokens (about 1,000 of them video) plus 100 to 300 answer tokens.

## Decisions and fallbacks

- **Image:** `anyscale/ray-llm:2.60.1-py312-cu130` (Ray 2.60.1, vLLM 0.29.0, transformers 5.17, torch 2.13). The workspace was switched from `anyscale/ray:2.60.1-py313`, which has no vLLM. Idle termination is set to 720 min.
- **Notebook layout:** a separate `00_prepare_data.ipynb` holds the data prep. Then 02 does not depend on 01, and 01 is only "raw video → PySceneDetect → base model batch", as requested.
- **One clip everywhere:** `shots.make_clip` writes 16 frames as a 2 fps H.264 mp4. Qwen samples video at 2 fps, so transformers, Ray Data LLM and Ray Serve LLM all see the same 16 frames. The token counts above prove it. The same H.264 writer makes the playable previews (12 s at 12 fps).
- **Target JSON:** FineVideo scenes have no `description` field, so the target is `title`, `activities`, `props`, `mood` and `editing` (from `videoEditingDetails`, shot-level camera and cut notes).
- **FineVideo timestamps:** about 22% of scenes end at or after the last decoded frame. `shots.frames_at` clamps sample times to 1 s before the end (one line).
- **No `accelerator_type`:** the cluster has one GPU type, so the notebooks ask for plain GPUs. The same notebooks run on the GCP config (A100 40 GB).
- **HF token:** FineVideo is gated. The token was put on the head node as `~/.cache/huggingface/token`, not as a workspace env var. Only the head downloads the dataset, and the Qwen weights are public.
- **Parent template files** (`notebooks/`, `scripts/`, `src/`, `job_config.yaml`, `requirements_ft.txt`) are still in the folder for now. They will be moved (not deleted) to `_parent_catalog/` after 02 and 03 are done.
