# RESULTS: vlm-shot-descriptions overnight run (2026-12-10)

Status: IN PROGRESS. This file is updated as each step finishes.

## What ran

| Step | Notebook | Status | Notes |
|---|---|---|---|
| Data prep | `00_prepare_data.ipynb` | done, outputs saved (2nd run) | 7 FineVideo shards; 198 videos → 947 scenes (726 train / 107 val / 114 test), split by video. Run again after the portrait-frame fix. |
| Model go/no-go | (dev smoke test) | done | Both passed the 3 gates. Qwen3.5-9B was chosen first, then dropped: out of memory in 2-GPU DDP training. **Qwen3-VL-8B-Instruct is the model.** |
| Fine-tune | `02_finetune.ipynb` | running | |
| Serve | `03_serve.ipynb` | pending | |
| Shot detection + batch | `01_batch_baseline.ipynb` | pending | |

## 02 · Fine-tune results

(filled in when the notebook finishes)

## 03 · Serve results

(filled in when the notebook finishes)

## 01 · Shot detection + batch results

(filled in when the notebook finishes)

## Model choice: Qwen/Qwen3-VL-8B-Instruct (fallback from Qwen3.5-9B)

The plan: try Qwen3.5-9B first, and fall back to Qwen3-VL-8B-Instruct if any gate fails within 30 min. Both models were tested in parallel, one L40S each (dev smoke test, about 10 min).

| Gate | Qwen3.5-9B | Qwen3-VL-8B-Instruct |
|---|---|---|
| (a) transformers forward + backward on 16 video frames, LoRA | pass (loss 1.47) | pass (loss 1.83) |
| label mask = answer only (`prefix_ok`) | pass | pass |
| prompt tokens, transformers vs vLLM (same clip) | 1032 = 1032 | 1028 = 1028 |
| (b) vLLM 0.29.0 generates from the clip | pass | pass |
| (c) vLLM loads the LoRA adapter | pass | pass |
| peak GPU memory, 1 training example | 41.2 GB | 32.6 GB |

**Why the fallback:** Qwen3.5-9B passed every gate on one GPU, but the first 2-worker DDP run went out of memory on rank 1 (44.45 of 44.47 GiB in use). One example already peaked at 41.2 GB, because transformers runs Qwen3.5's linear-attention layers with reference PyTorch kernels. DDP buffers and longer answers pushed it over. Qwen3-VL-8B uses standard attention, peaks at 32.6 GB, and trains faster. It is also most likely the "8B" model the customer's team evaluated. A second problem: in Ray Data LLM with `enable_lora=True`, the Qwen3.5 vLLM engine loaded and compiled, then stalled for 30 min after "Using default LoRA kernel configs" and never processed a row. Plain `vllm.LLM(enable_lora=True)` had worked in the smoke test. This was not investigated further. Ways to bring Qwen3.5 back: install `flash-linear-attention` and `causal-conv1d`, or use fewer or smaller frames. Swapping back is one line (`MODEL_ID` in `shots.py`).

Notes:
- Qwen3.5 has a thinking mode that is on by default. Every path still turns it off (Qwen3-VL ignores the flag), so swapping back needs no other change: `enable_thinking=False` (training chat template, `chat_template_stage` in Ray Data LLM, `chat_template_kwargs` in Serve requests).
- transformers runs the Qwen3.5 linear-attention layers with its reference PyTorch kernels (`flash-linear-attention` and `causal-conv1d` are not installed). That is correct but slower and uses more memory. We did not add those packages, to keep the stack to the stock `ray-llm` image plus `peft`.
- One example is 16 frames at 448×252 → about 1,030 prompt tokens (about 1,000 of them video) plus 100 to 300 answer tokens.

## Dev checks run before the real notebooks

| Check | Result |
|---|---|
| Ray Data LLM on video clips (02 "before" cells, Qwen3-VL-8B, LoRA enabled, 3 shots) | pass, 243 s including engine start-up; previews rendered |
| Same check with Qwen3.5-9B | stalled in vLLM LoRA setup for 30 min, then stopped |
| 2-worker DDP + forced crash at step 15 + resume (02 training cells, 40 rows) | pass, 95 s: checkpoint at step 10 → crash on rank 1 at step 15 → `FailureConfig` restarted both workers → "resumed from step 10: epoch 0, skipping 10 batches" → finished at step 20 (loss 1.77 → 1.54). Two bugs found and fixed on the way (see below). |
| PySceneDetect in its own `runtime_env` (01 cells, 2 raw videos) | pass, 27 s, about 100 shots. Needed `scenedetect[opencv-headless]==0.6.4`: 0.7.4 hard-requires desktop `opencv-python`, which needs `libGL`, and the image doesn't have it. |

## Bugs found by the dev checks

- **Resume put optimizer state on the CPU.** The first version loaded the optimizer state before `prepare_model` moved the model to the GPU. PyTorch puts the loaded state on the same device as the parameters (the CPU then), so the first step after a restart failed with "cuda:0 and cpu". Fix: `prepare_model` → create the optimizer → restore adapter, optimizer and position. That is also simpler.
- **Portrait videos** went out of memory (see below).

## Decisions and fallbacks

- **Image:** `anyscale/ray-llm:2.60.1-py312-cu130` (Ray 2.60.1, vLLM 0.29.0, transformers 5.17, torch 2.13). The workspace was switched from `anyscale/ray:2.60.1-py313`, which has no vLLM. Idle termination is set to 720 min.
- **Notebook layout:** a separate `00_prepare_data.ipynb` holds the data prep. Then 02 does not depend on 01, and 01 is only "raw video → PySceneDetect → base model batch", as requested.
- **One clip everywhere:** `shots.make_clip` writes 16 frames as a 2 fps H.264 mp4. Qwen samples video at 2 fps, so transformers, Ray Data LLM and Ray Serve LLM all see the same 16 frames. The token counts above prove it. The same H.264 writer makes the playable previews (12 s at 12 fps).
- **Target JSON:** FineVideo scenes have no `description` field, so the target is `title`, `activities`, `props`, `mood` and `editing` (from `videoEditingDetails`, shot-level camera and cut notes).
- **Portrait videos:** about 30 of 198 videos are portrait or narrow (for example 360×640 and 202×360). The first version kept the width at 448, so a portrait frame became 448×798, about 3× the video tokens, and a 2-worker run with Qwen3-VL-8B went out of memory on that rank (45.1 GB vs 35.7 GB on the other rank). Frames are now resized so the longest side is 448, which gives every clip about the same token budget. The data prep was run again; the first run's output was moved to `*_old_*` directories on cluster storage, not deleted.
- **FineVideo timestamps:** about 22% of scenes end at or after the last decoded frame. `shots.frames_at` clamps sample times to 1 s before the end (one line).
- **No `accelerator_type`:** the cluster has one GPU type, so the notebooks ask for plain GPUs. The same notebooks run on the GCP config (A100 40 GB).
- **HF token:** FineVideo is gated. The token was put on the head node as `~/.cache/huggingface/token`, not as a workspace env var. Only the head downloads the dataset, and the Qwen weights are public.
- **Parent template files** (`notebooks/`, `scripts/`, `src/`, `job_config.yaml`, `requirements_ft.txt`, the old `requirements.txt`) were moved, not deleted, to `_parent_catalog/`. The dev-check scripts behind the table above are in `_dev_checks/`. `requirements.txt` is now just `peft==0.22.0`, the only package the template adds to the `ray-llm` image.
- **Executed notebooks keep their outputs.** The repo's pre-commit hook `clear-notebook-outputs` strips outputs, so don't run `pre-commit run --all-files` on this branch before the demo. Clear the outputs only when the template goes to `main`.
