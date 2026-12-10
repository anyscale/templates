# Video shot descriptions: batch, fine-tune and serve a VLM with Ray

Media teams log every shot: what is on screen, what happens, the props, the mood and the camera work. A vision-language model (VLM) can write that log as JSON. This template runs the whole loop in one Anyscale workspace, with Ray built-ins only:

| Notebook | Ray libraries | What it shows |
|---|---|---|
| [`00_prepare_data.ipynb`](00_prepare_data.ipynb) | Ray Data | FineVideo → one row per annotated scene → a 16-frame clip and a JSON target, split by video. |
| [`01_batch_baseline.ipynb`](01_batch_baseline.ipynb) | Ray Data, Ray Data LLM | Raw video → PySceneDetect shots (in its own `runtime_env`) → the base VLM describes every shot in batch on vLLM → parquet. |
| [`02_finetune.ipynb`](02_finetune.ipynb) | Ray Data LLM, Ray Data, Ray Train | Watch held-out shots and the base model's descriptions. Fine-tune LoRA on 2 L40S with DDP, checkpoints and mid-epoch resume. The same shots through the fine-tuned model, plus scores on 50 held-out scenes. |
| [`03_serve.ipynb`](03_serve.ipynb) | Ray Serve LLM | Base and LoRA from one OpenAI-compatible endpoint. The served answer equals the batch answer. A load test with TTFT, TPOT and tokens/s. |

Run 00 first. Then 02 before 03, because 03 serves the adapter that 02 trains. 01 needs only 00.

## Data
[FineVideo](https://huggingface.co/datasets/HuggingFaceFV/finevideo) holds 43k YouTube videos with scene-level annotations written by Gemini. Notebook 00 downloads 7 shards: 6 give about 200 videos and 950 scenes, and the 7th gives raw videos for notebook 01. Each annotated scene becomes one example: a 16-frame clip, and a JSON target with `title`, `activities`, `props`, `mood` and `editing`. The dataset is gated: accept its terms on Hugging Face and set `HF_TOKEN`.

## One clip, everywhere
`shots.make_clip` cuts 16 evenly spaced frames from a scene and writes them as a 2 fps H.264 mp4. Qwen samples video at 2 fps, so training (transformers), batch inference (Ray Data LLM) and serving (Ray Serve LLM) see exactly the same 16 frames: the prompt is 1,032 tokens on every path. Batch and serving also send the same OpenAI chat message.

## Model and compute
- Model: `Qwen/Qwen3.5-9B` (`MODEL_ID` in `shots.py`). `Qwen/Qwen3-VL-8B-Instruct` also works.
- Image: `anyscale/ray-llm:2.60.1-py312-cu130` (Ray 2.60.1, vLLM 0.29.0), plus `peft`.
- Workers: 2 to 4 × `g6e.4xlarge` (one L40S 48 GB each). On GCP: `a2-highgpu-1g` (one A100 40 GB).
