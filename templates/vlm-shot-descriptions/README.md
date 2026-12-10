# Video shot descriptions: batch, fine-tune and serve a VLM with Ray

Media teams describe every shot of their video: what is on screen, what happens, the props, the mood and the camera work. Search, clips and highlights are built on these descriptions. A vision-language model (VLM) can write them as JSON. This template runs the full loop in one Anyscale workspace, with Ray built-ins only:

| Notebook | Ray libraries | What it shows |
|---|---|---|
| [`00_prepare_data.ipynb`](00_prepare_data.ipynb) | Ray Data | Videos → one row per labeled scene → a 16-frame clip and a JSON target, split by video. |
| [`01_batch_baseline.ipynb`](01_batch_baseline.ipynb) | Ray Data, Ray Data LLM | Raw video → shots (PySceneDetect, in its own `runtime_env`) → the base VLM describes every shot in batch → parquet. |
| [`02_finetune.ipynb`](02_finetune.ipynb) | Ray Data LLM, Ray Data, Ray Train | Watch held-out shots and read the base model's descriptions. Fine-tune a LoRA adapter on 2 L40S, with checkpoints and mid-epoch resume. Then the same shots through the fine-tuned model, and scores on 50 held-out scenes. |
| [`03_serve.ipynb`](03_serve.ipynb) | Ray Serve LLM | Base and fine-tuned from one OpenAI-compatible endpoint. The served answer is compared with the batch answer. A load test with TTFT, TPOT and tokens/s. |

Run 00 first. Run 02 before 03, because 03 serves the adapter that 02 trains. 01 needs only 00.

## Data
[FineVideo](https://huggingface.co/datasets/HuggingFaceFV/finevideo) has 43k YouTube videos with scene descriptions written by Gemini. Notebook 00 downloads 7 shards: 6 give about 200 videos and 950 scenes, and the 7th gives raw videos for notebook 01. Each scene becomes one example: a 16-frame clip, and a JSON target with `title`, `activities`, `props`, `mood` and `editing`. The dataset is gated: accept its terms on Hugging Face and set `HF_TOKEN`.

## One clip everywhere
`shots.make_clip` cuts 16 evenly spaced frames from a scene and writes them as a 2 fps H.264 mp4. Qwen samples video at 2 fps, so training (transformers), batch (Ray Data LLM) and serving (Ray Serve LLM) see the same 16 frames and the same number of prompt tokens. Batch and serving also send the same OpenAI chat message.

## Model and compute
- Model: `Qwen/Qwen3-VL-8B-Instruct` (`MODEL_ID` in `shots.py`). `Qwen/Qwen3.5-9B` also runs all four notebooks: add `flash-linear-attention` to `requirements.txt` so that it trains on a 48 GB L40S (see `RESULTS.md`).
- Image: `anyscale/ray-llm:2.60.1-py312-cu130` (Ray 2.60.1, vLLM 0.29.0), plus `peft`.
- Workers: 2 to 4 × `g6e.4xlarge` (one L40S 48 GB each). On GCP: `a2-highgpu-1g` (one A100 40 GB).
