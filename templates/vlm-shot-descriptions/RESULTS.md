# RESULTS: vlm-shot-descriptions overnight run (2026-12-10)

Status: **DONE.** The demo model is **Qwen3.5-9B**. Notebooks 00 to 03 are executed with saved outputs and committed. At 03:20 ET the demo switched from Qwen3-VL-8B to Qwen3.5-9B, after the 9B passed the training, Ray Data LLM and Ray Serve LLM checks; 02, 03 and 01 were executed again by 03:52 ET. The previous 8B demo is kept at git tag **`demo-qwen3vl-8b`** (and its artifacts on cluster storage, see below). Serve is shut down and the GPUs are idle.

## What ran

| Step | Notebook | Status | Notes |
|---|---|---|---|
| Data prep | `00_prepare_data.ipynb` | done, outputs saved | 7 FineVideo shards; 198 videos → 947 scenes (726 train / 107 val / 114 test), split by video. Model-independent. |
| Fine-tune | `02_finetune.ipynb` | done, outputs saved (Qwen3.5-9B) | LoRA on 2 L40S with `flash-linear-attention`, 471 clean labels, 2 epochs (470 steps per worker); base vs fine-tuned on 50 held-out scenes |
| Serve | `03_serve.ipynb` | done, outputs saved (Qwen3.5-9B) | base + LoRA from one endpoint (2 replicas); served vs batch; load test; server metrics |
| Shot detection + batch | `01_batch_baseline.ipynb` | done, outputs saved (Qwen3.5-9B) | PySceneDetect: 36 shots in 2 raw videos; base model describes all of them in batch |

## How to run the demo (in the demo workspace)

- The executed notebooks are in the workspace at `~/default_cld_g54aiirwj1s8t9ktgzikqur41k/templates/templates/vlm-shot-descriptions/` and on the branch `vlm-shot-descriptions`. Their outputs are saved, so you can present them without running anything. Local, origin and the workspace clone are on the same commit.
- Data, the 9B adapter and results are on cluster storage (`/mnt/cluster_storage/vlm-shot-descriptions/`), and the adapter is also at `$ANYSCALE_ARTIFACT_STORAGE/vlm-shot-descriptions/adapters/shots-lora`.
- Live re-run times measured tonight with Qwen3.5-9B on 2× L40S: **03 ≈ 11 min** (2 replicas take about 5 min to start, the load test about 1 min, the metrics waits 2 × 20 s), **01 ≈ 4 min**, **02 ≈ 12 min** (about 7 min of training), **00 ≈ 4 min**. If you run something live, the safest piece is 03; start it well before you need it.
- Before re-running 02 live: move `runs/shots-lora` and `eval` aside. A reused `RunConfig` name auto-resumes the finished run instead of training, and `write_parquet` appends to `eval`. Before re-running 00: move `scenes/` and `videos/` aside.
- **To go back to the 8B demo:** `git checkout demo-qwen3vl-8b -- templates/vlm-shot-descriptions/{00_prepare_data,01_batch_baseline,02_finetune,03_serve}.ipynb templates/vlm-shot-descriptions/shots.py templates/vlm-shot-descriptions/requirements.txt`. To re-run the 8B notebooks, also restore their artifacts on cluster storage: `qwen3vl8b_demo/eval` → `eval`, `qwen3vl8b_demo/shot_descriptions` → `shot_descriptions`, `runs/shots-lora_qwen3vl8b` → `runs/shots-lora`, and in cloud storage `adapters/shots-lora-qwen3vl8b/` → `adapters/shots-lora/`. Move the 9B ones aside first. The 9B notebooks are also saved in `qwen35_demo/`.

## Demo results: Qwen3.5-9B

**02 · Fine-tune** (03:20 → 03:32 ET, no errors). The same notebook as the 8B run 3 (clean-label filter, 2 epochs, 470 steps per worker), with `MODEL_ID = "Qwen/Qwen3.5-9B"`. Peak GPU memory was about 43 GB per rank (in the dev run).

| Qwen3.5-9B | json_valid | title | activities | props | mood | editing | list items |
|---|---|---|---|---|---|---|---|
| base | 1.00 | 0.07 | 0.08 | 0.18 | 0.00 | 0.07 | 7.3 |
| fine-tuned | 1.00 | **0.18** | 0.09 | 0.10 | **0.10** | 0.07 | **4.1** |
| label | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 5.0 |

- The same pattern as the 8B: titles, mood wording and answer length (7.3 → 4.1 list items; labels 5.0) move to the labels, while the content fields do not.
- An earlier dev training run of the same 9B setup scored higher on props and editing (0.17 and 0.12, in "Optional: Qwen3.5-9B revisited" below). The difference is run-to-run variance from a few hundred examples. The notebook shows this run as it came out.
- Showcase shots (label style, grounded in the frames): Sydney → `"editing": ["Smooth transition from the animated globe to footage of Sydney, Australia."]`, which matches the label's opening globe animation. Wildlife → koala eating eucalyptus, kangaroos, emu, quokka, the snake warning sign. Tasmania → one guess at narration ("Woman introduces Cape Grim as the cleanest air in Australia…"), which is the audio-label effect described below.
- The 9B base model wraps its JSON in ```` ```json ```` fences. `shots.parse` strips them before scoring.

**03 · Serve** (03:37 → 03:48 ET, no errors; the first attempt at 03:32 failed in the served-vs-batch cell because `shots.score` did not strip fences from the batch answer. Fixed in `shots.py`, the notebook code unchanged). `serve.run`, one `LLMConfig` with `lora_config`, 2 replicas. Qwen3.5 + LoRA loaded and served on the first try.

| served vs batch (same held-out shot) | identical | title | activities | props | mood | editing |
|---|---|---|---|---|---|---|
| base | no | 1.00 | 1.00 | 0.78 | 1.00 | 1.00 |
| fine-tuned (LoRA) | no | 0.57 | 0.64 | 0.73 | 0.00 | 0.64 |

The base answer differs only in the order of the props. The LoRA answer drifts more than with the 8B, for the same reason (batch and online run different batch sizes, so bf16 kernels round differently).

| load test (client, 50 clips × 2 model IDs, 16 concurrent) | requests | TTFT p50 / p90 | TPOT p50 | output tokens/s |
|---|---|---|---|---|
| base | 50 | 0.27 s / 0.61 s | 30.8 ms | 199 |
| fine-tuned (LoRA) | 50 | 0.32 s / 0.87 s | 36.3 ms | 175 |

Server side (Ray metrics, `model_name="shots"`, change across the load test): **100 requests, mean TTFT 0.39 s, mean TPOT 37.3 ms, 103,648 prompt tokens (1,036 per request), 9,746 generated tokens**, exactly the client-side total (5,187 + 4,559).

**01 · Shot detection + batch** (03:48 → 03:52 ET, no errors): the same 36 PySceneDetect shots as before (detection does not depend on the model). The base Qwen3.5-9B describes every shot in batch and writes them to parquet.

# Previous demo version: Qwen3-VL-8B-Instruct (tag `demo-qwen3vl-8b`)

Everything below was the demo until 03:20 ET. It explains how the notebooks got to their current form: three 02 runs, the clean-label filter, the scoring changes and the 03 metrics fix.

## 02 · Fine-tune results

**Run 1** (00:57 → 01:08 ET, executed and committed as `2b5592ab`): 2 epochs, 726 steps per worker on 2 L40S, about 0.5 s per step, final train loss 0.42. Training itself took about 6 minutes. The whole notebook took 11 minutes, including the "before" run, the adapter copy and the eval.

Run 1 on the 50 held-out scenes (same prompt, greedy decoding):

| | json_valid | title | activities | props | mood | editing | list items |
|---|---|---|---|---|---|---|---|
| base | 1.00 | 0.10 | 0.12 | 0.16 | 0.01 | 0.09 | 9.4 |
| fine-tuned | 0.96 | **0.19** | 0.11 | 0.10 | **0.13** | 0.09 | **3.9** |
| label | | | | | | | 5.0 |

(field columns = ROUGE-L against the Gemini label; list items = activities + props + editing items per answer)

What this shows:
- **Fine-tuning moved the schema and style to the labels.** Titles and mood words moved toward the label wording (title ROUGE-L doubled, mood went from 0.01 to 0.13). The answer length moved from 9 list items to 4 (labels: 5), with one-sentence activities, one-word moods such as "Excited", and editing notes such as "Fast cuts…, upbeat music".
- **Content fields did not improve, and props got worse.** The FineVideo labels were written by Gemini from video **and audio** (narration, music, names). A model that sees 16 frames cannot learn those facts. It learns to *guess* them. Example: for a Sydney aerial shot, the fine-tuned model listed Bondi Beach and the Blue Mountains, which are not in the shot.
- **2 of 50 fine-tuned answers were not valid JSON:** greedy repetition loops ("transition to a new video", "transition to a new video", …) that ran into `max_tokens`.

**Run 2** (started 01:30 ET): the same training, plus two changes based on run 1:
1. `shots.SAMPLING` adds `repetition_penalty=1.05` (Qwen3-VL's default is 1.0), against the loops. Batch and serve share this dict, so the served answer still matches the batch answer.
2. The score table reports ROUGE-L per field and list items, with a `label` reference row, instead of a single ROUGE-L over the whole JSON. The single number hid the real story (style moved, content did not).

**Run 2** results (executed and committed as `52972b71`; the table now scores two empty fields as a match, so absolute numbers differ a little from run 1):

| | json_valid | title | activities | props | mood | editing | list items |
|---|---|---|---|---|---|---|---|
| base | 1.00 | 0.10 | 0.25 | 0.19 | 0.01 | 0.09 | 8.9 |
| fine-tuned | **1.00** | 0.14 | 0.21 | **0.27** | 0.08 | **0.14** | 3.4 |
| label | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 5.0 |

The repetition loops were gone (100% valid JSON), and props and editing moved toward the labels. But **31 of 50 fine-tuned titles were placeholders** ("Scene 1", "Scene 8"). A dev check (`_dev_checks/dev_sampling.py`) ran the same adapter with `repetition_penalty` 1.0 and 1.05: 66% placeholder titles both times. So the penalty is not the cause, and it stays at 1.05. The cause is the labels: 51 of 726 training labels have a placeholder title, 118 have empty props, 68 empty activities and 78 empty editing. LoRA copied those patterns, and different runs lock onto different ones.

**Run 3: the demo version (LOCKED, executed and committed as `94aa7912`).** 01:46 → 01:55 ET. `02` trains on clean labels only: a one-line Ray Data `filter` drops scenes with a placeholder title or any empty list, which keeps 471 of 726. 2 epochs, 470 steps per worker. The eval set is unchanged.

| | json_valid | title | activities | props | mood | editing | list items |
|---|---|---|---|---|---|---|---|
| base | 1.00 | 0.10 | 0.25 | 0.19 | 0.01 | 0.08 | 8.7 |
| fine-tuned | 1.00 | **0.24** | 0.11 | 0.11 | **0.09** | 0.08 | **4.3** |
| label | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 5.0 |

- No placeholder titles. The top fine-tuned titles are "Introduction", "Introduction to the Problem" and "Benefits of Exercise", in the labels' style.
- The three showcase shots read like the labels and stay grounded in the frames. On the Sydney aerial, run 3 writes `"props": ["Sydney Opera House"]` and `"editing": ["Smooth transition from black screen to aerial footage.", "Slow zoom into the Sydney Opera House."]`. Run 1 had made up Bondi Beach and the Blue Mountains for that shot.
- ROUGE-L for activities and props is lower than base because the fine-tuned answers are short. They now have 4.3 list items, about the labels' 5.0, against the base model's 8.7. ROUGE-L rewards shared words, and a long list of guesses shares more words with a long label sentence. Read those two columns together with the list-items column.

For the customer: fine-tuning makes Qwen write in *your* schema and house style. Label quality limits it: the model copies the labels' quirks too (placeholder titles, empty lists), so clean the labels first. To also learn content the labels got from audio, give the model the same inputs (for example the transcript), or keep only the visual facts in the labels.

## 03 · Serve results

`serve.run` in the workspace (no Anyscale service). It runs one `LLMConfig` with `lora_config` and 2 replicas, one per L40S. `model="shots"` is the base model and `model="shots:shots-lora"` the adapter from 02, loaded from `$ANYSCALE_ARTIFACT_STORAGE` by name. **LoRA loading in Serve worked on the first try, so the "merge and serve two models" fallback was not needed.**

**Run 1** (01:56 → 02:00 ET), no errors:
- **Served vs batch: same start, then drift.** The served fine-tuned answer equals the batch answer from notebook 02 until the last `editing` item. The base answer drifts after its first lines. Greedy decoding is deterministic per engine, but batch (Ray Data LLM, batches of 8) and online (Serve, about 16 concurrent requests) run different batch sizes, and bf16 GPU kernels add numbers in a different order for different batch sizes. `VLLM_BATCH_INVARIANT=1` was tested later and did not fix this (see below). The notebook prints both answers, `identical: True/False`, and a per-field ROUGE-L between them.
- **Load test** (50 held-out clips × 2 model IDs, 16 concurrent, streaming):

| model | requests | TTFT p50 / p90 | TPOT p50 | output tokens/s |
|---|---|---|---|---|
| base | 50 | 0.27 s / 0.83 s | 30.7 ms | 235 |
| fine-tuned (LoRA) | 50 | 0.27 s / 0.98 s | 35.0 ms | 183 |

  The fine-tuned answers are shorter (3,982 vs 5,114 output tokens), and LoRA adds about 4 ms per output token.
- **Server-side metrics** (Ray's metrics endpoint, `model_name="shots"`): run 1 scraped right after the load test and undercounted (74 requests). Ray exports metrics about every 10 s, so run 2 waits 20 s before scraping.

**Run 3: the final version (executed and committed as `0cccf0ca`).** 02:09 → 02:13 ET, no errors. It adds the per-field similarity line and reports server metrics as the change across the load test. Run 2 had shown 204 requests, because Ray's metrics agent still held the counters of run 1's shut-down replicas; taking the difference cancels them.

| served vs batch (same held-out shot) | identical | title | activities | props | mood | editing |
|---|---|---|---|---|---|---|
| base | no | 1.00 | 0.56 | 0.62 | 1.00 | 0.50 |
| fine-tuned (LoRA) | no | 1.00 | 1.00 | 1.00 | 1.00 | 0.56 |

(ROUGE-L between the served and batch answers)

| load test (client) | requests | TTFT p50 / p90 | TPOT p50 | output tokens/s |
|---|---|---|---|---|
| base | 50 | 0.27 s / 0.67 s | 29.7 ms | 239 |
| fine-tuned (LoRA) | 50 | 0.27 s / 0.53 s | 34.7 ms | 190 |

Server side (Ray metrics, `model_name="shots"`, change across the load test): **100 requests, mean TTFT 0.29 s, mean TPOT 37.1 ms, 103,248 prompt tokens (1,032 per request, the same as in training), 9,168 generated tokens**, exactly the client-side total (5,107 + 4,061).

**`VLLM_BATCH_INVARIANT=1` (30-min timebox, 02:15 → 02:25 ET): did not make served equal batch.** A dev check (`_dev_checks/dev_batch_invariant.py`) set the env var in both engines' `runtime_env` (Ray Data LLM processor and Serve `LLMConfig`). The logs show vLLM's batch-invariant kernels were active. It then compared 8 held-out shots × {base, LoRA}: served answers identical to the batch answers **5/16 one at a time, 6/16 with 16 concurrent** (base 1–2/8, LoRA 4/8). Batch-invariant mode makes one engine's output independent of what else is in its batch. It does not make two differently configured engines agree: the batch engine runs inside Ray Data, Serve runs vLLM through Ray worker processes with its own scheduling settings, and LoRA plus the vision encoder add further kernel paths. Dropped. The notebooks keep the honest side-by-side with per-field similarity.

## 01 · Shot detection + batch results

Executed and committed as `0fa96c10` (02:05 → 02:08 ET, no errors).
- **PySceneDetect** ran in its own `runtime_env` (`scenedetect[opencv-headless]==0.6.4`, `click<8.3`; the cluster has click 8.5) and found **36 shots** in 2 raw FineVideo videos from shard 6. One is a hair-styling tutorial with long takes (one shot is 208 s). The other is a fast-cut video with a new shot every 1 to 2 s.
- **Ray Data LLM** (base Qwen3-VL-8B, 2 vLLM engines, `shots.SAMPLING`) described every shot and wrote them to `/mnt/cluster_storage/vlm-shot-descriptions/shot_descriptions` (parquet).
- The notebook shows 3 shots as playable video, each with its description. Example: `{"title": "Hair Styling Tutorial", "props": ["mannequin head", "orange comb", "blue hair clip", "hairbrush"], "editing": ["close-up shots", "side-angle views", ...]}`.
- Fallback not needed: PySceneDetect worked once the version was pinned (see Dev checks).

## Model choice history: Qwen3.5-9B → Qwen3-VL-8B (fallback, 00:15) → Qwen3.5-9B (demo, 03:20)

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
- Without `flash-linear-attention`, transformers runs the Qwen3.5 linear-attention layers with reference PyTorch kernels, which are correct but slower and use more memory. The 8B demo doesn't need it. It was installed for the 9B revisit and is now in `requirements.txt`, because the demo runs the 9B.
- One example is 16 frames at 448×252 → about 1,030 prompt tokens (about 1,000 of them video) plus 100 to 300 answer tokens.

## Qwen3.5-9B revisited after the core (led to the switch)

Dev script `_dev_checks/dev_qwen35.py`, 02:26 → 02:36 ET. It runs notebook 02's real training cells with the model swapped to `Qwen/Qwen3.5-9B`, under a separate run name (`qwen35-lora-232623`) and separate output paths, then base vs LoRA on the same 50 held-out scenes with plain `vllm.LLM`. The only change from the earlier failed attempt: **`flash-linear-attention` 0.6.1 installed** (registered for all workspace nodes; transformers uses it on the GPU workers). `causal-conv1d` is still not installed.

- **2-worker DDP training now fits:** peak 42.9 GB per rank (of 44.5 GB usable), versus out of memory before. 470 steps in 419 s (about 0.9 s per step, against 0.5 s for the 8B). Final loss 0.50.

| Qwen3.5-9B | json_valid | title | activities | props | mood | editing | list items |
|---|---|---|---|---|---|---|---|
| base | 1.00 | 0.05 | 0.10 | 0.18 | 0.02 | 0.05 | 7.4 |
| fine-tuned | 1.00 | 0.23 | 0.11 | **0.17** | 0.08 | **0.12** | 5.5 |
| (8B fine-tuned, for reference) | 1.00 | 0.24 | 0.11 | 0.11 | 0.09 | 0.08 | 4.3 |

- The fine-tuned 9B reads on-screen text and matches the labels on the showcase shots: `"editing": ["Title card “THE GEOGRAPHY BIBLE” appears over a cartoon globe.", ...]`, `"Text overlay: '2. Tasmania's air'"`, `"Text overlay '1. Wildlife'"`, `"props": ["Koala", "Kangaroos", "Emu", "Quokka", "Sign warning of snakes"]`. Its base answers come wrapped in ```` ```json ```` fences, which the scorer strips.
- **Gate checks for switching the demo (02:58 → 03:19 ET):** Ray Data LLM with Qwen3.5 + LoRA passed (`_dev_checks/dev_qwen35_ray.py`, 110 s, base and LoRA answers). Ray Serve LLM with 2 Qwen3.5 replicas + LoRA passed (`_dev_checks/dev_qwen35_serve.py`, up in 291 s, base and LoRA answers). The engine did not repeat its earlier 30-min stall after "Using default LoRA kernel configs". Two attempts failed first, both on dev-script bugs and not on the model: the checkpoint glob matched `checkpoint_manager_snapshot.json`, so no adapter was uploaded; and the Ray Data processor added `task_type` to an `engine_kwargs` dict that was then reused for Serve. **Result: the demo switched to Qwen3.5-9B** (see the top of this file).

## Dev checks run before the real notebooks

| Check | Result |
|---|---|
| Ray Data LLM on video clips (02 "before" cells, Qwen3-VL-8B, LoRA enabled, 3 shots) | pass, 243 s including engine start-up; previews rendered |
| Same check with Qwen3.5-9B | stalled in vLLM LoRA setup for 30 min, then stopped |
| 2-worker DDP + forced crash at step 15 + resume (02 training cells, 40 rows) | pass, 95 s: checkpoint at step 10 → crash on rank 1 at step 15 → `FailureConfig` restarted both workers → "resumed from step 10: epoch 0, skipping 10 batches" → finished at step 20 (loss 1.77 → 1.54). Two bugs found and fixed on the way (see below). |
| PySceneDetect in its own `runtime_env` (01 cells, 2 raw videos) | pass, 27 s, 36 shots. Needed `scenedetect[opencv-headless]==0.6.4`: 0.7.4 hard-requires desktop `opencv-python`, which needs `libGL`, and the image doesn't have it. |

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
- **Parent template files** (`notebooks/`, `scripts/`, `src/`, `job_config.yaml`, `requirements_ft.txt`, the old `requirements.txt`) were moved, not deleted, to `_parent_catalog/`. The dev-check scripts behind the table above are in `_dev_checks/`. `requirements.txt` is `peft==0.22.0` and `flash-linear-attention==0.6.1`, the only packages the template adds to the `ray-llm` image.
- **Executed notebooks keep their outputs.** The repo's pre-commit hook `clear-notebook-outputs` strips outputs, so don't run `pre-commit run --all-files` on this branch before the demo. Clear the outputs only when the template goes to `main`.
