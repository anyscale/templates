# AGENTS.md

## What this is

This kit trains a language model with reinforcement learning on SkyRL, using a verifiable reward: a function compares each answer with the known one and returns a score. The task is arithmetic on purchase records: from several purchases of one item and its current price, the model reports the average cost per unit (fees included) and the gain. The recipe scores Qwen/Qwen2.5-1.5B-Instruct on 200 held-out questions, trains it with GRPO, scores the best export from training on the same questions, and writes both scores and a question-by-question comparison to results.json.

## Run it

```
python run_recipe.py                                     # full recipe
python run_recipe.py --max-steps 1 --eval-questions 32   # short wiring run
```

The full recipe takes about 2.5 hours on one L40S or A100 and about 5 hours on a 4xL4 node. The wiring run takes about 20 minutes on one L40S and about 35 on a 4xL4 node; it uses the same settings as the template's CI test. It caps the overfit and full runs at one training step and the held-out set at 32 questions, so it shows that every step runs; the scores stay near the baseline and the reward does not move. For this model the baseline is about 0.1 on 200 questions; on the 32-question wiring run, 0 to 3 correct before and after is the expected range. results.json is written next to run_recipe.py; `--out PATH` writes it elsewhere. The path is printed as `RESULTS: <path>` at the start and the end of a run.

A finished recipe prints `BEFORE: [<baseline score>]   AFTER: [<scores of the best export>]` and `RESULTS: <path>`, and exits with status 0. The lists are every `eval/all/avg_score` value found in the run's log. An eval-only log prints that value twice, so `[0.09, 0.09]` is one evaluation, not two. The score to report is `baseline.pass_rate` and `after.pass_rate` in results.json (the same numbers as `compare.before.pass_rate` and `compare.after.pass_rate`). Status 2 means the scorer check failed; status 1 means another step failed. results.json is rewritten after every step, so a failed or interrupted recipe leaves the steps that ran. Its keys: `status` (`succeeded`, `failed` or `running`), `failed_step`, `error`, `traceback`, `started_at`, `finished_at`, `settings`, `model`, `layout`, `data`, `scorer_check`, `env_check`, `baseline`, `overfit`, `train`, `best_export`, `after`, `compare`, `timings` (seconds per step). Scores are shares from 0 to 1.

Where output lands:

- `logs/<run>.log`: the driver log of each GPU job (`eval_base`, `overfit32`, `full_1.5B`, `eval_full`); `logs/setup.log` holds the clone and install output.
- `data/`: train.parquet, eval.parquet, sample.json.
- The store, `/mnt/cluster_storage/advisor_calc` unless `ADVISOR_CALC_STORE` names another directory: `ckpts/<run>` (FSDP checkpoints, for resuming only), `exports/<run>/global_step_N/policy` (Hugging Face exports), `exports/evals/<tag>` (eval-only dumps that `compare` reads). The store has to be a disk every node mounts, because the GPU workers write it and the head reads it.

One GPU job runs at a time, because each job expects every GPU the layout declares; in a training job the policy, the reference model and vLLM share them. `launch()` refuses a second job while one started from the same process is running; it cannot see jobs started from another process, such as the notebook. The GPU node is started on demand. `detect_layout()` waits up to 20 minutes for it, and each job then waits up to 15 minutes for its GPUs (`SKYRL_RAY_PG_TIMEOUT_IN_S=900` in runs.py).

### Running it again

`launch()` opens `logs/<run>.log` with mode `w`, so a rerun replaces the log. It does not clear the store. `trainer.resume_mode` is `None`, so a training run starts from the base model and does not load old checkpoints, but it writes into the same `ckpts/<run>` and `exports/<run>` directories, and an eval writes into the same `exports/evals/<tag>`. `exports()` lists every `global_step_*` directory under `exports/full_1.5B`, so after a wiring run followed by a full run (or the reverse) `best_export()` chooses among exports from both. The recipe records the steps already present in `train.exports_before_run`. `ls /mnt/cluster_storage` lists the stores already present; the recipe writes under the default name unless `ADVISOR_CALC_STORE` is set. A separate store per recipe run keeps runs apart: `ADVISOR_CALC_STORE=/mnt/cluster_storage/advisor_calc_wiring python run_recipe.py --max-steps 1 --eval-questions 32`. `data/` is regenerated on every run from seed 0.

## The recipe step by step

The notebook 01-rlvr-walkthrough.ipynb (README.ipynb in the template) is the same recipe for a human reader; run_recipe.py calls the same functions in the same order and blocks on each job.

0. `layout`: `setup()` clones SkyRL at commit 94d53895 into `SkyRL/` and builds its environment with `uv sync --frozen`; it has worked when it prints `imports ok`. `detect_layout()` starts a one-GPU task, reads the node's GPU count and memory, prints `GPU node: <n>x <type>, <gb> GB each` and calls `use_layout()`. Recorded: the line and the settings changed.
1. `data`: `make_dataset(DATA)` writes 1000 training questions and the held-out set. Recorded: paths, `n_train`, `n_eval`.
2. `scorer_check`: `verify()` on the five answers in `verify.TEST_ANSWERS`, each against `TEST_TRUTH`. Passes at 5 of 5: four of the answers are built to fool the scorer. The recipe prints one line per check and the count to its stdout, so the log shows them.
3. `env_check`: `run_python()` builds `AdvisorCalcEnv` from the first row of sample.json and calls `step()` with the correct answer line and with `roughly break-even`. Passes when the two `STEP OUTPUT` lines carry rewards 1.0 and 0.0. The recipe prints both lines to its stdout, so the log shows them.
4. `baseline`: `eval_model(MODEL, "base")`, then `metrics()["eval"]`. Passes when the log holds a held-out score; `baseline.pass_rate` is the last one.
5. `overfit`: `overfit()` trains on 32 questions for 15 steps (one step per epoch). Passes when the log holds training steps. On the full settings the reward is expected to rise over the 15 steps, because the model sees the same 32 questions every step; a flat reward points to the wiring (data, scorer, environment), not the model. The recipe records `reward_first` and `reward_last` and does not judge them.
6. `train`: `train()` runs the full run, `full_1.5B`, with an eval before training and every 8 steps. Passes when the log holds training steps; `train.eval` lists the held-out scores, the first one from before training.
7. `best_export` and `after`: `exports("full_1.5B")` lists each export with the held-out score recorded at its step; `best_export()` takes the highest score (the earlier step on a tie) and raises when no export has one. `eval_model(<best export>, "full")` scores it; passes when the log holds a score. The score recorded with the export comes from the evaluation inside the training run; the after score comes from a separate eval-only job on the same export. The two are separate runs of the inference engine and can differ by a question or two; the after score is the one compared with the baseline.
8. `compare`: `compare("base", "full", show={})` re-scores every stored answer with `verify()`, stops if any stored score disagrees, and returns pass rates, mean answer length in characters, failure reasons and the fail-to-pass and pass-to-fail counts. `show={}` prints no example questions; `show=None` would print 20.

## Settings

| Variable | Effect |
|---|---|
| `ADVISOR_CALC_MAX_STEPS` | Sets `trainer.max_training_steps` in `OVERFIT` and `TRAIN`; read when runs.py is imported. SkyRL evaluates and exports at the last step whatever the intervals. `--max-steps` sets it. |
| `ADVISOR_CALC_EVAL_QUESTIONS` | Size of the held-out set (200 when unset); read when `make_dataset()` runs. `--eval-questions` sets it. |
| `ADVISOR_CALC_WAIT` | When set, `launch()` returns only after the job exits. run_recipe.py always sets it to 1. |
| `ADVISOR_CALC_STORE` | Directory for checkpoints, exports and eval dumps. |
| `ADVISOR_CALC_GPUS`, `ADVISOR_CALC_GPU_GB` | GPUs per node and memory per GPU for the layout applied when runs.py is imported (1 and 48 when unset). `detect_layout()` replaces that layout with the measured one, so in run_recipe.py these two have no effect. |

Each job's settings are `FIXED | OVERFIT` or `FIXED | TRAIN` (dicts in runs.py, SkyRL config keys), then the data and output paths, then keyword overrides. `train(name="full_n16", **{"generator.n_samples_per_prompt": 16})` runs a variant under its own name; `overfit(**{"trainer.epochs": 5})` runs fewer steps. run_recipe.py calls both with the defaults; `best_export()` and the after eval read the run named `full_1.5B`.

`use_layout()` below 40 GB per GPU (an L4 reports 23 GB) moves optimizer state and gradients to CPU memory (FSDP `cpu_offload`), lowers vLLM's memory share to 0.4 during training and 0.7 in eval-only jobs, and sets micro-batches to 4. A step is slower that way, but the 1.5B model fits.

## When a step fails

`failed_step` and `error` in results.json name the step and the exception. For a GPU job, `error` also carries `metrics()["errors"]`, the last log line containing `Traceback` or `Error`. That field can be set on a run that succeeded, since any line with the word matches; the exit status and the scores decide success. The full log is `logs/<run>.log`; `attach("<run>").tail(60)` from runs.py prints its last 60 lines.

| Symptom | Cause and place to look |
|---|---|
| `no GPU node joined the cluster in 20 minutes` | The compute config has no GPU worker group, or the cloud has no capacity for it. |
| `scorer_check` fails | verify.py: `ANSWER_RE`, `close()`, or an expected score in `TEST_ANSWERS`. |
| `env_check` rewards not 1.0 and 0.0 | env.py, or the `ground_truth` written by make_data.py. |
| No score in an eval log | The job failed before scoring; the log says why. |
| `best_export` raises `no export has an in-training eval` | `trainer.eval_interval` and `trainer.hf_save_interval` do not share steps. |
| CUDA out of memory | The layout: `detect_layout()` output in `layout.line` and the memory settings in `use_layout()`. |

A GPU job is not started while another runs. The budget is one retry per failed step; after that, the failure and the log lines go in the report. A relaunch loop on the same error spends GPU hours and changes nothing. The SkyRL commit stays at `SKYRL_COMMIT`: launch.py and env.py were checked against that commit's entrypoints and environment interface.

## Adapting to your own task

Three files define the task:

- **verify.py**: `verify(response, truth)` returns `(score, details)`, and `TEST_ANSWERS` lists `(label, response, expected score)` against `TEST_TRUTH`, including answers built to fool the scorer. Training, eval and `compare` all score with this one function.
- **env.py**: `AdvisorCalcEnv(env_config, extras)` receives the row without `prompt` and `env_class` and parses `reward_spec.ground_truth`; `init(prompt)` is the base class's and returns the prompt unchanged; `step(answer)` calls `verify` and returns the score with `done=True`. launch.py registers it as `register(id="advisor_calc", entry_point="env:AdvisorCalcEnv")`, and `FIXED["environment.env_class"]` names the same id; a new class name or id changes those two lines too.
- **make_data.py**: `make_dataset(out_dir)` writes train.parquet, eval.parquet and sample.json and returns their paths. Each row has `data_source`, `prompt` (a list of system and user messages), `env_class`, `reward_spec` with `ground_truth` as a JSON string, and `extra_info`. A prompt over `trainer.max_prompt_length` (512 tokens) is dropped without an error.

The output contract here is the example of a verifiable format. The system prompt asks for a last line `ANSWER: avg_cost=<number> gain=<number>` with plain numbers. `verify()` reads the last line that starts with `ANSWER:`; any other text on that line scores 0. Each number passes within 0.5% of the truth, or within 0.01 when the truth is near zero, and the score is 1.0 only when both pass.

Four tests prove a replacement, in this order:

1. Scorer check: `python verify.py` prints each test answer with its expected score and `verify()`'s result. It needs neither SkyRL nor a GPU. In the recipe it runs after `setup()` and `detect_layout()`.
2. Environment check: runs under SkyRL's environment with `uv run` on the node running the recipe, the head; it needs `setup()` done and no GPU. `correct_answer()` in run_recipe.py builds the answer line that must score 1 and is specific to this task.
3. Overfit run, the wiring test: data, scorer, environment and trainer connected, shown by the reward rising on 32 repeated questions. It says nothing about the final result.
4. Full run, only after the first three pass.

The recipe runs these in order and stops at the first failure. `compare` with `show={}` uses only `verify()` and the stored rows; its example printing (`show` with categories) calls `user_message` and `worked_answer` from make_data.py, which are task-specific.

## Files

- `AGENTS.md`: this file.
- `run_recipe.py`: the recipe without a notebook; writes results.json.
- `01-rlvr-walkthrough.ipynb` (README.ipynb in the template): the same recipe with explanations, for a human reader. README.md in the template is its markdown export.
- `runs.py`: setup, layout, settings dicts, job launch, logs, metrics, exports.
- `launch.py`: the job entrypoint, SkyRL's train and eval-only entrypoints with the environment registered.
- `env.py`: the environment SkyRL calls with each answer.
- `verify.py`: the scorer and its test answers.
- `make_data.py`: question generator, ground truth, worked answers.
- `inspect_evals.py`: `compare()`, before/after report from the eval dumps.
- `progress.py`: per-step reward, answer length and held-out score from a run's log, and the notebook's progress plot.
- `.rayignore`: keeps SkyRL's .git and .venv, logs, figures and notebooks out of the folder Ray ships to the workers.
- `figures/`: images the notebook shows.
