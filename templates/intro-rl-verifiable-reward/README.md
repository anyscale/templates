# Introduction to Reinforcement Learning with Verifiable Rewards

<div align="left">
  <a target="_blank" href="https://console.anyscale.com/template-preview/intro-rl-verifiable-reward"><img src="https://img.shields.io/badge/🚀 Run_on-Anyscale-9hf"></a>&nbsp;
  <a href="https://github.com/anyscale/templates/tree/main/templates/intro-rl-verifiable-reward" role="button"><img src="https://img.shields.io/static/v1?label=&message=View%20On%20GitHub&color=586069&logo=github&labelColor=2f363d"></a>&nbsp;
</div>

**⏱️ Time to complete**: ~30 minutes to read; ~2.5 hours to run on a single L40S or A100, ~5 hours on 4xL4. Most of the run time is the two training runs.

<img src="https://raw.githubusercontent.com/anyscale/templates/main/templates/intro-rl-verifiable-reward/figures/D-overview.png" alt="Two definitions above six cards that lay out the notebook from choosing a model to comparing answers before and after training." width="880">

This notebook covers introductory concepts to reinforcement learning (RL). In contrast to fine tuning, where all the data needed for training is acquired beforehand, RL generates data at each step: a base model is used to produce rollouts, those rollouts are scored and used to update the model, and the cycle repeats.

The simplest case of RL uses a **verifiable reward**, where the score is objective and can be calculated programmatically. We'll use this setup to walk through what it takes to run RL end to end.

In this example, assets are purchased up to three times at different prices with a small transaction fee for each purchase. Given the purchases and today's price, the model must output two numbers: the average price per unit and the gain (or loss) based on today's price. Scoring is binary; the model receives a 0 if its answer is incorrect and a 1 if it is correct.

We'll follow the recipe in the diagram above. At the end, we compare two **pass rates** on the same set of 200 questions, before and after RL, and inspect the answers qualitatively. For timing: steps 1 through 4 take a few minutes (no GPU needed), steps 5 and 8 take a few minutes each on a GPU, the overfit run in step 6 takes about 15 minutes, and the full run in step 7 takes about an hour on a single L40S or A100. On a 4xL4 node, both runs take roughly twice as long.

Reading the notebook without running it takes about 30 minutes. Running it is what produces the results: the scorer check, the baseline pass rate with its failure reasons, the training progress plot, the before-and-after pass rates, and the list of answers that flipped between them.

## Step 0. Setup

`setup()` clones SkyRL into this folder at a pinned commit, installs it, and does some checks for this notebook; prints `imports ok` if all are successful.

`detect_layout()` waits for the GPU node to join, prints its shape, and sizes the training runs for it. The compute config requests one L40S on AWS or one A100 on GCP, with a 4xL4 node as the fallback when neither is available. Training on the 4xL4 node takes about twice as long.



```python
from runs import setup, detect_layout
setup()  # clones SkyRL at the pinned commit and installs it; prints "imports ok" when done
detect_layout()  # waits for the GPU node, prints its shape, and sizes the runs for it
```


```python
import json
from runs import attach, run_python, eval_model, overfit, train, exports, best_export, MODEL, DATA, OVERFIT, TRAIN, FIXED
from make_data import make_dataset, worked_answer
from verify import verify, close, TEST_ANSWERS, TEST_TRUTH
from inspect_evals import compare
```

<img src="https://raw.githubusercontent.com/anyscale/templates/main/templates/intro-rl-verifiable-reward/figures/D-step1.png" alt="The six-step tracker with step 1, choosing the model and the data, highlighted." width="880">

## Step 1. Pick the model

Here, we use Qwen2.5-1.5B-Instruct so the notebook runs on a smaller, widely available GPU node. When selecting a model for your own task, [artificialanalysis.ai](https://artificialanalysis.ai) is a useful starting point for comparing open models on benchmarks and cost.

## Step 2. The data

We use `make_dataset` to write a training dataset with 1,000 question-answer pairs and a **held-out** set of 200 for evaluation. The system prompt, user prompt and a worked example are shown below.


```python
# One question as the model sees it, with its ground truth and the worked answer behind it.
paths = make_dataset(DATA)   # paths of the train, eval and sample files
row = json.load(open(paths["sample"]))[0]
system_prompt, user_prompt = row["prompt"][0]["content"], row["prompt"][-1]["content"]
gt = row["reward_spec"]["ground_truth"]
gt = json.loads(gt) if isinstance(gt, str) else gt
print(f"SYSTEM PROMPT:\n{system_prompt}\n\nUSER PROMPT:\n{user_prompt}\n\nGROUND TRUTH: {gt}\n")
print(worked_answer(row))  # the working, computed from the purchases and today's price
```

<img src="https://raw.githubusercontent.com/anyscale/templates/main/templates/intro-rl-verifiable-reward/figures/D-step2.png" alt="The six-step tracker with step 2, writing the scorer and connecting it to SkyRL, highlighted." width="880">

## Step 3. The scorer

To improve the model, we need to develop a scorer to grade its answers. Here, if the model's answer pair is within 0.5% or $0.01 of the correct answer, it gets a **reward** of 1. Otherwise, it receives a 0. During training, the model is optimized to maximize this score.


```python
import inspect
print(inspect.getsource(close))
print(inspect.getsource(verify))
```

**Checking the scorer before training.** The score is the only signal the model gets about which answers are correct, so a scorer that gives a 1 to a wrong answer teaches the model to produce that wrong answer. We test the scorer on answers whose correct score is already known before training on anything.

`verify.py` includes five hand-written answers with the expected score for each: one correct answer and four that are tricky in different ways (no `"ANSWER:"` line, two `"ANSWER:"` lines with only the last one correct, dollar signs and commas, one number wrong). All are scored below.


```python
# All five answers share one ground truth, TEST_TRUTH: 3 purchases, today's price 4200.00.
passed = 0
for label, text, expected in TEST_ANSWERS:
    reward, details = verify(text, TEST_TRUTH)
    passed += reward == expected
    print(f"{'pass' if reward == expected else 'FAIL':4s}  {label:45s} reward {reward}  expected {expected}  {details.get('reason')}")
print(f"\n{passed} of {len(TEST_ANSWERS)} checks pass")

```

### A note on loopholes

A **loophole** is an incorrect answer that earns a reward. Because RL optimizes the model against the scorer, loopholes cause the model to reinforce undesired behavior; this is a failure mode known as **reward hacking**. Below are two examples of what loopholes look like here: one where the average cost is off and another where the model outputs two answers. Both score 0 with this scorer, as they should; a wrong answer that scored 1 would be a loophole to close before training.


```python
truth = TEST_TRUTH                                           # avg_cost 3417.00, gain 1957.50
wrong = "ANSWER: avg_cost=3000.00 gain=1957.50"              # the average cost is off
hedged = "ANSWER: avg_cost=3417.00 gain=1957.50 or avg_cost=3000.00 gain=100.00"  # two answers on one line
for label, answer in (("wrong", wrong), ("hedged", hedged)):
    reward, details = verify(answer, truth)
    print(f"{label:7s} reward {reward}  {details.get('reason')}")   # both should score 0; a wrong answer that scores 1 would be a loophole
```

## Step 4. Connecting the scorer to SkyRL

Once defined, the scorer needs to be operationalized; it needs to be wrapped in an **environment** so SkyRL can interact with it. For each question, SkyRL calls two methods in an environment class: `init` (which loads the prompt) and `step` (which grades the model's answers and returns the score). This environment is defined in `env.py` and is tested in the cell below: a correct answer should score 1 and a wrong one 0.


```python
correct = f"ANSWER: avg_cost={gt['avg_cost']:.2f} gain={gt['gain']:.2f}"
print(run_python(f"""
import json
from env import AdvisorCalcEnv
row = json.load(open({str(paths['sample'])!r}))[0]
extras = {{k: v for k, v in row.items() if k not in ("prompt", "env_class")}}
for text in ({correct!r}, "roughly break-even"):
    env = AdvisorCalcEnv(env_config=None, extras=extras)
    env.init(row["prompt"])  # SkyRL hands over the prompt
    print("STEP OUTPUT:", env.step(text))  # SkyRL hands over the answer and gets the score back
"""))
```

<img src="https://raw.githubusercontent.com/anyscale/templates/main/templates/intro-rl-verifiable-reward/figures/D-step3.png" alt="The six-step tracker with step 3, measuring the baseline, highlighted." width="880">

## Step 5. Baseline

Before running RL, we measure a **baseline** on the held-out 200 questions. By default, evaluation happens with **temperature** 0 so that any before-and-after difference comes from weight updates rather than sampling randomness.

**Note:** The cells return immediately, but evaluation takes a few minutes. Rerun the second cell to check current progress. `running: True` means the evaluation is ongoing; a pass rate is shown once it completes.


```python
# Starts the evaluation in the background. We can check on it with `base`.
base = eval_model(MODEL, "base")
```


```python
# To see where the eval is, we print the log so far; `running()` turns False once it finishes.
print("running:", base.running())
print(base.tail())
# The held-out pass rate is a share from 0 to 1.
scores = base.metrics()["eval"]
if base.running():
    print("STILL RUNNING: no pass rate yet")
elif scores:
    print("HELD-OUT PASS RATE:", scores[-1])
else:
    print("FAILED, last error line:", base.metrics()["errors"])  # the log lines above say why
```

`compare` scores the model's stored answers against the ground truth and reports the pass rate and the reason for each failure. Here, we run it on the baseline alone. In step 9, we run it on the baseline and the trained model together to see how many answers flipped from failing to passing, and how many went the other way.

**What to look for:** the pass rate, and whether the failures are format errors (`no ANSWER line`, `malformed ANSWER line`) or arithmetic errors (`avg_cost off`, `gain off`).


```python
# To see what a pass and a fail look like, we compare the baseline with itself; `show` picks one example of each.
compare("base", "base", show={"pass": 1, "fail": 1})
```

<img src="https://raw.githubusercontent.com/anyscale/templates/main/templates/intro-rl-verifiable-reward/figures/D-step4.png" alt="The six-step tracker with step 4, overfitting on 32 questions, highlighted." width="880">

## Step 6. Overfit on 32 questions

Before committing to a full training run, we verify that the pipeline (generator, scorer, environment, and trainer) is wired up properly by **overfitting** on a subset of the training data. A rising reward confirms that everything is connected. If the reward does not rise, it means that one of these components needs to be fixed, and better to find out early on a smaller run!

For each question, the model writes several answers; during generation, SkyRL samples at a temperature of 1 by default so the outputs vary. Ideally, each **group** contains both correct and incorrect answers. Answers above the group's average are reinforced (become more likely) and those below are discouraged. Groups where every answer gets the same score provide no learning signal. This algorithm is **GRPO (Group Relative Policy Optimization)**.

**Notes:**

- The launch cell returns immediately, but the run takes ~15 minutes to complete. Rerunning the progress cell shows the newer steps.
- `OVERFIT` sets 15 steps. Fewer steps finish sooner, but the reward may not materially change; the reward rises after about 15 steps. To run fewer, pass the number of epochs when launching (one step per epoch here): `run = overfit(**{"trainer.epochs": 5})`.



```python
# The settings for this run: answers per question (the group size), steps, and questions per step.
print("OVERFIT SETTINGS:", OVERFIT)
# Starts the run in the background. We can check on it with `run`.
run = overfit()
```

**What to look for:** Across steps, an increasing reward means that answers that score 1 are becoming more likely. A reward that stays flat at a value above 0 usually means the new weights aren't reaching the inference engine, or that the learning rate is too low.


```python
# To follow the run, we print the log so far: one line per step, with the mean score over every answer
# in that step and the mean answer length. We're looking for the reward to rise.
print("running:", run.running())
for step, reward, length in run.metrics()["train"]:
    print(f"step {step:3d}  reward {reward:.3f}  length {length:.0f}")
print(run.metrics()["errors"] or run.tail(5))   # the last error, or the last five lines of the log
# To end the run early: run.stop()

```

<img src="https://raw.githubusercontent.com/anyscale/templates/main/templates/intro-rl-verifiable-reward/figures/D-step5.png" alt="The six-step tracker with step 5, training on the full set, highlighted." width="880">

## Step 7. Train on the full set

Once we've confirmed that the reward climbs, we train on the full training set for 3 **epochs** (passes through the data). At each step, the model updates its weights using a batch of questions, generating a group of answers per question for GRPO, and periodically evaluates on the held-out set to track generalization.

Here, each training **step** consists of a **batch** of 128 questions, each with a GRPO group size of 8. Each epoch contains 7 steps, with the data spanning 896 of the 1,000 training questions. We repeat this 3 times for 21 total updates to the model weights.

**Notes:**

- As in step 6, the launch cell returns immediately. Rerunning the progress cell shows the newer steps and held-out scores; training is complete when `running` is False.
- `TRAIN` sets 3 epochs, 21 steps. The run can be shortened to 1 epoch by changing this setting. A shorter run will likely show no clear difference between the base and the post-trained model in step 8. To shorten it, pass the number of epochs when launching: `run = train(**{"trainer.epochs": 1})`.



```python
# Same shape as the overfit settings, different numbers.
print("TRAIN SETTINGS:", TRAIN)
# Starts the run in the background. We can check on it with `run`.
run = train()
# To try a variation under its own name: train(name="full_n16", **{"generator.n_samples_per_prompt": 16})

```

**What to look for:** training reward and held-out score. If the training reward rises but the held-out score stays flat, the model is learning the training questions rather than the task.


```python
# To follow the run, we print the last ten steps (mean reward, mean answer length) and every held-out
# score recorded so far. The first held-out score is from before training; the rest come every eighth step.
m = run.metrics()
print("running:", run.running())
for step, reward, length in m["train"][-10:]:
    print(f"step {step:3d}  reward {reward:.3f}  length {length:.0f}")
print("HELD-OUT SCORES SO FAR:", m["eval"])

```

<img src="https://raw.githubusercontent.com/anyscale/templates/main/templates/intro-rl-verifiable-reward/figures/D-step6.png" alt="The six-step tracker with step 6, evaluating the best export and reading answers, highlighted." width="880">

## Step 8. Evaluate the best export

Throughout training, SkyRL periodically **exports** checkpoints of the model's weights. In this last step, we take the checkpoint with the best held-out score and evaluate it against our step 5 baseline to measure how much RL improved the model.

**Note:** The cells return immediately, but evaluation takes a few minutes. Rerun the second cell to check progress; the after score is shown once `running` is False.


```python
# Every export from the full run, with the held-out score recorded at that step.
# (after a kernel restart: run = attach("full_1.5B"))
for step, path, score in exports("full_1.5B"):
    print(f"step {step}  held-out score {score}  {path}")
# The export with the best held-out score. If none has a score, the eval and export intervals don't line up.
best = best_export("full_1.5B")
# To compare with the baseline, we score it on the held-out questions the same way as in step 5.
after = eval_model(str(best), "full")

```

**What to look for:** the after score next to the before score. It should also agree closely with the held-out score the training run recorded for the same export. On 200 questions, a pass rate has a standard error of up to about 3.5 points and the difference between two pass rates up to about 5, so a gain under about 10 points can be noise.


```python
print("running:", after.running())
print(after.tail())
# The comparison this notebook set out to make: before and after training, same questions, same scorer.
# (after a kernel restart: base = attach("eval_base"), the run from step 5)
print("BEFORE:", base.metrics()["eval"], "  AFTER:", after.metrics()["eval"])

```

**Training progress.** `plot_progress` reads the training log and plots the training reward at each of the 21 steps, the held-out score at the four steps where evaluation ran, and the mean answer length. An answer scores 1 only when its `"ANSWER:"` line is well formed and both numbers are within tolerance, so a rising reward means more answers are getting both the format and the arithmetic right. The training reward is averaged over one step's 1,024 answers (128 questions, 8 answers each) and the questions change from step to step, so it fluctuates even when the model hasn't changed much. The held-out score is measured on the same 200 questions each time, so it is the more reliable comparison across steps.

**What to look for:** whether the held-out score follows the training reward upward. If the reward rises but the held-out score stays flat, the model is fitting the training questions. If both rise, the improvement carries over to questions the model never trained on. In the second panel, answer lengths growing toward the dashed line are at risk of being cut off before the `"ANSWER:"` line.


```python
# To see the whole run at once, we plot the log: training reward per step, held-out score at the eval steps,
# mean answer length. This reads the log file, not the run handle, so it works after a kernel restart too.
from progress import plot_progress
fig = plot_progress("full_1.5B")
```

## Step 9. Read the answers before and after

The scores tell us whether the model improved; the answers tell us how. `compare` prints both pass rates, the failure reasons, and how many questions flipped each way. It then shows one question that flipped from fail to pass: the question, the correct working, and the model's answer before and after training. The comments in the cell show how to print more examples.


```python
# To see how the answers changed, we re-score both sets of stored answers with `verify` and print the pass rates
# before and after, mean answer length, failure reasons, how many questions flipped, and one question that went
# from fail to pass.
result = compare("base", "full", show={"fail->pass": 1})
# Twenty random questions instead: compare("base", "full", n=20)
# Other categories: show={"pass->fail": 1, "pass both": 1, "fail both": 1}
```

A higher pass rate is a good sign, but did RL actually make the model better? Three questions to ask:

1. **Is the change real?** Did the held-out pass rate move by more than about 10 points? With 200 questions, smaller differences can be sampling noise.
2. **Is the improvement worth the cost?** Did answer length change, and does it move with the pass rate? RL can change how much the model writes. Longer answers may carry more working, but if they hit the output limit before the `"ANSWER:"` line, they score 0.
3. **Is the model getting better at the underlying task?** Look at how the failure reasons change. Fewer `no ANSWER line` or `malformed ANSWER line` failures suggest the model is getting better at formatting its answers. Fewer `avg_cost off` and `gain off` failures suggest the model is getting better at the calculations themselves.

<img src="https://raw.githubusercontent.com/anyscale/templates/main/templates/intro-rl-verifiable-reward/figures/D-recap.png" alt="The six steps of the notebook again, each card labelled with its technical title." width="880">
