"""Launch and watch SkyRL runs from Python: setup, overfit, train, eval, pick the best export.

    import runs
    runs.setup()
    r = runs.eval_model(runs.MODEL, "base"); r.tail(); r.metrics()

Every job is `uv run --project SkyRL ... -m launch <key=value ...>` started with cwd = this folder.
Ray's uv hook ships this folder to the workers and runs the same `uv run` there, so launch.py, env.py,
verify.py and the SkyRL checkout all have to live under this folder; a relative --project keeps the
command valid on the workers, where the folder is unpacked somewhere else. `.rayignore` keeps the
checkout's .git and .venv out of the upload.
"""
import glob
import json
import os
import re
import signal
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKYRL_ROOT = HERE / "SkyRL"  # must be under HERE: Ray only ships this folder to the workers
SKYRL_COMMIT = "94d53895"  # the commit the Anyscale SkyRL template checks out
# Paths. This folder lives on the head node only; Ray copies it to the workers once, at launch.
# Data and logs are read and written by the driver on the head, so they stay in this folder.
# Checkpoints and exports are written by the GPU workers and read back by the head, so they need
# a disk that every node mounts: /mnt/cluster_storage. The Anyscale workspace dir is not shared.
DATA, LOGS = HERE / "data", HERE / "logs"
STORE = Path(os.environ.get("ADVISOR_CALC_STORE", "/mnt/cluster_storage/advisor_calc"))
CKPTS, EXPORTS = STORE / "ckpts", STORE / "exports"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # step 1 choice

# Placement keys (nodes, GPUs per node, engines, memory shares) are filled in by use_layout() at the end of this
# file: one GPU by default, since single-GPU nodes are the easiest to get; four on one node when available.
FIXED = {
    # --- Placement: who runs on which GPU ---
    "trainer.algorithm.advantage_estimator": "grpo",   # advantage = reward vs its group's mean; no value model
    "trainer.placement.colocate_all": True,            # policy, ref, and vLLM share the GPUs and take turns
    "trainer.strategy": "fsdp",                        # shards params, grads, optimizer state across GPUs
    # --- Inference engine: the vLLM side that produces rollouts ---
    "generator.inference_engine.tensor_parallel_size": 1,  # 1.5B fits one GPU
    "generator.inference_engine.backend": "vllm",
    "generator.inference_engine.run_engines_locally": True,
    "generator.inference_engine.weight_sync_backend": "nccl",  # push new weights to vLLM each step
    "generator.batched": True,                         # single turn: one batched generate call
    "environment.env_class": "advisor_calc",           # must match register(id=...) in launch.py
    # --- Batching and memory ---
    "trainer.max_prompt_length": 512,                  # longer prompts are silently dropped
    "trainer.algorithm.use_kl_loss": True,             # penalizes drift from the reference model
    "trainer.eval_batch_size": 200,                    # whole eval split in one batch
    "trainer.eval_before_train": True,                 # step-0 eval should land near the step 5 baseline
    "trainer.resume_mode": None,                       # start fresh; "latest" resumes after a crash
    # --- Logging ---
    "trainer.logger": "console",                       # default is wandb; console keeps it all in the log
    "trainer.project_name": "advisor_calc",
}
OVERFIT = {  # step 6: the plumbing test. 32 prompts, batch 32, 8 samples, 15 steps
    "generator.n_samples_per_prompt": 8,               # GRPO group size
    "trainer.epochs": 15,                              # 32 prompts / batch 32 = 1 step per epoch
    "trainer.train_batch_size": 32,                    # prompts per step
    "trainer.policy_mini_batch_size": 32,              # = batch: one update per step, fully on-policy
    "generator.sampling_params.max_generate_length": 1024,  # baseline answers run to about 540 tokens
    "trainer.policy.optimizer_config.lr": 1e-6,  # 1e-6; a ten-times larger rate collapsed the held-out score at this reward density (few correct samples per step)
    "trainer.eval_interval": 5,
    "trainer.ckpt_interval": 15,
    "trainer.hf_save_interval": 15,                    # HF export at the end: global_step_15/policy/
}
TRAIN = {  # step 7: starting values; REVISIT n_samples, batch sizes, lr, max_generate_length
    "generator.n_samples_per_prompt": 8,               # more = more groups with both a pass and a fail
    "trainer.epochs": 3,
    "trainer.train_batch_size": 128,
    "trainer.policy_mini_batch_size": 64,              # 2 updates per step; the 2nd is slightly off-policy
    "generator.sampling_params.max_generate_length": 1024,  # a cut-off response never reaches ANSWER
    "trainer.policy.optimizer_config.lr": 1e-6,        # gsm8k value
    "trainer.eval_interval": 8,                        # = hf_save_interval; 7 steps per epoch (1000/128), so an export without an eval at its step is skipped by best_export()
    "trainer.ckpt_interval": 8,                        # FSDP shards: resume only, vLLM cannot load them
    "trainer.hf_save_interval": 8,
}
# Eval only: no training, so vLLM gets the GPUs to itself. Length matches TRAIN so scores compare.
EVAL = {"trainer.placement.colocate_all": False, "generator.inference_engine.gpu_memory_utilization": 0.9,
        "generator.sampling_params.max_generate_length": 1024}
# ADVISOR_CALC_MAX_STEPS: caps the overfit and full runs at this many steps (SkyRL's max_training_steps), for a
# short test run; unset, neither dict has the key. SkyRL evaluates and exports at the last step whatever the intervals.
if os.environ.get("ADVISOR_CALC_MAX_STEPS"):
    for _d in (OVERFIT, TRAIN):
        _d["trainer.max_training_steps"] = int(os.environ["ADVISOR_CALC_MAX_STEPS"])

_RUNS = []  # every Run launched from this kernel; one GPU job at a time


# Ray's own hook: it makes `uv run` environments travel to the Ray workers. SkyRL's Docker image sets
# the same variable in .bashrc; on a plain anyscale/ray image the launcher sets it here instead.
SKYRL_ENV = {
    "SKYRL_DUMP_INFRA_LOG_TO_STDOUT": "1",  # vLLM and worker output into the run log; otherwise it goes to a file on the GPU node
    "RAY_worker_register_timeout_seconds": "600",  # workers build the uv env before they register; the default 60 s is too short
    # Ray 2.57 applies the uv hook on its own when the driver runs under `uv run`; set explicitly for older Ray.
    "RAY_RUNTIME_ENV_HOOK": "ray._private.runtime_env.uv_runtime_env_hook.hook",
    "SKYRL_RAY_PG_TIMEOUT_IN_S": "900",  # seconds a job waits for its GPUs; autoscaled nodes take minutes
}


SETUP_LOG = HERE / "logs" / "setup.log"


def _sh(cmd, **kw):
    """Run a setup command silently: its command line and output are appended to logs/setup.log.
    On failure the last lines of that log are raised, so nothing is lost; on success nothing is printed."""
    cmd = [str(c) for c in cmd]
    SETUP_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(SETUP_LOG, "a") as f:
        f.write(f"$ {' '.join(cmd)}\n")
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True, **kw)
    if p.returncode != 0:
        tail = "\n".join(SETUP_LOG.read_text().splitlines()[-30:])
        raise RuntimeError(f"{cmd[0]} failed (exit {p.returncode}); last lines of {SETUP_LOG}:\n{tail}")


def use_layout(gpus_per_node=None, num_nodes=1, gpu_gb=None) -> dict:
    """Place the run on the GPUs available; call before launching anything. Returns the settings it changed.
    use_layout(1, 1)  one GPU, the default: a 48 GB GPU fits the 1.5B model with room to spare.
    use_layout(4, 1)  four GPUs on one node, about 4x faster; the only shape that needs a multi-GPU node.
    use_layout(1, 4)  four single-GPU nodes; works, but every step moves weights over the network between nodes.
    gpu_gb: memory per GPU; below 40 GB (for example a 24 GB GPU) the optimizer state moves to CPU memory
    (FSDP cpu_offload), vLLM takes a smaller share, and micro-batches shrink; slower, but it fits.
    The default comes from the environment variable ADVISOR_CALC_GPU_GB (48 if unset), so a notebook
    run on a smaller GPU needs no cell change: set ADVISOR_CALC_GPU_GB=24 before starting the kernel.
    gpus_per_node: from ADVISOR_CALC_GPUS when None (1 if unset); the import-time default layout uses it.
    SkyRL only tests GPU-to-GPU peer access when a node has more than one GPU, so single-GPU shapes skip that check."""
    gpus_per_node = int(os.environ.get("ADVISOR_CALC_GPUS", 1)) if gpus_per_node is None else gpus_per_node
    one_gpu = gpus_per_node * num_nodes == 1
    gpu_gb = int(os.environ.get("ADVISOR_CALC_GPU_GB", 48)) if gpu_gb is None else gpu_gb
    small = gpu_gb < 40
    changes = {
        "trainer.placement.policy_num_nodes": num_nodes,
        "trainer.placement.ref_num_nodes": num_nodes,
        "trainer.placement.policy_num_gpus_per_node": gpus_per_node,
        "trainer.placement.ref_num_gpus_per_node": gpus_per_node,
        "generator.inference_engine.num_engines": gpus_per_node * num_nodes,   # one vLLM engine per GPU
        "generator.inference_engine.gpu_memory_utilization": 0.4 if small else (0.6 if one_gpu else 0.8),  # room for training on the same GPU
        "trainer.micro_forward_batch_size_per_gpu": 4 if small else (8 if one_gpu else 16),
        "trainer.micro_train_batch_size_per_gpu": 4 if small else (8 if one_gpu else 16),
        "trainer.policy.fsdp_config.cpu_offload": small,   # optimizer state and gradients in CPU memory on a 24 GB GPU
        "trainer.ref.fsdp_config.cpu_offload": small,
    }
    FIXED.update(changes)
    EVAL["generator.inference_engine.gpu_memory_utilization"] = 0.7 if small else 0.9  # eval-only: vLLM alone on the GPU; 0.9 leaves too little room on a 24 GB card at warmup
    return changes


def detect_layout(timeout_min=20) -> dict:
    """Ask the cluster for a GPU node, read its shape, and size the run for it with use_layout().
    A compute config can list more than one GPU node type (a single large GPU first, a four-GPU node as a
    fallback); which one comes up is only known once it joins, so this waits for it and prints what it got."""
    import ray
    ray.init(address="auto", ignore_reinit_error=True, log_to_driver=False, logging_level="ERROR")

    @ray.remote(num_cpus=1, num_gpus=1)
    def _gpu_node():
        mib = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout.split()[0]
        return ray.get_runtime_context().get_node_id(), -(-int(mib) // 1024)  # MiB -> GB, rounded up (an L4 reports 23034)

    ref = _gpu_node.remote()
    ready, _ = ray.wait([ref], timeout=timeout_min * 60)
    if not ready:
        ray.cancel(ref, force=True)
        raise RuntimeError(f"no GPU node joined the cluster in {timeout_min} minutes; check the worker groups in the compute config")
    node_id, gpu_gb = ray.get(ref)
    resources = next(n["Resources"] for n in ray.nodes() if n["NodeID"] == node_id)
    gpus = int(resources.get("GPU", 1))
    kind = next((k.split(":", 1)[1] for k in resources if k.startswith("accelerator_type:")), "GPU")
    print(f"GPU node: {gpus}x {kind}, {gpu_gb} GB each")
    return use_layout(gpus, 1, gpu_gb=gpu_gb)


def setup() -> None:
    """Clone SkyRL at SKYRL_COMMIT, build its venv, create the storage dirs. Idempotent.
    Prints only `imports ok`; the clone and install output goes to logs/setup.log."""
    for d in (DATA, CKPTS, EXPORTS, LOGS):
        d.mkdir(parents=True, exist_ok=True)
    if subprocess.run(["which", "uv"], capture_output=True).returncode != 0:  # plain anyscale/ray images lack uv
        _sh(["sh", "-c", "curl -LsSf https://astral.sh/uv/0.9.4/install.sh | sh"])
        os.environ["PATH"] = f"{Path.home() / '.local' / 'bin'}:{os.environ['PATH']}"
    if not (SKYRL_ROOT / ".git").exists():
        _sh(["git", "clone", "-q", "https://github.com/NovaSky-AI/SkyRL.git", str(SKYRL_ROOT)])
    _sh(["git", "-C", str(SKYRL_ROOT), "fetch", "-q"])
    _sh(["git", "-C", str(SKYRL_ROOT), "checkout", "-q", SKYRL_COMMIT])
    _check_layout()
    # --frozen: install exactly the lockfile; --isolated re-resolves and can pull missing wheels.
    _sh(["uv", "sync", "--frozen", "--extra", "fsdp"], cwd=SKYRL_ROOT)
    out = run_python('import launch, env; print("imports ok")')  # the pinned SkyRL names resolve
    with open(SETUP_LOG, "a") as f:  # library INFO lines printed during the import land here, not in the notebook
        f.write(out)
    if "imports ok" not in out:
        raise RuntimeError(f"SkyRL imports failed:\n{out}")
    print("imports ok")


def _check_layout() -> None:
    """The SkyRL checkout has to be at HERE/SkyRL with its pyproject.toml, or no job can start."""
    if not (SKYRL_ROOT / "pyproject.toml").exists():
        raise RuntimeError(f"no SkyRL checkout at {SKYRL_ROOT}; run setup() first")
    if not (HERE / ".rayignore").exists():
        raise RuntimeError(f"{HERE / '.rayignore'} is missing; without it Ray uploads SkyRL/.venv to every worker")


UV_RUN = ["uv", "run", "--frozen", "--extra", "fsdp", "--project", "SkyRL"]  # relative: also valid on the workers


def run_python(code: str) -> str:
    """Run a snippet under SkyRL's environment with this folder on sys.path. The notebook kernel has no skyrl_gym."""
    _check_layout()
    p = subprocess.run([*UV_RUN, "python", "-c", code],
                       cwd=HERE, capture_output=True, env=os.environ | SKYRL_ENV, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr)
    return p.stdout


def _render(v) -> str:
    if isinstance(v, bool):  # check before int: bool is a subclass of int
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, (list, tuple)):  # OmegaConf list literal
        return "[" + ",".join(f"'{x}'" for x in v) + "]"
    return str(v)


def command(name, overrides, eval_only=False) -> list:
    """The argv for one job. FIXED | overrides: a key in overrides replaces the FIXED value."""
    merged = FIXED | overrides
    return [*UV_RUN, "-m", "launch", *(["--eval"] if eval_only else []), *[f"{k}={_render(v)}" for k, v in merged.items()]]


class Run:
    """A launched background job: its name, log file, and process."""
    def __init__(self, name, log, proc):
        self.name, self.log, self.proc = name, Path(log), proc

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def tail(self, n=30) -> str:
        return "\n".join(self.log.read_text(errors="replace").splitlines()[-n:]) if self.log.exists() else ""

    def metrics(self) -> dict:
        text = self.log.read_text(errors="replace") if self.log.exists() else ""
        num = r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
        steps = re.findall(rf"avg_final_rewards:\s*{num},\s*avg_response_length:\s*{num}", text)
        # eval-only runs log `eval/all/avg_score: 0.12`; a training run logs it inside a dict, `'eval/all/avg_score': '0.1700',`
        evals = re.findall(rf"eval/all/avg_score['\"]?\s*[:=]\s*['\"]?(?:np\.float\d+\()?{num}", text)
        errs = [l for l in text.splitlines() if re.search(r"Traceback|Error", l)]
        return {"train": [(i, float(r), float(n)) for i, (r, n) in enumerate(steps, 1)],
                "eval": [float(x) for x in evals], "errors": errs[-1] if errs else None}

    def wait(self) -> "Run":
        """Block until the job exits. Raises RuntimeError naming the log file if it exited with a non-zero status.
        An attached run has no process and returns at once."""
        if self.proc is None:
            return self
        print(f"waiting for {self.name}")
        code = self.proc.wait()
        print(f"{self.name} exited with status {code}")
        if code != 0:
            raise RuntimeError(f"{self.name} exited with status {code}; log: {self.log}")
        return self

    def stop(self) -> None:
        # The job runs in its own session, so this reaches uv, python, and their children.
        if self.running():
            os.killpg(self.proc.pid, signal.SIGTERM)


def launch(name, overrides, eval_only=False) -> Run:
    """Start one job in the background and return its Run.
    ADVISOR_CALC_WAIT: when set, returns only after the job exits (Run.wait), for a notebook runner that runs each cell once."""
    _check_layout()
    busy = [r.name for r in _RUNS if r.running()]
    if busy:  # colocated jobs each expect every GPU the layout declares
        raise RuntimeError(f"still running: {busy}; wait or call .stop() first")
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{name}.log"
    with open(log, "w") as f:
        proc = subprocess.Popen(command(name, overrides, eval_only), cwd=HERE, stdout=f, stderr=subprocess.STDOUT,
                                env=os.environ | SKYRL_ENV, start_new_session=True)
    _RUNS.append(run := Run(name, log, proc))
    print(f"launched {name}; log: {log}")
    if os.environ.get("ADVISOR_CALC_WAIT"):
        run.wait()
    return run


def attach(name) -> Run:
    """Re-attach to a run's log after a kernel restart (running() is then unknown and returns False)."""
    return Run(name, LOGS / f"{name}.log", None)


def _rel(path) -> str:
    """Data paths relative to this folder. SkyRL reads the data inside a Ray task on the GPU node, where this
    folder exists only as the copy Ray unpacked and made the working directory; a relative path resolves
    there and on the head alike, an absolute head-node path does not."""
    return os.path.relpath(path, HERE)


def eval_model(model, tag) -> Run:
    """Steps 5 and 8. model: HF id or an HF export dir (never an FSDP ckpt dir)."""
    return launch(f"eval_{tag}", {"data.val_data": [_rel(DATA / "eval.parquet")], "trainer.policy.model.path": model,
                                  "trainer.export_path": str(EXPORTS / "evals" / tag),
                                  "trainer.run_name": f"eval_{tag}", **EVAL}, eval_only=True)


def _train_paths(name, train_file) -> dict:
    return {"data.train_data": [_rel(train_file)], "data.val_data": [_rel(DATA / "eval.parquet")],
            "trainer.policy.model.path": MODEL, "trainer.ckpt_path": str(CKPTS / name),
            "trainer.export_path": str(EXPORTS / name), "trainer.run_name": name}


def overfit(n_prompts=32, **changes) -> Run:
    """Step 6. If train reward does not climb in ~15 steps, suspect the plumbing, not the model.
    overfit(**{"trainer.epochs": 5}) runs fewer steps (one step per epoch at this batch size)."""
    import pandas as pd
    path = DATA / "train_overfit.parquet"
    pd.read_parquet(DATA / "train.parquet").head(n_prompts).to_parquet(path, index=False)
    return launch("overfit32", {**_train_paths("overfit32", path), **OVERFIT, **changes})


def train(name="full_1.5B", **changes) -> Run:
    """Step 7. train(name="full_n16", **{"generator.n_samples_per_prompt": 16}) runs a variant under its own name."""
    return launch(name, {**_train_paths(name, DATA / "train.parquet"), **TRAIN, **changes})


def exports(run_name="full_1.5B") -> list:
    """(step, policy_dir, in-training eval/all/avg_score or None), sorted by step."""
    out = []
    for d in glob.glob(str(EXPORTS / run_name / "global_step_*")):
        step = int(d.rsplit("_", 1)[1])
        agg = EXPORTS / run_name / "dumped_evals" / f"global_step_{step}_evals" / "aggregated_results.jsonl"
        lines = [l for l in agg.read_text().splitlines() if l.strip()] if agg.exists() else []
        out.append((step, Path(d) / "policy", json.loads(lines[-1]).get("eval/all/avg_score") if lines else None))
    return sorted(out, key=lambda e: e[0])


def best_export(run_name="full_1.5B") -> Path:
    scored = [e for e in exports(run_name) if e[2] is not None]
    if not scored:
        raise RuntimeError("no export has an in-training eval: check eval_interval against hf_save_interval")
    return max(scored, key=lambda e: (e[2], -e[0]))[1]  # ties -> earlier step


use_layout()  # default placement: ADVISOR_CALC_GPUS GPUs (1 if unset) on one node; use_layout(4, 1) for a four-GPU node
