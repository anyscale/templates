"""Entrypoint: training (default) or eval-only (--eval).

Started by runs.launch() with cwd = this folder and SkyRL's environment:
    uv run --frozen --extra fsdp --project <SkyRL> -m launch <key=value overrides>          # train
    uv run --frozen --extra fsdp --project <SkyRL> -m launch --eval <key=value overrides>   # eval
runs.command() builds that list; nothing needs to be copied into the SkyRL checkout.

Both halves are SkyRL's own entrypoint files from commit 94d53895 with one
register(...) line added first inside the Ray remote task, verified against SkyRL 94d53895:
  - train mirrors examples/train/multiply/main_multiply.py (BasePPOExp, validate_cfg).
  - eval mirrors skyrl/train/entrypoints/main_generate.py (which registers no custom envs):
    EvalOnlyEntrypoint, client built outside run() via get_inference_client() in a sync
    context so colocated sleep can asyncio.run(), validate_generator_cfg.
register() is in the remote task: the env is built in the Ray worker, not this driver.
Overrides: OmegaConf dotlist; `+key=` and unknown keys error. New pin: re-diff both files.
"""
import asyncio
import sys

import ray
from loguru import logger
from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.entrypoints.main_base import BasePPOExp, validate_cfg
from skyrl.train.entrypoints.main_generate import EvalOnlyEntrypoint
from skyrl.train.utils.utils import initialize_ray, validate_generator_cfg
from skyrl_gym.envs import register


@ray.remote(num_cpus=1)
def skyrl_entrypoint(cfg: SkyRLTrainConfig):
    register(id="advisor_calc", entry_point="env:AdvisorCalcEnv")
    BasePPOExp(cfg).run()


@ray.remote(num_cpus=1)
def eval_entrypoint(cfg: SkyRLTrainConfig) -> dict:
    register(id="advisor_calc", entry_point="env:AdvisorCalcEnv")
    exp = EvalOnlyEntrypoint(cfg)
    return asyncio.run(exp.run(exp.get_inference_client()))


def pin_registry_actors_to_this_node() -> None:
    """SkyRL keeps two small bookkeeping actors (its function registries). They ask for no GPU and, by Ray's
    default, one CPU to be placed, so they land on whichever worker node has a free CPU; when that node is
    one the autoscaler is about to drain as idle, the actor dies and the job fails at start
    (seen on autoscaling clusters). This creates them on the driver's node instead, the head, which is never drained, with
    no CPU reserved so the head's zero-CPU budget allows it. SkyRL finds them by name and reuses them."""
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
    from skyrl.backends.skyrl_train.utils import ppo_utils

    def get_or_create(cls):
        if not ray.is_initialized():
            raise Exception("Ray is not initialized, cannot create registry actor")
        if cls._ray_actor is None:
            here = NodeAffinitySchedulingStrategy(ray.get_runtime_context().get_node_id(), soft=True)
            cls._ray_actor = ppo_utils.RegistryActor.options(
                name=cls._actor_name, get_if_exists=True, num_cpus=0, scheduling_strategy=here).remote()
        return cls._ray_actor

    for registry in (ppo_utils.PolicyLossRegistry, ppo_utils.AdvantageEstimatorRegistry):
        registry._get_or_create_actor = classmethod(get_or_create)


def main() -> None:
    pin_registry_actors_to_this_node()
    args = sys.argv[1:]
    is_eval = args[:1] == ["--eval"]
    cfg = SkyRLTrainConfig.from_cli_overrides(args[1:] if is_eval else args)
    if not is_eval:
        validate_cfg(cfg)
        initialize_ray(cfg)
        ray.get(skyrl_entrypoint.remote(cfg))
        return
    validate_generator_cfg(cfg)
    initialize_ray(cfg)
    metrics = ray.get(eval_entrypoint.remote(cfg))
    logger.info(f"Metrics from eval only run: {metrics}")


if __name__ == "__main__":
    main()
