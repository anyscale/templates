"""Environment for SkyRL: one answer in, one score out.

Interface verified against SkyRL 94d53895 (skyrl-gym/skyrl_gym/envs/base_text_env.py,
examples/train/multiply/main_multiply.py, skyrl_gym/envs/gsm8k/env.py).

What SkyRL does with this class, for one prompt (single turn):
  1. The generator builds the env:  AdvisorCalcEnv(env_config, extras=<row minus prompt/env_class>)
  2. It calls env.init(prompt)  -> the base-class default returns (prompt, {}) unchanged.
  3. vLLM generates one response from that prompt.
  4. It calls env.step(response_text) -> reward, done=True. Episode over.

`extras` holds every parquet column except `prompt` and `env_class`:
data_source, reward_spec, extra_info. make_data.py wrote reward_spec.ground_truth
as a JSON string, so it is parsed here.

verify.py sits next to this file. runs.launch starts the job with cwd = this folder,
so `verify` and `env` import on the driver (python -m puts cwd on sys.path) and on
Ray workers (the workspace ships the launch cwd as the working dir). One scorer,
shared by training, eval, and inspect_evals.py.
"""
import json
from typing import Any, Dict

from skyrl_gym.envs.base_text_env import BaseTextEnv, BaseTextEnvStepOutput

from verify import verify


class AdvisorCalcEnv(BaseTextEnv):
    def __init__(self, env_config: Any = None, extras: Dict[str, Any] = {}):
        super().__init__()
        assert "reward_spec" in extras, "row has no reward_spec column"
        assert "ground_truth" in extras["reward_spec"], "reward_spec has no ground_truth"
        gt = extras["reward_spec"]["ground_truth"]
        # make_data.py stores a JSON string; accept a dict too in case a loader parses it.
        self.ground_truth = json.loads(gt) if isinstance(gt, str) else dict(gt)

    def step(self, action: str) -> BaseTextEnvStepOutput:
        reward, details = verify(action, self.ground_truth)
        # metadata = verify's details dict, so dumped evals show why an answer failed
        # (reason: no ANSWER line / malformed / avg_cost off / gain off).
        return BaseTextEnvStepOutput(observations=[], reward=float(reward), done=True, metadata=details)
