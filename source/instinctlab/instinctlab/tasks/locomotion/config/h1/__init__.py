import gymnasium as gym

from . import agents
from .flat_env_cfg import H1FlatEnvCfg, H1FlatEnvCfg_PLAY

gym.register(
    id="Instinct-Locomotion-Flat-H1-v0",
    entry_point="instinctlab.envs:InstinctRlEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": H1FlatEnvCfg,
        "instinct_rl_cfg_entry_point": f"{agents.__name__}.instinct_rl_ppo_cfg:H1FlatPPORunnerCfg",
    },
)

gym.register(
    id="Instinct-Locomotion-Flat-H1-Play-v0",
    entry_point="instinctlab.envs:InstinctRlEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": H1FlatEnvCfg_PLAY,
        "instinct_rl_cfg_entry_point": f"{agents.__name__}.instinct_rl_ppo_cfg:H1FlatPPORunnerCfg",
    },
)
