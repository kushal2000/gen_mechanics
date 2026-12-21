"""Shared helpers for the pen-insertion experiments (17 Dec 2026): the v16 run, its per-generation training config, the
env config switched to a task, the policy player. Import after the Isaac app is up (AppLauncher)."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "debug_outputs/coevolve/v16/evo_shell_motor"
OUT = REPO / "debug_outputs/17dec_pen_insertion"
DESIGNS = OUT / "designs/manifest.json"


def train_run(gen: int, run: Path = RUN) -> Path:
    S = json.loads((run / "state.json").read_text())
    tr = Path(S["train_runs"][str(gen)])
    return tr if tr.is_absolute() else REPO / tr


def hydra_cfg(gen: int, run: Path = RUN) -> dict:
    from omegaconf import OmegaConf
    tr = train_run(gen, run)
    p = tr / ".hydra/config.yaml" if (tr / ".hydra/config.yaml").exists() else tr / "rank_0/.hydra/config.yaml"
    return OmegaConf.to_container(OmegaConf.load(p), resolve=True)


def make_cfg(gen: int, ref: str, num_envs: int, task: str = "pen_insert", seed: int = 0, run: Path = RUN):
    """The generation's training env config (the v16 shell env's settings, observed exactly as trained), on ``ref``'s
    hands, running ``task`` only; per-episode logs off, no staggered clocks."""
    from isaacsimenvs.inhand_olympics.env_cfg import InHandOlympicsEnvCfg
    full = hydra_cfg(gen, run)
    env_d = dict(full["env"])
    for k in ("observation_space", "state_space", "action_space"):
        env_d.pop(k, None)
    cfg = InHandOlympicsEnvCfg()
    cfg.from_dict(env_d)
    cfg.task.names = (task,)
    cfg.hand.robot_spec = ref
    cfg.scene.num_envs = num_envs
    cfg.reset.stagger_initial_episodes = False
    cfg.reset.table_safe = True
    cfg.log.group_stats = cfg.log.design_stats = False
    cfg.seed = seed
    return cfg, full


def make_player(full: dict, ref: str, policy: str, obs_dim: int, n_act: int, device, num_envs: int):
    import yaml
    from coevolution.eval.rl_player import RlPlayer
    acfg = dict(full["agent"])
    acfg["params"]["config"]["multi_gpu"] = False
    acfg["params"]["network"]["robot_spec"] = ref
    f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump({"train": acfg}, f)
    f.close()
    return RlPlayer(obs_dim, n_act, f.name, policy, device=device, sapg_expl_coef=0.0, num_envs=num_envs)


def alias_onehot(env, as_task: str) -> None:
    """Show the policy another task's one-hot slot (e.g. pen_repose's for a zero-shot pen_insert eval: slot 6 was never
    seen in training). Eval-only; the env's own task logic is untouched."""
    from isaacsimenvs.inhand_olympics.tasks import TASK_NAMES
    env.task_onehot_index[:] = TASK_NAMES.index(as_task)
