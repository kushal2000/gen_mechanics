"""coevolution/train.py with the co-evolution env registered (17 Dec 2026; generalises experiments/01dec_v16/train_shell.py).

GenMech-InHandOlympics-Coevolve-v0 is v16's env -- the in-hand olympics env + the all-fingers gate + finger cross-section
and shell randomisation (coevolution/coevolve/shell_env.py) -- with every agent YAML entry point the driver may pick:
  rl_games_joint_transformer_cfg_entry_point       OlympicsJointTransformerSAPG.yaml (v16: the value head shares the actor)
  rl_games_joint_transformer_asym_cfg_entry_point  OlympicsJointTransformerSAPGAsym.yaml (a separate transformer critic on
                                                   the env's clean state_list, SimToolReal's asymmetric actor-critic)
  rl_games_joint_transformer_asym_mlp_cfg_entry_point  OlympicsJointTransformerSAPGAsymMLP.yaml (the MLP-critic fallback)
Every argument passes through. Registration needs only gymnasium, so it happens before train.py launches the app."""
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import gymnasium as gym  # noqa: E402

CFG = REPO / "coevolution" / "cfg" / "train"
gym.register(id="GenMech-InHandOlympics-Coevolve-v0", entry_point="coevolution.coevolve.shell_env:ShellOlympicsEnv",
             order_enforce=False, disable_env_checker=True,
             kwargs={"env_cfg_entry_point": "isaacsimenvs.inhand_olympics.env_cfg:InHandOlympicsEnvCfg",
                     "rl_games_cfg_entry_point": str(CFG / "PoseReachPPO.yaml"),
                     "rl_games_sapg_cfg_entry_point": str(CFG / "PoseReachSAPG.yaml"),
                     "rl_games_sapg_nolstm_cfg_entry_point": str(CFG / "PoseReachSAPGNoLSTM.yaml"),
                     "rl_games_joint_transformer_cfg_entry_point": str(CFG / "OlympicsJointTransformerSAPG.yaml"),
                     "rl_games_joint_transformer_asym_cfg_entry_point": str(CFG / "OlympicsJointTransformerSAPGAsym.yaml"),
                     "rl_games_joint_transformer_asym_mlp_cfg_entry_point":
                         str(CFG / "OlympicsJointTransformerSAPGAsymMLP.yaml")})


def _log_explained_variance(a2c_common) -> None:
    """Log the critic's explained variance, 1 - Var(returns - values) / Var(returns), over each epoch's batch (the
    values GAE used: the central value's with an asymmetric critic) as info/explained_variance, and print it every 25
    epochs on rank 0. rl_games has no such metric; this wraps ContinuousA2CBase.prepare_dataset in this process only."""
    import torch
    orig = a2c_common.ContinuousA2CBase.prepare_dataset

    def prepare_dataset(self, batch_dict, *a, **k):
        with torch.no_grad():
            r = batch_dict["returns"].float().flatten()
            v = batch_dict["values"].float().flatten()
            var = r.var()
            ev = float(1.0 - (r - v).var() / var) if float(var) > 0 else float("nan")
        if getattr(self, "writer", None) is not None:
            self.writer.add_scalar("info/explained_variance", ev, self.frame)
        if getattr(self, "global_rank", 0) == 0 and getattr(self, "epoch_num", 0) % 25 == 0:
            print(f"[ev] epoch {self.epoch_num} explained variance {ev:.3f}", flush=True)
        return orig(self, batch_dict, *a, **k)
    a2c_common.ContinuousA2CBase.prepare_dataset = prepare_dataset


class _PatchOnImport:
    """Apply _log_explained_variance when rl_games' a2c_common is first imported (after the app has booted: torch and
    rl_games are not imported here before AppLauncher)."""

    def find_spec(self, name, path=None, target=None):
        if name != "rl_games.common.a2c_common":
            return None
        sys.meta_path.remove(self)
        import importlib.util
        spec = importlib.util.find_spec(name)
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            _log_explained_variance(module)
        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _PatchOnImport())
sys.argv = [str(REPO / "coevolution/train.py")] + sys.argv[1:]
runpy.run_path(str(REPO / "coevolution/train.py"), run_name="__main__")
