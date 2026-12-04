"""v16 (1 Dec 2026): coevolution/train.py with GenMech-InHandOlympics-Shell-v0 registered (shell_env.py: v15 cross-sections + finger shell depth / offset); every
argument passes through. Registration needs only gymnasium, so it happens before train.py launches the app."""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "28nov_all_fingers"))
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[0] / "30nov_v15"), str(REPO)]
import gymnasium as gym  # noqa: E402

CFG = REPO / "coevolution" / "cfg" / "train"
gym.register(id="GenMech-InHandOlympics-Shell-v0", entry_point="shell_env:ShellOlympicsEnv",
             order_enforce=False, disable_env_checker=True,
             kwargs={"env_cfg_entry_point": "isaacsimenvs.inhand_olympics.env_cfg:InHandOlympicsEnvCfg",
                     "rl_games_cfg_entry_point": str(CFG / "PoseReachPPO.yaml"),
                     "rl_games_sapg_cfg_entry_point": str(CFG / "PoseReachSAPG.yaml"),
                     "rl_games_sapg_nolstm_cfg_entry_point": str(CFG / "PoseReachSAPGNoLSTM.yaml"),
                     "rl_games_joint_transformer_cfg_entry_point": str(CFG / "OlympicsJointTransformerSAPG.yaml")})
sys.argv = [str(REPO / "coevolution/train.py")] + sys.argv[1:]
runpy.run_path(str(REPO / "coevolution/train.py"), run_name="__main__")
