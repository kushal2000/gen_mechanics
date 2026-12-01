"""Exp 4 compilation (1 Dec 2026): the figure's highlighted designs in action, existing v14 colour clips, ~7 s each, labelled."""
import subprocess
from pathlib import Path
import cv2
import imageio_ffmpeg
R = Path(__file__).resolve().parents[2]; V = R / "debug_outputs/coevolve/v14/videos"
CLIPS = [("gen17/leap_left_uniform_handonly_canoncmount_abd30/colour/ep20_2goals.mp4", "LEAP Hand (anthropomorphic), zero-shot v14 gen 17"),
         ("gen19/f4_g0018r05_001313/colour/ep02_50goals.mp4", "Nearest to LEAP: 4 fingers incl. thumb (gen 19)"),
         ("gen13/f5_g0012r05_041318/colour/ep01_11goals.mp4", "5 fingers: 4 alike + thumb (gen 13)"),
         ("gen13/f6_g0012r05_026233/colour/ep02_3goals.mp4", "6 fingers, wrap-around spread (gen 13)"),
         ("gen17/f4_g0010r05_022461/colour/ep01_50goals.mp4", "4 fingers, mostly skewed joints (gen 17)"),
         ("gen17/f3_g0016r05_013505/colour/ep01_26goals.mp4", "3 fingers, no two alike (gen 17)"),
         ("gen17/f2_g0016r05_028575/colour/ep02_1goals.mp4", "2-finger gripper (gen 17)")]
SEC, W, H = 7.0, 960, 540
tmp = R / "debug_outputs/coevolve/reports/_exp4_tmp.mp4"; out = R / "debug_outputs/coevolve/reports/exp4_designs_compilation.mp4"
wr = None
for path, label in CLIPS:
    cap = cv2.VideoCapture(str(V / path)); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    if wr is None:
        wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    goals = path.rsplit("_", 1)[1].split("goals")[0]
    txt = f"{label}  |  {goals} goals this episode"
    for _ in range(int(SEC * fps)):
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f, (W, H))
        cv2.rectangle(f, (0, 0), (W, 40), (255, 255, 255), -1)
        cv2.putText(f, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2, cv2.LINE_AA)
        wr.write(f)
    cap.release()
wr.release()
subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "26", "-movflags", "+faststart", str(out)], check=True)
tmp.unlink(); print(out, out.stat().st_size / 1e6, "MB")
