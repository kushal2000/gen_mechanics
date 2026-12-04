"""Cycle the 3 co-evolution runs through 2 slots (3 Dec 2026, the user: "Just cycle the 3 runs in 2 slots"; budget 4 GPUs
off portal-compute-01, each run 2 GPUs). Polls Slurm every 10 s:
  1. strict FIFO: a co-evolution job that started < 4 min ago while an OLDER-submitted one is held is cancelled and
     resubmitted held (catches successors submitted un-held by job scripts stored before the --hold edit);
  2. at most 2 co-evolution jobs running or eligible: extra eligible pending jobs are held (newest first);
  3. a free slot releases the oldest-submitted held job, steering it off portal-compute-02 when one of ours is already
     there (the user keeps >= 4 GPUs free on compute-02) and always off portal-compute-01.
    nohup setsid python3 experiments/03dec_slots/slot_scheduler.py >> experiments/03dec_slots/scheduler.log 2>&1 &"""
import datetime as dt, re, subprocess, time
NAMES = {"CO16_evo_shell_motor", "CO15E_evo_xsec_lp", "CO15E_evo_xsec", "CO16_evo_shell_lp"}   # 4 Dec: + v16 learning progress (to gen 29)
SLOTS = 4   # 4 Dec: 4 runs x 2 GPUs (the user: "feel free to use more GPUs now")


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def log(msg):
    print(f"{dt.datetime.now():%m-%d %H:%M:%S} {msg}", flush=True)


def ts(s):
    try:
        return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return None


def jobs():
    out = []
    for line in sh("squeue -u kk837 -h -o '%i|%j|%T|%r|%V|%S|%N'").splitlines():
        i, name, state, reason, sub, start, node = line.split("|")
        if name in NAMES:
            out.append(dict(id=i, name=name, state=state, held="JobHeldUser" in reason, sub=ts(sub), start=ts(start), node=node))
    return out


def resubmit_held(j):
    line = sh(f"sacct -j {j['id']} -n -X -o SubmitLine%600").strip()
    if not line.startswith("sbatch"):
        log(f"cannot resubmit {j['id']} {j['name']}: no submit line"); return
    line = re.sub(r"--parsable\s+", "", line)
    if "--hold" not in line:
        line = line.replace("sbatch ", "sbatch --hold ", 1)
    if "--exclude" not in line:
        line = line.replace("sbatch ", "sbatch --exclude=portal-compute-01 ", 1)
    sh(f"scancel {j['id']}"); time.sleep(3)
    log(f"bumped {j['id']} {j['name']} (started out of turn) -> {sh('cd /share/portal/kk837/gen_mechanics && ' + line)}")


LAST_WARN = {}


def tick():
    J = jobs(); now = dt.datetime.now()
    try:                                                    # 3 Dec: runs listed in paused.txt stay held
        paused = {l.strip() for l in open("/share/portal/kk837/gen_mechanics/experiments/03dec_slots/paused.txt") if l.strip()}
    except OSError:
        paused = set()
    for name in NAMES - {j["name"] for j in J} - paused:            # 3 Dec: a failed generation submits no successor
        if (now - LAST_WARN.get(name, dt.datetime.min)).total_seconds() > 1800:
            LAST_WARN[name] = now; log(f"WARNING: {name} has no job (chain dead or finished) -- check its last train.log")
    run = [j for j in J if j["state"] in ("RUNNING", "CONFIGURING")]
    held = sorted([j for j in J if j["state"] == "PENDING" and j["held"] and j["name"] not in paused], key=lambda j: j["sub"])
    pend = sorted([j for j in J if j["state"] == "PENDING" and not j["held"]], key=lambda j: j["sub"])
    for j in run:                                           # 1. strict FIFO
        if j["start"] and (now - j["start"]).total_seconds() < 240 and held and held[0]["sub"] < j["sub"]:
            resubmit_held(j); return
    while len(run) + len(pend) > SLOTS and pend:            # 2. cap
        j = pend.pop(); sh(f"scontrol hold {j['id']}"); log(f"held {j['id']} {j['name']} (slots full)")
    if len(run) + len(pend) < SLOTS and held:               # 3. release the longest-waiting
        j = held[0]
        exc = "portal-compute-01,portal-compute-02" if any(r["node"] == "portal-compute-02" for r in run) else "portal-compute-01"
        sh(f"scontrol update JobId={j['id']} ExcNodeList={exc}"); sh(f"scontrol release {j['id']}")
        log(f"released {j['id']} {j['name']} (exclude {exc}); running: {[r['name'] for r in run]}")


log("slot scheduler start")
while True:
    try:
        tick()
    except Exception as e:  # noqa: BLE001
        log(f"error: {e!r}")
    time.sleep(10)
