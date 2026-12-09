#!/bin/bash
# 4 Dec evening: ours' gen-29 job carries MAX_GEN=30 in its env and stops; once it ends, resubmit to continue to gen 50
# (the user: "continue running v15 and v16 till 50 gens"). The other three runs pick up $RUN/MAX_GEN on their next resubmission.
cd /share/portal/kk837/gen_mechanics
R=debug_outputs/coevolve/v15/evo_xsec
while squeue -u kk837 -h -n CO15E_evo_xsec -o %i | grep -q .; do sleep 120; done
python3 -c "import json; s=json.load(open('$R/state.json')); print('state gen', s['generation'], 'trained', s['trained'])"
J=$(sbatch --parsable --hold --job-name=CO15E_evo_xsec --export=ALL,RUN=$R,MAX_GEN=50 experiments/30nov_v15_evo/coevolve_v15e.sub)
echo "$(date '+%m-%d %H:%M') resubmitted ours as $J (held; slot scheduler releases)"
