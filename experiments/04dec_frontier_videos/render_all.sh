#!/bin/bash
# Submit the Blender renders of every picked corner (picks_gen<G>.json), insets first: per design a chain of 4 Slurm
# jobs (clip window -> no-goal clip -> whole episode -> no-goal whole episode), so ~1 job per design runs at a time.
#   GEN=25 experiments/04dec_frontier_videos/render_all.sh
#   STYLE (all renders): COLOURS=paper PEN=#C40F1E PALETTE=abd=#F08A24+tip=#E8B020+palm=#6A6A72 LOOK="AgX - Punchy" (defaults; the user, 4 Dec night: a crimson pen, a lighter orange; gold / palm darkened for the 3D render)
cd /share/portal/kk837/gen_mechanics; D=experiments/04dec_zero_shot_videos; GEN=${GEN:-25}
S="--colours ${COLOURS:-paper} --pen-hex ${PEN:-#C40F1E} --palette ${PALETTE:-abd=#F08A24+tip=#E8B020+palm=#6A6A72}"; export LOOK="${LOOK-AgX - Punchy}"
python3 -c "
import json
p=json.load(open('experiments/04dec_frontier_videos/picks_gen$GEN.json'))
for x in sorted(p,key=lambda x:(-x['shown'],x['motors'])): print(x['hand'],x['npz'],x['clip_start_s'],x['clip_end_s'])" | while read id npz s e; do
 j1=$(sbatch --parsable --job-name=FRVID_clip_$id --export=ALL,NPZS=$npz,OUTROOT=frames_frontier_clip,EXTRA="--start $s --end $e $S" $D/render.sub)
 j2=$(sbatch --parsable --dependency=afterany:$j1 --job-name=FRVID_ngclip_$id --export=ALL,NPZS=$npz,OUTROOT=frames_frontier_clip_nogoal,EXTRA="--start $s --end $e --no-goal $S" $D/render.sub)
 j3=$(sbatch --parsable --dependency=afterany:$j2 --job-name=FRVID_full_$id --export=ALL,NPZS=$npz,OUTROOT=frames_frontier,EXTRA="$S" $D/render.sub)
 j4=$(sbatch --parsable --dependency=afterany:$j3 --job-name=FRVID_ngfull_$id --export=ALL,NPZS=$npz,OUTROOT=frames_frontier_nogoal,EXTRA="--no-goal $S" $D/render.sub)
 echo $id $j1 $j2 $j3 $j4
done | tee experiments/04dec_frontier_videos/logs/render_jobs_gen$GEN.txt
