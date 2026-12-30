#!/bin/bash
# run2.sh OUT CASES INITS KINDS MODES NSHARDS [extra flags] : SelfWatch episodes in parallel.
# With several segmentation services, list them in SAM3_URLS="http://127.0.0.1:8114 http://127.0.0.1:8115".
cd "$(dirname "$0")/.."; O=outputs/$1; mkdir -p "$O"; U=(${SAM3_URLS:-http://127.0.0.1:8114})
for k in $(seq 0 $(($6-1))); do
 ( export MUJOCO_GL=egl SAM3_URL=${U[$((k%${#U[@]}))]}
   python experiments/run_selfwatch.py --cases "$2" --inits "$3" --kinds "$4" --modes "$5" --shard $k/$6 --out "$O" "${@:7}" >> "$O-$k.log" 2>&1 ) &
done; wait
