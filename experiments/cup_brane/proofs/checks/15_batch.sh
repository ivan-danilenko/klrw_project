#!/bin/bash
# 15 -- run 15_first.py on a list of steps of one case (sequentially, one log per step)
#   bash 15_batch.sh A 4 2 "0 1 2 3"      (type rank node "step indices")   [timeout per step: $T, default 2400 s]
T=${T:-2400}
cd "$(dirname "$0")"
for s in $4; do
  tag="$1$2_w$3_s$s"
  if [ -f "15_data/first_$tag.json" ]; then echo "skip $tag"; continue; fi
  timeout $T python3 15_first.py $1 $2 $3 --step $s --tag $tag $EXTRA > 15_logs/first_$tag.log 2>&1
done
