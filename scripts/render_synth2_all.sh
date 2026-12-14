#!/bin/bash
# Second synthetic set: same models, random face proportions (--stretch). Usage: render_synth2_all.sh [frames] [parallel]
cd "$(dirname "$0")/.."
FRAMES=${1:-700}; PAR=${2:-3}
i=100
for m in tools/vrm_models/*.vrm; do i=$((i+1)); echo "$m $i"; done | xargs -P "$PAR" -L 1 bash -c '
  n=$(basename "$0" .vrm)
  if [ -f "data/synth2/$n/done" ]; then echo "$n: already done"; exit 0; fi
  tools/blender-5.2.5-windows-x64/blender.exe -b --python blender/render_synth.py -- --model "$0" --frames '"$FRAMES"' --seed "$1" --stretch 0.75 --out "data/synth2/$n" > "tools/logs/synth2_$n.log" 2>&1
  c=$(ls data/synth2/$n/*.png 2>/dev/null | wc -l)
  [ "$c" -ge '"$FRAMES"' ] && touch "data/synth2/$n/done"
  echo "$n: $c frames"
'
