#!/bin/bash
# Render the synthetic training set: every VRM model, random poses. Usage: render_synth_all.sh [frames] [parallel]
cd "$(dirname "$0")/.."
FRAMES=${1:-1000}; PAR=${2:-3}
i=0
for m in tools/vrm_models/*.vrm; do i=$((i+1)); echo "$m $i"; done | xargs -P "$PAR" -L 1 bash -c '
  n=$(basename "$0" .vrm)
  if [ -f "data/synth/$n/done" ]; then echo "$n: already done"; exit 0; fi
  tools/blender-5.2.5-windows-x64/blender.exe -b --python blender/render_synth.py -- --model "$0" --frames '"$FRAMES"' --seed "$1" > "tools/logs/synth_$n.log" 2>&1
  c=$(ls data/synth/$n/*.png 2>/dev/null | wc -l)
  [ "$c" -ge '"$FRAMES"' ] && touch "data/synth/$n/done"
  echo "$n: $c frames"
'
