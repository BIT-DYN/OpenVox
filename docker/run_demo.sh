#!/usr/bin/env bash
# Map the scenes in $SCENES with the unmodified main.py on a virtual display, then score them.
set -euo pipefail
cd /opt/openvox
SCENES=${SCENES:-room_0}
OUT_DIR=${OUT_DIR:-/out}
WORK=$(mktemp -d)
read -ra scenes <<< "$SCENES"

# The CLIP text encoder comes out of the YOLO-World checkpoint (docker/prepare_clip.py).
clip=/weights/clip-vit-large-patch14-336
if [ ! -e "$clip/model.safetensors" ] && [ ! -e "$clip/pytorch_model.bin" ]; then
  echo "[demo] $clip has no weights; run docker/prepare_clip.py first" >&2
  exit 2
fi

if [ "${EVAL_ONLY:-0}" != 1 ]; then
  # --vis_gui, as in the README, is needed: without it save_eval() stops at the end
  # because self.images_vis is only created by set_gui().
  Xvfb :99 -screen 0 1600x1200x24 -nolisten tcp > "$WORK/xvfb.log" 2>&1 &
  xvfb=$!
  trap 'kill $xvfb 2>/dev/null || true' EXIT
  export DISPLAY=:99
  sleep 2
  for scene in "${scenes[@]}"; do
    if [ -e "$OUT_DIR/$scene/finished" ]; then
      echo "[demo] $scene is already mapped"
      continue
    fi
    echo "[demo] mapping $scene"
    mkdir -p "$OUT_DIR/$scene"
    start=$(date +%s)
    python3 main.py --dataset replica --scene "$scene" --vis_gui --output "$OUT_DIR/$scene" ${LENGTH:+--length "$LENGTH"}
    echo "[demo] $scene mapped in $(($(date +%s) - start)) s"
    touch "$OUT_DIR/$scene/finished"
  done
fi
if [ "${MAP_ONLY:-0}" != 1 ]; then
  python3 docker/evaluate.py /data/dyn/object/vmap "$OUT_DIR" --scenes "${scenes[@]}" --json "$OUT_DIR/scores.json"
fi
