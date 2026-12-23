#!/bin/sh
# Keeps a run going: short GPU command buffers so the display stays responsive, resume after a GPU reset.
# usage: ./run.sh NAME ITERS [more train.py options]
export MLX_MAX_OPS_PER_BUFFER=20 MLX_MAX_MB_PER_BUFFER=40
NAME=$1 ITERS=$2; shift 2; EXTRA="$*"
for attempt in $(seq 60); do
  [ -f "runs/$NAME/state.json" ] && R=--resume || R=
  caffeinate -i ../.venv/bin/python train.py --run "$NAME" --iters "$ITERS" $R $EXTRA && exit 0
  echo "attempt $attempt stopped, resuming" >&2; sleep 5
done
exit 1
