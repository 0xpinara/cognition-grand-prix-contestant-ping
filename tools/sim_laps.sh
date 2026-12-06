#!/bin/zsh
# Run one public-sim lap per track in parallel and print the JSON summaries.
# Usage: tools/sim_laps.sh WEIGHTS_DIR [ENTRY_POINT] [TRACK ...]
# Env: GP_SIM (default: gp-sim on PATH), OUT (log dir, default ../sim-logs)
set -u
W=$1; shift
EP=driver:Drive
if [ $# -gt 0 ]; then EP=$1; shift; fi
if [ $# -gt 0 ]; then TRACKS=("$@"); else TRACKS=(Silverstone Spielberg Spa Zandvoort); fi
SRC=${0:A:h:h}
OUT=${OUT:-$SRC/../sim-logs}; mkdir -p $OUT
TAG=$(basename $W)_${EP//[:.]/-}_s${SEED:-0}
for t in $TRACKS; do
  ( ${GP_SIM:-gp-sim} lap --track $t --policy $SRC --entry-point $EP --weights-dir $W --seed ${SEED:-0} > $OUT/${TAG}_$t.json 2> $OUT/${TAG}_$t.err ) &
done
wait
for t in $TRACKS; do printf '%-12s %s %s\n' $t "$(tail -1 $OUT/${TAG}_$t.json)" "$(tail -1 $OUT/${TAG}_$t.err)"; done
