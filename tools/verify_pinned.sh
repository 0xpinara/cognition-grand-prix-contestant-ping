#!/bin/zsh
# Verify a pinned submission pair exactly as the portal would see it, with no credentials:
#   anonymous git fetch of SOURCE_SHA from the team repo, anonymous HF snapshot at WEIGHTS_REV,
#   checkpoint hash, static check, fresh-interpreter load from the full snapshot (empty env),
#   and one gp-sim Silverstone lap.
# Usage: tools/verify_pinned.sh SOURCE_SHA [WEIGHTS_REV] [HF_REPO]
set -eu
SHA=$1
REV=${2:-2cc86791dd823feccd665ccbbd32368c1d5b5215}
HF=${3:-piax0x/ping-gp2-weights}
REPO=https://github.com/0xpinara/cognition-grand-prix-contestant-ping.git
EXPECT=a30550b34e346cc39ab75f21d924b172100571290d3481775cbc263683791d5d
ROOT=${0:A:h:h}
PY=${PY:-$ROOT/../.venv/bin/python}
WORK=$(mktemp -d "${TMPDIR:-/tmp}/verify-pinned.XXXXXX")
mkdir -p $WORK/src && cd $WORK/src && git init -q
GIT_TERMINAL_PROMPT=0 git -c credential.helper= fetch -q --depth 1 $REPO $SHA && git checkout -q FETCH_HEAD
echo "source  : anonymous fetch OK $(git rev-parse HEAD)"
SNAP=$($PY -I -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$HF', revision='$REV', token=False, cache_dir='$WORK/hf'))" 2>/dev/null)
echo "weights : anonymous snapshot OK ($(ls -A $SNAP | tr '\n' ' '))"
GOT=$(shasum -a 256 $SNAP/rookie.weights.npz | cut -c1-64)
[ "$GOT" = "$EXPECT" ] && echo "weights : sha256 matches validated checkpoint" || { echo "weights : SHA MISMATCH $GOT"; exit 1; }
mkdir -p $WORK/single && cp $SNAP/rookie.weights.npz $WORK/single/
$PY tools/check_static.py $WORK/single | $PY -I -c "import json,sys; r=json.load(sys.stdin); print('static  :', 'ok' if r['ok'] else r['problems'])"
env -i $PY -s -c "
import numpy as np; from pathlib import Path; import driver
from simulation.grand_prix.policy import Observation
d = driver.Drive(); d.load(Path('$SNAP')); a = d.drive(Observation(np.full((240,320,3),96,np.uint8), 0.0, 0, 'preflight'))
print('load    : fresh interpreter, empty env OK; pace', getattr(getattr(d,'config',None),'pace',None), getattr(getattr(d,'config',None),'race_pace',None), '->', round(a.target_speed_mps,3))"
LAP=$(${PY:h}/gp-sim lap --track Silverstone --policy $WORK/src --weights-dir $SNAP 2>/dev/null | tail -1)
echo "lap     : $LAP"
echo "$LAP" | grep -q '"valid": true' && echo "VERIFIED $SHA" || { echo "LAP NOT VALID"; exit 1; }
