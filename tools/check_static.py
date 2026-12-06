"""Local stand-in for the organizer-only submission check (participants/check_submission.py).

Usage: python tools/check_static.py WEIGHTS_DIR

Checks: driver.py exposes Drive; the import closure of driver.py uses only stdlib, numpy,
participants.* and simulation.grand_prix.policy (+ its tyres helper, supplied by the official
worker); committed source has no weights/data/secrets; artifact limits (100 MiB, 2,000 files,
25 MiB per file) for source and weights; the weights dir holds exactly one PING checkpoint; and
driver:Drive loads and drives once in a fresh interpreter with an empty environment.
"""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys

_args = sys.argv[1:]
ROOT = Path(_args[_args.index("--root") + 1]).resolve() if "--root" in _args else Path(__file__).resolve().parents[1]
weights = Path(next(a for i, a in enumerate(_args) if a != "--root" and (i == 0 or _args[i - 1] != "--root"))).resolve()
problems, notes = [], []

files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
sizes = [(ROOT / f).stat().st_size for f in files if (ROOT / f).is_file()]
if len(files) > 2000 or sum(sizes) > 100 * 2**20 or max(sizes) > 25 * 2**20:
    problems.append("source tree exceeds artifact limits")
banned = [f for f in files if f.endswith((".npz", ".npy", ".pt", ".pth", ".safetensors", ".zip", ".env", ".jsonl.gz"))
          or "manifest.json" in f or "shards/" in f]
if banned:
    problems.append(f"weights/data committed to source: {banned}")
notes.append(f"source: {len(files)} files, {sum(sizes) / 2**20:.2f} MiB")

stdlib = set(sys.stdlib_module_names)
allowed_external = {"numpy", "simulation.grand_prix.policy", "simulation.grand_prix.tyres"}
seen, queue, external = set(), [ROOT / "driver.py"], set()
while queue:
    path = queue.pop()
    if path in seen:
        continue
    seen.add(path)
    tree = ast.parse(path.read_text())
    package = path.relative_to(ROOT).parent.parts
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = ".".join(package[: len(package) - node.level + 1])
                names = [f"{base}.{node.module}" if node.module else base]
            else:
                names = [node.module]
        for name in names:
            top = name.split(".")[0]
            if top in stdlib or top == "__future__":
                continue
            if top == "participants":
                target = ROOT / Path(*name.split("."))
                queue.append(target.with_suffix(".py") if target.with_suffix(".py").is_file() else target / "__init__.py")
                continue
            external.add(name)
bad = sorted(n for n in external if not any(n == a or n.startswith(a + ".") for a in allowed_external))
if bad:
    problems.append(f"imports not available to the worker: {bad}")
notes.append(f"driver import closure: {len(seen)} files, external: {sorted(external)}")

checkpoints = [p.name for p in weights.iterdir() if p.is_file()] if weights.is_dir() else []
if sorted(checkpoints) not in (["rookie.weights.npz"], ["track.weights.npz"]):
    problems.append(f"weights dir must hold exactly one PING checkpoint, found {checkpoints}")
if any(p.stat().st_size > 25 * 2**20 for p in weights.iterdir() if p.is_file()):
    problems.append("weights file exceeds 25 MiB")

probe = (
    "import json, time, numpy as np; from pathlib import Path; t=time.perf_counter(); import driver;"
    "from simulation.grand_prix.policy import Observation, Action; d=driver.Drive(); d.load(Path(%r));"
    "a=d.drive(Observation(np.full((240,320,3),96,np.uint8),0.0,0,'preflight'));"
    "assert isinstance(a, Action); print(json.dumps({'startup_s': round(time.perf_counter()-t,3),"
    "'action': [a.steering_rad, a.target_speed_mps, a.pit_request, a.pit_compound]}))" % str(weights)
)
result = subprocess.run([sys.executable, "-s", "-c", probe], cwd=ROOT, env={}, capture_output=True, text=True,
                        timeout=60)
if result.returncode:
    problems.append(f"fresh-interpreter load failed: {result.stderr.strip().splitlines()[-1:]}")
else:
    notes.append(f"fresh interpreter, empty environment: {result.stdout.strip()}")

print(json.dumps({"ok": not problems, "problems": problems, "notes": notes}, indent=1))
sys.exit(1 if problems else 0)
