"""Hash every action a driver emits in Devin's GP3 scenario suites, to prove two trees drive identically.

Each scenario's digest is SHA-256 over repr() of every (steering_rad, target_speed_mps, pit_request,
pit_compound) in order, so equal digests mean bit-identical action streams.
Usage: python tools/action_digest.py --tree TREE --weights DIR --harness ROOT [--suite targeted|random] [--seeds 42]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path


class Recorder:
    def __init__(self, inner, sink):
        self._inner, self._sink = inner, sink

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def drive(self, obs):
        a = self._inner.drive(obs)
        self._sink.update(repr((a.steering_rad, a.target_speed_mps, a.pit_request, a.pit_compound)).encode())
        self._sink.n += 1
        return a


class Sink:
    def __init__(self):
        self.h, self.n = hashlib.sha256(), 0

    def update(self, data):
        self.h.update(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--harness", type=Path, required=True)
    ap.add_argument("--suite", default="targeted", choices=("targeted", "random"))
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--config-json", default="", help="SafetyConfig overrides on the tree's own ping_driver")
    ap.add_argument("--gp4", action="store_true", help="Devin's GP4 Zandvoort suites (harness must have them)")
    args = ap.parse_args()
    sys.path.insert(0, str(args.harness.resolve()))
    from tools.gp3_racecraft_bench import build_targeted_spa, build_randomized_suite, _make_driver_factory
    from tools.devin_multicar import run_scenario
    if args.gp4:
        from tools.gp4_zandvoort_bench import build_targeted_gp4, build_randomized_gp4
        cases = ([("gp4", 0, n, kw) for n, kw in build_targeted_gp4()] if args.suite == "targeted" else
                 [("gp4r", int(s), n, kw) for s in args.seeds.split(",") for n, kw in build_randomized_gp4(int(s))])
    else:
        cases = ([("targeted", 0, n, kw) for n, kw in build_targeted_spa()] if args.suite == "targeted" else
                 [("random", int(s), n, kw) for s in args.seeds.split(",") for n, kw in build_randomized_suite(int(s))])
    if args.config_json:
        import json as _json
        tree, overrides = str(args.tree.resolve()), _json.loads(args.config_json)

        def factory():
            for mod in list(sys.modules):
                if mod == "driver" or mod.startswith("participants"):
                    del sys.modules[mod]
            if sys.path[0] != tree:
                sys.path.insert(0, tree)
            import participants.ping_driver as pd
            policy = pd.Driver(pd.SafetyConfig(**overrides))
            policy.load(args.weights)
            return policy
    else:
        factory = _make_driver_factory(args.tree, args.weights)
    rows = []
    for suite, seed, name, kw in cases:
        sink = Sink()
        r = run_scenario(name, lambda: Recorder(factory(), sink), **kw)
        rows.append({"suite": suite, "seed": seed, "scenario": name, "actions": sink.n, "digest": sink.h.hexdigest(),
                     "collisions": r.get("collisions"), "traveled_m": r.get("traveled_m")})
    print("ROWS " + json.dumps(rows))


if __name__ == "__main__":
    main()
