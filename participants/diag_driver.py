"""DIAGNOSTIC ONLY (never a race candidate): measure the official sandbox from inside load() and report
it through the load error message, which the portal receipt displays. Drives nothing."""
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

from .ping_driver import Driver as A4CDriver


def _read(path, limit=80):
    try:
        return Path(path).read_text().strip().replace("\n", " ")[:limit]
    except OSError:
        return "-"


class Driver(A4CDriver):
    def load(self, weights_dir):
        t0 = time.perf_counter()
        super().load(weights_dir)
        load_s = time.perf_counter() - t0
        from simulation.grand_prix.policy import Observation, OpponentReading
        frame = np.full((240, 320, 3), 96, dtype=np.uint8)
        frame[:100] = (90, 140, 200)
        opp = tuple(OpponentReading(valid=True, range_m=3.0, longitudinal_m=3.0, lateral_m=0.2, side=1, track_gap_m=3.0,
                                    closing_speed_mps=0.5, length_m=0.58, width_m=0.31) for _ in range(4))
        wall, cpu = [], []
        for tick in range(60):
            obs = Observation(frame, 3.0, tick, "practice", opponents=opp)
            w0, c0 = time.perf_counter(), time.process_time()
            self.drive(obs)
            wall.append((time.perf_counter() - w0) * 1e3)
            cpu.append((time.process_time() - c0) * 1e3)
            time.sleep(0.05)
        wall, cpu = np.asarray(wall[5:]), np.asarray(cpu[5:])
        try:
            affinity = len(os.sched_getaffinity(0))
        except AttributeError:
            affinity = -1
        blas = [m for m in sys.modules if m.split(".")[0] in ("torch", "mkl", "threadpoolctl", "numba", "cupy", "jax")]
        info = (f"DIAG py={platform.python_version()} np={np.__version__} cpus={os.cpu_count()} aff={affinity} "
                f"quota={_read('/sys/fs/cgroup/cpu.max')} v1quota={_read('/sys/fs/cgroup/cpu/cpu.cfs_quota_us')} "
                f"load={os.getloadavg()[0]:.1f} cpu={platform.processor() or platform.machine()} "
                f"model={_read('/proc/cpuinfo', 4000).split('model name')[1].split(':')[1].split(' flags')[0].strip()[:40] if 'model name' in _read('/proc/cpuinfo', 4000) else '-'} "
                f"mods={','.join(sorted(set(m.split('.')[0] for m in blas)))[:60] or 'none'} "
                f"env={','.join(k for k in os.environ if 'THREAD' in k or k.startswith(('OMP', 'MKL', 'OPENBLAS')))[:60] or 'none'} "
                f"load_s={load_s:.3f} drive_wall_ms p50={np.percentile(wall, 50):.2f} p99={np.percentile(wall, 99):.2f} max={wall.max():.2f} "
                f"drive_cpu_ms p50={np.percentile(cpu, 50):.2f} max={cpu.max():.2f}")
        raise RuntimeError(info)


Drive = Driver
