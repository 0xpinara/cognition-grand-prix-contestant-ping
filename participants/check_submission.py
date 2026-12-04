"""Smoke-test a trusted local policy with the judged worker protocol."""

import argparse
import asyncio
from pathlib import Path


def main() -> int:
    from simulation.grand_prix.submissions.isolation import PolicySmokeError, TrustedLocalSmokeRunner

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--entry-point", default="driver:drive")
    args = parser.parse_args()
    runner = TrustedLocalSmokeRunner(acknowledge_not_a_sandbox=True, source_only=True)
    try:
        asyncio.run(runner.smoke(args.source, args.weights, args.entry_point, timeout_s=15.0))
    except PolicySmokeError as error:
        parser.exit(1, f"{error}\n")
    print("Worker startup and preflight actions passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
