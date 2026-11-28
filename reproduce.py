"""Regenerate every Project 1 result used in the presentation.

Usage: python reproduce.py [--output results]
"""

import argparse
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    output = str(parser.parse_args().output.resolve())
    steps = [
        ("P/A/F model, required evaluation and case studies", ["project1_disaggregation.py", "--output", output]),
        ("Published-data validation", ["validate_project1.py", "--output", output]),
        ("Presentation charts", ["plot_results.py", output]),
        ("Consistency check", ["check_project1_results.py", output]),
    ]
    for name, args in steps:
        print(f"== {name}", flush=True)
        start = time.time()
        subprocess.run([sys.executable, str(ROOT / args[0]), *args[1:]], cwd=ROOT, check=True,
                       stdout=None if args[0].startswith("check") else subprocess.DEVNULL)
        print(f"   done in {time.time() - start:.0f} s", flush=True)
    print(f"Results are in {output}")


if __name__ == "__main__":
    main()
