"""Reproduce every figure and number of the replication.

    python run_all.py            # full run (~4 min on a laptop, no GPU)
    python run_all.py --quick    # Fig. 6 with 1e5 single-agent trials and 1e4 agents (~1 min)

Figures go to figures/, numbers to results/*.json.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

STEPS = [
    ("Eq. 5 / S1-S5  reward-deviation equivalence", ["experiments.eq5_equivalence"]),
    ("Fig. 3         anticipatory responding", ["experiments.fig03_anticipatory"]),
    ("Fig. 4 / Eq. 6-9 drive properties", ["experiments.fig04_drive_properties"]),
    ("Fig. 5         risk aversion", ["experiments.fig05_risk_aversion"]),
    ("Fig. 6 + S2-S7 avoiding extreme deviations", ["experiments.fig06_extreme_deviations"]),
    ("Fig. 6         max deviation vs number of agents", ["experiments.fig06b_maxdev_scaling"]),
    ("Fig. 8, 9      oral vs fistula, satiation", ["experiments.fig08_09_oral_fistula"]),
    ("Fig. 10        over-eating", ["experiments.fig10_overeating"]),
    ("Fig. 11, 12    predictions", ["experiments.fig11_12_predictions"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t_all = time.time()
    for label, mod in STEPS:
        if args.quick and mod[0].endswith("fig06b_maxdev_scaling"):
            print(f"-- skipping {label} in --quick mode")
            continue
        cmd = [sys.executable, "-m", *mod] + (["--quick"] if args.quick and mod[0].endswith("fig06_extreme_deviations") else [])
        print(f"== {label}", flush=True)
        t = time.time()
        subprocess.run(cmd, check=True)
        print(f"   done in {time.time() - t:.1f} s", flush=True)
    print(f"all done in {time.time() - t_all:.1f} s")


if __name__ == "__main__":
    main()
