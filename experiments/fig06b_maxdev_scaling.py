"""How does "the maximum deviation among all agents was 61" depend on the number of agents?

The text of Fig. 6 reports 1e5 agents and a maximum deviation of 61 over 1500 trials; the authors'
public script simulates 1e3 agents. A maximum over agents grows with the number of agents, so we
measure its distribution for 1e3 and 1e4 agents (several independent replicates) and 1e5 agents.
"""
from __future__ import annotations

import numpy as np

from hrrl import rng_for, save_json
from experiments.fig06_extreme_deviations import BASE, population


def main():
    out = {}
    for agents, reps in ((1_000, 30), (10_000, 6), (100_000, 2)):
        maxima = []
        for r in range(reps):
            rng = rng_for(f"fig6b:{agents}:{r}")
            _, _, mx = population(BASE, agents, 1500, rng, chunk=min(agents, 10000))
            maxima.append(mx)
        out[str(agents)] = dict(replicates=reps, maxima=maxima, median=float(np.median(maxima)),
                                min=int(min(maxima)), max=int(max(maxima)))
        print(agents, out[str(agents)], flush=True)
    save_json("fig06b_maxdev_scaling.json", out)


if __name__ == "__main__":
    main()
