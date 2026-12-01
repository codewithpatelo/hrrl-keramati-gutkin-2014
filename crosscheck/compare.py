"""Compare the outputs of the authors' original scripts (crosscheck/original_outputs, produced by
run_original.py) with ours (results/*.json). Writes results/crosscheck_original.json.

Both are Monte Carlo estimates from independent random streams, so differences are expected to be of
the order of the sampling error; we report each pair and, where useful, the difference in units of
the standard error of the difference.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ORIG = ROOT / "crosscheck" / "original_outputs"


def load(name):
    return json.loads((ROOT / "results" / name).read_text())


def main():
    out = {}
    if (ORIG / "fig5_risk.npz").exists():
        d = np.load(ORIG / "fig5_risk.npz")
        runs = 1                                      # the script already averages over runs
        ours = load("fig05_risk_aversion.json")["homeostatic"]
        p_o = float(d["exstate"][-50:, 1].mean() / runs)
        out["fig5"] = dict(p_risky_last50=dict(original=p_o, ours=ours["p_risky_last50"]),
                           h_mean_last50=dict(original=float(d["h"][-50:].mean() / runs), ours=ours["h_mean_last50"]))
    if (ORIG / "fig8_reinforcement.npz").exists():
        d = np.load(ORIG / "fig8_reinforcement.npz")
        ours = load("fig08_09_oral_fistula.json")["fig8"]
        T, animals = 1200, 100
        res = {}
        for g, s in (("oral", 1), ("fistula", 3)):
            sl = slice(s * T, (s + 1) * T)
            og = d["green"][sl].reshape(-1, 150).sum(1)
            oy = d["yellow"][sl].reshape(-1, 150).sum(1)
            mg, my = np.array(ours[g]["green_per5min"]), np.array(ours[g]["yellow_per5min"])
            # binomial-type SE of a 5-min count averaged over animals, for the difference of two runs
            se = np.sqrt(2 * 150 * np.clip(np.concatenate([og, oy]) / 150, 1e-3, 1) *
                         (1 - np.clip(np.concatenate([og, oy]) / 150, 0, 0.999)) / animals)
            diff = np.abs(np.concatenate([og - mg, oy - my]))
            res[g] = dict(green_original=og, green_ours=mg, yellow_original=oy, yellow_ours=my,
                          max_abs_diff=float(diff.max()), max_diff_in_SE=float((diff / se).max()),
                          final_h=dict(original=float(d["h"][sl][-1]), ours=ours[g]["final_h"]))
        out["fig8"] = res
    if (ORIG / "fig10_single.npz").exists():
        d = np.load(ORIG / "fig10_single.npz")
        ours = load("fig10_overeating.json")["single"]
        out["fig10_single"] = {
            k: dict(steady_original=float(d[f"h_{ko}"][-100:].mean()), steady_ours=ours[k]["steady_h"],
                    peak_original=float(d[f"h_{ko}"].max()), peak_ours=ours[k]["peak_h"],
                    food300_original=float(d[f"food_{ko}"][:300].sum()), food300_ours=ours[k]["total_food_300"])
            for k, ko in (("normal", "normal"), ("hyperpalatable", "tasty"))}
    if (ORIG / "fig10_multi.npz").exists():
        d = np.load(ORIG / "fig10_multi.npz")
        ours = load("fig10_overeating.json")["multi"]
        a = d["action"][-100:].mean(0)
        out["fig10_multi"] = dict(p_hyper=dict(original=float(a[0]), ours=ours["p_hyper_last100"]),
                                  p_normal=dict(original=float(a[1]), ours=ours["p_normal_last100"]),
                                  steady_h=dict(original=float(d["h"][-100:].mean()), ours=ours["steady_h"]))
    if (ORIG / "fig3_anticipatory.npz").exists():
        d = np.load(ORIG / "fig3_anticipatory.npz")
        ours = load("fig03_anticipatory.json")
        tol = (d["states"][:, :, 0] * d["actions"][:, :, 0]).mean(0)     # P(tolerance) per day
        acq0, ext0, rea0 = 24, 48, 60
        blocks = [tol[acq0 + 3 * b: acq0 + 3 * b + 3].mean() for b in range(8)]
        blocks += [tol[ext0: ext0 + 3].mean(), tol[rea0: rea0 + 3].mean()]
        out["fig3"] = dict(p_tolerance_blocks_original=blocks, p_tolerance_blocks_ours=ours["p_tolerance_per_block"],
                           max_abs_diff=float(np.max(np.abs(np.array(blocks) - np.array(ours["p_tolerance_per_block"])))))
    (ROOT / "results" / "crosscheck_original.json").write_text(
        json.dumps(out, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))
    print(json.dumps(out, indent=1, default=lambda o: np.round(o, 3).tolist() if hasattr(o, "tolist") else round(float(o), 3)))


if __name__ == "__main__":
    main()
