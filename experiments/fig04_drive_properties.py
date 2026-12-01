"""Figure 4 / Eqs. 6-9: behavioural properties of the drive function, checked numerically.

For n > m > 1 and an internal state below the setpoint, with outcome K on dimension j:
  Eq. 6  dr/dk_j > 0                       (bigger doses are more rewarding, while below setpoint)
  Eq. 7  dr/d|h*_j - h_j| > 0              (deprivation increases reward)
  Eq. 8  dr/d|h*_i - h_i| > 0, i != j      (stated in the paper; see note)
  Eq. 9  d2r/dk_j^2 < 0                    (concavity -> risk aversion)

Note on Eq. 8. The paper describes it as an *inhibitory* effect of irrelevant drives but writes the
derivative with a positive sign. With the separable drive of Eq. 1, D = sum_i |h*_i - h_i|^(n/m),
the reward r = D(H) - D(H + K) does not depend on h_i for i != j at all (the i-th terms cancel), so
the derivative is exactly zero. We report this as a finding: Eq. 8 does not follow from Eq. 1 as
written; it needs a non-separable drive, e.g. the Euclidean-type form (sum_i |h*_i - h_i|^n)^(1/m)
(the form the authors' code PlotHomeoSpace.m uses for the two-dimensional schematic of Fig. 1). With
that form the derivative is negative, i.e. irrelevant deprivation *inhibits* reward, as the text says:
the sign printed in Eq. 8 is inconsistent with its own verbal statement. We check both forms.
"""
from __future__ import annotations

import numpy as np

from hrrl import rng_for, save_json


def D_separable(H, sp, n, m):
    return np.sum(np.abs(sp - H) ** (n / m), axis=-1)


def D_nonseparable(H, sp, n, m):
    return np.sum(np.abs(sp - H) ** n, axis=-1) ** (1 / m)


def check(Dfun, rng, n_samples=20000, eps=1e-5):
    res = {"eq6": 0, "eq7": 0, "eq8": 0, "eq8_zero": 0, "eq8_negative": 0, "eq9": 0}
    for _ in range(n_samples):
        n = rng.uniform(1.5, 6)
        m = rng.uniform(1.05, n - 0.05)           # n > m > 1
        sp = np.zeros(2)
        dev = rng.uniform(0.5, 30, 2)
        H = sp - dev                               # below setpoint on both dimensions
        k = rng.uniform(0.01, 0.9) * dev[0]        # outcome on dimension 0, no overshoot
        K = np.array([k, 0.0])
        r = lambda H_, K_: Dfun(H_, sp, n, m) - Dfun(H_ + K_, sp, n, m)
        d6 = (r(H, K + [eps, 0]) - r(H, K - [eps, 0])) / (2 * eps)
        d7 = (r(H - [eps, 0], K) - r(H + [eps, 0], K)) / (2 * eps)      # more deprivation on j
        d8 = (r(H - [0, eps], K) - r(H + [0, eps], K)) / (2 * eps)      # more deprivation on i != j
        e2 = 1e-3 * k
        d9 = (r(H, K + [e2, 0]) - 2 * r(H, K) + r(H, K - [e2, 0])) / e2 ** 2
        scale = max(1.0, abs(r(H, K)))
        res["eq6"] += d6 > 0
        res["eq7"] += d7 > 0
        res["eq8"] += d8 > 1e-6 * scale
        res["eq8_zero"] += abs(d8) <= 1e-6 * scale
        res["eq8_negative"] += d8 < -1e-6 * scale
        res["eq9"] += d9 < 0
    return {k: v / n_samples for k, v in res.items()}


def main():
    rng = rng_for("fig4")
    out = {"separable_Eq1": check(D_separable, rng), "nonseparable": check(D_nonseparable, rng)}
    save_json("fig04_drive_properties.json", out)
    for k, v in out.items():
        print(k, {kk: round(vv, 4) for kk, vv in v.items()})


if __name__ == "__main__":
    main()
