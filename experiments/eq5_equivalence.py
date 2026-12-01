"""Numerical verification of the central theorem (Eq. 5; Materials and methods, Eqs. S1-S5).

Claim: with reward r_t = D(H_t) - D(H_{t+1}) and gamma < 1, the policy that maximises the
sum of discounted rewards (SDR) is the one that minimises the sum of discounted drives (SDD).
The proof rests on the identity SDR = D(H_0) + (gamma - 1) * SDD (Eq. S5).

We check it three ways:
  1. Identity S5 on random trajectories that end at the setpoint (the paper's set P(H_0)),
     in 1-D and 3-D homeostatic spaces.
  2. Infinite-horizon stochastic MDP: the identity V_R = D(H_0) - (1 - gamma) V_D holds for
     every policy (not only trajectories that end at H*), so the optimal policies coincide.
     Verified with exact policy evaluation and value iteration.
  3. gamma = 1: the counter-example behind "Normative role of temporal discounting".
  4. Hyperbolic discounting. The article states that its results "hold for any form of temporal
     discounting (e.g., exponential, hyperbolic)". The identity S5 factors a constant ratio gamma between
     consecutive weights, which only exponential discounting has (as does potential-based shaping), so we
     test whether argmax SDR = argmin SDD survives f(t) = 1/(1 + k t).
"""
from __future__ import annotations

import numpy as np

from hrrl import drive, drive_nd, drive_reduction, rng_for, save_json, figures_path, style, panel_label, OKABE_ITO

N_M = (4.0, 3.0)  # (n, m) as in Fig. 6


def D(H, setpoint):
    # multi-dimensional drive, Eq. 1: m-th root of the sum of n-th powers
    return drive_nd(H, setpoint, *N_M)


def random_trajectory(rng, dim, setpoint):
    """Random walk with random step lengths that is forced to end exactly at the setpoint."""
    H = [rng.uniform(-30, 30, dim)]
    for _ in range(rng.integers(5, 80)):
        H.append(H[-1] + rng.normal(0, 4, dim))
    H.append(np.array(setpoint, float))
    return np.array(H)


def sdr_sdd(H, setpoint, gamma):
    d = D(H, setpoint)
    w = len(H) - 1
    disc = gamma ** np.arange(w)
    sdr = np.sum(disc * (d[:-1] - d[1:]))      # Eq. S2
    sdd = np.sum(disc * d[1:])                 # Eq. S1
    return sdr, sdd, d[0]


def part1(rng):
    out = {}
    scatter = None
    for dim in (1, 3):
        sp = np.zeros(dim)
        trajs = [random_trajectory(rng, dim, sp) for _ in range(5000)]
        for gamma in (0.0, 0.5, 0.9, 0.99):
            vals = np.array([sdr_sdd(H, sp, gamma) for H in trajs])
            sdr, sdd, d0 = vals.T
            err = np.abs(sdr - (d0 + (gamma - 1) * sdd)) / np.maximum(1, np.abs(sdr))
            out[f"dim{dim}_gamma{gamma}"] = float(err.max())
            if dim == 1 and gamma == 0.9:
                scatter = (sdr, d0 + (gamma - 1) * sdd)
    # argmax SDR == argmin SDD among many trajectories that share H_0
    agree = 0
    for _ in range(500):
        sp = np.zeros(2)
        H0 = rng.uniform(-30, 30, 2)
        cands = []
        for _ in range(50):
            H = random_trajectory(rng, 2, sp)
            H[0] = H0
            cands.append(sdr_sdd(H, sp, 0.9))
        c = np.array(cands)
        agree += int(np.argmax(c[:, 0]) == np.argmin(c[:, 1]))
    out["argmax_SDR_equals_argmin_SDD_fraction"] = agree / 500
    return out, scatter


def build_mdp(n_states=61, slip=0.2, drift=0.3):
    """1-D homeostatic space h in [-30, 30]; actions move -1, 0, +1. The intended move fails with
    probability `slip` (random move instead) and an independent metabolic drift of -1 happens with
    probability `drift`. Boundaries are reflecting (clipped)."""
    hs = np.arange(n_states) - n_states // 2
    moves = np.array([-1, 0, 1])
    P = np.zeros((3, n_states, n_states))
    for a, mv in enumerate(moves):
        for s in range(n_states):
            for eff, p_eff in [(mv, 1 - slip)] + [(m2, slip / 3) for m2 in moves]:
                for dr, p_dr in ((-1, drift), (0, 1 - drift)):
                    s2 = int(np.clip(s + eff + dr, 0, n_states - 1))
                    P[a, s, s2] += p_eff * p_dr
    return hs, P


def evaluate(P, pi, R, gamma):
    """Exact policy evaluation for stochastic policy pi[s, a] and reward R[a, s, s']."""
    n = P.shape[1]
    Ppi = np.einsum("sa,ast->st", pi, P)
    rpi = np.einsum("sa,ast,ast->s", pi, P, R)
    return np.linalg.solve(np.eye(n) - gamma * Ppi, rpi)


def value_iteration(P, R, gamma, maximise=True, tol=1e-12):
    n = P.shape[1]
    V = np.zeros(n)
    for _ in range(100000):
        Q = np.einsum("ast,ast->as", P, R + gamma * V[None, None, :])
        Vn = Q.max(0) if maximise else Q.min(0)
        if np.max(np.abs(Vn - V)) < tol:
            break
        V = Vn
    return V, (Q.argmax(0) if maximise else Q.argmin(0)), Q


def part2(rng):
    hs, P = build_mdp()
    d = drive(hs, 0.0, *N_M)
    Rrew = np.broadcast_to(d[None, :, None] - d[None, None, :], P.shape)   # r = D(H_t) - D(H_t+1)
    Rdev = np.broadcast_to(d[None, None, :], P.shape)                      # cost = D(H_t+1)
    out = {}
    for gamma in (0.0, 0.3, 0.6, 0.9, 0.95, 0.99):
        # identity for 200 random stochastic policies
        errs = []
        for _ in range(200):
            pi = rng.dirichlet(np.ones(3), size=len(hs))
            VR = evaluate(P, pi, Rrew, gamma)
            VD = evaluate(P, pi, Rdev, gamma)
            errs.append(np.max(np.abs(VR - (d - (1 - gamma) * VD))) / max(1, np.abs(VR).max()))
        VR, piR, QR = value_iteration(P, Rrew, gamma, True)
        VD, piD, QD = value_iteration(P, Rdev, gamma, False)
        # Ties (identical Q up to round-off) are compared through the Q-values, not the argmax index.
        same = np.all(np.isclose(QR.max(0), np.take_along_axis(QR, piD[None], 0)[0], rtol=1e-9, atol=1e-9))
        out[f"gamma{gamma}"] = {"identity_max_rel_err_random_policies": float(max(errs)),
                                "optimal_policies_identical": bool(same),
                                "identity_err_optimal": float(np.max(np.abs(VR - (d - (1 - gamma) * VD))))}
    return out


def part3():
    """gamma = 1: a direct path and a dangerous detour from H0 = 10 to H* = 0."""
    direct = np.arange(10, -1, -1, dtype=float)
    detour = np.concatenate([np.arange(10, 41), np.arange(39, -1, -1)]).astype(float)
    res = {}
    for gamma in (1.0, 0.9):
        for name, H in (("direct", direct), ("detour", detour)):
            sdr, sdd, d0 = sdr_sdd(H[:, None], np.zeros(1), gamma)
            res[f"{name}_gamma{gamma}"] = {"SDR": float(sdr), "SDD": float(sdd), "max_dev": float(np.abs(H).max())}
    return res, direct, detour


def part4(rng, k=1.0, sets=2000, per_set=20):
    """Same check as part 1 (argmax SDR == argmin SDD among trajectories sharing H_0 and ending at H*),
    with exponential weights gamma^t and with hyperbolic weights 1/(1 + k t)."""
    out = {}
    for name, f in (("exponential_0.9", lambda t: 0.9 ** t), (f"hyperbolic_k{k:g}", lambda t: 1.0 / (1.0 + k * t))):
        agree = 0
        for _ in range(sets):
            sp = np.zeros(1)
            H0 = rng.uniform(-30, 30, 1)
            vals = []
            for _ in range(per_set):
                H = random_trajectory(rng, 1, sp)
                H[0] = H0
                d = D(H, sp)
                w = f(np.arange(len(H) - 1))
                vals.append((np.sum(w * (d[:-1] - d[1:])), np.sum(w * d[1:])))
            v = np.array(vals)
            agree += int(np.argmax(v[:, 0]) == np.argmin(v[:, 1]))
        out[name] = agree / sets
    return out


def main():
    rng = rng_for("eq5")
    r1, scatter = part1(rng)
    r2 = part2(rng)
    r3, direct, detour = part3()
    r4 = part4(rng_for("eq5:hyperbolic"))
    save_json("eq5_equivalence.json", {"trajectory_identity_S5_max_rel_err": r1,
                                       "mdp_infinite_horizon": r2, "gamma1_counterexample": r3,
                                       "argmax_SDR_equals_argmin_SDD_by_discounting": r4})

    plt = style()
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    a = ax[0]
    a.plot(scatter[1], scatter[0], ".", ms=2, color=OKABE_ITO["blue"], alpha=0.5)
    lim = [min(scatter[0].min(), scatter[1].min()), max(scatter[0].max(), scatter[1].max())]
    a.plot(lim, lim, "-", color=OKABE_ITO["black"], lw=0.8)
    a.set(xlabel=r"$D(H_0)+(\gamma-1)\,\mathrm{SDD}$", ylabel="SDR",
          title=f"Ec. S5 en 5000 trayectorias (γ=0,9)\nerror relativo máx. {r1['dim1_gamma0.9']:.1e}")
    panel_label(a, "A")

    a = ax[1]
    gs = [0.0, 0.3, 0.6, 0.9, 0.95, 0.99]
    errs = [r2[f"gamma{g}"]["identity_max_rel_err_random_policies"] for g in gs]
    a.semilogy(gs, np.maximum(errs, 1e-17), "o-", color=OKABE_ITO["vermillion"])
    a.set(xlabel="factor de descuento γ", ylabel="error relativo máximo",
          title="MDP estocástico, 200 políticas al azar por γ\n" +
                ("políticas óptimas idénticas para todo γ" if all(r2[f"gamma{g}"]["optimal_policies_identical"] for g in gs)
                 else "las políticas óptimas DIFIEREN"))
    a.set_ylim(1e-17, 1e-8)
    panel_label(a, "B")

    a = ax[2]
    a.plot(direct, color=OKABE_ITO["green"], label="directa")
    a.plot(detour, color=OKABE_ITO["vermillion"], label="desvío")
    a.axhline(0, color=OKABE_ITO["grey"], ls="--", lw=0.8)
    t1d, t1x = r3["direct_gamma1.0"], r3["detour_gamma1.0"]
    t9d, t9x = r3["direct_gamma0.9"], r3["detour_gamma0.9"]
    a.set(xlabel="paso", ylabel="estado interno",
          title=f"γ=1: SDR {t1d['SDR']:.1f} vs {t1x['SDR']:.1f} (empate)\n"
                f"γ=0.9: SDR {t9d['SDR']:.1f} vs {t9x['SDR']:.1f}")
    a.legend(frameon=False)
    panel_label(a, "C")
    fig.tight_layout()
    fig.savefig(figures_path("eq5_equivalence.png"))
    print("S5 identity max rel err:", {k: f"{v:.1e}" if isinstance(v, float) and k.startswith('dim') else v for k, v in r1.items()})
    print("MDP:", {k: (f"{v['identity_max_rel_err_random_policies']:.1e}", v["optimal_policies_identical"]) for k, v in r2.items()})
    print("gamma=1 counterexample:", r3)
    print("agreement by discounting form:", r4)


if __name__ == "__main__":
    main()
