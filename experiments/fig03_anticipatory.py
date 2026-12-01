"""Figure 3 (with the data of Figure 2): anticipatory responding — conditioned tolerance to
ethanol-induced hypothermia (Mansfield & Cunningham, 1980).

Each simulated day starts with a cue. The agent chooses between initiating a tolerance response
(heat production) and doing nothing; ethanol is injected one hour later (acquisition and
re-acquisition days) or not (pre-training and extinction days). Temperature is followed minute by
minute for 24 h; the value of each choice is the sum of drive reductions discounted per minute.

Temperature kernels, MDP and parameters are those of "Anticipatory Shivering 2.1.py" (authors' code).
The source-data table of the article agrees except for n = 4 (code: n = 2). With n = m = 2 the learning
curve matches the published Fig. 3C block by block; with the table's n = 4 it does not (reported as a
variant in the results). Parameters:
  ethanol(l)   = -1.963 exp(-0.3632 l/100) + 1.964 exp(-4.064 l/100)     (l in minutes)
  tolerance(l) = -15000 exp(-0.004705 l) + 15000 exp(-0.004704 l)
  setpoint 0, n = m = 2 (D = |h|), alpha = 0.2, per-minute discount 0.96, per-hour discount 0.66,
  softmax temperature 0.1; 24 pre-training, 24 acquisition, 12 extinction, 3 re-acquisition days.
The figure caption reports 500 simulated agents (the public script runs 1); we use 500.

Implementation detail reproduced from the code and reported: the discounted sum accumulated during
the first hour is not reset before the post-injection hours, so the value of the post-choice state
includes the first-hour drive reductions as well.
"""
from __future__ import annotations

import numpy as np

from hrrl import rng_for, save_json, figures_path, style, panel_label, OKABE_ITO

P = dict(alpha=0.2, gamma_min=0.96, gamma_hour=0.66, temperature=0.1, agents=500,
         days=dict(pretraining=24, acquisition=24, extinction=12, reacquisition=3))
MIN_PER_DAY = 24 * 60

# Mansfield & Cunningham (1980), change of temperature at 30/60/90/120 min, as digitised in the
# authors' script (blocks 1-8 of acquisition, first extinction block E1, first re-acquisition R1).
EXPERIMENT = np.array([
    [-1.17, -1.4375, -1.3275, -1.27], [-0.9145, -1.075, -0.9475, -0.985], [-0.71, -0.895, -0.695, -0.705],
    [-0.62, -0.8475, -0.74, -0.64], [-0.6285, -0.763, -0.5935, -0.453], [-0.547, -0.665, -0.525, -0.375],
    [-0.46, -0.512, -0.433, -0.236], [-0.37, -0.45, -0.37, -0.2], [0.29, 0.44, 0.55, 0.62],
    [-0.69, -0.83, -0.82, -0.56]])


def ethanol(lag):
    lag = np.asarray(lag, float)
    return np.where(lag >= 0, -1.963 * np.exp(-0.3632 * lag / 100) + 1.964 * np.exp(-4.064 * lag / 100), 0.0)


def tolerance(lag):
    lag = np.asarray(lag, float)
    return np.where(lag >= 0, -15000 * np.exp(-0.004705 * lag) + 15000 * np.exp(-0.004704 * lag), 0.0)


def day_trace(tolerant: bool, injected: bool):
    t = np.arange(MIN_PER_DAY)
    h = np.zeros(MIN_PER_DAY)
    if tolerant:
        h += tolerance(t)
    if injected:
        h += ethanol(t - 60)
    return h


def day_rewards(tolerant, injected, g, power=1.0):
    """(first-hour reward, reward credited to the post-choice state), as in the authors' code.
    power = n/m: 1 in the authors' code (n = m = 2); 2 in the source-data table (n = 4, m = 2)."""
    h = day_trace(tolerant, injected)
    D = np.abs(h) ** power
    prev = np.concatenate([[0.0], D[:-1]])
    dr = prev - D                                    # drive reduction per minute
    r1 = np.sum(g ** np.arange(60) * dr[:60])
    r2 = r1 + np.sum(g ** np.arange(MIN_PER_DAY - 60) * dr[60:])
    return r1, r2


def simulate(rng, power):
    g = P["gamma_min"]
    R = {(tol, inj): day_rewards(tol, inj, g, power) for tol in (True, False) for inj in (True, False)}
    phases = [("pretraining", False), ("acquisition", True), ("extinction", False), ("reacquisition", True)]
    n = P["agents"]
    Q0 = np.zeros((n, 2))            # state 0: action 0 = tolerance, action 1 = nothing
    Qs = np.zeros((n, 2))            # value of post-choice states 1 (after tolerance) and 2 (after nothing)
    p_tol = []
    labels = []
    rows = np.arange(n)
    for phase, inj in phases:
        for d in range(P["days"][phase]):
            z = Q0 / P["temperature"]
            z -= z.max(axis=1, keepdims=True)
            pr = np.exp(z)
            pr /= pr.sum(axis=1, keepdims=True)
            a = (rng.random(n) > pr[:, 0]).astype(int)        # 0 = tolerance
            p_tol.append(float(np.mean(a == 0)))
            labels.append(phase)
            r1 = np.where(a == 0, R[(True, inj)][0], R[(False, inj)][0])
            r2 = np.where(a == 0, R[(True, inj)][1], R[(False, inj)][1])
            Q0[rows, a] += P["alpha"] * (r1 + P["gamma_hour"] * Qs[rows, a] - Q0[rows, a])
            Qs[rows, a] += P["alpha"] * (r2 + P["gamma_hour"] * 0.0 - Qs[rows, a])
    p_tol = np.array(p_tol)
    nd = P["days"]
    acq0 = nd["pretraining"]
    ext0 = acq0 + nd["acquisition"]
    rea0 = ext0 + nd["extinction"]
    blocks = [p_tol[acq0 + 3 * b: acq0 + 3 * b + 3].mean() for b in range(8)]
    blocks += [p_tol[ext0: ext0 + 3].mean(), p_tol[rea0: rea0 + 3].mean()]
    sim = np.zeros((10, 4))
    for b in range(10):
        for k in range(1, 5):
            sim[b, k - 1] = blocks[b] * tolerance(60 + 30 * k) + (0.0 if b == 8 else ethanol(30 * k))
    corr = float(np.corrcoef(sim.ravel(), EXPERIMENT.ravel())[0, 1])
    rmse = float(np.sqrt(np.mean((sim - EXPERIMENT) ** 2)))
    return p_tol, blocks, sim, corr, rmse, R, (acq0, ext0, rea0)


def main():
    rng = rng_for("fig3")
    n = P["agents"]
    p_tol, blocks, sim, corr, rmse, R, (acq0, ext0, rea0) = simulate(rng, power=1.0)
    _, blocks_t, _, corr_t, rmse_t, _, _ = simulate(rng_for("fig3:table"), power=2.0)
    res = dict(params=P, p_tolerance_per_day=p_tol, p_tolerance_per_block=blocks,
               sim_temperature_blocks=sim, experiment_blocks=EXPERIMENT,
               corr_sim_vs_experiment=corr, rmse_sim_vs_experiment=rmse,
               rewards={f"tol={k[0]},eth={k[1]}": v for k, v in R.items()},
               variant_source_data_table_n4_m2=dict(p_tolerance_per_block=blocks_t, corr_sim_vs_experiment=corr_t,
                                                    rmse_sim_vs_experiment=rmse_t))
    save_json("fig03_anticipatory.json", res)

    plt = style()
    C = OKABE_ITO
    hours = np.arange(MIN_PER_DAY) / 60
    fig = plt.figure(figsize=(11, 6.4))
    gs = fig.add_gridspec(2, 3)
    traces = [("B", "inyección de etanol", day_trace(False, True), C["vermillion"]),
              ("D", "respuesta de tolerancia", day_trace(True, False), C["green"]),
              ("F", "tolerancia + etanol", day_trace(True, True), C["blue"])]
    for i, (lab, title, h, c) in enumerate(traces):
        a = fig.add_subplot(gs[0, i])
        a.plot(hours, h, color=c)
        a.axhline(0, color=C["grey"], ls="--", lw=0.8)
        for k in range(1, 5):
            a.axvline(1 + 0.5 * k, color=C["grey"], lw=0.5)
        a.set(xlabel="hora", ylabel="cambio de temperatura", title=title, ylim=(-1.6, 1.6), xlim=(0, 24))
        panel_label(a, lab)
    a = fig.add_subplot(gs[1, 0])
    a.plot(np.arange(1, len(p_tol) + 1), p_tol, color=C["black"])
    for s0, s1, lab in ((acq0, ext0, "acq."), (rea0, len(p_tol), "re-acq.")):
        a.axvspan(s0 + 0.5, s1 + 0.5, color=C["orange"], alpha=0.15, lw=0)
    a.set(xlabel="día (pre-entren. | adquisición | extinción | readq.)", ylabel="P(respuesta de tolerancia)",
          title=f"curva de aprendizaje ({n} agentes)", ylim=(-0.03, 1.03))
    panel_label(a, "C")
    a = fig.add_subplot(gs[1, 1:])
    x = np.arange(40)
    for b in range(10):
        a.plot(x[4 * b:4 * b + 4], sim[b], "o-", color=C["blue"], ms=3, label="modelo" if b == 0 else None)
        a.plot(x[4 * b:4 * b + 4], EXPERIMENT[b], "s--", color=C["black"], ms=3, alpha=0.6,
               label="Mansfield & Cunningham (1980)" if b == 0 else None)
    a.axhline(0, color=C["grey"], ls="--", lw=0.8)
    a.axvspan(31.5, 35.5, color=C["grey"], alpha=0.2, lw=0)
    a.set_xticks([1.5 + 4 * i for i in range(10)], [str(i + 1) for i in range(8)] + ["E1", "R1"])
    a.set(xlabel="bloque (3 días); temperatura a 30, 60, 90 y 120 min de la inyección",
          ylabel="cambio de temperatura", title=f"temperatura por bloque (r = {corr:.2f}, RMSE = {rmse:.2f} °C)")
    a.legend(frameon=False, loc="upper left")
    panel_label(a, "E")
    fig.suptitle("Figura 3: respuesta anticipatoria (tolerancia condicionada al etanol)", y=1.0)
    fig.tight_layout()
    fig.savefig(figures_path("fig3.png"))
    print("blocks", np.round(blocks, 2), "r", round(corr, 3), "rmse", round(rmse, 3))
    print("table variant (n=4, m=2) blocks", np.round(blocks_t, 2), "r", round(corr_t, 3))
    print("rewards", {k: tuple(round(x, 3) for x in v) for k, v in R.items()})


if __name__ == "__main__":
    main()
