"""Figure 10: over-eating of hyperpalatable food (Eq. 11: r = D(H) - D(H + K) + T).

Model-free TD(0) Q-learning in a one-state MDP. Parameters from the article's source-data table and the
authors' scripts ("Tasty or non-tasty.py", "Tasty vs non-tasty.py"), which disagree on two points:
  * learning rate: table 0.25; single-option script 0.7. The published Fig. 10C (peaks near 25 and 48
    over 400 trials) matches 0.25 and 400 trials, so we use the table value for both tasks.
  * setpoint: table 0; scripts -5. The published steady states (about 0 and 13) match -5, so we use the
    script value and report the table value as a variant. The published panel draws the setpoint at 0.
Parameters:
  food K = 4, metabolic expenditure 1 per trial (included in the drive reduction, as in the code:
  r = D(h) - D(h + o - 1)), setpoint -5, initial state -50, n = 4, m = 2 (quadratic drive),
  gamma = 0.8, softmax temperature 50, T = 100 for the hyperpalatable food.
  Single-option task: alpha = 0.25, 400 trials, 2000 runs per group.
  Concurrent-choice task: alpha = 0.25, 400 trials, 2000 runs.

Analytical cross-check (Materials and methods, Eq. S6): for n/m = 2 (quadratic drive), adding T
shifts the effective setpoint for that food by T/(2K). With K = 4, T = 100 the predicted shift of the
steady state between the two groups is 12.5 units. (The expenditure term cancels in the comparison:
the choice depends on D(h-1) - D(h+3) = -2K(h - H*) + const.) The simulated shift is compared below.
"""
from __future__ import annotations

import numpy as np

from hrrl import drive_reduction, rng_for, save_json, figures_path, style, panel_label, OKABE_ITO

P = dict(food=4.0, expenditure=1.0, setpoint=-5.0, h0=-50.0, n=4.0, m=2.0, gamma=0.8,
         temperature=50.0, T=100.0)


def run(rng, outcomes, palatability, alpha, trials, runs):
    """outcomes[a] = nutritional content of action a; palatability[a] = T bonus of action a."""
    outcomes = np.asarray(outcomes, float)
    palat = np.asarray(palatability, float)
    nA = len(outcomes)
    Q = np.zeros((runs, nA))
    h = np.full(runs, P["h0"])
    rows = np.arange(runs)
    log_h = np.zeros(trials)
    log_food = np.zeros(trials)
    log_choice = np.zeros((trials, nA))
    for t in range(trials):
        z = Q / P["temperature"]
        z -= z.max(axis=1, keepdims=True)
        pr = np.exp(z)
        pr /= pr.sum(axis=1, keepdims=True)
        a = (np.cumsum(pr, axis=1) < rng.random((runs, 1))).sum(axis=1)
        o = outcomes[a]
        r = drive_reduction(h, o - P["expenditure"], P["setpoint"], P["n"], P["m"]) + palat[a]
        Q[rows, a] += alpha * (r + P["gamma"] * Q.max(axis=1) - Q[rows, a])
        log_h[t] = h.mean()
        log_food[t] = o.mean()
        log_choice[t] = np.bincount(a, minlength=nA) / runs
        h = h + o - P["expenditure"]
    return dict(h=log_h, food=log_food, choice=log_choice)


def main():
    rng = rng_for("fig10")
    single = {name: run(rng, [P["food"], 0.0], [T, 0.0], alpha=0.25, trials=400, runs=2000)
              for name, T in (("normal", 0.0), ("hyperpalatable", P["T"]))}
    sp_code = P["setpoint"]
    P["setpoint"] = 0.0                       # variant: setpoint as printed in the source-data table
    table_sp = {name: run(rng_for(f"fig10:table:{name}"), [P["food"], 0.0], [T, 0.0], alpha=0.25, trials=400, runs=2000)
                for name, T in (("normal", 0.0), ("hyperpalatable", P["T"]))}
    P["setpoint"] = sp_code
    multi = run(rng, [P["food"], P["food"], 0.0], [P["T"], 0.0, 0.0], alpha=0.25, trials=400, runs=2000)

    def steady(x):
        return float(np.mean(x[-100:]))

    res = dict(params=P,
               single=dict({k: dict(steady_h=steady(v["h"]), peak_h=float(v["h"].max()),
                                    total_food_300=float(v["food"][:300].sum()), total_food_400=float(v["food"].sum()))
                            for k, v in single.items()}),
               variant_table_setpoint_0={k: dict(steady_h=steady(v["h"]), peak_h=float(v["h"].max()))
                                         for k, v in table_sp.items()},
               multi=dict(steady_h=steady(multi["h"]), p_hyper_last100=steady(multi["choice"][:, 0]),
                          p_normal_last100=steady(multi["choice"][:, 1]), p_nothing_last100=steady(multi["choice"][:, 2])),
               analytic_effective_setpoint_shift=P["T"] / (2 * P["food"]))
    res["simulated_shift"] = res["single"]["hyperpalatable"]["steady_h"] - res["single"]["normal"]["steady_h"]
    save_json("fig10_overeating.json", res)

    plt = style()
    C = OKABE_ITO
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.2))
    a = ax[0, 0]
    for k, c in (("normal", C["blue"]), ("hyperpalatable", C["vermillion"])):
        a.plot(single[k]["h"], color=c, label=f"{ {'normal': 'normal', 'hyperpalatable': 'hiperpalatable'}[k] } (estable {res['single'][k]['steady_h']:.1f})")
    a.axhline(P["setpoint"], color=C["grey"], ls="--", lw=0.8)
    a.set(xlabel="ensayo", ylabel="estado interno", title="opción única: estado interno")
    a.legend(frameon=False)
    panel_label(a, "C")
    a = ax[0, 1]
    for k, c in (("normal", C["blue"]), ("hyperpalatable", C["vermillion"])):
        a.plot(np.cumsum(single[k]["food"]), color=c, label={"normal": "normal", "hyperpalatable": "hiperpalatable"}[k])
    a.set(xlabel="ensayo", ylabel="comida consumida acumulada", title="opción única: consumo")
    a.legend(frameon=False)
    panel_label(a, "D")
    a = ax[1, 0]
    a.plot(multi["choice"][:, 0], color=C["vermillion"], label="hiperpalatable")
    a.plot(multi["choice"][:, 1], color=C["blue"], label="normal")
    a.plot(multi["choice"][:, 2], color=C["grey"], label="nada")
    a.set(xlabel="ensayo", ylabel="probabilidad de elección", title="elección concurrente: preferencia", ylim=(0, 1))
    a.legend(frameon=False)
    panel_label(a, "E")
    a = ax[1, 1]
    a.plot(multi["h"], color=C["black"])
    a.axhline(P["setpoint"], color=C["grey"], ls="--", lw=0.8)
    a.set(xlabel="ensayo", ylabel="estado interno", title=f"elección concurrente: estado interno (estable {res['multi']['steady_h']:.1f})")
    panel_label(a, "F")
    fig.suptitle("Figura 10: sobreingesta de comida hiperpalatable (T=100) vs normal (T=0)", y=1.0)
    fig.tight_layout()
    fig.savefig(figures_path("fig10.png"))
    print(res)


if __name__ == "__main__":
    main()
