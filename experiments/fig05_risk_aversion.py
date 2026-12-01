"""Figure 5: risk aversion in a conditioned-place-preference task (Eq. 9: reward concave in dose).

Two compartments with equal expected energy input: the "certain" one gives 2 units every trial,
the "risky" one gives 8 units with probability 0.25. Every trial the agent stays or switches
compartment and spends 2 units, so the internal state stays near its initial value (= setpoint 0).
The outcome is that of the compartment the agent ends up in (Figure 5B MDP, authors' "CPP version.py").

Parameters from the authors' script, identical to the article's source-data table: alpha = 0.25,
gamma = 0.8, softmax temperature 10, n = 4, m = 2, setpoint 0, initial state 0, random initial
compartment. The public script runs a single agent for 30 trials; the published figure shows 300
trials, so we run 2000 agents for 300 trials.

Control (not in the paper): the same agent with a risk-neutral reward r = K - expenditure
(classical RL, no homeostatic drive) — it should show no preference.
"""
from __future__ import annotations

import numpy as np

from hrrl import drive_reduction, rng_for, save_json, figures_path, style, panel_label, OKABE_ITO

P = dict(small=2.0, risk=0.25, expenditure=2.0, setpoint=0.0, h0=0.0, n=4.0, m=2.0,
         alpha=0.25, gamma=0.8, temperature=10.0, agents=2000, trials=300)


def run(rng, homeostatic=True):
    n = P["agents"]
    big = P["small"] / P["risk"]
    # state 0 = certain compartment, 1 = risky; action 0 = stay, 1 = switch
    nxt = np.array([[0, 1], [1, 0]])
    Q = np.zeros((n, 2, 2))
    s = (rng.random(n) < 0.5).astype(int)
    h = np.full(n, P["h0"])
    rows = np.arange(n)
    in_risky = np.zeros(P["trials"])
    hs = np.zeros(P["trials"])
    hsd = np.zeros(P["trials"])
    for t in range(P["trials"]):
        in_risky[t] = s.mean()
        hs[t] = h.mean()
        hsd[t] = h.std()
        q = Q[rows, s]
        z = q / P["temperature"]
        z -= z.max(axis=1, keepdims=True)
        pr = np.exp(z)
        pr /= pr.sum(axis=1, keepdims=True)
        a = (rng.random(n) > pr[:, 0]).astype(int)
        s2 = nxt[s, a]
        o = np.where(s2 == 0, P["small"], np.where(rng.random(n) < P["risk"], big, 0.0))
        if homeostatic:
            r = drive_reduction(h, o - P["expenditure"], P["setpoint"], P["n"], P["m"])
        else:
            r = o - P["expenditure"]
        Q[rows, s, a] += P["alpha"] * (r + P["gamma"] * Q[rows, s2].max(axis=1) - Q[rows, s, a])
        h = h + o - P["expenditure"]
        s = s2
    return dict(in_risky=in_risky, h=hs, h_sd=hsd)


def main():
    rng = rng_for("fig5")
    hom = run(rng, True)
    neu = run(rng, False)
    res = dict(params=P,
               homeostatic=dict(p_risky_trial30=float(hom["in_risky"][29]),
                                p_risky_last50=float(hom["in_risky"][-50:].mean()),
                                h_mean_last50=float(hom["h"][-50:].mean()), h_sd_last50=float(hom["h_sd"][-50:].mean())),
               risk_neutral_control=dict(p_risky_trial30=float(neu["in_risky"][29]),
                                         p_risky_last50=float(neu["in_risky"][-50:].mean())))
    save_json("fig05_risk_aversion.json", res)
    plt = style()
    C = OKABE_ITO
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    t = np.arange(1, P["trials"] + 1)
    a = ax[0]
    a.plot(t, 1 - hom["in_risky"], color=C["blue"], label="compartimento seguro")
    a.plot(t, hom["in_risky"], color=C["vermillion"], label="compartimento riesgoso")
    a.plot(t, neu["in_risky"], color=C["grey"], ls=":", label="riesgoso, control neutral al riesgo")
    a.set(xlabel="ensayo", ylabel="probabilidad de estar en", ylim=(0, 1),
          title=f"preferencia de lugar ({P['agents']} agentes)")
    a.legend(frameon=False, fontsize=7)
    panel_label(a, "C")
    a = ax[1]
    a.plot(t, hom["h"], color=C["black"], label="media")
    a.fill_between(t, hom["h"] - hom["h_sd"], hom["h"] + hom["h_sd"], color=C["grey"], alpha=0.3, lw=0, label="±1 DE")
    a.axhline(0, color=C["grey"], ls="--", lw=0.8)
    a.set(xlabel="ensayo", ylabel="estado interno", title="estado interno")
    a.legend(frameon=False)
    panel_label(a, "D")
    fig.suptitle("Figura 5: aversión al riesgo (igual pago esperado, distinta varianza)", y=1.02)
    fig.tight_layout()
    fig.savefig(figures_path("fig5.png"))
    print(res)


if __name__ == "__main__":
    main()
