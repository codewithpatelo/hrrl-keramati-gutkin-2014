"""Figure 6 and Figure 6—figure supplements 2-7: "Stepping back from the brink".

One-dimensional homeostatic space, setpoint 0. In every trial the agent increases or decreases its
internal state by one unit (Figure 6—figure supplement 1). Model-free Q-learning on (internal state,
action) with reward = drive reduction (Eq. 2) and softmax action selection.

Parameters (Fig. 6—figure supplement 2 caption and the authors' main.m / multipleParticles.m):
alpha = 0.4, gamma = 0.9, beta = 0.05 (inverse temperature: p ∝ exp(beta * Q)), n = 4, m = 3,
initial internal state 30. Single agent: 1e6 trials. Population: 1e5 agents x 1500 trials
(the text says 1e5; the authors' public script uses 1e3).

Claims checked:
  * a single agent never visits deviations larger than 40 in 1e6 trials (Fig. 6A);
  * across 1e5 agents the mean converges to the setpoint and the SD to a steady level (Fig. 6C, D);
  * the maximum deviation over all agents and trials was 61;
  * the property survives the parameter changes of supplements 3-7.
"""
from __future__ import annotations

import argparse

import numpy as np

from hrrl import drive, rng_for, save_json, figures_path, style, panel_label, OKABE_ITO

BASE = dict(alpha=0.4, gamma=0.9, beta=0.05, n=4.0, m=3.0, x0=30)
VARIANTS = {
    "fig6": dict(BASE),
    "supp3_x0_0": dict(BASE, x0=0),
    "supp4_beta0.03": dict(BASE, x0=0, beta=0.03),
    "supp5_m1_n1": dict(BASE, x0=0, n=1.0, m=1.0),
    "supp6_gamma0": dict(BASE, x0=0, gamma=0.0),
    "supp7_gamma1": dict(BASE, x0=0, gamma=1.0),
}


def single_agent(p, trials, rng):
    """Exact transcription of the update rule of Fig. 6 for one agent (scalar loop)."""
    off = trials + 5
    Q = np.zeros((2 * off + 1, 2))          # column 0: decrease, column 1: increase
    visits = np.zeros(2 * off + 1, np.int64)
    x = p["x0"]
    a_pow = p["n"] / p["m"]
    u = rng.random(trials)
    alpha, gamma, beta = p["alpha"], p["gamma"], p["beta"]
    for t in range(trials):
        i = x + off
        visits[i] += 1
        q0, q1 = Q[i]
        p_dec = 1.0 / (1.0 + np.exp(beta * (q1 - q0)))
        if u[t] <= p_dec:
            a, ai = -1, 0
        else:
            a, ai = 1, 1
        r = abs(x) ** a_pow - abs(x + a) ** a_pow
        j = i + a
        Q[i, ai] += alpha * (r + gamma * max(Q[j, 0], Q[j, 1]) - Q[i, ai])
        x += a
    return Q, visits, off


def population(p, agents, trials, rng, chunk=10000, half_width=400):
    """Vectorised over agents. Q tables are stored on [-half_width, half_width]; an assertion
    guarantees no agent leaves that window (so the truncation is exact)."""
    a_pow = p["n"] / p["m"]
    alpha, gamma, beta = p["alpha"], p["gamma"], p["beta"]
    mean = np.zeros(trials)
    sq = np.zeros(trials)
    max_dev = 0
    for start in range(0, agents, chunk):
        na = min(chunk, agents - start)
        Q = np.zeros((na, 2 * half_width + 1, 2))
        x = np.full(na, p["x0"], np.int64)
        rows = np.arange(na)
        for t in range(trials):
            mean[t] += x.sum()
            sq[t] += (x.astype(float) ** 2).sum()
            i = x + half_width
            q = Q[rows, i]
            p_dec = 1.0 / (1.0 + np.exp(np.clip(beta * (q[:, 1] - q[:, 0]), -700, 700)))
            dec = rng.random(na) <= p_dec
            a = np.where(dec, -1, 1)
            ai = np.where(dec, 0, 1)
            r = np.abs(x) ** a_pow - np.abs(x + a) ** a_pow
            j = i + a
            target = r + gamma * Q[rows, j].max(axis=1)
            Q[rows, i, ai] += alpha * (target - Q[rows, i, ai])
            x = x + a
            max_dev = max(max_dev, int(np.abs(x).max()))
            if max_dev >= half_width - 1:
                raise RuntimeError("agent left the stored window; increase half_width")
    mean /= agents
    sd = np.sqrt(np.maximum(sq / agents - mean ** 2, 0) * agents / (agents - 1))
    return mean, sd, max_dev


def run(name, p, single_trials, agents, pop_trials):
    rng = rng_for(f"fig6:{name}")
    Q, visits, off = single_agent(p, single_trials, rng)
    xs = np.arange(-off, off + 1)
    visited = xs[visits > 0]
    mean, sd, max_dev = population(p, agents, pop_trials, rng)
    res = dict(params=p, single_trials=single_trials, agents=agents, pop_trials=pop_trials,
               single_min_state=int(visited.min()), single_max_state=int(visited.max()),
               single_max_abs_deviation=int(np.abs(visited).max()),
               pop_max_abs_deviation=max_dev,
               pop_mean_last100=float(mean[-100:].mean()), pop_sd_last100=float(sd[-100:].mean()),
               pop_mean_trial1500=float(mean[-1]), pop_sd_trial1500=float(sd[-1]))
    w = 60
    sl = slice(off - w, off + w + 1)
    arrays = dict(xs=xs[sl], visits=visits[sl], Q=Q[sl], mean=mean, sd=sd)
    return res, arrays


def plot(name, p, res, arr, title):
    plt = style()
    fig, ax = plt.subplots(2, 3, figsize=(11, 5.6))
    ax = ax.ravel()
    xs = arr["xs"]
    ax[0].bar(xs, arr["visits"], width=1.0, color=OKABE_ITO["blue"])
    ax[0].set(xlabel="estado interno", ylabel="número de visitas",
              title=f"visitas en {res['single_trials']:.0e} ensayos (máx. |desvío| = {res['single_max_abs_deviation']})")
    ax[1].plot(xs, drive(xs, 0, p["n"], p["m"]), color=OKABE_ITO["black"])
    ax[1].set(xlabel="estado interno", ylabel="impulso D(h)", title=f"impulso (drive), n={p['n']:g}, m={p['m']:g}")
    ax[2].plot(xs, arr["Q"][:, 0], color=OKABE_ITO["vermillion"], label="disminuir")
    ax[2].plot(xs, arr["Q"][:, 1], color=OKABE_ITO["blue"], label="aumentar")
    ax[2].set(xlabel="estado interno", ylabel="valor Q", title="función de valor (un agente)")
    ax[2].legend(frameon=False)
    pr = 1 / (1 + np.exp(p["beta"] * (arr["Q"][:, 1] - arr["Q"][:, 0])))
    ax[3].plot(xs, pr, color=OKABE_ITO["vermillion"], label="disminuir")
    ax[3].plot(xs, 1 - pr, color=OKABE_ITO["blue"], label="aumentar")
    ax[3].set(xlabel="estado interno", ylabel="probabilidad de elección", title="preferencias", ylim=(0, 1))
    ax[3].legend(frameon=False)
    ax[4].plot(np.arange(1, len(arr["mean"]) + 1), arr["mean"], color=OKABE_ITO["black"])
    ax[4].axhline(0, color=OKABE_ITO["grey"], ls="--", lw=0.8)
    ax[4].set(xlabel="ensayo", ylabel="estado interno medio",
              title=f"media de {res['agents']:.0e} agentes (últimos 100: {res['pop_mean_last100']:.2f})")
    ax[5].plot(np.arange(1, len(arr["sd"]) + 1), arr["sd"], color=OKABE_ITO["black"])
    ax[5].set(xlabel="ensayo", ylabel="DE del estado interno",
              title=f"DE (últimos 100: {res['pop_sd_last100']:.2f}); máx. |desvío| = {res['pop_max_abs_deviation']}")
    for k, a in enumerate(ax):
        panel_label(a, "ABCDEF"[k])
    fig.suptitle(title, y=1.01)
    fig.tight_layout()
    fig.savefig(figures_path(f"{name}.png"))
    plt.close(fig)


TITLES = {
    "fig6": "Figura 6 (+ suplemento 2): inicio en 30, α=0,4, β=0,05, γ=0,9, n=4, m=3",
    "supp3_x0_0": "Figura 6, suplemento 3: estado inicial 0",
    "supp4_beta0.03": "Figura 6, suplemento 4: estado inicial 0, β=0,03",
    "supp5_m1_n1": "Figura 6, suplemento 5: estado inicial 0, m=n=1",
    "supp6_gamma0": "Figura 6, suplemento 6: estado inicial 0, γ=0",
    "supp7_gamma1": "Figura 6, suplemento 7: estado inicial 0, γ=1",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1e5 single-agent trials, 1e4 agents")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    single, agents = (100_000, 10_000) if args.quick else (1_000_000, 100_000)
    summary = {}
    for name, p in VARIANTS.items():
        if args.only and name != args.only:
            continue
        res, arr = run(name, p, single, agents, 1500)
        plot(name, p, res, arr, TITLES[name])
        summary[name] = res
        print(f"{name:16s} single max|dev|={res['single_max_abs_deviation']:3d}  "
              f"pop max|dev|={res['pop_max_abs_deviation']:3d}  mean_end={res['pop_mean_last100']:+.2f}  "
              f"sd_end={res['pop_sd_last100']:.2f}", flush=True)
    save_json("fig06_extreme_deviations.json" if not args.quick else "fig06_extreme_deviations_quick.json", summary)


if __name__ == "__main__":
    main()
