"""Figures 8 and 9: reinforcement vs satiation (McFarland, 1969), orosensory approximation (Eq. 10).

Model-based agent (Figure 8—figure supplement 1) in a one-state MDP with actions
{nothing, green key, yellow key} (Figure 8—figure supplement 2). The agent learns, by exponential
averaging, the expected *sensed* outcome of each action, the transition function and the
non-homeostatic (effort) reward; it values each action with a one-step look-ahead and chooses by
softmax. The internal state evolves with the *actual* water received minus a constant loss.

Parameters and procedural details are those of the authors' scripts
("Reinforcement test.py", "Satiation test.py" in github.com/mehdiKeramati/HomeoRL), because the
source-data tables of the article were not retrievable here:
  water = 1, loss = 0.1 per trial (2 s), key-press cost = 10, setpoint = 50, initial state = 0,
  n = 4, m = 3, learning rates 0.04, softmax temperature 5 applied to values normalised by
  max(1, max_a V(a)), 100 animals, sessions of 40 min = 1200 trials, estimates initialised at 0.

Discrepancies between article and code, reproduced as in the code and reported in results:
  * Fig. 8 caption says "setpoint = 0"; the code uses setpoint = 50 (initial state 0).
  * Fig. 9 (satiation test) uses setpoint 48 for the all-oral group and 46 for the half-oral group.
    We run it as coded and, as a control, with a common setpoint of 50.
"""
from __future__ import annotations

import numpy as np

from hrrl import drive_reduction, rng_for, save_json, figures_path, style, panel_label, OKABE_ITO

P = dict(water=1.0, loss=0.1, cost=10.0, setpoint=50.0, h0=0.0, n=4.0, m=3.0,
         lr_outcome=0.04, lr_transition=0.04, lr_reward=0.04, temperature=5.0,
         animals=100, trials=1200)

# McFarland (1969) data as digitised in the authors' script (responses / 5 min).
EXPERIMENT = {
    "oral": {"green": [27, 14, 8.7, 2.4, 0.8, 0.7, 0.6, 0.5], "yellow": [17, 39, 37.5, 10.2, 6.3, 3, 1.5, 0.5]},
    "fistula": {"green": [22.5, 15.1, 11.7, 6.1, 2.9, 0.1, 0, 0], "yellow": [5, 2.2, 2.9, 1.8, 0.2, 0, 0, 0]},
}


class Animals:
    """A population of independent model-based agents, vectorised over animals."""

    def __init__(self, n_animals, n_actions, p, setpoint):
        self.p, self.sp = p, setpoint
        self.O = np.zeros((n_animals, n_actions))      # expected sensed outcome
        self.T = np.zeros((n_animals, n_actions))      # estimated P(s'=0 | s=0, a)
        self.N = np.zeros((n_animals, n_actions))      # expected non-homeostatic reward
        self.N[:, 1:] = -p["cost"]
        self.h = np.full(n_animals, p["h0"])

    def values(self):
        p = self.p
        r_h = drive_reduction(self.h, p["water"], self.sp, p["n"], p["m"])[:, None]
        return self.T * (r_h * self.O / p["water"] + self.N)

    def choose(self, rng):
        V = self.values()
        # authors' normalisation: divide by max(V0 or 1, max_a V(a))
        base = np.where(V[:, 0] == 0, 1.0, V[:, 0])
        vmax = np.maximum(base, V.max(axis=1))
        z = V / vmax[:, None] / self.p["temperature"]
        z -= z.max(axis=1, keepdims=True)
        pr = np.exp(z)
        pr /= pr.sum(axis=1, keepdims=True)
        u = rng.random((len(pr), 1))
        return (np.cumsum(pr, axis=1) < u).sum(axis=1)

    def step(self, rng, rewarded_action, sensed_fraction):
        p = self.p
        rows = np.arange(len(self.h))
        a = self.choose(rng)
        out = np.where(a == rewarded_action, p["water"], 0.0)
        sensed = out * sensed_fraction
        self.O[rows, a] += p["lr_outcome"] * (sensed - self.O[rows, a])
        self.T[rows, a] += p["lr_transition"] * (1.0 - self.T[rows, a])
        nonhomeo = np.where(a > 0, -p["cost"], 0.0)
        self.N[rows, a] += p["lr_reward"] * (nonhomeo - self.N[rows, a])
        self.h = self.h + out - p["loss"]
        return a, out


def session(an, rng, trials, rewarded_action, sensed_fraction, n_actions):
    log = dict(press=np.zeros((trials, n_actions)), h=np.zeros(trials),
               O=np.zeros((trials, n_actions)), water=np.zeros(trials))
    for t in range(trials):
        log["h"][t] = an.h.mean()
        log["O"][t] = an.O.mean(axis=0)
        a, out = an.step(rng, rewarded_action, sensed_fraction)
        log["press"][t] = np.bincount(a, minlength=n_actions) / len(a)
        log["water"][t] = out.mean()
    return log


def per5min(x, trials_per_bin=150):
    return x[: len(x) // trials_per_bin * trials_per_bin].reshape(-1, trials_per_bin, *x.shape[1:]).sum(axis=1)


def fig8(rng):
    p = P
    logs = {}
    for group, frac in (("oral", 1.0), ("fistula", 0.0)):
        an = Animals(p["animals"], 3, p, p["setpoint"])
        session(an, rng, p["trials"], rewarded_action=1, sensed_fraction=1.0, n_actions=3)  # pre-training: green
        an.h[:] = p["h0"]
        logs[group] = session(an, rng, p["trials"], rewarded_action=2, sensed_fraction=frac, n_actions=3)
    return logs


def fig9(rng, setpoints):
    p = P
    logs = {}
    for group, frac in (("oral", 1.0), ("half_oral", 0.5)):
        an = Animals(p["animals"], 2, p, setpoints[group])
        logs[group] = session(an, rng, p["trials"], rewarded_action=1, sensed_fraction=frac, n_actions=2)
        logs[group]["setpoint"] = setpoints[group]
    return logs


def summary9(logs):
    out = {}
    for g, L in logs.items():
        sp = L["setpoint"]
        reach = np.argmax(L["h"] >= sp - 1) if np.any(L["h"] >= sp - 1) else None
        out[g] = dict(setpoint=sp, total_water=float(L["water"].sum()), final_h=float(L["h"][-1]),
                      trial_within_1_of_setpoint=None if reach is None else int(reach),
                      minutes_to_setpoint=None if reach is None else float(reach * 2 / 60))
    return out


def main():
    rng = rng_for("fig8_9")
    L8 = fig8(rng)
    L9_code = fig9(rng, {"oral": 48.0, "half_oral": 46.0})
    L9_equal = fig9(rng, {"oral": 50.0, "half_oral": 50.0})

    res = {"params": P, "fig8": {}, "fig9_as_coded": summary9(L9_code), "fig9_equal_setpoint": summary9(L9_equal)}
    for g, L in L8.items():
        b = per5min(L["press"])
        res["fig8"][g] = dict(green_per5min=b[:, 1], yellow_per5min=b[:, 2],
                              yellow_peak_bin_min=int((np.argmax(b[:, 2]) + 1) * 5),
                              final_h=float(L["h"][-1]), O_green_end=float(L["O"][-1, 1]),
                              O_yellow_end=float(L["O"][-1, 2]))
    save_json("fig08_09_oral_fistula.json", res)

    plt = style()
    minutes = np.arange(P["trials"]) * 2 / 60
    bins = np.arange(5, 41, 5)
    C = OKABE_ITO
    fig, ax = plt.subplots(3, 2, figsize=(9, 8.4))
    for col, g in enumerate(("oral", "fistula")):
        L = L8[g]
        b = per5min(L["press"])
        a = ax[0, col]
        a.plot(bins, b[:, 1], "o-", color=C["green"], label="tecla verde (modelo)")
        a.plot(bins, b[:, 2], "o-", color=C["orange"], label="tecla amarilla (modelo)")
        a.plot(bins, EXPERIMENT[g]["green"], "s--", color=C["green"], alpha=0.5, ms=4, label="tecla verde (McFarland)")
        a.plot(bins, EXPERIMENT[g]["yellow"], "s--", color=C["orange"], alpha=0.5, ms=4, label="tecla amarilla (McFarland)")
        a.set(xlabel="tiempo (min)", ylabel="respuestas / 5 min", title={"oral": "grupo oral", "fistula": "grupo fístula"}[g], ylim=(0, 45))
        if col == 0:
            a.legend(frameon=False, fontsize=7)
        panel_label(a, "AB"[col])
        a = ax[1, col]
        a.plot(minutes, L["O"][:, 1], color=C["green"], label="tecla verde")
        a.plot(minutes, L["O"][:, 2], color=C["orange"], label="tecla amarilla")
        a.set(xlabel="tiempo (min)", ylabel="agua sensada esperada", ylim=(-0.05, 1.05))
        a.legend(frameon=False)
        panel_label(a, "CD"[col])
        a = ax[2, col]
        a.plot(minutes, L["h"], color=C["black"])
        a.axhline(P["setpoint"], color=C["grey"], ls="--", lw=0.8)
        a.set(xlabel="tiempo (min)", ylabel="estado interno", ylim=(-10, 60))
        panel_label(a, "EF"[col])
    fig.suptitle("Figura 8: agua oral vs intragástrica (fístula), fase de prueba (100 agentes)", y=1.0)
    fig.tight_layout()
    fig.savefig(figures_path("fig8.png"))
    plt.close(fig)

    for tag, L9 in (("as_coded", L9_code), ("equal_setpoint", L9_equal)):
        fig, ax = plt.subplots(3, 2, figsize=(9, 8.4))
        for col, g in enumerate(("oral", "half_oral")):
            L = L9[g]
            b = per5min(L["press"])
            ax[0, col].plot(bins, b[:, 1], "o-", color=C["blue"])
            ax[0, col].set(xlabel="tiempo (min)", ylabel="respuestas / 5 min", ylim=(0, 45),
                           title=f"{ {'oral': 'oral', 'half_oral': 'mitad oral'}[g] } (equilibrio {L['setpoint']:g}); agua bebida {L['water'].sum():.1f}")
            ax[1, col].plot(minutes, L["O"][:, 1], color=C["blue"])
            ax[1, col].set(xlabel="tiempo (min)", ylabel="agua sensada esperada", ylim=(-0.05, 1.05))
            ax[2, col].plot(minutes, L["h"], color=C["black"])
            ax[2, col].axhline(L["setpoint"], color=C["grey"], ls="--", lw=0.8)
            ax[2, col].set(xlabel="tiempo (min)", ylabel="estado interno", ylim=(-10, 60))
            for r in range(3):
                panel_label(ax[r, col], "ACEBDF"[col * 3 + r])
        fig.suptitle(f"Figura 9: prueba de saciedad ({'puntos de equilibrio del código de los autores: 48 / 46' if tag == 'as_coded' else 'control: punto de equilibrio común 50'})", y=1.0)
        fig.tight_layout()
        fig.savefig(figures_path(f"fig9_{tag}.png"))
        plt.close(fig)

    for g in ("oral", "fistula"):
        r = res["fig8"][g]
        print(g, "green/5min", np.round(r["green_per5min"], 1), "yellow/5min", np.round(r["yellow_per5min"], 1), "h_end", round(r["final_h"], 1))
    print("fig9 as coded:", res["fig9_as_coded"])
    print("fig9 equal sp:", res["fig9_equal_setpoint"])


if __name__ == "__main__":
    main()
