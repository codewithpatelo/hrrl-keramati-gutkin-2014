"""Figures 11 and 12: testable predictions.

Figure 11 (analytical):
  B. Reward as a function of outcome size for a slightly deprived agent: the drive-reduction reward
     (Eq. 2) is an inverted U that turns negative when the outcome overshoots the setpoint, whereas
     multiplicative (linear) models predict a monotone increase (Eq. 13 is its first-order term).
  C. Two sequences with the same net effect on the internal state: "reduce deviation first, then
     increase it" is preferred to the reverse order whenever gamma < 1, and they tie at gamma = 1.

Figure 12 (simulation). Parameters from the article's source-data table: outcome-learning rate 0.4,
transition-learning rate 0.2, softmax temperature 0.25, gamma = 1, m = 3, n = 4, setpoint 200, initial
state 0, 1 g of outcome = 50 units, effort cost ~3 per press. The table does not give the decay of the
internal state nor the trial duration, and the script is not in the authors' public repository; we use
4-s trials (as in the authors' other self-administration scripts) and a decay of 0.4 units per trial,
the value at which the steady response rates match the published Fig. 12C (about one press per 8 min
with 1 g, about 5 per 5 min with 0.125 g). Prediction under test: a transitory burst of responding
after the dose reduction in the homeostatic agent and none in the classical model, which presses
whenever the internal state is below the setpoint.
"""
from __future__ import annotations

import numpy as np

from hrrl import drive, drive_reduction, rng_for, save_json, figures_path, style, panel_label, OKABE_ITO

P12 = dict(big=50.0, small=6.25, loss_per_trial=0.4, setpoint=200.0, h0=0.0, n=4.0, m=3.0, cost=3.0,
           lr_outcome=0.4, temperature=0.25, trial_seconds=4, trials=1800, switch=900, agents=200)


def fig11():
    h, sp = -6.0, 0.0
    K = np.linspace(0, 14, 281)
    r_hrl = drive_reduction(h, K, sp, 4.0, 2.0)
    r_lin = -K * (-2 * (sp - h))            # first-order Taylor term of Eq. 13 for n/m = 2: K * dD/dh
    seq = {}
    for gamma in (0.5, 0.9, 0.99, 1.0):
        H0, k = -4.0, 4.0
        g_first = drive_reduction(H0, k, sp, 4, 2) + gamma * drive_reduction(H0 + k, -k, sp, 4, 2)
        b_first = drive_reduction(H0, -k, sp, 4, 2) + gamma * drive_reduction(H0 - k, k, sp, 4, 2)
        seq[str(gamma)] = dict(reduce_then_increase=float(g_first), increase_then_reduce=float(b_first))
    return dict(h=h, K=K, r_hrl=r_hrl, r_lin=r_lin, K_peak=float(K[np.argmax(r_hrl)]),
                K_zero_crossing=float(K[np.where(r_hrl[1:] < 0)[0][0] + 1]), sequences=seq)


def fig12(rng, model):
    """Model-based agent of the authors' self-administration scripts: value of pressing =
    D(h) - D(h + expected dose) - effort cost; nothing has value 0; values divided by max(1, max V)
    and passed through a softmax with temperature 0.25. The single-state transition model is trivially
    learned, so the transition-learning rate (0.2) and gamma play no role with a one-step look-ahead."""
    p = P12
    n = p["agents"]
    h = np.full(n, p["h0"])
    O = np.full(n, p["big"])          # pre-trained: expects the big dose
    press = np.zeros((p["trials"], n), bool)
    hs = np.zeros(p["trials"])
    h0 = np.zeros(p["trials"])
    for t in range(p["trials"]):
        dose = p["big"] if t < p["switch"] else p["small"]
        if model == "hrl":
            v = drive_reduction(h, O, p["setpoint"], p["n"], p["m"]) - p["cost"]
            z = v / np.maximum(1.0, v) / p["temperature"]
            pr = 1 / (1 + np.exp(-np.clip(z, -50, 50)))
            a = rng.random(n) < pr
        else:                          # classical negative feedback: correct whenever below setpoint
            a = h < p["setpoint"]
        press[t] = a
        if model == "hrl":
            O = np.where(a, O + p["lr_outcome"] * (dose - O), O)
        h = h + a * dose - p["loss_per_trial"]
        hs[t] = h.mean()
        h0[t] = h[0]
    return press, hs, h0, None


def burst_stats(press):
    p = P12
    per_bin = 5 * 60 // p["trial_seconds"]                           # 5-min bins, as in Fig. 12C
    rate = press.mean(axis=1).reshape(-1, per_bin).sum(axis=1)      # presses / 5 min, mean over agents
    sw = p["switch"] // per_bin
    # burst: presses in the 2 minutes that follow the first press with the small dose, per agent
    after = press[p["switch"]:]
    first = after.argmax(axis=0)
    win = 120 // p["trial_seconds"]
    burst = np.array([after[f:f + win, i].sum() for i, f in enumerate(first)])
    return dict(presses_in_2min_after_first_small_dose=float(burst.mean()),rate_hour1_per5min=float(rate[:sw].mean()),
                peak_first15min_hour2_per5min=float(rate[sw:sw + 3].max()),
                rate_last30min_hour2_per5min=float(rate[-6:].mean()),
                burst_ratio=float(rate[sw:sw + 3].max() / rate[-6:].mean())), rate


def main():
    rng = rng_for("fig11_12")
    f11 = fig11()
    out12 = {}
    sims = {}
    for model in ("hrl", "classical"):
        press, hs, h0, Olog = fig12(rng, model)
        stats, rate = burst_stats(press)
        out12[model] = stats
        sims[model] = (press, hs, h0, Olog, rate)
    save_json("fig11_12_predictions.json", dict(
        fig11=dict(h=f11["h"], K_peak=f11["K_peak"], K_zero_crossing=f11["K_zero_crossing"], sequences=f11["sequences"]),
        fig12_params=P12, fig12=out12))

    plt = style()
    C = OKABE_ITO
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    a = ax[0]
    a.plot(f11["K"], f11["r_hrl"], color=C["blue"], label="reducción del impulso (Ec. 2)")
    a.plot(f11["K"], f11["r_lin"], color=C["vermillion"], ls="--", label="lineal / multiplicativo")
    a.axhline(0, color=C["grey"], lw=0.8)
    a.axvline(-f11["h"], color=C["grey"], ls=":", lw=0.8)
    a.set(xlabel="tamaño del resultado K", ylabel="recompensa", title=f"privación {-f11['h']:g}: máximo en K={f11['K_peak']:.1f}",
          ylim=(-60, 80))
    a.legend(frameon=False)
    panel_label(a, "B")
    a = ax[1]
    gs = [float(g) for g in f11["sequences"]]
    a.plot(gs, [f11["sequences"][str(g)]["reduce_then_increase"] for g in gs], "o-", color=C["green"], label="primero reducir, luego aumentar")
    a.plot(gs, [f11["sequences"][str(g)]["increase_then_reduce"] for g in gs], "s-", color=C["vermillion"], label="primero aumentar, luego reducir")
    a.set(xlabel="factor de descuento γ", ylabel="recompensa descontada", title="mismo efecto neto, distinto orden")
    a.legend(frameon=False)
    panel_label(a, "C")
    fig.suptitle("Figura 11: predicciones (analíticas)", y=1.03)
    fig.tight_layout()
    fig.savefig(figures_path("fig11.png"))
    plt.close(fig)

    fig, ax = plt.subplots(3, 2, figsize=(9, 7.2))
    minutes = np.arange(P12["trials"]) * P12["trial_seconds"] / 60
    for col, model in enumerate(("hrl", "classical")):
        press, hs, h0, Olog, rate = sims[model]
        a = ax[0, col]
        a.plot(minutes, h0, color=C["black"], lw=0.8)
        a.axhline(P12["setpoint"], color=C["grey"], ls="--", lw=0.8)
        a.axvspan(60, 120, color=C["orange"], alpha=0.12, lw=0)
        a.set(ylabel="estado interno (agente 1)", title="RL homeostático" if model == "hrl" else "retroalimentación negativa clásica")
        a = ax[1, col]
        ev = minutes[press[:, 0]]
        a.eventplot(ev, colors=C["blue"], lineoffsets=0.5, linelengths=0.8)
        a.axvspan(60, 120, color=C["orange"], alpha=0.12, lw=0)
        a.set(ylabel="presiones (agente 1)", yticks=[], xlim=(50, 80), xlabel="tiempo (min), detalle del cambio de dosis")
        a = ax[2, col]
        a.plot(5 * np.arange(len(rate)) + 2.5, rate, "o-", color=C["blue"], ms=3)
        a.axvspan(60, 120, color=C["orange"], alpha=0.12, lw=0)
        a.set(xlabel="tiempo (min); sombreado: dosis chica", ylabel=f"presiones / 5 min ({P12['agents']} agentes)")
        for r in range(3):
            panel_label(ax[r, col], "ABC"[r] if col == 0 else "DEF"[r])
    fig.suptitle("Figura 12: ráfaga de respuestas tras reducir la dosis (1 g → 0,125 g)", y=1.0)
    fig.tight_layout()
    fig.savefig(figures_path("fig12.png"))
    print("fig11", {k: f11[k] for k in ("K_peak", "K_zero_crossing")}, f11["sequences"])
    print("fig12", out12)


if __name__ == "__main__":
    main()
