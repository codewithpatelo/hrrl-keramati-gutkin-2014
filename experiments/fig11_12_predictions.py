"""Figures 11 and 12: testable predictions.

Figure 11 (analytical):
  B. Reward as a function of outcome size for a slightly deprived agent: the drive-reduction reward
     (Eq. 2) is an inverted U that turns negative when the outcome overshoots the setpoint, whereas
     multiplicative (linear) models predict a monotone increase (Eq. 13 is its first-order term).
  C. Two sequences with the same net effect on the internal state: "reduce deviation first, then
     increase it" is preferred to the reverse order whenever gamma < 1, and they tie at gamma = 1.

Figure 12 (simulation, RECONSTRUCTED): the article's source-data table and the corresponding script
are not in the authors' public repository, so the parameters below are ours. We follow the text:
lever presses deliver a big dose during the first hour and a dose 8 times smaller during the second
hour (1 g -> 0.125 g in the paper). The HRL agent learns the expected dose (orosensory estimate) and
presses when the predicted drive reduction exceeds a small effort cost; a classical negative-feedback
agent presses whenever the internal state is below the setpoint. Prediction under test: a transitory
burst of responding after the dose reduction in the HRL agent, and none in the classical model.
"""
from __future__ import annotations

import numpy as np

from hrrl import drive, drive_reduction, rng_for, save_json, figures_path, style, panel_label, OKABE_ITO

P12 = dict(big=1.0, small=0.125, loss_per_trial=0.02, setpoint=10.0, n=4.0, m=2.0, cost=0.01,
           lr_outcome=0.3, temperature=0.02, trial_seconds=4, trials=1800, switch=900, agents=200)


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
    p = P12
    n = p["agents"]
    h = np.full(n, p["setpoint"])
    O = np.full(n, p["big"])          # pre-trained: expects the big dose
    press = np.zeros((p["trials"], n), bool)
    hs = np.zeros(p["trials"])
    h0 = np.zeros(p["trials"])
    Olog = np.zeros(p["trials"])
    for t in range(p["trials"]):
        dose = p["big"] if t < p["switch"] else p["small"]
        if model == "hrl":
            v = drive_reduction(h, O, p["setpoint"], p["n"], p["m"]) - p["cost"]
        else:                          # classical negative feedback: correct when below setpoint
            v = (p["setpoint"] - h) - p["cost"]
        pr = 1 / (1 + np.exp(-np.clip(v / p["temperature"], -50, 50)))
        a = rng.random(n) < pr
        press[t] = a
        if model == "hrl":
            O = np.where(a, O + p["lr_outcome"] * (dose - O), O)
        h = h + a * dose - p["loss_per_trial"]
        hs[t] = h.mean()
        h0[t] = h[0]
        Olog[t] = O.mean()
    return press, hs, h0, Olog


def burst_stats(press):
    p = P12
    per_min = 60 // p["trial_seconds"]
    rate = press.mean(axis=1).reshape(-1, per_min).sum(axis=1)      # presses / min, mean over agents
    sw = p["switch"] // per_min
    return dict(rate_last10min_hour1=float(rate[sw - 10:sw].mean()),
                peak_rate_first10min_hour2=float(rate[sw:sw + 10].max()),
                rate_last20min_hour2=float(rate[-20:].mean()),
                burst_ratio=float(rate[sw:sw + 10].max() / rate[-20:].mean())), rate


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
        fig12_params_reconstructed=P12, fig12=out12))

    plt = style()
    C = OKABE_ITO
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    a = ax[0]
    a.plot(f11["K"], f11["r_hrl"], color=C["blue"], label="reducción de necesidad (Ec. 2)")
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
        a.set(ylabel="presiones (agente 1)", yticks=[], xlim=(50, 75), xlabel="tiempo (min), detalle del cambio de dosis")
        a = ax[2, col]
        a.plot(np.arange(len(rate)) + 0.5, rate, color=C["blue"])
        a.axvspan(60, 120, color=C["orange"], alpha=0.12, lw=0)
        a.set(xlabel="tiempo (min); sombreado: dosis chica", ylabel=f"presiones / min ({P12['agents']} agentes)")
        for r in range(3):
            panel_label(ax[r, col], "ABC"[r] if col == 0 else "DEF"[r])
    fig.suptitle("Figura 12 (parámetros reconstruidos): ráfaga de respuestas tras reducir la dosis", y=1.0)
    fig.tight_layout()
    fig.savefig(figures_path("fig12.png"))
    print("fig11", {k: f11[k] for k in ("K_peak", "K_zero_crossing")}, f11["sequences"])
    print("fig12", out12)


if __name__ == "__main__":
    main()
