"""Core of homeostatic reinforcement learning (Keramati & Gutkin, 2014, eLife 3:e04811).

Equation numbers refer to the paper.
"""
from __future__ import annotations

import numpy as np


def drive(h, setpoint=0.0, n=4.0, m=3.0):
    """Eq. 1 for a one-dimensional internal state: D(h) = |h* - h|^(n/m). Works elementwise."""
    return np.abs(np.asarray(setpoint, float) - np.asarray(h, float)) ** (n / m)


def drive_nd(H, setpoint, n=4.0, m=3.0):
    """Eq. 1 in N dimensions (last axis): D(H) = (sum_i |h*_i - h_i|^n)^(1/m), the m-th root of a sum."""
    return np.sum(np.abs(np.asarray(setpoint, float) - np.asarray(H, float)) ** n, axis=-1) ** (1.0 / m)


def drive_reduction(h, k, setpoint=0.0, n=4.0, m=3.0):
    """Eq. 2: r(H_t, K_t) = D(H_t) - D(H_t + K_t)."""
    h = np.asarray(h, float)
    return drive(h, setpoint, n, m) - drive(h + k, setpoint, n, m)


def softmax_probs(values, temperature):
    """Boltzmann policy p(a) ∝ exp(Q(a)/temperature), stable along the last axis."""
    z = np.asarray(values, float) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def sample_softmax(rng, values, temperature):
    """Draw one action per row of `values` from the Boltzmann policy."""
    p = softmax_probs(values, temperature)
    u = rng.random(p.shape[:-1] + (1,))
    return (np.cumsum(p, axis=-1) < u).sum(axis=-1)


# Okabe & Ito (2008) colour-blind-safe palette.
OKABE_ITO = {
    "black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
    "grey": "#999999",
}


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.alpha": 0.25, "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "axes.prop_cycle": matplotlib.cycler(color=[OKABE_ITO[c] for c in
                                                     ("blue", "vermillion", "green", "orange",
                                                      "purple", "skyblue", "black")]),
    })
    return plt


def panel_label(ax, s):
    ax.text(-0.14, 1.06, s, transform=ax.transAxes, fontweight="bold", fontsize=11, va="bottom")
