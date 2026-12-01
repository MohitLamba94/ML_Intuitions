"""
Figures for `ddpm_ddim_flow_score.md`, Part 4 (score unification).

  score_posterior_average.jpg   (section 4.4)
      Denoising score matching on a toy 2-D dataset. A noisy point z gets one
      "conditional" target per data point that could have produced it; the
      network can only learn their posterior-weighted average, which points
      at E[x0 | z]. Shown at a large and a small noise level.

  pf_ode_vs_sde.jpg             (section 4.5)
      (a) Adding noise spreads a density exactly as a deterministic outward
          drift  -1/2 g^2 grad log p  would.
      (b) Reverse SDE vs probability-flow ODE on a 1-D VP diffusion with an
          analytic (Gaussian-mixture) score: different trajectories, same
          density p_t at every time.
      (c) Final samples of both match the data density.

Everything is closed-form (no training).

Run:
    /Users/mohitl/Documents/miniconda3/envs/general/bin/python scripts/score_unification_plots.py
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE = "#2a78d6"
AQUA = "#1baf7a"
ORANGE = "#e8833a"
RED = "#d64545"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#dcdcd8"
SURFACE = "#fcfcfb"

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "..", "assets")


def _style(ax, equal=True):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_color(GRID)
    if equal:
        ax.set_aspect("equal")


# ---------------------------------------------------------------------------
# Figure 1: conditional targets vs their posterior average
# ---------------------------------------------------------------------------
DATA2D = np.array([[-1.6, 1.0], [-1.0, 1.6], [1.5, 1.3], [1.9, 0.5],
                   [0.2, -1.7], [-0.6, -1.3]])


def posterior_panel(ax, z, sigma, title):
    _style(ax)
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3)
    ax.set_xticks([]); ax.set_yticks([])

    d2 = ((DATA2D - z) ** 2).sum(-1)
    logw = -d2 / (2 * sigma ** 2)
    w = np.exp(logw - logw.max()); w /= w.sum()
    xhat = (w[:, None] * DATA2D).sum(0)

    # noise "reach": circle of radius sigma around z
    ax.add_patch(plt.Circle(z, sigma, color=BLUE, alpha=0.08, lw=0))
    ax.add_patch(plt.Circle(z, sigma, fill=False, color=BLUE, alpha=0.35, lw=1, ls="--"))

    for xi, wi in zip(DATA2D, w):
        ax.annotate("", xy=xi, xytext=z,
                    arrowprops=dict(arrowstyle="-|>", color=INK2,
                                    alpha=0.15 + 0.85 * wi, lw=0.6 + 3.0 * wi,
                                    shrinkA=4, shrinkB=6))
        off = (xi - z) / (np.linalg.norm(xi - z) + 1e-9) * 0.28
        ax.text(*(xi + off), f"{wi:.2f}", fontsize=8.5, color=INK2,
                ha="center", va="center")

    ax.scatter(DATA2D[:, 0], DATA2D[:, 1], color=INK, s=34, zorder=5,
               label="clean data points $x_0^{(i)}$")
    ax.annotate("", xy=xhat, xytext=z,
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.6,
                                shrinkA=3, shrinkB=0), zorder=6)
    ax.scatter(*xhat, marker="*", color=RED, s=170, zorder=7,
               label=r"average $\mathbb{E}[x_0\mid z]$")
    ax.scatter(*z, color=BLUE, s=60, zorder=8, edgecolors="white", lw=1.2,
               label="noisy point $z$")
    ax.set_title(title, fontsize=10.5, color=INK)


def fig_posterior_average():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    z = np.array([1.05, -0.45])
    posterior_panel(axes[0], z, 1.6,
                    "High noise ($\\sigma$ large): many points could explain $z$\n"
                    "→ average pulled toward the centre of the data (coarse guess)")
    posterior_panel(axes[1], z, 0.6,
                    "Low noise ($\\sigma$ small): only nearby points explain $z$\n"
                    "→ average snaps toward the closest point (fine guess)")
    h, l = axes[1].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h.insert(1, Line2D([0], [0], color=INK2, lw=1.6))
    l.insert(1, "per-sample target (width ∝ posterior weight)")
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path = os.path.join(ASSETS, "score_posterior_average.jpg")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("wrote", os.path.normpath(path))


# ---------------------------------------------------------------------------
# Figure 2: noise = outward drift; reverse SDE vs probability-flow ODE
# ---------------------------------------------------------------------------
MU1 = np.array([-1.5, 0.3, 1.7])
S1 = np.array([0.18, 0.15, 0.2])
W1 = np.array([0.3, 0.42, 0.28])
BMIN, BMAX = 0.1, 20.0          # continuous VP schedule (Song et al.)


def beta(t):
    return BMIN + t * (BMAX - BMIN)


def alpha(t):
    return np.exp(-0.5 * (BMIN * t + 0.5 * (BMAX - BMIN) * t ** 2))


def mixture(x, means, stds, w):
    x = np.asarray(x)[..., None]
    comp = w * np.exp(-(x - means) ** 2 / (2 * stds ** 2)) / np.sqrt(2 * np.pi * stds ** 2)
    p = comp.sum(-1)
    dp = (comp * (-(x - means) / stds ** 2)).sum(-1)
    return p, dp / (p + 1e-300)


def pt_and_score(x, t):
    a = alpha(t)
    std = np.sqrt(a ** 2 * S1 ** 2 + (1 - a ** 2))
    return mixture(x, a * MU1, std, W1)


def simulate(n, rng, stochastic, steps=1000, t_end=1e-3):
    ts = np.linspace(1.0, t_end, steps + 1)
    x = rng.normal(0, 1, n)
    traj = [x.copy()]
    for k in range(steps):
        t, h = ts[k], ts[k] - ts[k + 1]
        b = beta(t)
        _, s = pt_and_score(x, t)
        if stochastic:   # reverse SDE: drift f - g^2 s, plus fresh kicks
            x = x + h * (0.5 * b * x + b * s) + np.sqrt(b * h) * rng.normal(0, 1, n)
        else:            # probability-flow ODE: drift f - 1/2 g^2 s
            x = x + h * (0.5 * b * x + 0.5 * b * s)
        traj.append(x.copy())
    return ts, np.array(traj)


def fig_pf_ode_vs_sde():
    fig = plt.figure(figsize=(16, 4.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.75, 0.75], wspace=0.18)
    axA = fig.add_subplot(gs[0]); axB = fig.add_subplot(gs[1]); axC = fig.add_subplot(gs[2])

    # (a) noise spreads mass = outward drift
    _style(axA, equal=False)
    xs = np.linspace(-3, 3, 600)
    m, sd, w = np.array([-0.9, 1.0]), np.array([0.35, 0.45]), np.array([0.5, 0.5])
    p0, s0 = mixture(xs, m, sd, w)
    p1, _ = mixture(xs, m, np.sqrt(sd ** 2 + 0.25 ** 2), w)
    axA.fill_between(xs, p0, color=BLUE, alpha=0.25)
    axA.plot(xs, p0, color=BLUE, lw=2, label="density now")
    axA.plot(xs, p1, color=ORANGE, lw=2, ls="--", label="a moment later (after noise)")
    xq = np.linspace(-2.5, 2.5, 11)
    _, sq = mixture(xq, m, sd, w)
    vq = -0.5 * sq
    vq = np.sign(vq) * np.sqrt(np.abs(vq) / np.max(np.abs(vq))) * 0.42
    axA.quiver(xq, np.full_like(xq, -0.07), vq, np.zeros_like(vq), color=RED,
               angles="xy", scale_units="xy", scale=1, width=0.008,
               headwidth=3.5, headlength=4, headaxislength=3.5)
    axA.text(0, -0.15, r"equivalent velocity  $-\frac{1}{2}g^2\nabla_x\log p$" "\n"
             "(points downhill: mass leaks out of the peaks)",
             ha="center", va="top", fontsize=9, color=RED)
    axA.set_ylim(-0.3, max(p0) * 1.18); axA.set_xlim(-3, 3)
    axA.set_yticks([]); axA.set_xlabel("$x$", color=INK2)
    axA.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=1)
    axA.set_title("(a) Noise acts like an outward drift", fontsize=10.5, color=INK)

    # (b) heatmap of p_t with SDE and ODE trajectories
    _style(axB, equal=False)
    tg = np.linspace(1.0, 1e-3, 400)
    xg = np.linspace(-3.2, 3.2, 400)
    P = np.stack([pt_and_score(xg, t)[0] for t in tg], axis=1)
    P = P / P.max(axis=0, keepdims=True)
    axB.imshow(P, extent=[0, 1, xg[0], xg[-1]], origin="lower", aspect="auto",
               cmap="Blues", alpha=0.95)
    rng = np.random.default_rng(7)
    ts, tr_sde = simulate(7, rng, stochastic=True)
    rng = np.random.default_rng(7)
    _, tr_ode = simulate(7, rng, stochastic=False)
    prog = 1.0 - ts       # plot left=noise (t=1) to right=data (t=0)
    for i in range(tr_sde.shape[1]):
        axB.plot(prog, tr_sde[:, i], color=ORANGE, lw=0.8, alpha=0.9)
        axB.plot(prog, tr_ode[:, i], color=INK, lw=1.8)
    axB.plot([], [], color=INK, lw=1.8, label="probability-flow ODE (deterministic)")
    axB.plot([], [], color=ORANGE, lw=1.0, label="reverse SDE (DDPM-style, noisy)")
    axB.legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=8.5, loc="lower left")
    axB.set_xlim(0, 1); axB.set_ylim(xg[0], xg[-1])
    axB.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axB.set_xticklabels(["$t=1$\nnoise", "0.75", "0.5", "0.25", "$t=0$\ndata"])
    axB.set_ylabel("$x$", color=INK2)
    axB.set_title("(b) Same starting noise, two samplers: different paths,\n"
                  "but both stay inside the same shaded density $p_t$ at every time",
                  fontsize=10.5, color=INK)

    # (c) final histograms
    _style(axC, equal=False)
    rng = np.random.default_rng(1)
    _, big_sde = simulate(4000, rng, stochastic=True, steps=500)
    rng = np.random.default_rng(2)
    _, big_ode = simulate(4000, rng, stochastic=False, steps=500)
    bins = np.linspace(-3.2, 3.2, 70)
    axC.hist(big_sde[-1], bins=bins, orientation="horizontal", density=True,
             color=ORANGE, alpha=0.5, label="reverse SDE")
    axC.hist(big_ode[-1], bins=bins, orientation="horizontal", density=True,
             histtype="step", color=INK, lw=1.4, label="PF-ODE")
    pd, _ = mixture(xg, MU1, S1, W1)
    axC.plot(pd, xg, color=BLUE, lw=1.6, label="true data density")
    axC.set_ylim(xg[0], xg[-1]); axC.set_yticks([]); axC.set_xticks([])
    axC.legend(frameon=False, fontsize=8.5, loc="lower right")
    axC.set_title("(c) Final samples:\nsame distribution", fontsize=10.5, color=INK)

    fig.patch.set_facecolor(SURFACE)
    path = os.path.join(ASSETS, "pf_ode_vs_sde.jpg")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("wrote", os.path.normpath(path))


if __name__ == "__main__":
    fig_posterior_average()
    fig_pf_ode_vs_sde()
