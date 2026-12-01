"""
DDIM figures for `ddpm_ddim_flow_score.md`, Part 3.

  ddim_samplers.jpg
      2-D toy (two-moons made of a fine Gaussian mixture, so the score is exact,
      i.e. a "perfectly trained" epsilon network). Same network, four samplers:
        (a) DDPM ancestral, 1000 steps            - the reference
        (b) DDPM mean with the noise switched off - over-shrinks onto the spine
        (c) DDIM (eta=0), 1000 steps              - deterministic, right distribution
        (d) DDIM (eta=0), 20 steps                - still good with 50x fewer calls
  ddim_step.jpg
      One 10-step DDIM trajectory: at every step the predicted clean image x0_hat
      (stars), then the re-noised next point. x0_hat sharpens as noise drops.

Run:
    /Users/mohitl/Documents/miniconda3/envs/general/bin/python scripts/ddim_plots.py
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

STEP_SEED = 6
HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "..", "assets")

# two moons as a fine Gaussian mixture (analytic score)
th = np.linspace(0, np.pi, 30)
M1 = np.stack([np.cos(th), np.sin(th)], 1)
M2 = np.stack([1 - np.cos(th), 0.5 - np.sin(th)], 1)
MU = np.concatenate([M1, M2]) - np.array([0.5, 0.25])
MU = MU / 0.75
SD = 0.06
K = len(MU)

T = 1000
BETA = np.linspace(1e-4, 0.02, T)
ALPHA = 1 - BETA
ABAR = np.cumprod(ALPHA)


def score(x, ab):
    m = np.sqrt(ab) * MU
    var = ab * SD ** 2 + (1 - ab)
    d2 = ((x[:, None, :] - m[None]) ** 2).sum(-1)
    logw = -d2 / (2 * var)
    logw -= logw.max(1, keepdims=True)
    w = np.exp(logw); w /= w.sum(1, keepdims=True)
    return (w[..., None] * (m[None] - x[:, None, :])).sum(1) / var


def eps_hat(x, ab):
    return -np.sqrt(1 - ab) * score(x, ab)


def sample_generalized(n, steps, eta, rng, record=False):
    """DDIM-family sampler on a sub-sequence of timesteps (eta=0 DDIM, eta=1 DDPM-like)."""
    ts = np.linspace(T - 1, 0, steps).round().astype(int)
    x = rng.normal(0, 1, (n, 2))
    rec = [(x.copy(), None)]
    for i, t in enumerate(ts):
        ab_t = ABAR[t]
        ab_s = ABAR[ts[i + 1]] if i + 1 < len(ts) else 1.0
        e = eps_hat(x, ab_t)
        x0 = (x - np.sqrt(1 - ab_t) * e) / np.sqrt(ab_t)
        sig = eta * np.sqrt((1 - ab_s) / (1 - ab_t)) * np.sqrt(1 - ab_t / ab_s)
        x = np.sqrt(ab_s) * x0 + np.sqrt(np.maximum(1 - ab_s - sig ** 2, 0)) * e \
            + sig * rng.normal(0, 1, x.shape)
        rec.append((x.copy(), x0.copy()))
    return (x, rec) if record else x


def sample_ddpm(n, rng, noise=True):
    x = rng.normal(0, 1, (n, 2))
    for t in range(T - 1, -1, -1):
        s = score(x, ABAR[t])
        x = (x + BETA[t] * s) / np.sqrt(ALPHA[t])
        if noise and t > 0:
            x = x + np.sqrt(BETA[t]) * rng.normal(0, 1, x.shape)
    return x


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_xlim(-2.3, 2.3); ax.set_ylim(-1.7, 1.7)


def data_bg(ax):
    rng = np.random.default_rng(0)
    idx = rng.integers(0, K, 3000)
    d = MU[idx] + SD * rng.normal(0, 1, (3000, 2))
    ax.scatter(d[:, 0], d[:, 1], s=2, color=GRID, zorder=1)


def fig_samplers():
    n = 1500
    panels = [
        ("(a) DDPM ancestral, 1000 steps\n(reference)", sample_ddpm(n, np.random.default_rng(1)), BLUE),
        ("(b) DDPM mean, noise switched off\n1000 steps: collapses onto a few points", sample_ddpm(n, np.random.default_rng(1), noise=False), RED),
        ("(c) DDIM ($\\eta=0$), 1000 steps\ndeterministic, yet the right distribution", sample_generalized(n, 1000, 0.0, np.random.default_rng(1)), AQUA),
        ("(d) DDIM ($\\eta=0$), only 20 steps\nsame network, 50$\\times$ fewer calls", sample_generalized(n, 20, 0.0, np.random.default_rng(1)), AQUA),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
    for ax, (title, x, c) in zip(axes, panels):
        _style(ax); data_bg(ax)
        ax.scatter(x[:, 0], x[:, 1], s=3, color=c, alpha=0.7, zorder=2)
        ax.set_title(title, fontsize=10.5, color=INK)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    path = os.path.join(ASSETS, "ddim_samplers.jpg")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("wrote", os.path.normpath(path))


def fig_step():
    _, rec = sample_generalized(1, 20, 0.0, np.random.default_rng(STEP_SEED), record=True)
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    _style(ax); ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.0, 2.0)
    data_bg(ax)
    xs = np.array([r[0][0] for r in rec])
    x0s = np.array([r[1][0] for r in rec[1:]])
    cm = plt.get_cmap("viridis")
    for i, x0 in enumerate(x0s):
        c = cm(i / (len(x0s) - 1))
        ax.plot([xs[i, 0], x0[0]], [xs[i, 1], x0[1]], color=c, lw=0.8, ls=":", alpha=0.9)
        ax.scatter(*x0, marker="*", s=120, color=c, edgecolors=INK2, lw=0.4, zorder=7)
    ax.plot(xs[:, 0], xs[:, 1], color=INK, lw=1.6, zorder=3)
    ax.scatter(xs[:, 0], xs[:, 1], color=INK, s=12, zorder=5)
    ax.scatter(*xs[0], color=BLUE, s=80, zorder=6, edgecolors="white", lw=1.2)
    ax.annotate("start: pure noise $x_T$", xs[0], xytext=(12, 8), textcoords="offset points", fontsize=9, color=BLUE)
    ax.annotate("final sample", xs[-1], xytext=(-78, 10), textcoords="offset points", fontsize=9, color=INK)
    from matplotlib.lines import Line2D
    h = [Line2D([0], [0], color=INK, marker="o", ms=4, lw=1.6),
         Line2D([0], [0], color=cm(0.0), marker="*", ms=10, lw=0),
         Line2D([0], [0], color=cm(1.0), marker="*", ms=10, lw=0),
         Line2D([0], [0], color=INK2, ls=":", lw=1)]
    ax.legend(h, ["DDIM path $x_t$ (20 steps)", "$\\hat x_0$ at the first step (blurry average)",
                  "$\\hat x_0$ at the last step (sharp)", "'where the network thinks I'm headed'"],
              frameon=False, fontsize=8.5, loc="lower left")
    ax.set_title("One DDIM run: predict $\\hat x_0$, re-noise to the next level, repeat",
                 fontsize=10.5, color=INK)
    fig.patch.set_facecolor(SURFACE)
    path = os.path.join(ASSETS, "ddim_step.jpg")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("wrote", os.path.normpath(path))


if __name__ == "__main__":
    fig_samplers()
    fig_step()
