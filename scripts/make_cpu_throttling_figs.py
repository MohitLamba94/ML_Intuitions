"""Figures for CPU_throttling.md.

Parameters come from the camera-viewpoint captioning run (4 Nov 2026): 32 pairs in flight per lane,
about 0.5 pairs/s per 8x H100 vLLM server, model calls of about 43 s under load and about 4.5 s alone,
about 51 core-seconds of router CPU per pair, a 78-core router budget. The burst figure is a toy
simulation with those parameters, not a recording.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ASSETS = Path(__file__).resolve().parent.parent / "assets"
INK = "#202b36"
MUTED = "#516271"
GRID = "#d9dfe1"
CPU = "#cb753c"
GPU = "#2679ad"
OK = "#3c9a78"
BAD = "#c0392b"

MU = 0.5  # server capacity, requests per second (measured, about 30 pairs/min)
S0 = 4.5  # model call on an idle server, seconds (measured)
P = 21.0  # time per pair outside the model call, seconds (from Little's law, see the note)
C = 51.0  # router core-seconds per pair (measured)
B = 78  # router core budget


def save(fig, name):
    fig.savefig(ASSETS / name, dpi=175, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("wrote", ASSETS / name)


def box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                fc=color, ec=INK, lw=1.2, alpha=0.18))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                fc="none", ec=INK, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5, color=INK)


def arrow(ax, x0, y0, x1, y1, text=None, dy=0.12):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, color=INK, lw=1.2))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=8.5, color=MUTED)


def pipeline():
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    box(ax, 0.2, 1.8, 1.7, 1.0, "S3\n(two 4K videos\n≈117 MB per pair)", MUTED)
    ax.add_patch(FancyBboxPatch((2.4, 0.5), 4.6, 3.7, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="none", ec=CPU, lw=1.6, ls="--"))
    ax.text(4.7, 4.0, "Router (CPU machine, 78-core budget)", ha="center", fontsize=10, color=CPU, weight="bold")
    box(ax, 2.7, 2.6, 1.9, 0.9, "download", CPU)
    box(ax, 2.7, 1.2, 1.9, 0.9, "decode 4K,\npick 8 frames,\nresize, JPEG", CPU)
    box(ax, 4.9, 1.9, 1.9, 0.9, "build request\n(16 images +\nprompt)", CPU)
    arrow(ax, 1.9, 2.3, 2.7, 3.0)
    arrow(ax, 3.65, 2.6, 3.65, 2.1)
    arrow(ax, 4.6, 1.65, 4.9, 2.2)
    ax.text(4.7, 0.7, "window: 32 pairs in flight per lane\n(a finished pair is replaced at once)",
            ha="center", fontsize=8.5, color=MUTED)
    box(ax, 8.2, 2.7, 3.0, 1.0, "GPU server 1 (8× H100, vLLM)\nqueue → batched model", GPU)
    box(ax, 8.2, 1.1, 3.0, 1.0, "GPU server 2 (8× H100, vLLM)\nqueue → batched model", GPU)
    arrow(ax, 6.8, 2.5, 8.2, 3.2, "lane 1", dy=0.05)
    arrow(ax, 6.8, 2.2, 8.2, 1.6, "lane 2", dy=-0.35)
    ax.text(9.7, 0.55, "each server: ≈0.5 pairs/s ≈ 30/min", ha="center", fontsize=8.5, color=MUTED)
    save(fig, "cpu_throttling_pipeline.jpg")


def lane_sim(n_window=32, total=200, t_end=480.0, dt=0.05, k_cores=6.0, download_s=6.0, seed=0):
    """One lane: download (no CPU), CPU work C core-s at up to k_cores each (shared fairly within B),
    then the model call on a processor-sharing server: each request progresses at min(1/S0, MU/n)."""
    rng = np.random.default_rng(seed)
    state, left = [], []  # state: 0 download, 1 cpu, 2 server, 3 done
    started = 0

    def admit():
        nonlocal started
        state.append(0)
        left.append(download_s * rng.uniform(0.7, 1.3))
        started += 1

    for _ in range(min(n_window, total)):
        admit()
    t, ts, cores, inflight, done_t = 0.0, [], [], [], []
    while t < t_end:
        st = np.array(state)
        n_cpu = int(np.sum(st == 1))
        n_srv = int(np.sum(st == 2))
        cpu_each = min(k_cores, B / n_cpu) if n_cpu else 0.0
        srv_rate = min(1.0 / S0, MU / n_srv) if n_srv else 0.0
        ts.append(t)
        cores.append(cpu_each * n_cpu)
        inflight.append(n_srv)
        for i, s in enumerate(state):
            if s == 0:
                left[i] -= dt
                if left[i] <= 0:
                    state[i], left[i] = 1, C * rng.uniform(0.8, 1.2)
            elif s == 1:
                left[i] -= cpu_each * dt
                if left[i] <= 0:
                    state[i], left[i] = 2, 1.0
            elif s == 2:
                left[i] -= srv_rate * dt
                if left[i] <= 0:
                    state[i] = 3
                    done_t.append(t)
                    if started < total:
                        admit()
        t += dt
    return np.array(ts), np.array(cores), np.array(inflight), np.array(done_t)


def bursts():
    ts, cores, inflight, done_t = lane_sim()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11.2, 5.6), sharex=True, layout="constrained")
    a1.fill_between(ts, cores, color=CPU, alpha=0.35, lw=0)
    a1.plot(ts, cores, color=CPU, lw=1.1)
    a1.axhline(B, color=INK, ls="--", lw=1)
    a1.text(5, B + 2, f"router budget B = {B} cores", fontsize=8.5, color=INK)
    avg = C * len(done_t) / ts[-1]
    a1.axhline(avg, color=OK, ls=":", lw=1.5)
    a1.text(300, avg + 2, f"average ≈ {avg:.0f} cores", fontsize=8.5, color=OK)
    a1.set_ylabel("router cores busy")
    a1.set_ylim(0, 92)
    a1.set_title("One lane, one shard of 200 pairs (toy simulation with measured parameters)", fontsize=10.5)
    a2.plot(ts, inflight, color=GPU, lw=1.3)
    a2.fill_between(ts, inflight, color=GPU, alpha=0.18, lw=0)
    a2.set_ylabel("requests at the GPU server")
    a2.set_xlabel("time since the shard started (s)")
    a2.set_ylim(0, 34)
    for ax in (a1, a2):
        ax.grid(color=GRID)
        ax.set_axisbelow(True)
    a1.annotate("all 32 pairs start together:\nfull-machine burst", xy=(12, 76), xytext=(60, 60),
                fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="->", color=INK))
    last = done_t[-1] if len(done_t) else ts[-1]
    a2.annotate("tail: no new pairs\nenter, the window\ndrains", xy=(last - 15, 6), xytext=(last + 8, 18),
                fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="->", color=INK))
    a2.set_xlim(-10, last + 95)
    save(fig, "cpu_throttling_bursts.jpg")
    rate = 60 * len(done_t) / last
    print(f"sim: {len(done_t)} pairs in {last:.0f} s = {rate:.1f}/min; mean in-flight at server "
          f"{inflight[ts < last].mean():.1f}")


def knee():
    n = np.arange(1, 81)
    x_bound = np.minimum(n / (P + S0), MU) * 60
    w = np.maximum(S0, n / MU - P)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.2, 4.2), layout="constrained")
    a1.plot(n, x_bound, color=GPU, lw=2)
    a1.axvline(MU * (P + S0), color=MUTED, ls=":", lw=1.2)
    a1.text(MU * (P + S0) + 1, 6, f"knee N* ≈ {MU * (P + S0):.0f}", fontsize=8.5, color=MUTED)
    a1.scatter([32], [30], color=INK, zorder=3)
    a1.annotate("now: 32 in flight\n≈30 pairs/min", xy=(32, 30), xytext=(38, 18), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color=INK))
    a1.scatter([48], [30], color=BAD, zorder=3)
    a1.annotate("48 in flight:\nstill ≈30/min", xy=(48, 30), xytext=(54, 23), fontsize=8.5, color=BAD,
                arrowprops=dict(arrowstyle="->", color=BAD))
    a1.set_xlabel("window N (pairs in flight in the lane)")
    a1.set_ylabel("throughput (pairs/min)")
    a1.set_title("Throughput: rises, then flat at the server's capacity", fontsize=10)
    a1.set_ylim(0, 40)
    a2.plot(n, w, color=CPU, lw=2)
    a2.scatter([32], [43], color=INK, zorder=3)
    a2.annotate("now: ≈43 s", xy=(32, 43), xytext=(14, 70), fontsize=8.5, arrowprops=dict(arrowstyle="->", color=INK))
    a2.scatter([48], [48 / MU - P], color=BAD, zorder=3)
    a2.annotate(f"48: ≈{48 / MU - P:.0f} s", xy=(48, 48 / MU - P), xytext=(55, 50), fontsize=8.5, color=BAD,
                arrowprops=dict(arrowstyle="->", color=BAD))
    a2.axhline(S0, color=MUTED, ls=":", lw=1.2)
    a2.text(60, S0 + 3, "idle-server call ≈4.5 s", fontsize=8.5, color=MUTED)
    a2.set_xlabel("window N (pairs in flight in the lane)")
    a2.set_ylabel("model call time (s)")
    a2.set_title("Latency: past the knee, extra pairs only wait", fontsize=10)
    for ax in (a1, a2):
        ax.grid(color=GRID)
        ax.set_axisbelow(True)
    save(fig, "cpu_throttling_knee.jpg")


def cfs():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.2, 3.9), layout="constrained")
    period = 100
    t = np.linspace(0, 3 * period, 3001)
    demand = 40
    quota_cores = 14
    run_ms = period * quota_cores / demand
    use = np.where((t % period) < run_ms, demand, 0)
    a1.fill_between(t, use, step="pre", color=BAD, alpha=0.3)
    a1.plot(t, use, color=BAD, lw=1.2)
    a1.axhline(quota_cores, color=INK, ls="--", lw=1)
    a1.text(205, quota_cores + 1.5, "quota: 14 cores on average", fontsize=8.5)
    for k in range(3):
        a1.axvspan(k * period + run_ms, (k + 1) * period, color=GRID, alpha=0.6)
    a1.text(65, 25, "throttled:\nall threads\npaused", ha="center", fontsize=8.5, color=INK)
    a1.set_title("40 busy threads, 14-core quota (like the LTA pod)", fontsize=10)
    a1.set_xlabel("time (ms); periods of 100 ms")
    a1.set_ylabel("cores in use")
    a1.set_ylim(0, 45)
    use2 = np.full_like(t, 78.0)
    a2.fill_between(t, use2, color=OK, alpha=0.3)
    a2.plot(t, use2, color=OK, lw=1.2)
    a2.axhline(80, color=INK, ls="--", lw=1)
    a2.text(5, 81.5, "quota: 80 cores", fontsize=8.5)
    a2.text(150, 60, "taskset pins the work to 78 cores,\nso it can never spend the 80-core\nbudget early: never throttled",
            ha="center", fontsize=8.5, color=INK)
    a2.set_title("Our router: work pinned to 78 of 80 cores", fontsize=10)
    a2.set_xlabel("time (ms)")
    a2.set_ylim(0, 92)
    for ax in (a1, a2):
        ax.grid(color=GRID)
        ax.set_axisbelow(True)
    save(fig, "cpu_throttling_cfs.jpg")


def scaling():
    k = np.arange(1, 6)
    servers = 30 * k
    router = 60 * B / C
    total = np.minimum(servers, router)
    fig, ax = plt.subplots(figsize=(7.6, 4.0), layout="constrained")
    ax.bar(k, total, color=[GPU if s <= router else CPU for s in servers], alpha=0.75, width=0.6)
    ax.plot(k, servers, "o--", color=GPU, lw=1.2, label="what the servers could do (30/min each)")
    ax.axhline(router, color=CPU, ls="--", lw=1.4, label=f"what the router can feed (≈{router:.0f}/min)")
    ax.scatter([1, 2], [30.4, 57], color=INK, zorder=3, label="measured")
    ax.set_xticks(k)
    ax.set_xlabel("number of 8× H100 servers")
    ax.set_ylabel("pairs per minute")
    ax.set_title("The slowest stage sets the pace", fontsize=10.5)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 165)
    save(fig, "cpu_throttling_scaling.jpg")


def life_of_pair():
    """One pair's life: prepared on the router, then waiting for the model's answer."""
    fig, ax = plt.subplots(figsize=(11.2, 2.6), layout="constrained")
    ax.barh(1, 21, left=0, color=CPU, alpha=0.8, height=0.5)
    ax.barh(1, 43, left=21, color=GPU, alpha=0.8, height=0.5)
    ax.text(10.5, 1, "router prepares it\n(download, cut frames)\n≈21 s", ha="center", va="center", fontsize=9, color="white")
    ax.text(42.5, 1, "request sent; router waits for the model's answer (the model call)\n≈43 s", ha="center",
            va="center", fontsize=9, color="white")
    ax.barh(0, 21, left=0, color=CPU, alpha=0.8, height=0.5)
    ax.barh(0, 4.5, left=21, color=GPU, alpha=0.8, height=0.5)
    ax.text(10.5, 0, "≈21 s", ha="center", va="center", fontsize=9, color="white")
    ax.text(27.5, 0, "≈4.5 s: the same call when the server has nothing else to do", ha="left", va="center",
            fontsize=9, color=INK)
    ax.set_yticks([1, 0], ["during the run", "alone"])
    ax.set_xlabel("seconds since the pair started")
    ax.set_xlim(0, 66)
    ax.set_ylim(-0.5, 1.5)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("The life of one pair", fontsize=10.5)
    save(fig, "cpu_throttling_life.jpg")


def window_slots():
    """A window of 4 slots: when a pair finishes, the next one starts in its slot at once."""
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(figsize=(11.2, 3.6), layout="constrained")
    t_end = 200
    pairs = []
    for slot in range(4):
        t = rng.uniform(0, 6) if slot else 0.0
        while t < t_end:
            prep, wait = rng.uniform(15, 27), rng.uniform(36, 50)
            pairs.append((t, slot, prep, wait))
            t += prep + wait
    for n_pair, (t, slot, prep, wait) in enumerate(sorted(pairs), start=1):
        ax.barh(slot, prep, left=t, color=CPU, alpha=0.8, height=0.6, edgecolor="white")
        ax.barh(slot, wait, left=t + prep, color=GPU, alpha=0.8, height=0.6, edgecolor="white")
        if t + 12 < t_end:
            ax.text(t + 2, slot, f"pair {n_pair}", va="center", fontsize=7.5, color="white")
    ax.axvline(120, color=INK, ls="--", lw=1.2)
    ax.text(121, 3.55, "at any moment: 4 pairs in flight\n(some being prepared, some waiting for an answer)",
            fontsize=8.5, color=INK, va="bottom")
    ax.set_yticks(range(4), [f"slot {i + 1}" for i in range(4)])
    ax.set_xlim(0, t_end)
    ax.set_ylim(-0.6, 4.4)
    ax.set_xlabel("time (s)")
    ax.set_title("A window of 4 (the real run uses 32): orange = being prepared, blue = waiting for the model",
                 fontsize=10)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    save(fig, "cpu_throttling_window.jpg")


if __name__ == "__main__":
    life_of_pair()
    window_slots()
    pipeline()
    bursts()
    knee()
    cfs()
    scaling()
