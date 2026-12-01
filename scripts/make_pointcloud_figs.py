"""Generate the figures used by image_video_to_pointcloud.md.

Run with:
    /Users/mohitl/Documents/miniconda3/envs/general/bin/python scripts/make_pointcloud_figs.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"

BG = "#f7f8fa"
INK = "#20242b"
MUTED = "#69707d"
BLUE = "#2878b5"
CYAN = "#55a9bd"
GREEN = "#4c956c"
AMBER = "#d99b2b"
RED = "#c9574f"
PURPLE = "#7b61a8"
GRAY = "#a5aab2"


def save(fig, name):
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / name, dpi=170, bbox_inches="tight", facecolor=BG,
                pil_kwargs={"quality": 90})
    plt.close(fig)
    print("wrote", name)


def clean(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color(GRAY)
    ax.tick_params(colors=MUTED, labelsize=8)


def arrow(ax, p0, p1, color=INK, lw=1.4, style="-|>", ms=12, **kw):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color,
                                 lw=lw, **kw))


# ----------------------------------------------------------------------------
# A tiny ray caster for a synthetic scene (floor + back wall + two spheres).
# World axes for plotting: X right, Y up, Z forward.
# ----------------------------------------------------------------------------

SPHERES = [  # center, radius, base color
    (np.array([0.7, -0.35, 3.6]), 0.65, np.array([0.80, 0.30, 0.27])),
    (np.array([-1.1, -0.6, 4.6]), 0.40, np.array([0.30, 0.62, 0.42])),
]
FLOOR_Y = -1.0
WALL_Z = 7.0
HALF_W = 4.5  # floor and wall only span |x| < HALF_W
SKY = np.array([0.86, 0.87, 0.89])
LIGHT = np.array([-0.5, 0.8, -0.4])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def look_at(center, target):
    fwd = target - center
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(np.array([0.0, 1.0, 0.0]), fwd)
    right = right / np.linalg.norm(right)
    up = np.cross(fwd, right)
    return right, up, fwd


def render(center, target, H=120, W=160, fov_deg=90.0):
    right, up, fwd = look_at(center, target)
    f = (W / 2) / np.tan(np.radians(fov_deg) / 2)
    cx, cy = (W - 1) / 2, (H - 1) / 2
    v, u = np.mgrid[0:H, 0:W]
    dirs = (fwd[None, None] * f
            + right[None, None] * (u - cx)[..., None]
            - up[None, None] * (v - cy)[..., None])  # forward component of each dir = f
    t_best = np.full((H, W), np.inf)
    rgb = np.zeros((H, W, 3))
    normal = np.zeros((H, W, 3))
    normal[:] = LIGHT  # no-hit pixels stay unshaded

    # floor
    dy = dirs[..., 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (FLOOR_Y - center[1]) / dy
    hit = (t > 0) & np.isfinite(t)
    p = center + t[..., None] * dirs
    hit &= (np.abs(p[..., 0]) < HALF_W) & (p[..., 2] < WALL_Z)
    upd = hit & (t < t_best)
    checker = ((np.floor(p[..., 0] / 0.7) + np.floor(p[..., 2] / 0.7)) % 2)[..., None]
    floor_col = np.where(checker > 0, [0.86, 0.80, 0.68], [0.55, 0.48, 0.40])
    rgb[upd] = floor_col[upd]
    normal[upd] = [0, 1, 0]
    t_best[upd] = t[upd]

    # back wall
    dz = dirs[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (WALL_Z - center[2]) / dz
    hit = (t > 0) & np.isfinite(t)
    p = center + t[..., None] * dirs
    upd = hit & (t < t_best) & (p[..., 1] > FLOOR_Y) & (np.abs(p[..., 0]) < HALF_W)
    stripe = (0.5 + 0.5 * np.sin(p[..., 0] * 2.2))[..., None]
    wall_col = np.array([0.45, 0.62, 0.80]) * (0.75 + 0.25 * stripe)
    rgb[upd] = wall_col[upd]
    normal[upd] = [0, 0, -1]
    t_best[upd] = t[upd]

    # spheres
    for c, r, col in SPHERES:
        oc = center - c
        a = np.sum(dirs * dirs, -1)
        b = 2 * np.sum(dirs * oc, -1)
        cc = np.dot(oc, oc) - r * r
        disc = b * b - 4 * a * cc
        ok = disc > 0
        t = np.where(ok, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), np.inf)
        upd = ok & (t > 0) & (t < t_best)
        p = center + t[..., None] * dirs
        n = (p - c) / r
        rgb[upd] = col
        normal[upd] = n[upd]
        t_best[upd] = t[upd]

    shade = 0.45 + 0.55 * np.clip(np.sum(normal * LIGHT, -1), 0, 1)
    rgb = np.clip(rgb * shade[..., None], 0, 1)
    rgb[~np.isfinite(t_best)] = SKY
    depth = t_best * f  # forward distance of the hit point (the camera-frame Z)
    with np.errstate(invalid="ignore"):
        world = center + t_best[..., None] * dirs
    return rgb, depth, world, (f, cx, cy), (right, up, fwd)


def unproject(depth, f, cx, cy):
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    X = (u - cx) * depth / f
    Y = (v - cy) * depth / f
    return np.stack([X, Y, depth], -1)  # camera frame: X right, Y down, Z forward


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------


def fig_pinhole():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), facecolor=BG)
    f, P = 1.0, np.array([4.0, 1.6])  # (Z, Y)
    for ax in axes:
        ax.set_facecolor(BG)
        ax.set_xlim(-0.6, 5.2)
        ax.set_ylim(-0.9, 2.5)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.plot([-0.4, 5.0], [0, 0], color=GRAY, lw=1, ls="--")
        ax.text(5.0, -0.12, "optical axis (Z)", va="top", ha="right", fontsize=9, color=MUTED)
        ax.plot([f, f], [-0.8, 1.9], color=BLUE, lw=3, alpha=0.6)
        ax.text(f + 0.05, -0.85, "image plane\n(Z = f)", fontsize=9, color=BLUE, va="top")
        ax.add_patch(Polygon([[0, 0], [-0.35, 0.22], [-0.35, -0.22]], color=INK))
        ax.text(-0.2, -0.45, "camera\ncenter", ha="center", fontsize=9, color=INK, va="top")

    ax = axes[0]
    ax.set_title("Projection: 3D point -> pixel", color=INK, fontsize=13, fontweight="bold")
    y_img = f * P[1] / P[0]
    ax.plot([0, P[0]], [0, P[1]], color=RED, lw=1.8)
    ax.scatter([P[0]], [P[1]], s=70, color=RED, zorder=3)
    ax.text(P[0] + 0.08, P[1] + 0.05, "3D point (Y, Z)", color=RED, fontsize=10)
    ax.scatter([f], [y_img], s=50, color=INK, zorder=3)
    ax.text(f + 0.08, y_img + 0.12, "pixel  y = f Y / Z", fontsize=10, color=INK)
    ax.plot([P[0], P[0]], [0, P[1]], color=RED, lw=1, ls=":")
    ax.plot([f, f], [0, y_img], color=INK, lw=1, ls=":")
    ax.text(P[0] + 0.06, P[1] / 2, "Y", color=RED, fontsize=11)
    ax.text(P[0] / 2 + 0.3, 0.08, "Z (depth)", color=RED, fontsize=10, ha="center")
    ax.text(f / 2, -0.2, "f", color=INK, fontsize=11, ha="center")
    ax.text(2.6, 2.3, "similar triangles:  y / f = Y / Z", fontsize=11, color=INK, ha="center")

    ax = axes[1]
    ax.set_title("Back-projection: pixel + depth -> 3D point", color=INK, fontsize=13,
                 fontweight="bold")
    d = np.array([1.0, 0.4])
    ax.plot([0, 4.9], [0, 4.9 * 0.4], color=PURPLE, lw=1.8)
    ax.scatter([f], [0.4], s=50, color=INK, zorder=3)
    ax.text(f + 0.08, 0.4 - 0.25, "pixel", fontsize=10, color=INK)
    for z, lab, c in [(2.0, "Z = 2", GRAY), (3.2, "Z = 3.2", GREEN), (4.4, "Z = 4.4", GRAY)]:
        ax.scatter([z], [z * 0.4], s=60, color=c, zorder=3)
        ax.text(z + 0.05, z * 0.4 + 0.15, lab, fontsize=9, color=c)
    ax.text(2.6, 2.3, "a pixel only fixes a ray; depth picks the point on it",
            fontsize=11, color=INK, ha="center")
    fig.subplots_adjust(wspace=0.05)
    save(fig, "pc_pinhole_projection.jpg")


def fig_unprojection_demo():
    rgb, depth, _, (f, cx, cy), _ = render(np.array([0.0, 0.0, 0.0]), np.array([0.0, -0.3, 4.0]))
    pts = unproject(depth, f, cx, cy)
    fig = plt.figure(figsize=(15, 4.8), facecolor=BG)
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.imshow(rgb)
    ax1.set_title("1. Input image (synthetic)", color=INK, fontsize=12, fontweight="bold")
    ax1.axis("off")
    ax2 = fig.add_subplot(1, 3, 2)
    im = ax2.imshow(np.where(np.isfinite(depth), depth, np.nan), cmap="magma_r", vmin=0,
                    vmax=8)
    ax2.set_title("2. Depth map Z(u, v)", color=INK, fontsize=12, fontweight="bold")
    ax2.axis("off")
    cb = fig.colorbar(im, ax=ax2, fraction=0.035, pad=0.02)
    cb.ax.tick_params(labelsize=8, colors=MUTED)
    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    s = 2
    P = pts[::s, ::s].reshape(-1, 3)
    C = rgb[::s, ::s].reshape(-1, 3)
    keep = np.isfinite(P).all(1) & (P[:, 2] < 9)
    ax3.scatter(P[keep, 0], P[keep, 2], -P[keep, 1], c=C[keep], s=2.5, depthshade=False)
    ax3.set_xlim(-4.5, 4.5)
    ax3.set_ylim(0, 7.5)
    ax3.set_zlim(-1.5, 3.5)
    ax3.set_box_aspect((9, 7.5, 5))
    ax3.scatter([0], [0], [0], color=INK, s=40, marker="^")
    ax3.set_xlabel("X", color=MUTED)
    ax3.set_ylabel("Z (depth)", color=MUTED)
    ax3.set_zlabel("-Y (up)", color=MUTED)
    ax3.view_init(elev=24, azim=-58)
    ax3.set_title("3. Colored point cloud (side view)", color=INK, fontsize=12,
                  fontweight="bold")
    ax3.set_facecolor(BG)
    ax3.tick_params(labelsize=7, colors=MUTED)
    fig.text(0.5, 0.02, "Every pixel becomes one colored 3D point. Note the spheres are only "
             "front shells: the camera never saw their backs.", ha="center", color=MUTED,
             fontsize=10)
    save(fig, "pc_unprojection_demo.jpg")


def fig_affine_depth():
    # side view of a floor plane y = -1.5 seen by a camera at origin
    f, cy = 1.0, 0.0
    z = np.linspace(1.0, 12.0, 60)
    y = -1.5 * np.ones_like(z)
    v = f * y / z  # image coordinate
    disp = 1 / z
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), facecolor=BG)

    ax = axes[0]
    clean(ax)
    cases = [
        ("true depth", z, INK, "-"),
        ("wrong scale only (x 1.5)", 1.5 * z, BLUE, "--"),
        ("wrong shift in disparity (1/Z + 0.12)", 1 / (disp + 0.12), RED, "-"),
        ("wrong shift in depth (Z + 2)", z + 2.0, PURPLE, "-."),
    ]
    for lab, zz, c, ls in cases:
        ax.plot(z, zz, color=c, ls=ls, lw=2, label=lab)
    ax.set_xlabel("true depth Z", color=INK)
    ax.set_ylabel("depth used for back-projection", color=INK)
    ax.set_title("Relative depth is only known up to scale AND shift", color=INK,
                 fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    clean(ax)
    for lab, zz, c, ls in cases:
        ax.plot(zz, v * zz / f, color=c, ls=ls, lw=2.2, label=lab)
        ax.scatter(zz[::6], (v * zz / f)[::6], color=c, s=14, zorder=3)
    ax.scatter([0], [0], marker=">", s=90, color=INK)
    ax.set_xlabel("Z (forward)", color=INK)
    ax.set_ylabel("Y (up)", color=INK)
    ax.set_title("Back-projected floor (side view; dots = equal true-depth steps)", color=INK, fontsize=11, fontweight="bold")
    ax.text(9.0, -2.19, "scale error: still flat, just bigger", color=BLUE, fontsize=9)
    ax.text(5.3, -0.55, "disparity shift: still a plane but\ntilted, and far points crushed\n"
            "toward Z = 1/0.12 = 8.3", color=RED, fontsize=9)
    ax.text(8.5, -1.75, "depth shift: plane bends", color=PURPLE, fontsize=9)
    ax.set_ylim(-2.6, 0.3)
    fig.subplots_adjust(wspace=0.25)
    save(fig, "pc_affine_depth_bending.jpg")


def fig_fov_error():
    # top-down view of a room corner, true horizontal FOV 60 deg
    W = 400
    cx = (W - 1) / 2
    f_true = (W / 2) / np.tan(np.radians(30))
    u = np.arange(W)
    dirs = np.stack([(u - cx) / f_true, np.ones(W)], -1)  # (x, z) per unit z
    # walls: line 1 from (-3, 6) to (0.8, 4); line 2 from (0.8, 4) to (3, 7.5)
    B = np.array([0.8, 4.0])
    d1 = np.array([-2.0, 1.0]) / np.sqrt(5)
    d2 = np.array([1.0, 2.0]) / np.sqrt(5)  # perpendicular to d1: a true 90 deg corner
    A, Cc = B + 4.2 * d1, B + 4.0 * d2

    def hit(p0, p1):
        d = p1 - p0
        out = np.full(W, np.inf)
        for i, r in enumerate(dirs):
            M = np.array([r, -d]).T
            try:
                t, s = np.linalg.solve(M, p0)
            except np.linalg.LinAlgError:
                continue
            if t > 0 and 0 <= s <= 1:
                out[i] = t  # since dir has z component 1, t equals depth Z
        return out

    Z = np.minimum(hit(A, B), hit(B, Cc))
    fig, ax = plt.subplots(figsize=(8.5, 6), facecolor=BG)
    clean(ax)
    for fov, c, lab in [(60, INK, "assumed FOV 60 deg (correct)"), (90, RED, "assumed FOV 90 deg"),
                        (35, BLUE, "assumed FOV 35 deg")]:
        fa = (W / 2) / np.tan(np.radians(fov / 2))
        X = (u - cx) * Z / fa
        ok = np.isfinite(Z)
        idx = np.where(ok)[0]
        k = np.argmin(Z)
        i0, i1 = idx[0], idx[-1]
        v1 = np.array([X[i0] - X[k], Z[i0] - Z[k]])
        v2 = np.array([X[i1] - X[k], Z[i1] - Z[k]])
        ang = np.degrees(np.arccos(np.dot(v1, v2) / np.linalg.norm(v1) / np.linalg.norm(v2)))
        ax.plot(X[ok], Z[ok], color=c, lw=2.4, label=f"{lab}: corner looks {ang:.0f} deg")
    ax.scatter([0], [0], marker="^", s=120, color=INK)
    ax.text(0.15, -0.1, "camera", fontsize=9, color=INK)
    ax.set_xlabel("X (sideways)", color=INK)
    ax.set_ylabel("Z (forward)", color=INK)
    ax.set_aspect("equal")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("Same depth map, different assumed FOV (top-down view of a room corner)",
                 color=INK, fontsize=11.5, fontweight="bold")
    save(fig, "pc_fov_error.jpg")


def fig_scale_ambiguity():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=BG,
                             gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    ax.set_facecolor(BG)
    ax.axis("off")
    ax.set_aspect("equal")
    pts = np.array([[-0.6, 3.0], [0.4, 2.4], [1.2, 3.4]])
    C1 = np.array([0.0, 0.0])
    C2 = np.array([1.0, 0.0])
    for s, ls, a, lab in [(1, "-", 1.0, "scene x 1, camera moves 1 m"),
                          (2.2, "--", 0.55, "scene x 2.2, camera moves 2.2 m")]:
        P = pts * s
        c2 = C2 * s
        for p in P:
            ax.plot([C1[0], p[0]], [C1[1], p[1]], color=BLUE, ls=ls, lw=1.2, alpha=a)
            ax.plot([c2[0], p[0]], [c2[1], p[1]], color=RED, ls=ls, lw=1.2, alpha=a)
        ax.scatter(P[:, 0], P[:, 1], s=60, color=GREEN, alpha=a, zorder=3)
        ax.add_patch(Polygon([c2 + [0, 0.18], c2 + [-0.15, -0.1], c2 + [0.15, -0.1]],
                             color=RED, alpha=a))
        ax.text(P[2, 0] + 0.1, P[2, 1], lab, fontsize=9, color=INK, alpha=max(a, 0.8))
    ax.add_patch(Polygon([C1 + [0, 0.18], C1 + [-0.15, -0.1], C1 + [0.15, -0.1]], color=BLUE))
    ax.text(-0.2, -0.3, "camera 1", color=BLUE, fontsize=9, ha="right", va="top")
    ax.text(1.0, -0.3, "camera 2\n(small move)", color=RED, fontsize=9, ha="center", va="top")
    ax.text(2.4, -0.3, "camera 2\n(big move)", color=RED, fontsize=9, alpha=0.8, ha="left",
            va="top")
    ax.set_xlim(-1.8, 4.6)
    ax.set_ylim(-1.2, 7.9)
    ax.set_title("Two different worlds, identical photos", color=INK, fontsize=12,
                 fontweight="bold")

    ax = axes[1]
    clean(ax)
    for s, mk, c in [(1, "o", GREEN), (2.2, "x", INK)]:
        P = pts * s
        c2 = C2 * s
        x1 = (P[:, 0] - 0) / P[:, 1]
        x2 = (P[:, 0] - c2[0]) / P[:, 1]
        ax.scatter(x1, np.zeros(3) + 1, marker=mk, s=80 if mk == "o" else 60, color=c)
        ax.scatter(x2, np.zeros(3), marker=mk, s=80 if mk == "o" else 60, color=c)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["camera 2\npixels", "camera 1\npixels"])
    ax.set_xlabel("image coordinate x = X / Z", color=INK)
    ax.set_ylim(-0.6, 1.6)
    ax.set_title("o = small world,  x = big world", color=INK, fontsize=11)
    save(fig, "pc_scale_ambiguity.jpg")


def fig_triangulation():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor=BG)
    X = np.array([0.0, 5.0])
    for ax, base, title in [(axes[0], 4.0, "Wide baseline: rays cross steeply"),
                            (axes[1], 0.6, "Narrow baseline: depth is poorly pinned")]:
        ax.set_facecolor(BG)
        ax.axis("off")
        ax.set_aspect("equal")
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-0.7, 8.0)
        for cx, col in [(-base / 2, BLUE), (base / 2, RED)]:
            C = np.array([cx, 0.0])
            d = X - C
            ang = np.arctan2(d[1], d[0])
            L = 8.5
            half = np.radians(2.0)
            tri = [C, C + L * np.array([np.cos(ang - half), np.sin(ang - half)]),
                   C + L * np.array([np.cos(ang + half), np.sin(ang + half)])]
            ax.add_patch(Polygon(tri, color=col, alpha=0.18, lw=0))
            ax.plot([C[0], C[0] + L * np.cos(ang)], [C[1], C[1] + L * np.sin(ang)], color=col,
                    lw=1.3)
            ax.add_patch(Polygon([C + [0, 0.22], C + [-0.18, -0.12], C + [0.18, -0.12]],
                                 color=col))
        ax.scatter([X[0]], [X[1]], s=60, color=GREEN, zorder=4)
        ax.text(X[0] + 0.25, X[1], "3D point", color=GREEN, fontsize=10)
        ax.set_title(title, color=INK, fontsize=12, fontweight="bold")
        ax.annotate("", xy=(base / 2, -0.5), xytext=(-base / 2, -0.5),
                    arrowprops=dict(arrowstyle="<->", color=INK))
        ax.text(0, -0.75, "baseline", ha="center", va="top", fontsize=9, color=INK)
    fig.text(0.5, 0.01, "Shaded wedges = +/- 2 deg of pixel/matching noise. Their overlap is "
             "where the point could be: compact for wide baselines, a long sliver along the "
             "depth direction for narrow ones.", ha="center", color=MUTED, fontsize=9.5)
    save(fig, "pc_triangulation_parallax.jpg")


def fig_epipolar():
    fig = plt.figure(figsize=(10, 7), facecolor=BG)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(BG)
    C1 = np.array([0.0, 0.0, 0.0])
    C2 = np.array([4.0, 0.0, 0.6])
    X = np.array([2.2, 1.2, 6.0])
    tgt = np.array([2.0, 0.6, 6.0])
    fl, w, h = 1.4, 0.9, 0.65

    def plane(C):
        r, u, fw = look_at(C, tgt)
        c0 = C + fl * fw
        corners = [c0 - w * r - h * u, c0 + w * r - h * u, c0 + w * r + h * u, c0 - w * r + h * u]
        return np.array(corners), (r, u, fw), c0

    def intersect(C, ray_o, ray_d, fw, c0):
        t = np.dot(c0 - ray_o, fw) / np.dot(ray_d, fw)
        return ray_o + t * ray_d

    for C, col, name in [(C1, BLUE, "camera 1 center"), (C2, RED, "camera 2 center")]:
        corners, (r, u, fw), c0 = plane(C)
        poly = np.vstack([corners, corners[:1]])
        ax.plot(poly[:, 0], poly[:, 2], poly[:, 1], color=col, lw=1.5)
        for cpt in corners:
            ax.plot([C[0], cpt[0]], [C[2], cpt[2]], [C[1], cpt[1]], color=col, lw=0.5, alpha=0.5)
        xi = intersect(C, C, X - C, fw, c0)
        ax.scatter([xi[0]], [xi[2]], [xi[1]], color=col, s=30)
        ax.scatter([C[0]], [C[2]], [C[1]], color=col, s=50)
        ax.text(C[0], C[2] - 0.4, C[1] - 0.35, name, color=col, fontsize=9)
    ax.plot([C1[0], X[0]], [C1[2], X[2]], [C1[1], X[1]], color=BLUE, lw=1.6)
    ax.plot([C2[0], X[0]], [C2[2], X[2]], [C2[1], X[1]], color=RED, lw=1.6)
    ax.plot([C1[0], C2[0]], [C1[2], C2[2]], [C1[1], C2[1]], color=INK, lw=1.6, ls="--")
    ax.text((C1[0] + C2[0]) / 2, (C1[2] + C2[2]) / 2 - 0.2, -0.25, "baseline", color=INK,
            fontsize=9)
    ax.scatter([X[0]], [X[2]], [X[1]], color=GREEN, s=70)
    ax.text(X[0] + 0.1, X[2], X[1] + 0.15, "3D point X", color=GREEN, fontsize=10)
    # epipolar plane
    tri = np.array([C1, C2, X, C1])
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    ax.add_collection3d(Poly3DCollection([tri[:3][:, [0, 2, 1]]], color=AMBER, alpha=0.15))
    # epipolar line in image 2 = projection of the ray C1 -> X at many depths
    corners2, (r2, u2, fw2), c02 = plane(C2)
    line = []
    for lam in np.linspace(0.25, 3.0, 40):
        P = C1 + lam * (X - C1)
        line.append(intersect(C2, C2, P - C2, fw2, c02))
    line = np.array(line)
    ax.plot(line[:, 0], line[:, 2], line[:, 1], color=PURPLE, lw=2.4)
    ax.text(line[-1, 0] + 0.1, line[-1, 2], line[-1, 1] - 0.55, "epipolar line\nin image 2",
            color=PURPLE, fontsize=9)
    for lam in [0.5, 1.4]:
        P = C1 + lam * (X - C1)
        ax.scatter([P[0]], [P[2]], [P[1]], color=GRAY, s=20)
    ax.text(*(C1 + 1.4 * (X - C1))[[0, 2]], (C1 + 1.4 * (X - C1))[1] + 0.15,
            "other candidates\non ray 1", color=MUTED, fontsize=8)
    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_zlabel("Y")
    ax.view_init(elev=24, azim=-62)
    ax.set_box_aspect((4.5, 8.5, 2.6))
    ax.tick_params(labelsize=6, colors=MUTED)
    ax.set_title("Epipolar geometry: a pixel in image 1 can only match along a line in image 2",
                 color=INK, fontsize=11.5, fontweight="bold")
    save(fig, "pc_epipolar_geometry.jpg")


def fig_bundle_adjustment():
    fig, ax = plt.subplots(figsize=(11, 5.6), facecolor=BG)
    ax.set_facecolor(BG)
    ax.axis("off")
    ax.set_aspect("equal")
    cams = [np.array([-3.5, 0.0]), np.array([0.0, -0.6]), np.array([3.5, 0.0])]
    X_est = np.array([1.9, 3.9])
    X_true = np.array([0.0, 5.3])
    cols = [BLUE, PURPLE, RED]
    for C, col in zip(cams, cols):
        d = (np.array([0, 5.0]) - C)
        d = d / np.linalg.norm(d)
        n = np.array([-d[1], d[0]])
        c0 = C + 1.3 * d
        a, b = c0 - 0.9 * n, c0 + 0.9 * n
        ax.plot([a[0], b[0]], [a[1], b[1]], color=col, lw=3, alpha=0.6)
        ax.add_patch(Polygon([C + 0.25 * d, C - 0.2 * d + 0.18 * n, C - 0.2 * d - 0.18 * n],
                             color=col))

        def proj(P):
            r = P - C
            t = np.dot(c0 - C, d) / np.dot(r, d)
            return C + t * r

        obs = proj(X_true)
        pred = proj(X_est)
        ax.plot([C[0], X_est[0]], [C[1], X_est[1]], color=col, lw=1, ls=":")
        ax.scatter(*obs, marker="x", s=70, color=INK, zorder=4)
        ax.scatter(*pred, s=40, facecolor="white", edgecolor=col, lw=2, zorder=4)
        arrow(ax, pred, obs, color=AMBER, lw=1.8, ms=10)
    ax.scatter(*X_est, s=90, color=GREEN, zorder=4)
    ax.text(X_est[0] + 0.2, X_est[1] + 0.1, "current estimate of 3D point", color=GREEN,
            fontsize=10)
    ax.scatter([5.6], [5.6], marker="x", s=70, color=INK)
    ax.text(5.85, 5.55, "observed pixel (from feature matching)", fontsize=9, color=INK,
            va="center")
    ax.scatter([5.6], [5.0], s=40, facecolor="white", edgecolor=INK, lw=2)
    ax.text(5.85, 4.95, "where the current estimate projects", fontsize=9, color=INK,
            va="center")
    arrow(ax, (5.4, 4.4), (5.8, 4.4), color=AMBER, lw=1.8, ms=10)
    ax.text(5.85, 4.4, "reprojection error", fontsize=9, color=AMBER, va="center")
    ax.set_xlim(-4.5, 10)
    ax.set_ylim(-1.2, 6.2)
    ax.set_title("Bundle adjustment: nudge all cameras and points until every amber arrow "
                 "is as short as possible", color=INK, fontsize=11.5, fontweight="bold")
    save(fig, "pc_bundle_adjustment.jpg")


def fig_slam_drift():
    rng = np.random.default_rng(3)
    n = 200
    th = np.linspace(0, 2 * np.pi, n)
    gt = np.stack([5 * np.cos(th) + 1.5 * np.cos(2 * th), 3.5 * np.sin(th)], -1)
    steps = np.diff(gt, axis=0)
    # odometry: integrate steps with a small heading bias + scale drift
    pos = [gt[0]]
    heading_err = 0.0
    scale = 1.0
    for s in steps:
        heading_err += 0.0016 + rng.normal(0, 0.002)
        scale *= 1 + rng.normal(0.0015, 0.002)
        c, si = np.cos(heading_err), np.sin(heading_err)
        R = np.array([[c, -si], [si, c]])
        pos.append(pos[-1] + scale * R @ s)
    odo = np.array(pos)
    # loop closure: spread the accumulated heading, scale and position error back along the
    # loop (a crude stand-in for pose-graph optimisation)
    final_heading, final_scale = heading_err, scale
    rng = np.random.default_rng(3)
    pos = [gt[0]]
    heading_err, scale = 0.0, 1.0
    for k, s in enumerate(steps):
        heading_err += 0.0016 + rng.normal(0, 0.002)
        scale *= 1 + rng.normal(0.0015, 0.002)
        frac = (k + 1) / len(steps)
        h = heading_err - frac * final_heading
        sc = scale / final_scale ** frac
        c, si = np.cos(h), np.sin(h)
        pos.append(pos[-1] + sc * np.array([[c, -si], [si, c]]) @ s)
    corr = np.array(pos)
    corr = corr - np.linspace(0, 1, n)[:, None] * (corr[-1] - gt[-1])[None]
    fig, ax = plt.subplots(figsize=(9, 6), facecolor=BG)
    clean(ax)
    ax.plot(gt[:, 0], gt[:, 1], color=INK, lw=2, label="true trajectory")
    ax.plot(odo[:, 0], odo[:, 1], color=RED, lw=2, ls="--", label="visual odometry (drifts)")
    ax.plot(corr[:, 0], corr[:, 1], color=GREEN, lw=2, alpha=0.85,
            label="after loop closure")
    ax.scatter(*gt[0], s=80, color=INK, zorder=4)
    ax.text(gt[0, 0] - 0.25, gt[0, 1] + 0.05, "start = end", fontsize=9, color=INK, ha="right")
    ax.scatter(*odo[-1], s=60, color=RED, zorder=4)
    arrow(ax, odo[-1], gt[-1], color=AMBER, lw=1.8)
    ax.text((odo[-1, 0] + gt[-1, 0]) / 2 - 0.25, (odo[-1, 1] + gt[-1, 1]) / 2,
            "loop-closure\nconstraint", color=AMBER, fontsize=9, ha="right")
    ax.set_aspect("equal")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("Small per-frame errors accumulate into drift; recognising a revisited place "
                 "lets SLAM pull the loop shut", color=INK, fontsize=10.5, fontweight="bold")
    save(fig, "pc_slam_drift_loop.jpg")


def fig_depth_alignment():
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), facecolor=BG)
    ax = axes[0]
    clean(ax)
    z_true = rng.uniform(1, 9, 80)
    s_true, b_true = 0.42, 0.6
    z_mono = (z_true - b_true) / s_true * (1 + rng.normal(0, 0.03, 80))
    z_sfm = z_true * (1 + rng.normal(0, 0.02, 80))
    A = np.stack([z_mono, np.ones_like(z_mono)], 1)
    s, b = np.linalg.lstsq(A, z_sfm, rcond=None)[0]
    ax.scatter(z_mono, z_sfm, s=18, color=BLUE, label="sparse SfM points seen in this frame")
    xx = np.linspace(z_mono.min(), z_mono.max(), 10)
    ax.plot(xx, s * xx + b, color=RED, lw=2, label=f"least-squares fit: s = {s:.2f}, b = {b:.2f}")
    ax.set_xlabel("monocular depth at that pixel (arbitrary units)", color=INK)
    ax.set_ylabel("depth from SfM / SLAM (shared scene scale)", color=INK)
    ax.set_title("Per-frame alignment: solve for scale s and shift b", color=INK, fontsize=12,
                 fontweight="bold")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    clean(ax)
    frames = np.arange(60)
    raw = 1.0 + np.cumsum(rng.normal(0, 0.03, 60)) + 0.08 * np.sin(frames / 3)
    ax.plot(frames, raw, color=RED, lw=2, label="raw monocular depth: implied scene scale")
    aligned = 1.0 + rng.normal(0, 0.008, 60)
    ax.plot(frames, aligned, color=GREEN, lw=2, label="after per-frame alignment")
    ax.set_xlabel("frame index", color=INK)
    ax.set_ylabel("scale of frame's depth vs. frame 0", color=INK)
    ax.set_title("Why alignment matters: raw per-frame scale flickers", color=INK, fontsize=12,
                 fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    fig.subplots_adjust(wspace=0.25)
    save(fig, "pc_depth_alignment.jpg")


def fig_method_families():
    fig, ax = plt.subplots(figsize=(15, 7.4), facecolor=BG)
    ax.set_facecolor(BG)
    ax.axis("off")
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 7.6)
    rows = [
        ("A. Classical SfM + MVS\n(COLMAP, GLOMAP)", BLUE,
         ["features +\nmatching", "two-view geometry\n(essential matrix)",
          "register frames (PnP)\n+ triangulate", "bundle\nadjustment", "dense MVS\n+ fusion"]),
        ("B. Visual SLAM / VO\n(ORB-SLAM3, DROID-SLAM)", PURPLE,
         ["track frame-to-\nframe (online)", "keyframes +\nlocal BA", "loop closure\n(pose graph)",
          "trajectory +\nmap", ""]),
        ("C. Depth prior + poses\n(CVD, MegaSaM)", GREEN,
         ["poses from\nA or B", "monocular depth\nper frame", "align scale/shift\nper frame",
          "back-project into\nworld frame", "fuse (voxel / TSDF)"]),
        ("D. Feed-forward 3D model\n(DUSt3R, VGGT, ...)", AMBER,
         ["N frames in", "one transformer\nforward pass", "poses + intrinsics\n+ depth + points",
          "(optional) BA\nrefinement", ""]),
    ]
    for r, (name, col, steps) in enumerate(rows):
        y = 6.3 - r * 1.85
        ax.add_patch(FancyBboxPatch((0.05, y - 0.55), 2.85, 1.1, boxstyle="round,pad=0.05",
                                    facecolor=col, edgecolor="none", alpha=0.9))
        ax.text(1.475, y, name, ha="center", va="center", color="white", fontsize=9.3,
                fontweight="bold")
        x = 3.15
        prev = None
        for s in steps:
            if not s:
                continue
            ax.add_patch(FancyBboxPatch((x, y - 0.5), 2.05, 1.0, boxstyle="round,pad=0.04",
                                        facecolor="white", edgecolor=col, lw=1.8))
            ax.text(x + 1.025, y, s, ha="center", va="center", color=INK, fontsize=9)
            if prev is not None:
                arrow(ax, (prev, y), (x - 0.02, y), color=col)
            prev = x + 2.1
            x += 2.4
    ax.set_title("Four families for video -> camera trajectory + colored point cloud", color=INK,
                 fontsize=13, fontweight="bold")
    save(fig, "pc_method_families.jpg")


def fig_vggt_architecture():
    fig, ax = plt.subplots(figsize=(16, 7.2), facecolor=BG)
    ax.set_facecolor(BG)
    ax.axis("off")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 7.4)

    # input frames
    for i, (y, lab) in enumerate([(5.5, "frame 1\n(reference)"), (3.6, "frame 2"),
                                  (1.7, "frame N")]):
        ax.add_patch(Rectangle((0.2, y - 0.6), 1.3, 1.2, facecolor=["#b7d0e6", "#cfe3d3",
                                                                    "#f0dcc0"][i],
                               edgecolor=INK, lw=1))
        ax.text(0.85, y, lab, ha="center", va="center", fontsize=9, color=INK)
        arrow(ax, (1.55, y), (2.25, y), color=INK)
    ax.text(0.85, 2.65, "...", ha="center", fontsize=16, color=MUTED)
    ax.add_patch(FancyBboxPatch((2.3, 1.0), 1.25, 5.2, boxstyle="round,pad=0.05",
                                facecolor=PURPLE, alpha=0.85, edgecolor="none"))
    ax.text(2.92, 3.6, "DINOv2\npatchify\n(14x14\npatches)", ha="center", va="center",
            color="white", fontsize=9.5, fontweight="bold")

    # token rows
    for y, special in [(5.5, True), (3.6, False), (1.7, False)]:
        x = 3.9
        cam_col = RED if special else AMBER
        ax.add_patch(Rectangle((x, y - 0.22), 0.36, 0.44, facecolor=cam_col, edgecolor="white"))
        x += 0.4
        for _ in range(4):
            ax.add_patch(Rectangle((x, y - 0.22), 0.2, 0.44,
                                   facecolor="#7d8a99" if special else GRAY, edgecolor="white"))
            x += 0.22
        for _ in range(7):
            ax.add_patch(Rectangle((x, y - 0.22), 0.25, 0.44, facecolor=BLUE, alpha=0.8,
                                   edgecolor="white"))
            x += 0.27
        ax.text(x + 0.05, y, "...", va="center", color=MUTED)
        arrow(ax, (x + 0.35, y), (7.25, y), color=INK)
    ax.text(4.08, 6.75, "camera token", fontsize=8, color=RED, ha="center")
    arrow(ax, (4.08, 6.7), (4.08, 5.78), color=RED, lw=0.9, ms=7)
    ax.text(4.83, 6.3, "4 register tokens", fontsize=8, color=MUTED, ha="center")
    arrow(ax, (4.83, 6.25), (4.83, 5.78), color=MUTED, lw=0.9, ms=7)
    ax.text(6.2, 5.95, "K image (patch) tokens", fontsize=8, color=BLUE, ha="center")
    ax.text(3.9, 0.95, "frame 1 gets its own learnable\ncamera + register tokens (red/dark);\n"
            "all other frames share a second set", fontsize=8.5, color=MUTED, va="top")

    # AA transformer
    ax.add_patch(FancyBboxPatch((7.3, 1.0), 3.1, 5.2, boxstyle="round,pad=0.05",
                                facecolor="white", edgecolor=INK, lw=1.6))
    ax.text(8.85, 5.85, "Alternating-Attention\ntransformer (x 24)", ha="center", va="top",
            fontsize=10.5, fontweight="bold", color=INK)
    ax.add_patch(FancyBboxPatch((7.6, 3.55), 2.5, 0.9, boxstyle="round,pad=0.04",
                                facecolor=CYAN, alpha=0.85, edgecolor="none"))
    ax.text(8.85, 4.0, "frame-wise self-attention\n(tokens see own frame)", ha="center",
            va="center", fontsize=9, color="white", fontweight="bold")
    ax.add_patch(FancyBboxPatch((7.6, 2.05), 2.5, 0.9, boxstyle="round,pad=0.04",
                                facecolor=GREEN, alpha=0.9, edgecolor="none"))
    ax.text(8.85, 2.5, "global self-attention\n(tokens see all frames)", ha="center",
            va="center", fontsize=9, color="white", fontweight="bold")
    arrow(ax, (8.85, 3.5), (8.85, 3.0), color=INK)
    ax.annotate("", xy=(7.5, 4.0), xytext=(7.5, 2.5),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, connectionstyle="arc3,rad=-0.6"))
    ax.text(8.85, 1.35, "~1.2B parameters, no cross-attention,\nno 3D-specific layers",
            ha="center", fontsize=8.5, color=MUTED)

    # heads
    arrow(ax, (10.45, 4.9), (11.25, 5.6), color=INK)
    arrow(ax, (10.45, 3.0), (11.25, 2.7), color=INK)
    ax.add_patch(FancyBboxPatch((11.3, 5.0), 1.9, 1.2, boxstyle="round,pad=0.05",
                                facecolor=RED, alpha=0.85, edgecolor="none"))
    ax.text(12.25, 5.6, "camera head\n(4 attn layers\n+ linear)", ha="center", va="center",
            color="white", fontsize=9, fontweight="bold")
    ax.text(13.45, 5.6, "per frame: g = [q, t, f]\nquaternion q (4)\ntranslation t (3)\n"
            "field of view f (2)", va="center", fontsize=9, color=INK)
    ax.add_patch(FancyBboxPatch((11.3, 1.6), 1.9, 2.2, boxstyle="round,pad=0.05",
                                facecolor=BLUE, alpha=0.85, edgecolor="none"))
    ax.text(12.25, 2.7, "DPT head\n(tokens ->\ndense maps)", ha="center", va="center",
            color="white", fontsize=9, fontweight="bold")
    ax.text(13.45, 3.25, "depth map D + confidence", va="center", fontsize=9, color=INK)
    ax.text(13.45, 2.7, "point map P + confidence\n(in frame-1 coordinates)", va="center",
            fontsize=9, color=INK)
    ax.text(13.45, 2.05, "tracking features T", va="center", fontsize=9, color=INK)
    arrow(ax, (14.6, 1.85), (14.6, 1.15), color=INK)
    ax.add_patch(FancyBboxPatch((13.4, 0.35), 2.4, 0.75, boxstyle="round,pad=0.04",
                                facecolor=GRAY, edgecolor="none"))
    ax.text(14.6, 0.72, "tracking head (CoTracker2)\n-> 2D tracks of query points",
            ha="center", va="center", fontsize=8.5, color=INK)
    ax.set_title("VGGT: N images in, cameras + depth + point maps + tracks out, in one forward "
                 "pass", color=INK, fontsize=13, fontweight="bold")
    save(fig, "pc_vggt_architecture.jpg")


def fig_vggt_attention_masks():
    N, K = 3, 4
    T = N * K
    frame_mask = np.zeros((T, T))
    for i in range(N):
        frame_mask[i * K:(i + 1) * K, i * K:(i + 1) * K] = 1
    global_mask = np.ones((T, T))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), facecolor=BG)
    fig.subplots_adjust(wspace=0.45)
    for ax, m, title, sub in [
        (axes[0], frame_mask, "Frame-wise attention", "cost ~ N K^2  (grows linearly in N)"),
        (axes[1], global_mask, "Global attention", "cost ~ (N K)^2  (grows quadratically in N)"),
    ]:
        ax.imshow(m, cmap="Blues", vmin=-0.2, vmax=1.2)
        for k in range(1, N):
            ax.axhline(k * K - 0.5, color=INK, lw=1)
            ax.axvline(k * K - 0.5, color=INK, lw=1)
        ax.set_xticks([K / 2 - 0.5 + i * K for i in range(N)])
        ax.set_xticklabels([f"frame {i + 1}" for i in range(N)])
        ax.set_yticks([K / 2 - 0.5 + i * K for i in range(N)])
        ax.set_yticklabels([f"frame {i + 1}" for i in range(N)])
        ax.set_xlabel("keys (tokens being looked at)", color=INK)
        ax.set_ylabel("queries (tokens doing the looking)", color=INK)
        ax.set_title(f"{title}\n{sub}", color=INK, fontsize=11.5, fontweight="bold")
        ax.tick_params(colors=MUTED, labelsize=9)
    fig.text(0.5, 0.0, "Toy example: N = 3 frames, K = 4 tokens per frame. Blue = allowed to "
             "attend. VGGT alternates the two patterns, 24 times each.", ha="center",
             color=MUTED, fontsize=9.5)
    save(fig, "pc_vggt_attention_masks.jpg")


def fig_vggt_runtime():
    frames = np.array([1, 2, 4, 8, 10, 20, 50, 100, 200])
    secs = np.array([0.04, 0.05, 0.07, 0.11, 0.14, 0.31, 1.04, 3.12, 8.75])
    mem = np.array([1.88, 2.07, 2.45, 3.23, 3.63, 5.58, 11.41, 21.15, 40.63])
    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor=BG)
    clean(ax)
    ax.plot(frames, secs, "o-", color=BLUE, lw=2, label="runtime (s)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of input frames", color=INK)
    ax.set_ylabel("backbone runtime (s)", color=BLUE)
    ax2 = ax.twinx()
    ax2.plot(frames, mem, "s--", color=RED, lw=2, label="peak memory (GB)")
    ax2.set_ylabel("peak GPU memory (GB)", color=RED)
    ax2.tick_params(colors=MUTED, labelsize=8)
    for s in ax2.spines.values():
        s.set_color(GRAY)
    ax.axhline(1.0, color=GRAY, lw=0.8, ls=":")
    ax.text(1.1, 1.08, "1 second", fontsize=8, color=MUTED)
    ax2.axhline(80, color=GRAY, lw=0.8, ls=":")
    ax2.text(1.1, 81.5, "80 GB = one H100's memory", fontsize=8, color=MUTED)
    ax2.set_ylim(0, 90)
    ax.set_title("VGGT backbone cost on one H100 (336 x 518 images), from the paper's Table 9",
                 color=INK, fontsize=11, fontweight="bold")
    lines = ax.get_lines()[:1] + ax2.get_lines()[:1]
    ax.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=9,
              loc="center left")
    save(fig, "pc_vggt_runtime.jpg")


def fig_pointmap_two_views():
    c1, t1 = np.array([0.0, 0.0, 0.0]), np.array([0.0, -0.3, 4.0])
    c2, t2 = np.array([1.8, 0.4, 0.8]), np.array([0.2, -0.4, 4.0])
    rgb1, depth1, w1, _, axes1 = render(c1, t1)
    rgb2, depth2, w2, _, _ = render(c2, t2)
    r1, u1, f1 = axes1

    def to_cam1(w):
        d = np.nan_to_num(w - c1, nan=1e6, posinf=1e6, neginf=-1e6)
        return np.stack([d @ r1, -(d @ u1), d @ f1], -1)  # X right, Y down, Z fwd of camera 1

    P1, P2 = to_cam1(w1), to_cam1(w2)
    fig = plt.figure(figsize=(15, 5), facecolor=BG)
    for k, (img, title) in enumerate([(rgb1, "image 1 (reference)"), (rgb2, "image 2")]):
        ax = fig.add_subplot(1, 3, k + 1)
        ax.imshow(img)
        ax.set_title(title, color=INK, fontsize=12, fontweight="bold")
        ax.axis("off")
    ax = fig.add_subplot(1, 3, 3, projection="3d")
    s = 3
    for P, col, lab in [(P1, BLUE, "point map 1"), (P2, RED, "point map 2")]:
        Q = P[::s, ::s].reshape(-1, 3)
        Q = Q[np.isfinite(Q).all(1) & (Q[:, 2] < 9) & (np.abs(Q[:, 0]) < 5)]
        ax.scatter(Q[:, 0], Q[:, 2], -Q[:, 1], s=1.5, color=col, alpha=0.5, label=lab,
                   depthshade=False)
    ax.set_xlabel("X", color=MUTED)
    ax.set_ylabel("Z", color=MUTED)
    ax.set_zlabel("-Y", color=MUTED)
    ax.view_init(elev=26, azim=-58)
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(0, 7.5)
    ax.set_zlim(-1.5, 3.5)
    ax.set_box_aspect((9, 7.5, 5))
    ax.tick_params(labelsize=7, colors=MUTED)
    ax.set_facecolor(BG)
    ax.legend(frameon=False, fontsize=9, markerscale=6, loc="upper left")
    ax.set_title("both point maps, in camera-1 coordinates", color=INK, fontsize=12,
                 fontweight="bold")
    fig.text(0.5, 0.02, "A point map stores, for every pixel, an (X, Y, Z) point in ONE shared "
             "frame. Where the views overlap, the two clouds land on the same surfaces; image 2 "
             "also adds regions image 1 never saw.", ha="center", color=MUTED, fontsize=10)
    save(fig, "pc_pointmap_two_views.jpg")


if __name__ == "__main__":
    fig_pinhole()
    fig_unprojection_demo()
    fig_affine_depth()
    fig_fov_error()
    fig_scale_ambiguity()
    fig_triangulation()
    fig_epipolar()
    fig_bundle_adjustment()
    fig_slam_drift()
    fig_depth_alignment()
    fig_method_families()
    fig_vggt_architecture()
    fig_vggt_attention_masks()
    fig_vggt_runtime()
    fig_pointmap_two_views()
