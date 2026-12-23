#!/usr/bin/env python3
"""[2026-12-17] Plots of the rocket run (input_Rocket).

    python3 tests/FlowNozzleCutSolid/reference/rocket_plots.py <plot_file dir> [<out dir>] [--gif]

<out>/rocket_history.png  chamber pressure (centreline, x = 20), flame anchor (most upstream centreline cell with
                          Y_Product > 0.5) and thrust per unit depth at the exit plane,
                          F = 2 int_0^he (rho u^2 + p - p_amb) dy  (both halves), against time;
<out>/rocket_history.csv  the numbers;
<out>/rocket_final.png    the last frame (pressure, Mach number with the sonic line, temperature with the plume
                          boundary Y_Air = 0.5 and the burnt boundary Y_Product = 0.5);
<out>/rocket.gif          the same three panels for every frame (--gif).
The half domain is mirrored about y = 0 for the pictures.
"""
import glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import yt

yt.set_log_level(40)
G, XT, XE, HE, P_AMB = 1.2, 60.0, 160.0, 30.0, 0.1
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 13,
                     "xtick.labelsize": 13, "ytick.labelsize": 13})
KEYS = ("pressure", "density", "velocityx", "velocityy", "T", "phi", "Y_Product", "Y_Air", "Y_Fuel")


def load(pf):
    ds = yt.load(pf)
    cg = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)
    f = {k: cg["boxlib", k].d[:, :, 0] for k in KEYS}
    lo, hi, n = ds.domain_left_edge.d, ds.domain_right_edge.d, ds.domain_dimensions
    x = lo[0] + (np.arange(n[0]) + 0.5) * (hi[0] - lo[0]) / n[0]
    y = lo[1] + (np.arange(n[1]) + 0.5) * (hi[1] - lo[1]) / n[1]
    return float(ds.current_time), x, y, f


def mirror(a, odd=False):
    return np.concatenate([(-1 if odd else 1) * a[:, ::-1], a], axis=1)


def frame_fig(t, x, y, f):
    ym = np.concatenate([-y[::-1], y])
    sol = mirror(f["phi"]) < 0.5
    c = np.sqrt(G * np.maximum(f["pressure"], 1e-12) / np.maximum(f["density"], 1e-12))
    M = np.sqrt(f["velocityx"] ** 2 + f["velocityy"] ** 2) / c
    asp = (2 * y[-1]) / (x[-1] - x[0])                       # mirrored height / length
    W = 11 if asp > 0.45 else 15
    fig, axs = plt.subplots(4, 1, figsize=(W, 3 * (W * 0.92 * asp + 0.9) + 3.2), sharex=True,
                            gridspec_kw=dict(height_ratios=[1, 1, 1, max(0.55, 0.9 * asp / 0.6)]))
    panels = [(mirror(f["pressure"]), dict(norm=LogNorm(0.03, 5), cmap="inferno"), "$p/p_0$ (chamber 10 atm = 1)"),
              (mirror(M), dict(vmin=0, vmax=5, cmap="viridis"), "Mach number"),
              (mirror(f["T"]), dict(vmin=0.3, vmax=11, cmap="magma"), "$T/T_0$")]
    for ax, (a, kw, lab) in zip(axs[:3], panels):
        im = ax.pcolormesh(x, ym, np.ma.masked_where(sol, a).T, shading="auto", **kw)
        ax.contourf(x, ym, sol.T.astype(float), levels=[0.5, 1.5], colors=["0.65"])
        ax.set_aspect("equal"); ax.set_ylabel("$y$")
        fig.colorbar(im, ax=ax, label=lab, shrink=0.9, pad=0.01)
    axs[1].contour(x, ym, np.where(sol, 0, mirror(M)).T, levels=[1.0], colors="w", linewidths=1.0)
    axs[2].contour(x, ym, np.where(sol, 0, mirror(f["Y_Air"])).T, levels=[0.5], colors="cyan", linewidths=1.0)
    axs[2].contour(x, ym, np.where(sol, 0, mirror(f["Y_Product"])).T, levels=[0.5], colors="lime", linewidths=1.0)
    axs[1].text(0.005, 0.95, "white: sonic line", transform=axs[1].transAxes, va="top", color="w", fontsize=13)
    axs[2].text(0.005, 0.95, "green: burnt gas    cyan: air", transform=axs[2].transAxes, va="top", color="w", fontsize=13)
    # centreline Mach number and pressure: shock cells (Mach diamonds) show as a periodic saw-tooth downstream of the exit
    ax = axs[3]; fl = f["phi"][:, 0] >= 0.5
    ax.plot(x[fl], M[fl, 0], "-", color="C0", lw=1.8, label="Numerical Mach (centreline)")
    ax.set_ylabel("centreline $M$"); ax.set_ylim(0, 6); ax.axvline(XE, color="0.5", ls=":", lw=1.2)
    ax2 = ax.twinx(); ax2.plot(x[fl], f["pressure"][fl, 0] / P_AMB, "-", color="C3", lw=1.5, label="Numerical $p/p_{amb}$")
    ax2.set_ylabel("$p/p_{amb}$", color="C3"); ax2.set_yscale("log"); ax2.set_ylim(0.1, 30)
    ax.legend(loc="upper left"); ax2.legend(loc="upper right")
    axs[-1].set_xlabel("$x$ (half-reaction lengths)")
    fig.suptitle("Rocket Firing Into 1 atm Air, Flame Held At The Throat, $t$ = %.1f" % t, y=0.995)
    fig.tight_layout()
    pos0 = axs[0].get_position(); p3 = axs[3].get_position()      # line the profile panel up with the images
    axs[3].set_position([pos0.x0, p3.y0, pos0.width, p3.height]); ax2.set_position(axs[3].get_position())
    return fig


def main(d, out, gif):
    os.makedirs(out, exist_ok=True)
    # several plot_file dirs (a run and its restarts) may be given comma-separated; frames are merged by step number
    pfs = sorted(sum((glob.glob(os.path.join(dd, "*cell")) for dd in d.split(",")), []),
                 key=lambda q: int(os.path.basename(q)[:-4]))
    seen = set(); pfs = [q for q in pfs if not (os.path.basename(q) in seen or seen.add(os.path.basename(q)))]
    rows, imgs = [], []
    for pf in pfs:
        t, x, y, f = load(pf)
        j0 = 0
        ic = np.argmin(np.abs(x - 20.0)); ie = np.argmin(np.abs(x - (XE - 1.0)))
        pc = f["pressure"][ic, j0]
        burnt = (f["Y_Product"][:, j0] > 0.5) & (f["phi"][:, j0] >= 0.5)
        xa = x[burnt].min() if burnt.any() else np.nan
        dy = y[1] - y[0]
        m = (y <= HE) & (f["phi"][ie] >= 0.5)
        F = 2 * np.sum((f["density"][ie] * f["velocityx"][ie] ** 2 + f["pressure"][ie] - P_AMB)[m]) * dy
        mdot = 2 * np.sum((f["density"][ie] * f["velocityx"][ie])[m]) * dy
        rows.append((t, pc, xa, F, mdot))
        if gif:
            fig = frame_fig(t, x, y, f); fig.canvas.draw()
            from PIL import Image
            imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])); plt.close(fig)
    A = np.array(rows)
    np.savetxt(os.path.join(out, "rocket_history.csv"), A, delimiter=",", header="t,p_chamber,x_flame_anchor,thrust,mdot_exit",
               comments="")
    fig = frame_fig(*load(pfs[-1])); fig.savefig(os.path.join(out, "rocket_final.png"), dpi=130); plt.close(fig)
    fig, axs = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    axs[0].plot(A[:, 0], A[:, 1], "-", lw=2, label="Numerical"); axs[0].set_ylabel("chamber $p/p_0$")
    axs[1].plot(A[:, 0], A[:, 2], "-", lw=2, label="Numerical"); axs[1].axhline(XT, color="0.4", ls=":", lw=1.5)
    axs[1].axhspan(XT - 2, XT + 2, color="orange", alpha=0.25, label="igniter box")
    axs[1].set_ylabel("flame anchor $x$"); axs[1].set_ylim(0, XE)
    axs[2].plot(A[:, 0], A[:, 3], "-", lw=2, label="Numerical"); axs[2].set_ylabel("thrust (per depth)")
    axs[2].axhline(0, color="0.5", lw=1)
    axs[-1].set_xlabel("$t$")
    for a in axs: a.legend(loc="best")
    axs[0].set_title("Chamber Pressure, Flame Anchor And Thrust")
    fig.tight_layout(); fig.savefig(os.path.join(out, "rocket_history.png"), dpi=140); plt.close(fig)
    if gif:
        imgs[0].save(os.path.join(out, "rocket.gif"), save_all=True, append_images=imgs[1:], duration=170, loop=0)
    print("frames", len(pfs), "last t %.1f p_c %.3f anchor %.2f thrust %.3f mdot %.3f" % tuple(A[-1]))


if __name__ == "__main__":
    a = [s for s in sys.argv[1:] if not s.startswith("--")]
    main(a[0], a[1] if len(a) > 1 else os.path.join(a[0], "..", "figs"), "--gif" in sys.argv)
