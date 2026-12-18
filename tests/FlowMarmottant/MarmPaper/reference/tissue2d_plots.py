#!/usr/bin/env python3
"""[2026-12-17] Plots of the PLANAR 2-D coated bubble next to the PEG gel (input_06Exp_Cattaneo_HighPa_Tissue_2D).

    python3 tests/FlowMarmottant/MarmPaper/reference/tissue2d_plots.py <plot_file dir> [<out dir>] [--gif]

Gas = 1 - eta; gel = Y_gel; the undeformed gel surface is y = zs (species.ic constant zs, read from the deck copy in
the metadata, default 3.55 um).  Writes
  <out>/t2d_history.png/.csv  equivalent radius R = sqrt(A_gas/pi) (thermo.dat gas_volume = area per unit depth),
                              gas centroid y_c (toward the gel is +y), gap = gel surface on the axis - top of the bubble,
                              and the S1 running maxima (sonopor.dat: wall shear, areal strain);
  <out>/t2d_snapshots.png     six frames: speed, bubble outline (eta = 0.5, white), gel surface (Y_gel = 0.5, cyan);
  <out>/t2d.gif               every frame (--gif).
"""
import glob, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yt

yt.set_log_level(40)
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 13,
                     "xtick.labelsize": 13, "ytick.labelsize": 13})
HALF = 9e-6           # half width of the picture window (m)
UM, US = 1e6, 1e6


def zs_of(d):
    for m in (os.path.join(d, "metadata"), os.path.join(d, "..", "metadata")):
        if os.path.exists(m):
            g = re.search(r"species\.ic\.expression\.constant\.zs\s*=\s*(\S+)", open(m).read())
            if g:
                return float(g.group(1))
    return 3.55e-6


def load(pf):
    ds = yt.load(pf)
    lev = ds.index.max_level
    dx = (ds.domain_right_edge.d - ds.domain_left_edge.d) / ds.domain_dimensions / 2 ** lev
    lo = np.array([-HALF, -HALF, 0.0]); n = np.ceil(2 * HALF / dx[:2]).astype(int)
    lo[:2] = np.floor(lo[:2] / dx[:2]) * dx[:2]
    cg = ds.covering_grid(lev, lo, [n[0], n[1], 1])
    f = {k: cg["boxlib", k].d[:, :, 0] for k in ("eta", "Y_gel", "velocityx", "velocityy", "pressure")}
    x = lo[0] + (np.arange(n[0]) + 0.5) * dx[0]; y = lo[1] + (np.arange(n[1]) + 0.5) * dx[1]
    return float(ds.current_time), x, y, f


def measures(x, y, f):
    g = np.clip(1 - f["eta"], 0, 1); X, Y = np.meshgrid(x, y, indexing="ij")
    yc = (g * Y).sum() / max(g.sum(), 1e-30)
    i0 = np.argmin(np.abs(x))
    col_g, col_s = g[i0], f["Y_gel"][i0]
    top = y[col_g > 0.5].max() if (col_g > 0.5).any() else np.nan
    gel = y[col_s > 0.5].min() if (col_s > 0.5).any() else np.nan
    vy_max = np.max(f["velocityy"][np.abs(x) < 1e-6][:, (y < gel) if np.isfinite(gel) else slice(None)])
    return yc, top, gel, vy_max


def frame(ax, t, x, y, f, zs, cb=True):
    sp = np.hypot(f["velocityx"], f["velocityy"])
    im = ax.pcolormesh(x * UM, y * UM, sp.T, shading="auto", cmap="viridis", vmin=0, vmax=8)
    ax.contour(x * UM, y * UM, f["eta"].T, levels=[0.5], colors="w", linewidths=1.6)
    ax.contour(x * UM, y * UM, f["Y_gel"].T, levels=[0.5], colors="cyan", linewidths=1.6)
    ax.axhline(zs * UM, color="cyan", ls=":", lw=1)
    ax.set_aspect("equal"); ax.set_title("$t$ = %.2f µs" % (t * US))
    return im


def main(d, out, gif):
    os.makedirs(out, exist_ok=True)
    pfs = sorted(glob.glob(os.path.join(d, "*cell")))
    zs = zs_of(d)
    rows, frames = [], []
    for pf in pfs:
        t, x, y, f = load(pf)
        rows.append((t,) + measures(x, y, f))
        frames.append(pf)
    A = np.array(rows)
    th = np.genfromtxt(os.path.join(d, "thermo.dat"), names=True)
    son = np.loadtxt(d + "_sonopor.dat") if os.path.exists(d + "_sonopor.dat") else None
    np.savetxt(os.path.join(out, "t2d_history.csv"), A, delimiter=",",
               header="t,gas_centroid_y,bubble_top_y,gel_surface_y_axis,max_vy_axis_below_gel", comments="")

    R = np.sqrt(th["gas_volume"] / np.pi)
    fig, axs = plt.subplots(4, 1, figsize=(9, 12), sharex=True)
    axs[0].plot(th["time"] * US, R * UM, "-", lw=1.5, label="Numerical"); axs[0].set_ylabel("$R_{eq}$ (µm)")
    axs[1].plot(A[:, 0] * US, A[:, 1] * UM, "-", lw=2, label="Numerical, gas centroid")
    axs[1].set_ylabel("$y_c$ (µm)")
    axs[2].plot(A[:, 0] * US, (A[:, 3] - A[:, 2]) * UM, "-", lw=2, label="Numerical, bubble top to gel")
    axs[2].plot(A[:, 0] * US, (A[:, 3] - zs) * UM, "--", lw=2, label="Numerical, gel surface displacement")
    axs[2].axhline(0, color="0.5", lw=1); axs[2].set_ylabel("µm")
    if son is not None:
        axs[3].semilogy(son[:, 1] * US, son[:, 4], "-", lw=2, label="Numerical, wall shear (running max, Pa)")
        axs[3].semilogy(son[:, 1] * US, son[:, 11] * 1e4, "--", lw=2, label="Numerical, areal strain x 10$^4$")
        axs[3].set_ylabel("S1 maxima")
    axs[-1].set_xlabel("$t$ (µs)")
    for a in axs: a.legend(loc="best")
    axs[0].set_title("Planar 2-D Coated Bubble Beside A PEG Gel, 160 kPa Drive")
    fig.tight_layout(); fig.savefig(os.path.join(out, "t2d_history.png"), dpi=140); plt.close(fig)

    sel = np.unique(np.linspace(0, len(frames) - 1, 6).round().astype(int))
    fig, axs = plt.subplots(2, 3, figsize=(14, 9.5), sharex=True, sharey=True)
    for ax, k in zip(axs.flat, sel):
        im = frame(ax, *load(frames[k]), zs)
    for a in axs[-1]: a.set_xlabel("$x$ (µm)")
    for a in axs[:, 0]: a.set_ylabel("$y$ (µm)")
    fig.colorbar(im, ax=axs, label="speed (m/s)", shrink=0.8)
    fig.suptitle("Bubble (White) And Gel Surface (Cyan, Dotted = Undeformed)")
    fig.savefig(os.path.join(out, "t2d_snapshots.png"), dpi=140, bbox_inches="tight"); plt.close(fig)

    if gif:
        from PIL import Image
        imgs = []
        for pf in frames:
            fig, ax = plt.subplots(figsize=(7, 6.4))
            im = frame(ax, *load(pf), zs); fig.colorbar(im, ax=ax, label="speed (m/s)")
            ax.set_xlabel("$x$ (µm)"); ax.set_ylabel("$y$ (µm)"); fig.tight_layout(); fig.canvas.draw()
            imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])); plt.close(fig)
        imgs[0].save(os.path.join(out, "t2d.gif"), save_all=True, append_images=imgs[1:], duration=90, loop=0)
    print("frames", len(frames), "R range %.2f-%.2f um" % (R.min() * UM, R.max() * UM),
          "yc end %.3f um, gel disp min/max %.3f/%.3f um, min gap %.3f um" % (
              A[-1, 1] * UM, np.nanmin(A[:, 3] - zs) * UM, np.nanmax(A[:, 3] - zs) * UM, np.nanmin(A[:, 3] - A[:, 2]) * UM))


if __name__ == "__main__":
    a = [s for s in sys.argv[1:] if not s.startswith("--")]
    main(a[0], a[1] if len(a) > 1 else os.path.join(a[0], "..", "figs"), "--gif" in sys.argv)
