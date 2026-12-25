#!/usr/bin/env python3
"""[2026-12-23] Publication movie of the 2D planar SI rocket engine (input_Rocket_Engine_SI).

Split view about the symmetry plane y = 0:
  top    : numerical schlieren |grad ln rho| (log scale)
  bottom : temperature T (default), or with FIELD=Y_Product the product mass fraction (burnt gas). Chemistry in this deck is a one-step Fuel -> Product
           reaction forced in the chamber flame holder only (chem.T_min blocks Arrhenius burning elsewhere), so
           the heat release (chem_heat) is zero in the plume; Y_Product shows where the burnt gas goes and how it
           mixes with the ambient air.
Nozzle walls (phi < 0.5) are drawn in grey.

Usage:
  rocket_movie.py <dir of NNNNNcell plotfiles> <out.gif|out.mp4> [step]   (movie)
  rocket_movie.py <NNNNNcell> <out.png>                                    (one frame)
  FIELD=Y_Product rocket_movie.py ...                                      (product fraction below the axis)
"""
import glob, os, subprocess, sys, tempfile
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import yt

yt.set_log_level(40)
plt.rcParams.update({"font.size": 20, "axes.titlesize": 22, "axes.labelsize": 21,
                     "xtick.labelsize": 18, "ytick.labelsize": 18})


FIELD = os.environ.get("FIELD", "T")       # bottom-half field: "T" (default) or "Y_Product"
BOTTOM = {"T": dict(cmap="magma", vmin=250.0, vmax=3500.0, name="Temperature", cbar="Temperature, $T$ [K]"),
          "Y_Product": dict(cmap="inferno", vmin=0.0, vmax=1.0, name="Product Mass Fraction",
                            cbar="Product Mass Fraction, $Y_{\\mathrm{Product}}$")}[FIELD]


def render(pf, dpi=100):
    ds = yt.load(pf)
    cg = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)
    t = float(ds.current_time)
    g = lambda k: cg["boxlib", k].d[:, :, 0]
    rho, phi, YP = g("density"), g("phi"), g(FIELD)
    n = ds.domain_dimensions
    L = float((ds.domain_right_edge[0] - ds.domain_left_edge[0]) / n[0])
    x = (np.arange(n[0]) + 0.5) * L
    y = (np.arange(n[1]) + 0.5) * L
    gx, gy = np.gradient(np.log(np.maximum(rho, 1e-12)), L, L)
    sch = np.hypot(gx, gy)                                    # 1/m
    sol = phi < 0.5

    fig, ax = plt.subplots(figsize=(16, 10), dpi=dpi)
    im1 = ax.pcolormesh(x, y, np.ma.masked_where(sol, sch).T, shading="auto", cmap="Greys",
                        norm=LogNorm(0.01 / L, 1.0 / L), rasterized=True)
    im2 = ax.pcolormesh(x, -y, np.ma.masked_where(sol, YP).T, shading="auto", cmap=BOTTOM["cmap"],
                        vmin=BOTTOM["vmin"], vmax=BOTTOM["vmax"], rasterized=True)
    for s in (1, -1):
        ax.contourf(x, s * y, sol.T.astype(float), levels=[0.5, 1.5], colors=["0.55"])
        ax.contour(x, s * y, sol.T.astype(float), levels=[0.5], colors="k", linewidths=1.0)
    ax.axhline(0, color="w", lw=1.5)

    ax.set_aspect("equal")
    ax.set_xlim(0, n[0] * L)
    ax.set_ylim(-n[1] * L, n[1] * L)
    ax.set_xlabel("Axial Distance, $x$ [m]")
    ax.set_ylabel("Transverse Distance, $y$ [m]")

    c1 = fig.colorbar(im1, cax=ax.inset_axes([1.015, 0.52, 0.02, 0.46]))
    c1.set_label(r"Numerical Schlieren, $|\nabla \ln\rho|$")
    c2 = fig.colorbar(im2, cax=ax.inset_axes([1.015, 0.02, 0.02, 0.46]))
    c2.set_label(BOTTOM["cbar"], labelpad=12)
    ax.set_title("Planar Rocket Nozzle Exhaust: 40 atm Chamber Into 1 atm Air, $t$ = %5.2f ms" % (t * 1e3))
    fig.subplots_adjust(left=0.08, right=0.87, bottom=0.08, top=0.94)
    return fig


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    step = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    if src.rstrip("/").endswith("cell"):
        fig = render(src, dpi=150)
        fig.savefig(out, dpi=150)
        sys.exit(0)
    pfs = sorted(glob.glob(os.path.join(src, "*cell")), key=lambda q: int(os.path.basename(q)[:-4]))[::step]
    if out.endswith(".mp4"):
        tmp = tempfile.mkdtemp(prefix="rocket_movie_", dir=os.path.dirname(os.path.abspath(out)))
        for i, pf in enumerate(pfs):
            fig = render(pf)
            fig.savefig(os.path.join(tmp, "f%05d.png" % i))
            plt.close(fig)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "12", "-i", os.path.join(tmp, "f%05d.png"),
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "18", out], check=True)
        print("frames", len(pfs), "png frames kept in", tmp)
    else:
        from PIL import Image
        # ONE fixed palette for every frame (a per-frame adaptive palette makes the same value change colour from
        # frame to frame): the bottom colormap, the schlieren grey ramp, and the wall grey / black / white.
        cols = np.vstack([plt.get_cmap(BOTTOM["cmap"])(np.linspace(0, 1, 140))[:, :3],
                          plt.get_cmap("Greys")(np.linspace(0, 1, 110))[:, :3],
                          [[0.55, 0.55, 0.55], [0, 0, 0], [1, 1, 1]]])
        pal = Image.new("P", (1, 1))
        pal.putpalette(list((np.round(cols * 255).astype(int)).ravel()) + [0] * (3 * (256 - len(cols))))
        imgs = []
        for pf in pfs:
            fig = render(pf)
            fig.canvas.draw()
            imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
                        .quantize(palette=pal, dither=Image.Dither.NONE))
            plt.close(fig)
        imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=100, loop=0)
        print("frames", len(imgs))
