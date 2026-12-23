#!/usr/bin/env python3
"""[2026-12-17] GIF of the nozzle detonation (input_Detonation): pressure (log) with the burnt-gas boundary
Y_Product = 0.5 (cyan), solid grey; one frame per plotfile.
    python3 tests/FlowNozzleCutSolid/reference/detonation_gif.py <plot_file dir> <out.gif> [fps]
"""
import glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detonation_plots import load

plt.rcParams.update({"font.size": 14, "axes.titlesize": 15})
d, out = sys.argv[1], sys.argv[2]
fps = float(sys.argv[3]) if len(sys.argv) > 3 else 6
imgs = []
for pf in sorted(glob.glob(os.path.join(d, "*cell"))):
    t, x, y, f = load(pf)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    p = np.ma.masked_where(f["phi"] < 0.5, f["pressure"])
    im = ax.pcolormesh(x, y, p.T, norm=LogNorm(0.1, 60), cmap="inferno", shading="auto")
    ax.contourf(x, y, (f["phi"] < 0.5).T.astype(float), levels=[0.5, 1.5], colors=["0.7"])
    ax.contour(x, y, np.where(f["phi"] >= 0.5, f["Y_Product"], 0).T, levels=[0.5], colors="cyan", linewidths=1.0)
    ax.set_aspect("equal"); ax.set_xlabel("$x$ (half-reaction lengths)"); ax.set_ylabel("$y$")
    ax.set_title("Detonation From The Nozzle Throat, $t$ = %.2f" % t)
    fig.colorbar(im, ax=ax, label="$p/p_0$", shrink=0.9)
    fig.canvas.draw()
    imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    plt.close(fig)
imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)
print(out, len(imgs), "frames")
