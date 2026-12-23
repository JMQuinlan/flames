#!/usr/bin/env python3
"""
cattaneo_06_v0076 -- the 06Exp bubble against the APS Gallery of Fluid Motion video V0076 (Cattaneo, Presse, Shakya,
Supponen, "Jet formation of ultrasound-driven microbubbles near a substrate"; frames built by make_gallery_v0076.py
into gallery_v0076.npz).  Same two figures as the Extended Data Fig. 3 (PEG hydrogel) and Fig. 1 comparisons:

  <stem>_v0076                   4 x 6 tiles: video frames, the simulation at the matched times, video, simulation;
                                 the simulated eta isosurface shaded and semi-transparent (cattaneo_06_fig1
                                 surface_alpha) so the jet inside the bubble shows through
  <stem>_v0076_overlay           2 x 6: the video frames with the simulated outline (silhouette) on top in red

What is compared (printed and to be said in the caption): the video bubble is an UNCOATED air bubble, R = 36 um, on
GLASS, 30 kPa at 100 kHz; the 06Exp bubble is coated, R0 = 2.95 um, 142.3 kPa at 1 MHz.  Both are near resonance and
both jet towards the substrate after a conical collapse, so the comparison is made in units of the bubble size and
the drive period:
  * time: in drive cycles about the FIRST JET of each (video: camera frame 116; simulation: --v0076-jet, default
    6.87 us paper time, the first conical collapse of the 06Exp HighPa run).  Tile k is video camera frame
    jet + k0 + k (2 us = 0.2 cycle apart) and simulation paper time t_jet + (k0 + k) * 0.2 / f_sim.
  * size: the simulated bubble is scaled by R_video / R0 = 36 / 2.95 into the video's micrometres, so a bubble at its
    rest radius covers the same area in both rows; the scale bars are 50 um (video) and 50 R0/R_video um (sim).
  * registration, substrate fixed (lab frame): substrate on substrate (vertical; the video's substrate is at the
    TOP, so the simulation is drawn unflipped, as Extended Data Fig. 3); horizontally ONE offset, the silhouette
    centroid of the jet tile (else the first tile with a surface) on the video bubble centroid of that frame, the
    other tiles moving with the simulated gas centroid (cattaneo_06_fig1 F1 register = "centroid": every tile on
    its own video centroid, as before).
Simulation frames: from the plotfiles (pipeline, cattaneo_06exp.post), or, without plotfiles, from the rendered
3dside GIF frames of an earlier analysis (EPS: every projected triangle with its shading, in paint order):
    python3 cattaneo_06_v0076.py --gif-frames <figdir>/<stem>_gif_frames --figdir OUT [--stem S]
Video frames: APS Gallery of Fluid Motion V0076 -- the caption must credit the authors (and permission/licence of the
gallery video must be checked before publication).
"""
import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "..", "..", "FlowRayleighPlesset", "reference"))
import cattaneo_06_common as cc          # noqa: E402
import cattaneo_06_gif as G              # noqa: E402
import cattaneo_06_fig1 as F             # noqa: E402
from sch20_analysis import _pool_map, _apply_rc, plt   # noqa: E402

DATA = os.path.join(_HERE, "gallery_v0076.npz")
V = dict(k0=-4, n=12,                 # tiles: camera frames jet-4 .. jet+7 (-0.8 .. +1.4 cycles)
         t_jet=6.87,                  # simulation first jet [us, paper time] (06Exp HighPa: first conical collapse)
         f_sim=1.0e6, R0_sim=2.95,    # 06Exp drive frequency [Hz] and rest radius [um]
         bar_um=50.0,
         half_R0=8.0 / 2.95)          # side-view box half-width in R0 (8 um for the 06Exp 2.95 um bubble)


def load_video():
    Z = np.load(DATA)
    E = {k: Z[k] for k in Z.files}
    E["size_um"] = E["img"].shape[2] / float(E["px_per_um"])
    E["wall_y"] = (E["img"].shape[1] - float(E["wall_row"])) / float(E["px_per_um"])   # substrate, tile um (y up)
    return E


def _video_cx(E, i):
    """Horizontal centroid [um] of the dark bubble pixels below the substrate."""
    im = E["img"][i].astype(float)
    r0 = int(np.ceil(float(E["wall_row"]))) + 1
    m = im[r0:] < 100
    xs = np.nonzero(m)[1]
    return (xs.mean() + 0.5) / float(E["px_per_um"]) if xs.size else E["size_um"] / 2


def tiles(E, a=None):
    """Video indices, cycles about the jet and the matched simulation paper times of the n tiles."""
    k0 = V["k0"]; n = V["n"]
    t_jet = getattr(a, "v0076_jet", None) or V["t_jet"]
    idx = [int(E["jet"]) + k0 + k for k in range(n)]
    cyc = np.array([float(E["cyc"][i]) for i in idx])
    t_sim = t_jet + cyc / V["f_sim"] * 1e6
    return idx, cyc, t_sim


# =========================================================================================== #
#  Simulation frames from rendered 3dside GIF frames (EPS)
# =========================================================================================== #
def _parse_eps(path):
    """Filled triangles (paint order), their RGB and the substrate edge y [pt] of a cattaneo_06_gif 3dside EPS."""
    tris, cols = [], []
    col = (0.0, 0.0, 0.0); gray = None; cur = []; pend = None; wall = None
    with open(path, "rb") as fh:
        for ln in fh:
            if ln[:1] == b"%" or len(ln) > 120:
                continue
            t = ln.split()
            if not t:
                continue
            op = t[-1]
            if op == b"setrgbcolor":
                col = tuple(float(x) for x in t[:3]); gray = None
            elif op == b"setgray":
                gray = float(t[0])
            elif op == b"m":
                cur = [(float(t[0]), float(t[1]))]
            elif op == b"l":
                cur.append((float(t[0]), float(t[1])))
            elif op == b"cl":
                pend = list(cur)
            elif op == b"fill":
                if pend is not None and len(pend) == 3 and gray is None:
                    tris.append(pend); cols.append(col)
                pend = None
            elif op == b"stroke":
                if len(cur) == 2 and pend is None and gray == 0.35 and abs(cur[0][1] - cur[1][1]) < 1e-6:
                    wall = cur[0][1]
    return np.array(tris, float), np.array(cols, float), wall


class GifFrames:
    """Simulation side views from <stem>_gif_frames/bubble3d_side[_eta035]/frame_NNNN.eps (flipped: substrate at the
    bottom).  Frame k >= 1 is plotfile k - 1, t_sim = (k - 1) * dt; t = 0 sphere (eta = 0.5 radius R0) calibrates
    pt per um and the origin (gas centroid), the same fixed 3-D box for every frame and both levels."""

    def __init__(self, root, R0_um, dt_us=0.05, toff_us=1.32):
        self.root, self.dt, self.toff = root, dt_us, toff_us
        T, _, _ = _parse_eps(self._path(0.5, 1))
        P = T.reshape(-1, 2)
        lo, hi = P.min(0), P.max(0)
        self.o = 0.5 * (lo + hi)
        self.ppu = (hi[1] - lo[1]) / (2.0 * R0_um)
        self.kmax = len([f for f in os.listdir(os.path.join(root, "bubble3d_side")) if f.endswith(".eps")]) - 1

    def _path(self, lv, k):
        return os.path.join(self.root, "bubble3d_side" + G._iso_tag(lv), "frame_%04d.eps" % k)

    def index(self, t_paper):
        k = 1 + int(round((t_paper - self.toff) / self.dt))
        return k if 1 <= k <= self.kmax else None

    def frame(self, t_paper, levels, flip):
        """fig1-style frame: dict(t, wall [m], lv: {XY [um, about the centroid], depth, fc, segs, c}) or None."""
        k = self.index(t_paper)
        if k is None:
            return None
        out = dict(t=(self.dt * (k - 1)) * 1e-6, lv={}, wall=None)
        for lv in levels:
            T, C, w = _parse_eps(self._path(lv, k))
            if not len(T):
                out["lv"][lv] = None; continue
            XY = (T - self.o) / self.ppu
            if w is not None:
                out["wall"] = (self.o[1] - w) / self.ppu * 1e-6
            if not flip:                                       # the EPS is flipped (substrate at the bottom)
                XY[..., 1] *= -1.0
            segs, c = F._silhouette(XY, F.F1["sil_res"])
            out["lv"][lv] = dict(XY=XY.astype(np.float32), depth=np.arange(len(T), dtype=np.float32), fc=C,
                                 segs=segs, c=c)
        return out


# =========================================================================================== #
#  Drawing
# =========================================================================================== #
def _bar(ax, E, label, color, S):
    L = V["bar_um"]; x1 = E["size_um"] - 6.0; y = 7.0
    ax.plot([x1 - L, x1], [y, y], color=color, lw=2.6, solid_capstyle="butt", zorder=8)
    ax.text(x1 - L / 2, y + 3.0, label, color=color, ha="center", va="bottom", fontsize=S["label_size"], zorder=8)


def _stamp(ax, E, cyc, color, S):
    ax.text(4.0, E["size_um"] - 4.0, r"%+.1f $T$" % cyc if abs(cyc) > 1e-9 else r"0 $T$ (jet)", color=color,
            ha="left", va="top", fontsize=S["label_size"], zorder=8)


def _video_tile(ax, E, i, cyc, S, bar):
    s = E["size_um"]
    ax.imshow(E["img"][i], cmap="gray", vmin=0, vmax=255, extent=(0, s, 0, s), origin="upper",
              interpolation="bilinear", zorder=0)
    _stamp(ax, E, cyc, "black", S)
    if bar:
        _bar(ax, E, "%g µm" % V["bar_um"], "black", S)


def _place(E, i, fr, lv, scale, ref=None):
    """Screen shift of the simulated silhouette: substrate on the video substrate (vertical); horizontally the
    centroid on the video bubble centroid of frame i, or, with ref = (i_ref, fr_ref), on that of the reference tile
    plus the lab-frame centroid motion since it."""
    d = fr["lv"][lv]
    wall = fr["wall"] * 1e6 * scale
    if ref is None:
        return np.array([_video_cx(E, i) - d["c"][0] * scale, E["wall_y"] - wall])
    ir, fr0 = ref
    x = _video_cx(E, ir) - fr0["lv"][lv]["c"][0] * scale + scale * F.lab_disp(fr, fr0, G.GIF["side_azim"], False)[0]
    return np.array([x, E["wall_y"] - wall])


def _refs(idx, frames, lv):
    """Per tile the horizontal reference (i_ref, fr_ref) of the lab-frame registration (None: per-tile centroid)."""
    if F.F1["register"] == "centroid":
        return [None] * len(idx)
    ok = [k for k in range(len(idx)) if frames[k] is not None and frames[k]["lv"].get(lv) is not None]
    if not ok:
        return [None] * len(idx)
    r = -V["k0"] if -V["k0"] in ok else ok[0]                    # the jet tile (0 T) if it has a surface
    return [(idx[r], frames[r])] * len(idx)


def _scaled(d, scale):
    return dict(d, XY=d["XY"] * scale, segs=[sg * scale for sg in d["segs"]], c=d["c"] * scale)


def _num_tile(ax, E, i, cyc, fr, lv, color, scale, S, bar, ref=None):
    s = E["size_um"]
    ax.set_facecolor("white")
    band = lambda a2: a2.axhspan(E["wall_y"], s, color=G.GIF["wall_color"], lw=0, zorder=1)
    band(ax)
    ax.axhline(E["wall_y"], color=G.GIF["wall_edge"], lw=1.4, zorder=5)
    if fr is not None and fr["lv"].get(lv) is not None:
        sh = _place(E, i, fr, lv, scale, ref)
        F.draw_surface(ax, _scaled(fr["lv"][lv], scale), color, sh, bg=band)
    else:
        ax.text(s / 2, s / 2, "past the end\nof the run" if fr is None else "no surface", ha="center", va="center",
                fontsize=S["label_size"], color="0.35")
    _stamp(ax, E, cyc, "black", S)
    if bar:
        _bar(ax, E, "%.2g µm" % (V["bar_um"] / scale), "black", S)


def _grid(fig, E, rows, H, tw, draw, S):
    W = F.F1["width"]; x0 = F.F1["label_w"]
    for r, (who, k0) in enumerate(rows):
        y = F._row_y(r, len(rows), H, tw)
        for j in range(6):
            ax = F._tile_axes(fig, (x0 + j * (tw + F.F1["gap"])) / W, y / H, tw / W, tw / H, E["size_um"])
            draw(ax, who, k0 + j, j == 0)
        fig.text((x0 - 0.06) / W, (y + tw / 2) / H, who, rotation=90, ha="right", va="center", fontsize=S["label_size"])


def fig_compare(E, idx, cyc, frames, lv, color, scale, title, out_stem, S, formats):
    W, H, tw = F._layout(4)
    fig = plt.figure(figsize=(W, H))
    refs = _refs(idx, frames, lv)

    def draw(ax, who, k, bar):
        if who == "Exp.":
            _video_tile(ax, E, idx[k], cyc[k], S, bar)
        else:
            _num_tile(ax, E, idx[k], cyc[k], frames[k], lv, color, scale, S, bar, refs[k])
    _grid(fig, E, [("Exp.", 0), ("Num.", 0), ("Exp.", 6), ("Num.", 6)], H, tw, draw, S)
    from matplotlib.patches import Patch
    x0 = F.F1["label_w"]
    from matplotlib.colors import to_rgb
    fc = 1.0 - F.F1["surface_alpha"] * (1.0 - np.array(to_rgb(color)))     # the colour over white, opaque (EPS)
    h = [Patch(facecolor=fc, edgecolor=F.F1["surface_edge"], lw=0.5,
               label=r"Num. $\eta$ = %g Isosurface (semi-transparent)" % lv),
         Patch(facecolor=G.GIF["wall_color"], edgecolor=G.GIF["wall_edge"], lw=0.8, label="Substrate")]
    fig.legend(handles=h, loc="center", bbox_to_anchor=(0.5 + 0.5 * x0 / W, 1 - (F.F1["title_h"] + F.F1["legend_h"] / 2) / H),
               ncol=2, frameon=False, fontsize=S["legend_size"], handlelength=1.4,
               **{k: v for k, v in cc.LEG.items() if k != "handlelength"})
    fig.text(0.5 + 0.5 * x0 / W, 1 - 0.04 / H, title, ha="center", va="top", fontsize=S["title_size"])
    F._save(fig, out_stem, formats)


def fig_overlay(E, idx, cyc, frames, lv, scale, title, out_stem, S, formats):
    W, H, tw = F._layout(2)
    fig = plt.figure(figsize=(W, H))
    refs = _refs(idx, frames, lv)

    def draw(ax, who, k, bar):
        i = idx[k]
        _video_tile(ax, E, i, cyc[k], S, bar)
        fr = frames[k]
        if fr is not None and fr["lv"].get(lv) is not None:
            sh = _place(E, i, fr, lv, scale, refs[k])
            for sg in fr["lv"][lv]["segs"]:
                sg = sg * scale
                ax.plot(sg[:, 0] + sh[0], sg[:, 1] + sh[1], "-", color=F.F1["outline"], lw=F.F1["outline_lw"],
                        zorder=6, path_effects=F.outline_pe())
        else:
            ax.text(E["size_um"] / 2, 8.0, "past the end\nof the run" if fr is None else "no surface",
                    ha="center", va="bottom", fontsize=S["label_size"], color="black", zorder=8)
    _grid(fig, E, [("Exp. + Num.", 0), ("Exp. + Num.", 6)], H, tw, draw, S)
    from matplotlib.lines import Line2D
    x0 = F.F1["label_w"]
    h = [Line2D([], [], color=F.F1["outline"], lw=F.F1["outline_lw"], path_effects=F.outline_pe(),
                label=r"Num. $\eta$ = %g Outline" % lv)]
    fig.legend(handles=h, loc="center", bbox_to_anchor=(0.5 + 0.5 * x0 / W, 1 - (F.F1["title_h"] + F.F1["legend_h"] / 2) / H),
               ncol=1, frameon=False, fontsize=S["legend_size"], **cc.LEG)
    fig.text(0.5 + 0.5 * x0 / W, 1 - 0.04 / H, title, ha="center", va="top", fontsize=S["title_size"])
    F._save(fig, out_stem, formats)


# =========================================================================================== #
#  Drivers
# =========================================================================================== #
TITLE = "Gallery of Fluid Motion V0076 (air, R = 36 µm, 30 kPa, 100 kHz, glass) Comparison"


def _figures(E, idx, cyc, frames, figdir, stem, formats, levels):
    S = dict(cc.FIG)
    _apply_rc(S)
    scale = float(E["R_um"]) / V["R0_sim"]
    outs = []
    for lv in levels:
        tag = G._iso_tag(lv)
        color = G.GIF["iso_surface"].get(lv, S["bubble_color"][True])
        st = os.path.join(figdir, stem + "_v0076" + tag)
        fig_compare(E, idx, cyc, frames, lv, color, scale, TITLE, st, S, formats)
        st2 = os.path.join(figdir, stem + "_v0076_overlay" + tag)
        fig_overlay(E, idx, cyc, frames, lv, scale, TITLE, st2, S, formats)
        outs += [st, st2]
    return outs


def _report(idx, cyc, t_sim, frames):
    print("  [v0076] video R = 36 um, 100 kHz, glass  vs  simulation R0 %.2f um, %.0f kHz: scale x%.2f, time in cycles about"
          " the first jet (sim %.2f us paper time)" % (V["R0_sim"], V["f_sim"] / 1e3, 36.0 / V["R0_sim"], t_sim[0] - cyc[0] / V["f_sim"] * 1e6))
    for i, c, t, fr in zip(idx, cyc, t_sim, frames):
        print("  [v0076] %+.1f T: video camera frame %d (%+.0f us)  <->  sim t = %.2f us paper %s"
              % (c, i, c * 10.0, t, "" if fr is not None else "(past the end of the run)"))


def v0076_figures(a, C, plotdir, figdir):
    """Pipeline entry (cattaneo_06exp.post): simulation frames from the plotfiles."""
    E = load_video()
    idx, cyc, t_sim = tiles(E, a)
    toff = (-a.exp_shift if getattr(a, "time", "paper") == "paper" else -cc.EXP_SHIFT_US) + a.sim_shift
    fs = cc._plotfiles(plotdir)
    tp = np.array([G.plotfile_time(pf) for pf in fs]) * 1e6
    dtp = np.median(np.diff(tp)) if len(tp) > 1 else 0.05
    pfs = []
    for t in t_sim:
        ts = t - toff
        i = int(np.argmin(np.abs(tp - ts))) if len(tp) else -1
        pfs.append(fs[i] if i >= 0 and abs(tp[i] - ts) <= 0.5 * dtp + 1e-6 else None)
    V["R0_sim"] = C.R0 * 1e6
    levels = tuple(G.GIF["iso_levels"])
    todo = sorted({pf for pf in pfs if pf is not None})
    got = dict(zip(todo, _pool_map(F._side_frame, [(pf, V["half_R0"] * C.R0, G.GIF["side_azim"], levels, F.F1["sil_res"], False)
                                                   for pf in todo], max(1, a.nproc)))) if todo else {}
    frames = [got.get(pf) if pf is not None else None for pf in pfs]
    _report(idx, cyc, t_sim, frames)
    formats = a.formats.split(",") if getattr(a, "formats", None) else list(cc.FIG["formats"])
    return _figures(E, idx, cyc, frames, figdir, a.stem, formats, levels)


def add_args(g):
    g.add_argument("--no-v0076", action="store_true",
                   help="skip the Gallery of Fluid Motion V0076 video comparison (<stem>_v0076, _v0076_overlay)")
    g.add_argument("--v0076-jet", type=float, default=None, metavar="T",
                   help="simulation first-jet time [us, paper axis] aligned on the video's first jet (default %g)" % V["t_jet"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gif-frames", required=True, help="<figdir>/<stem>_gif_frames of an earlier 06Exp analysis")
    ap.add_argument("--figdir", required=True)
    ap.add_argument("--stem", default="06Exp_Cattaneo_HighPa")
    ap.add_argument("--formats", default=None)
    ap.add_argument("--dt", type=float, default=0.05, help="plotfile interval [us] (default 0.05)")
    ap.add_argument("--toff", type=float, default=1.32, help="paper - simulation time [us] (default 1.57 - 0.25)")
    ap.add_argument("--v0076-jet", type=float, default=None)
    a = ap.parse_args()
    os.makedirs(a.figdir, exist_ok=True)
    E = load_video()
    idx, cyc, t_sim = tiles(E, a)
    levels = tuple(G.GIF["iso_levels"])
    GF = GifFrames(a.gif_frames, V["R0_sim"], a.dt, a.toff)
    frames = [GF.frame(t, levels, flip=False) for t in t_sim]
    _report(idx, cyc, t_sim, frames)
    formats = a.formats.split(",") if a.formats else list(cc.FIG["formats"])
    _figures(E, idx, cyc, frames, a.figdir, a.stem, formats, levels)


if __name__ == "__main__":
    main()
