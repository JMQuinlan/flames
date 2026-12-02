#!/usr/bin/env python3
"""
cattaneo_06_ed3 -- 06Exp bubbles against the Cattaneo et al. (2025) Extended Data Fig. 3 frames (jets from shape
modes; panels built by make_cattaneo2025_fig3.py into cattaneo2025_ed3.npz):
  a      l = 1, single conical collapse,           R0 2.95 um, 7.6 .. 8.5 us  -> 06Exp HighPa / LowPa (R0 2.95)
  b_con  l = 2, double conical collapse,           R0 4.46 um, 8.7 .. 9.6 us  -> 06Exp R0 sweep, R0 4.46
  b_par  l = 2, single parabolic collapse,         R0 3.31 um, 10.8 .. 11.7 us -> 06Exp R0 sweep, R0 3.31
  c      l = 4, multiple conical collapses,        R0 5.83 um, 9.3 .. 10.2 us  -> 06Exp R0 sweep, R0 5.83
A run gets every panel whose bubble is within 3 % of its R0 (--ed3 picks panels by name).

Output (<figdir>/<stem>_ed3<panel>_overlay[_eta035].{png,eps}, full text width, FONT pt): 2 x 6 tiles as the paper,
the 0.0 us frame then the ten frames 0.1 us apart, each the experimental frame (19.7 um, 13.9 px/um, no resampling)
with the outline (silhouette) of the projected eta = 0.5 (or 0.35) isosurface drawn on top in red, the eta contour
on the midplane (the vertical plane through the gas centroid facing the camera) in cyan -- it shows a jet inside the
bubble, which the silhouette cannot -- and the substrate
as the white dashed line where the paper draws it.  Side view as cattaneo_06_fig1 (orthographic, level, 45 deg
between x and y) but NOT flipped: the substrate is at the top, as in Extended Data Fig. 3.
Registration: ONE fixed offset per panel -- the simulated bubble's initial centre (the origin) is put on the
experimental bubble's centre in the 0.0 us frame (ring template).  Every frame then shows the simulated bubble where
the simulation moved it, so translation towards / along the substrate (l = 1) is compared as well as size and shape
(cattaneo_06_fig1 instead registers each frame on the bubble centre).  The wall of the simulation sits 3.55 um *
R0/2.95 um above the bubble centre; the experimental line is 3.2 .. 6.2 um (0.2 .. 0.5 um gaps): the dashed line is
the paper's.
Times: paper axis as Fig. 1 (t_sim = t + exp_shift - sim_shift, 06Exp t - 1.57 + 0.25 us); the 0.0 us frame shows
the first plotfile.
Caveats printed on the figure caption side (not on the figure): the paper's Extended Data Fig. 3 bubbles sit on a
soft PEG hydrogel with the transducer at 45 deg (a, b) or 90 deg (c) to it; the paper gives no p_a for them.  The
06Exp drive is uniform (no direction), p_a 142.3 kPa.
Experimental frames: Cattaneo et al., Nature Physics 21:590 (2025), Extended Data Fig. 3, CC BY 4.0 -- the caption
must credit them ("adapted from Cattaneo et al. (2025), Extended Data Fig. 3, CC BY 4.0").
"""
import os

import numpy as np

import cattaneo_06_common as cc
import cattaneo_06_gif as G
import cattaneo_06_fig1 as F
from sch20_analysis import _pool_map, _apply_rc, plt

_HERE = os.path.dirname(os.path.abspath(__file__))
ED3 = os.path.join(_HERE, "cattaneo2025_ed3.npz")
PANELS = ("a", "b_con", "b_par", "c")
MID = dict(color="#00B4E6", lw=0.5, dashes=(2.6, 1.6))   # dashed: the red outline shows where they coincide                          # midplane cut: cyan, apart from the red outline
LABEL = {"a": "a", "b_con": "b (upper)", "b_par": "b (lower)", "c": "c"}
# Extra time shift [us] of the simulated outline per panel, on top of the Fig. 1 shift: the outline drawn on the
# frame at t is the simulation at t - shift.  a: +0.3 us puts the numerical jetting collapse (7.9 us) on the 8.2 us
# experimental frame (to be stated in the caption).
SIM_SHIFT = {"a": 0.3}



def mid_pe():
    """Midplane cut: black casing under the cyan dashes -- in a black-and-white print it reads as a dark dashed line
    with a light core, distinct from the outline (dark core, white casing) and from the image greys."""
    import matplotlib.patheffects as pe
    return [pe.Stroke(linewidth=MID["lw"] + 0.5, foreground="black"), pe.Normal()]

def load_ed3(panel):
    Z = np.load(ED3)
    img = Z[panel + "_img"]
    ppu = float(Z["px_per_um"])
    return dict(img=img, t=Z[panel + "_t"], ctr0=Z[panel + "_ctr0"], sub_row=int(Z[panel + "_sub_row"]),
                R0=float(Z[panel + "_R0"]), l=int(Z[panel + "_l"]), title=str(Z[panel + "_title"]), px_per_um=ppu,
                size_um=img.shape[2] / ppu)


def panels_for(R0, names=None):
    """Panels whose bubble radius is within 3 % of R0 [m] (or the named ones)."""
    if names:
        return [p for p in names if p in PANELS]
    out = []
    for p in PANELS:
        r = float(np.load(ED3)[p + "_R0"])
        if abs(r - R0 * 1e6) <= 0.03 * r:
            out.append(p)
    return out


def _exp_tile(ax, E, k, S, bar):
    size, ppu = E["size_um"], E["px_per_um"]
    ax.imshow(E["img"][k], cmap="gray", vmin=0, vmax=255, extent=(0, size, 0, size), origin="upper",
              interpolation="bilinear", zorder=0)
    ys = size - (E["sub_row"] + 0.5) / ppu                     # the paper's dashed substrate line
    ax.plot([0, size], [ys, ys], color="white", lw=1.3, dashes=(3.0, 2.0), zorder=5)
    ax.text(F.F1["tdx"], size - F.F1["tdy"], "%.1f µs" % E["t"][k], color="white", ha="left", va="top",
            fontsize=S["label_size"], zorder=8)
    if bar:
        F._scale_bar(ax, size, "white", S)


def _offset(E, fr, azim):
    """Screen offset [um] of the centroid-relative silhouette: initial bubble centre (sim origin) on the experimental
    0.0 us bubble centre, the simulated centroid displacement kept."""
    ppu, size = E["px_per_um"], E["size_um"]
    x0 = (E["ctr0"][0] + 0.5) / ppu
    y0 = size - (E["ctr0"][1] + 0.5) / ppu
    _, side = F._view(azim)
    c = fr["centre"] * 1e6
    return np.array([x0 + c @ side, y0 + c[2]])


def fig_overlay(E, frames, lv, title, out_stem, S, formats, azim):
    W, H, tw = F._layout(2)
    fig = plt.figure(figsize=(W, H))
    x0 = F.F1["label_w"]
    for r in range(2):
        y = F._row_y(r, 2, H, tw)
        for j in range(6):
            if r == 1 and j == 0:
                continue                                        # the paper's schematic slot: empty
            k = 0 if (r == 0 and j == 0) else 1 + 5 * r + (j - 1)
            ax = F._tile_axes(fig, (x0 + j * (tw + F.F1["gap"])) / W, y / H, tw / W, tw / H, E["size_um"])
            _exp_tile(ax, E, k, S, bar=(j == 0 or (r == 0 and j == 1)))
            fr = frames[k]
            if fr is not None and fr["lv"].get(lv) is not None:
                sh = _offset(E, fr, azim)
                for s in fr["lv"][lv]["segs"]:
                    ax.plot(s[:, 0] + sh[0], s[:, 1] + sh[1], "-", color=F.F1["outline"], lw=F.F1["outline_lw"], zorder=6, path_effects=F.outline_pe())
                for s in fr["lv"][lv].get("mid", []):
                    ax.plot(s[:, 0] + sh[0], s[:, 1] + sh[1], "-", color=MID["color"], lw=MID["lw"], dashes=MID["dashes"], zorder=7, path_effects=mid_pe())   # thin cased core on top of the wider outline: both visible where they coincide
            else:
                ax.text(E["size_um"] / 2, 1.0, "past the end\nof the run" if fr is None else "no surface",
                        ha="center", va="bottom", fontsize=S["label_size"], color="white", zorder=8)
        fig.text((x0 - 0.06) / W, (y + tw / 2) / H, "Exp. + Num.", rotation=90, ha="right", va="center",
                 fontsize=S["label_size"])
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=F.F1["outline"], lw=F.F1["outline_lw"], path_effects=F.outline_pe(), label=r"Num. $\eta$ = %g Outline" % lv),
         Line2D([], [], color=MID["color"], lw=MID["lw"], dashes=MID["dashes"], path_effects=mid_pe(), label=r"Num. $\eta$ = %g Midplane" % lv),
         Line2D([], [], color="0.35", lw=1.3, dashes=(3.0, 2.0), label="Substrate (Exp.)")]
    fig.legend(handles=h, loc="center", bbox_to_anchor=(0.5 + 0.5 * x0 / W, 1 - (F.F1["title_h"] + F.F1["legend_h"] / 2) / H),
               ncol=3, frameon=False, fontsize=S["legend_size"], **cc.LEG)
    fig.text(0.5 + 0.5 * x0 / W, 1 - 0.04 / H, title, ha="center", va="top", fontsize=S["title_size"])
    F._save(fig, out_stem, formats)


def ed3_figures(a, C, plotdir, figdir, names=None, plotfiles=None):
    """Extended Data Fig. 3 overlays for the panels matching this run's R0.  plotfiles: {panel: list of 11
    plotfiles} in place of the time lookup (tests)."""
    todo_panels = panels_for(C.R0, names)
    if not todo_panels:
        print("  [ed3] no Extended Data Fig. 3 panel with R0 within 3 %% of %.2f um" % (C.R0 * 1e6)); return []
    S = dict(cc.FIG)
    _apply_rc(S)
    toff = (-a.exp_shift if getattr(a, "time", "paper") == "paper" else -cc.EXP_SHIFT_US) + a.sim_shift
    fs = cc._plotfiles(plotdir) if plotfiles is None else []
    tp = np.array([G.plotfile_time(pf) for pf in fs]) * 1e6 if fs else np.array([])
    dtp = np.median(np.diff(tp)) if len(tp) > 1 else 0.05
    levels = tuple(G.GIF["iso_levels"])
    azim = G.GIF["side_azim"]
    half = float(np.clip(2.5 * C.R0, 8.0e-6, 12.0e-6))       # surface box: the frame (19.7 um) about the bubble
    formats = a.formats.split(",") if getattr(a, "formats", None) else list(cc.FIG["formats"])
    outs = []
    for p in todo_panels:
        E = load_ed3(p)
        if plotfiles is not None:
            pfs = plotfiles[p]
        else:
            pfs = []
            for k, t in enumerate(E["t"]):
                if k == 0:                                      # the 0.0 us frame: initial conditions
                    pfs.append(fs[0] if fs else None); continue
                ts = t - toff - SIM_SHIFT.get(p, 0.0)
                i = int(np.argmin(np.abs(tp - ts))) if len(tp) else -1
                ok = i >= 0 and abs(tp[i] - ts) <= 0.5 * dtp + 1e-6
                pfs.append(fs[i] if ok else None)
                print("  [ed3 %s] t = %4.1f us -> t_sim %.3f us: %s" % (p, t, ts, os.path.basename(fs[i]) + " (t_sim %.3f)" % tp[i]
                                                                       if ok else "no plotfile (run ends at %.3f us)" % (tp.max() if len(tp) else 0)))
        if SIM_SHIFT.get(p, 0.0):
            print("  [ed3 %s] simulated outline shifted by %+.2f us" % (p, SIM_SHIFT[p]))
        todo = sorted({pf for pf in pfs if pf is not None})
        got = dict(zip(todo, _pool_map(F._side_frame, [(pf, half, azim, levels, F.F1["sil_res"], False, True) for pf in todo],
                                       max(1, a.nproc)))) if todo else {}
        frames = [got.get(pf) if pf is not None else None for pf in pfs]
        title = r"Cattaneo et al. (2025) Ext. Data Fig. 3%s ($R_0$ %.2f µm)" % (LABEL[p], E["R0"])
        for lv in levels:
            st = os.path.join(figdir, a.stem + "_ed3" + p + "_overlay" + G._iso_tag(lv))
            fig_overlay(E, frames, lv, title, st, S, formats, azim)
            outs.append(st)
        fr0 = frames[0]
        if fr0 is not None and fr0["lv"].get(0.5) is not None:
            r = [np.sqrt(np.abs(0.5 * np.sum(s[:-1, 0] * s[1:, 1] - s[1:, 0] * s[:-1, 1])) / np.pi) for s in fr0["lv"][0.5]["segs"]]
            print("  [ed3 %s] 0.0 us: experiment R0 %.2f um, Num. silhouette (eta 0.5) equivalent r %.2f um; "
                  "experimental centre %.2f um below the dashed line, simulated wall %.2f um above the bubble centre"
                  % (p, E["R0"], max(r) if r else np.nan, (E["ctr0"][1] - E["sub_row"]) / E["px_per_um"], fr0["wall"] * 1e6))
    return outs
