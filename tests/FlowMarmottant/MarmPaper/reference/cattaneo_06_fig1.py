#!/usr/bin/env python3
"""
cattaneo_06_fig1 -- the 06Exp bubble against the Cattaneo et al. (2025) high-speed frames (their Fig. 1c, 60 kPa,
for 06Exp LowPa; Fig. 1d, 160 kPa, for 06Exp HighPa).  Full text width (6.5 in, FONT pt), PNG + EPS.

Outputs (<figdir>/<stem>..., one set per interface level in GIF iso_levels, default eta = 0.5 only;
         adding 0.35 writes _eta035 files too):
  _fig1          4 x 6 frames: experiment 3.5 .. 6.0 us, the simulation at the same times, experiment
                 9.5 .. 12.0 us, the simulation at those times.  Every frame is 20 um x 20 um at the same scale
                 (10 um scale bars), the substrate at the bottom as in the experiment.  The simulated bubble is the
                 shaded eta isosurface (orange 0.5, as the GIFs; blue for 0.35 if enabled), semi-transparent (F1 surface_alpha)
                 so a jet inside the bubble shows through, seen side-on like the microscope:
                 orthographic, level with the bubble, 45 deg between x and y (cattaneo_06_gif GIF side_elev /
                 side_azim), the substrate drawn as a grey band at its height below the bubble.
  _fig1_overlay  2 x 6: the experimental frames with the outline (silhouette) of the same projected isosurface
                 drawn on top in red.
Registration (F1 register):
  "wall" (default)  lab frame, substrate fixed: ONE offset per strip (3.5-6.0 us, 9.5-12.0 us), placing the
                    silhouette centroid of the strip's first simulated frame on the bubble centre of that experimental
                    frame (cattaneo2025_fig1cd.npz, ring template); the later frames of the strip move with the
                    simulated gas centroid, so the substrate stays put and the migration is compared too.
  "centroid"        every frame on its own experimental bubble centre (position matched; size and shape compared).
The scale is the experiment's (12 px/um), nothing is rescaled.
Times: frame label t on the paper axis; the simulation frame used is the plotfile nearest to
t_sim = t + exp_shift - sim_shift (06Exp: t - 1.57 + 0.25 us), within half the plot interval; a frame past the
end of the run is left empty and says so.
Experimental frames: Cattaneo et al., Nature Physics 21:590 (2025), Fig. 1c,d, CC BY 4.0 -- the paper caption
must credit them ("adapted from Cattaneo et al. (2025), Fig. 1c/d, CC BY 4.0").
"""
import os

import numpy as np
import matplotlib
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb

import cattaneo_06_common as cc
import cattaneo_06_gif as G
from sch20_analysis import _yt, _pool_map, _apply_rc, plt

_HERE = os.path.dirname(os.path.abspath(__file__))
FIG1 = os.path.join(_HERE, "cattaneo2025_fig1cd.npz")
F1 = dict(width=6.5, label_w=0.30, gap=0.035, group_gap=0.12, title_h=0.26, legend_h=0.22, bottom=0.04,
          outline="#D62728", outline_lw=1.3, sil_res=0.02,          # silhouette raster [um]
          bg="white", tdx=0.6, tdy=0.6,                              # time label inset [um]
          overlay_rot=-45.0,
          # Num. tiles: the shaded isosurface is drawn semi-transparent (every triangle, back faces included, far to
          # near) so structure inside the bubble (the re-entrant jet) shows through as darker, more-layered regions;
          # the silhouette is redrawn as a thin dark line so the outline stays crisp.  1 = opaque (old look).
          surface_alpha=0.45, surface_edge="0.15", surface_edge_lw=0.5, surface_dpi=300,
          register="wall", strips=((0, 6), (6, 12)))   # registration (docstring); frames registered together          # _fig1_overlay: outline rotated about its centroid [deg, + = counter-clockwise]



def outline_pe():
    """Path effects of the numerical outline: white casing under the red line, so it stays visible on any grey of the
    microscope images in a black-and-white print (red prints at grey 0.44, the images span ~0.35-0.80)."""
    import matplotlib.patheffects as pe
    return [pe.Stroke(linewidth=F1["outline_lw"] + 1.0, foreground="white"), pe.Normal()]

def _rot(s, c, deg):
    """Rotate the points s (n, 2) about c by deg degrees (counter-clockwise positive)."""
    if not deg:
        return s
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (s - c) @ R.T + c


def load_fig1(case_tag):
    """Experimental frames: dict(img (12, n, n) uint8, t (12,) us, ctr (12, 2) px, px_per_um, size_um)."""
    Z = np.load(FIG1)
    img = Z[case_tag + "_img"]
    ppu = float(Z["px_per_um"])
    return dict(img=img, t=Z[case_tag + "_t"], ctr=Z[case_tag + "_ctr"], rad=Z[case_tag + "_rad"], px_per_um=ppu,
                size_um=img.shape[2] / ppu)


# =========================================================================================== #
#  Simulation side view
# =========================================================================================== #
def _view(azim):
    """Unit vectors (towards the viewer, screen horizontal) of the level side-view camera at azimuth azim [deg]."""
    az = np.radians(azim)
    return np.array([np.cos(az), np.sin(az), 0.0]), np.array([-np.sin(az), np.cos(az), 0.0])


def _project(T, azim, flip=True):
    """Triangles (n, 3, 3) [m, about the gas centroid] -> screen (n, 3, 2) [um] of the side view (level camera at
    azimuth azim, orthographic; flip: z flipped so the substrate is at the bottom, as Fig. 1; flip=False keeps it at
    the top, as Extended Data Fig. 3), depth (n,) towards the viewer and the shading of _draw_3d_side."""
    view, side = _view(azim)
    P = T.astype(float) * 1e6
    if flip:
        P[:, :, 2] *= -1.0
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    n *= np.where(np.einsum("ij,ij->i", n, P.mean(1)) < 0, -1.0, 1.0)[:, None]
    L = view + 0.6 * side + np.array([0.0, 0.0, 0.75]); L /= np.linalg.norm(L)
    lam = np.clip(n @ L, 0.0, 1.0)
    spec = np.clip(n @ ((L + view) / np.linalg.norm(L + view)), 0.0, 1.0) ** 40
    XY = np.stack([P @ side, P[:, :, 2]], axis=-1)
    return XY.astype(np.float32), (P.mean(1) @ view).astype(np.float32), lam.astype(np.float32), spec.astype(np.float32)


def _silhouette(XY, res):
    """Outline of the union of the projected triangles: list of (m, 2) closed polylines [um] and the area centroid."""
    from PIL import Image, ImageDraw
    lo = XY.reshape(-1, 2).min(0) - 4 * res
    hi = XY.reshape(-1, 2).max(0) + 4 * res
    n = np.ceil((hi - lo) / res).astype(int) + 1
    im = Image.new("L", (int(n[0]), int(n[1])), 0)
    d = ImageDraw.Draw(im)
    Q = (XY - lo) / res
    for q in Q:
        d.polygon([tuple(p) for p in q], fill=255, outline=255)
    M = np.asarray(im, float) / 255.0                         # rows = y index
    ys, xs = np.nonzero(M > 0.5)
    c = lo + res * np.array([xs.mean(), ys.mean()])
    x = lo[0] + res * np.arange(M.shape[1]); y = lo[1] + res * np.arange(M.shape[0])
    fig = matplotlib.figure.Figure()
    cs = fig.add_subplot().contour(x, y, M, levels=[0.5])
    segs = [s for s in cs.allsegs[0] if len(s) > 8]
    return segs, c


def _eta_box(ds, half, centre):
    """Finest-level eta on a box +-half about `centre` (full 3-D), liquid (eta = 1) outside the domain, as
    cattaneo_06_gif._surface: (E, x0 = position of E[0, 0, 0] relative to the centre [m], dx [m])."""
    dx = G._finest_dx(ds)
    dle = np.array([float(v) for v in ds.domain_left_edge])
    nf = np.array(ds.domain_dimensions) * 2 ** ds.index.max_level
    m = np.array([int(np.ceil(half / dx[a])) + 1 for a in range(3)])
    ic = np.floor((centre - dle) / dx).astype(int)
    i0, i1 = ic - m, ic + m + 1
    c0, c1 = np.maximum(i0, 0), np.minimum(i1, nf)
    E = G._cgrid(ds, ds.index.max_level, c0, c1 - c0, (G.FIELD_E,))[G.FIELD_E]
    E = np.pad(E, [(c0[a] - i0[a], i1[a] - c1[a]) for a in range(3)], mode="constant", constant_values=1.0)
    return np.clip(E, 0.0, 1.0), dle + (i0 + 0.5) * dx - centre, dx


def _midplane(E, x0, dx, azim, flip, levels, half):
    """eta = level contours on the vertical plane through the centre that faces the camera (spanned by the screen
    horizontal and z): {level: list of (m, 2) polylines [um]} in the screen coordinates of _project, i.e. the cut
    through the middle of the bubble, which shows what the silhouette hides (a jet inside the bubble)."""
    from scipy.ndimage import map_coordinates
    _, side = _view(azim)
    h = 0.5 * float(np.min(dx))
    u = np.arange(-half, half + h / 2, h)
    U, V = np.meshgrid(u, u)                                  # rows = v (z), columns = u (side)
    P = U[..., None] * side + V[..., None] * np.array([0.0, 0.0, 1.0])
    idx = [(P[..., a] - x0[a]) / dx[a] for a in range(3)]
    S = map_coordinates(E, idx, order=1, mode="constant", cval=1.0)
    y = -u if flip else u
    fig = matplotlib.figure.Figure()
    ax = fig.add_subplot()
    out = {}
    for lv in levels:
        if not (S.min() < lv < S.max()):
            out[lv] = []; continue
        cs = ax.contour(u * 1e6, y * 1e6, S, levels=[lv])
        out[lv] = [sg for sg in cs.allsegs[0] if len(sg) > 3]
    return out


def _side_frame(args):
    pf, half, azim, levels, res = args[:5]
    flip = args[5] if len(args) > 5 else True
    ds = _yt().load(pf)
    centre = G.gas_centroid(ds)
    out = dict(t=float(ds.current_time), wall=float(ds.domain_right_edge[2]) - centre[2], centre=np.array(centre, float),
               lv={})
    for lv in levels:
        T = G._surface(ds, "full", half, centre, lv)
        if T is None or not len(T):
            out["lv"][lv] = None; continue
        XY, depth, lam, spec = _project(T, azim, flip)
        segs, c = _silhouette(XY, res)
        out["lv"][lv] = dict(XY=XY, depth=depth, lam=lam, spec=spec, segs=segs, c=c)
    if len(args) > 6 and args[6]:                              # midplane cut (Extended Data Fig. 3 overlays)
        E, x0, dx = _eta_box(ds, half, centre)
        mid = _midplane(E, x0, dx, azim, flip, levels, half)
        for lv in levels:
            if out["lv"].get(lv) is not None:
                out["lv"][lv]["mid"] = mid.get(lv, [])
    return out


# =========================================================================================== #
#  Drawing
# =========================================================================================== #
def _scale_bar(ax, size, color, S):
    L = 10.0; x1 = size - 1.0; y = 1.2
    ax.plot([x1 - L, x1], [y, y], color=color, lw=2.6, solid_capstyle="butt", zorder=8)
    ax.text(x1 - L / 2, y + 0.55, "10 µm", color=color, ha="center", va="bottom", fontsize=S["label_size"], zorder=8)


def _tile_axes(fig, x, y, w, h, size):
    ax = fig.add_axes([x, y, w, h])
    ax.set_xlim(0, size); ax.set_ylim(0, size); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.5); s.set_color("0.25")
    return ax


def _exp_tile(ax, E, k, S, bar):
    size = E["size_um"]
    ax.imshow(E["img"][k], cmap="gray", vmin=0, vmax=255, extent=(0, size, 0, size), origin="upper",
              interpolation="bilinear", zorder=0)
    ax.text(F1["tdx"], size - F1["tdy"], "%.1f µs" % E["t"][k], color="white", ha="left", va="top",
            fontsize=S["label_size"], zorder=8)
    if bar:
        _scale_bar(ax, size, "white", S)


def _shift(E, k, fr, lv):
    """Screen offset placing the simulated silhouette centroid on the experimental bubble centre [um]."""
    ppu, size = E["px_per_um"], E["size_um"]
    cx, cy = E["ctr"][k]
    return np.array([cx / ppu, size - cy / ppu]) - fr["lv"][lv]["c"]


def lab_disp(fr, ref, azim, flip):
    """Screen displacement [um] of frame fr's gas centroid from frame ref's (side view at azim, z flipped if flip);
    zero when a frame carries no centroid (frames parsed from rendered GIF EPS)."""
    if fr.get("centre") is None or ref.get("centre") is None:
        return np.zeros(2)
    d = (np.asarray(fr["centre"], float) - np.asarray(ref["centre"], float)) * 1e6
    _, side = _view(azim)
    return np.array([d @ side, -d[2] if flip else d[2]])


def shifts(E, frames, lv, register=None, flip=True):
    """Screen offset of every frame (None without a surface): F1 register "wall" = one offset per strip from its
    first frame with a surface, then the lab-frame centroid motion; "centroid" = _shift per frame."""
    reg = register or F1["register"]
    has = lambda k: frames[k] is not None and frames[k]["lv"].get(lv) is not None
    out = [None] * len(frames)
    if reg == "centroid":
        return [_shift(E, k, frames[k], lv) if has(k) else None for k in range(len(frames))]
    for k0, k1 in F1["strips"]:
        ks = [k for k in range(k0, min(k1, len(frames))) if has(k)]
        if not ks:
            continue
        r = ks[0]
        s0 = _shift(E, r, frames[r], lv)
        for k in ks:
            out[k] = s0 + lab_disp(frames[k], frames[r], G.GIF["side_azim"], flip)
    return out


def _num_tile(ax, E, k, fr, lv, color, S, bar, sh=None):
    size = E["size_um"]
    ax.set_facecolor(F1["bg"])
    ok = fr is not None and fr["lv"].get(lv) is not None
    if ok:
        d = fr["lv"][lv]
        sh = _shift(E, k, fr, lv) if sh is None else sh
        zw = -fr["wall"] * 1e6 + sh[1]                          # substrate (flipped: below the bubble)
        band = lambda a2: a2.axhspan(0, zw, color=G.GIF["wall_color"], lw=0, zorder=1) if zw > 0 else None
        if zw > 0:
            band(ax)
            ax.axhline(zw, color=G.GIF["wall_edge"], lw=1.4, zorder=2)
        draw_surface(ax, d, color, sh, bg=band)
    else:
        ax.set_facecolor("0.93")
        ax.text(size / 2, size / 2, "past the end\nof the run" if fr is None else "no surface",
                ha="center", va="center", fontsize=S["label_size"], color="0.35")
    ax.text(F1["tdx"], size - F1["tdy"], "%.1f µs" % E["t"][k], color="black", ha="left", va="top",
            fontsize=S["label_size"], zorder=8)
    if bar:
        _scale_bar(ax, size, "black", S)


def _composite(ax, draw_fn, dpi):
    """Draw draw_fn(ax_off) on an off-screen Agg canvas with ax's limits and size and put the result into ax as one
    opaque RGB image (zorder 0.5): transparency flattened, so it survives EPS (PostScript has no alpha)."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = ax.figure
    bb = ax.get_position()
    xl, yl = ax.get_xlim(), ax.get_ylim()
    f2 = Figure(figsize=(bb.width * fig.get_figwidth(), bb.height * fig.get_figheight()), dpi=dpi)
    FigureCanvasAgg(f2)
    a2 = f2.add_axes([0, 0, 1, 1])
    a2.set_axis_off()
    draw_fn(a2)
    a2.set_xlim(xl); a2.set_ylim(yl)
    f2.canvas.draw()
    img = np.asarray(f2.canvas.buffer_rgba())[..., :3].copy()
    ax.imshow(img, extent=(xl[0], xl[1], yl[0], yl[1]), origin="upper", interpolation="bilinear", zorder=0.5)
    ax.set_xlim(xl); ax.set_ylim(yl)


def draw_surface(ax, d, color, sh, alpha=None, bg=None):
    """Shaded projected isosurface d (XY, depth, lam/spec or fc, segs) shifted by sh, painter order far -> near.
    alpha < 1 (default F1 surface_alpha): semi-transparent, composited with the tile background bg(ax) (white if None)
    into one opaque image (EPS-safe), and the silhouette outlined as vector lines."""
    a = F1["surface_alpha"] if alpha is None else alpha
    o = np.argsort(d["depth"])                              # painter: far first
    if d.get("fc") is not None:                             # colours taken over from a rendered frame
        fc = np.asarray(d["fc"], float)[o]
    else:
        base = np.array(to_rgb(color))
        fc = np.clip(base[None, :] * (0.30 + 0.70 * d["lam"][o])[:, None] + 0.35 * d["spec"][o][:, None], 0, 1)
    if a >= 1.0:
        pc = PolyCollection(d["XY"][o] + sh, facecolors=fc, edgecolors=fc, linewidths=0.12, zorder=3)
        pc.set_rasterized(True)
        ax.add_collection(pc)
        return

    def paint(a2):
        a2.set_facecolor("white")
        a2.add_patch(matplotlib.patches.Rectangle((0, 0), 1, 1, transform=a2.transAxes, color="white", zorder=-1))
        if bg is not None:
            bg(a2)
        a2.add_collection(PolyCollection(d["XY"][o] + sh, facecolors=np.c_[fc, np.full(len(fc), a)],
                                         edgecolors="none", linewidths=0.0, zorder=3))
    _composite(ax, paint, F1["surface_dpi"])
    for sg in d.get("segs", []):
        ax.plot(sg[:, 0] + sh[0], sg[:, 1] + sh[1], "-", color=F1["surface_edge"], lw=F1["surface_edge_lw"], zorder=4)


def _layout(nrows):
    """Tile size and figure height for nrows rows of 6 tiles in two groups (rows split in half)."""
    W = F1["width"]
    tw = (W - F1["label_w"] - 0.01 - 5 * F1["gap"]) / 6.0
    H = F1["title_h"] + F1["legend_h"] + nrows * tw + (nrows - 2) * F1["gap"] + F1["group_gap"] + F1["bottom"]
    return W, H, tw


def _row_y(r, nrows, H, tw):
    """Bottom of row r (0 = top) in inches."""
    top = H - F1["title_h"] - F1["legend_h"]
    half = nrows // 2
    y = top - (r + 1) * tw - r * F1["gap"]
    if r >= half:
        y -= F1["group_gap"] - F1["gap"]
    return y


def _save(fig, stem, formats):
    imgs = [im for ax in fig.axes for im in ax.get_images()]
    for f in formats:
        # vector formats: the experimental frames embedded at their native 240 px (no resampling, small file);
        # raster: smooth bilinear at the output dpi.  The rasterized isosurfaces at 400 dpi.
        for im in imgs:
            im.set_interpolation("bilinear" if f == "png" else "none")
        fig.savefig(stem + "." + f, dpi=600 if f == "png" else 400)
    plt.close(fig)
    print("  wrote %s.{%s}" % (stem, ",".join(formats)))


def fig_compare(E, frames, lv, color, title, out_stem, S, formats):
    SH = shifts(E, frames, lv)
    W, H, tw = _layout(4)
    fig = plt.figure(figsize=(W, H))
    rows = [("Exp.", 0), ("Num.", 0), ("Exp.", 6), ("Num.", 6)]
    x0 = F1["label_w"]
    for r, (who, k0) in enumerate(rows):
        y = _row_y(r, 4, H, tw)
        for j in range(6):
            k = k0 + j
            ax = _tile_axes(fig, (x0 + j * (tw + F1["gap"])) / W, y / H, tw / W, tw / H, E["size_um"])
            if who == "Exp.":
                _exp_tile(ax, E, k, S, bar=(j == 0))
            else:
                _num_tile(ax, E, k, frames[k], lv, color, S, bar=(j == 0), sh=SH[k])
        fig.text((x0 - 0.06) / W, (y + tw / 2) / H, who, rotation=90, ha="right", va="center", fontsize=S["label_size"])
    # legend line under the title: what the simulated frames show
    from matplotlib.patches import Patch
    fcl = 1.0 - min(F1["surface_alpha"], 1.0) * (1.0 - np.array(to_rgb(color)))   # the tint over white (EPS-safe)
    h = [Patch(facecolor=fcl, edgecolor=F1["surface_edge"], lw=0.5, label=r"Num. $\eta$ = %g Isosurface" % lv),
         Patch(facecolor=G.GIF["wall_color"], edgecolor=G.GIF["wall_edge"], lw=0.8, label="Substrate")]
    fig.legend(handles=h, loc="center", bbox_to_anchor=(0.5 + 0.5 * x0 / W, 1 - (F1["title_h"] + F1["legend_h"] / 2) / H),
               ncol=2, frameon=False, fontsize=S["legend_size"], handlelength=1.4, **{k: v for k, v in cc.LEG.items() if k != "handlelength"})
    fig.text(0.5 + 0.5 * x0 / W, 1 - 0.04 / H, title, ha="center", va="top", fontsize=S["title_size"])
    _save(fig, out_stem, formats)


def fig_overlay(E, frames, lv, title, out_stem, S, formats):
    SH = shifts(E, frames, lv)
    W, H, tw = _layout(2)
    fig = plt.figure(figsize=(W, H))
    x0 = F1["label_w"]
    for r, k0 in enumerate((0, 6)):
        y = _row_y(r, 2, H, tw)
        for j in range(6):
            k = k0 + j
            ax = _tile_axes(fig, (x0 + j * (tw + F1["gap"])) / W, y / H, tw / W, tw / H, E["size_um"])
            _exp_tile(ax, E, k, S, bar=(j == 0))
            fr = frames[k]
            if fr is not None and fr["lv"].get(lv) is not None:
                sh = SH[k]
                for s in fr["lv"][lv]["segs"]:
                    s = _rot(s, fr["lv"][lv]["c"], F1["overlay_rot"])          # about the silhouette centroid
                    ax.plot(s[:, 0] + sh[0], s[:, 1] + sh[1], "-", color=F1["outline"], lw=F1["outline_lw"], zorder=6, path_effects=outline_pe())
            else:
                ax.text(E["size_um"] / 2, 1.0, "past the end\nof the run" if fr is None else "no surface",
                        ha="center", va="bottom", fontsize=S["label_size"], color="white", zorder=8)
        fig.text((x0 - 0.06) / W, (y + tw / 2) / H, "Exp. + Num.", rotation=90, ha="right", va="center",
                 fontsize=S["label_size"])
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=F1["outline"], lw=F1["outline_lw"], path_effects=outline_pe(),
                label=r"Num. $\eta$ = %g Outline" % lv)]
    fig.legend(handles=h, loc="center", bbox_to_anchor=(0.5 + 0.5 * x0 / W, 1 - (F1["title_h"] + F1["legend_h"] / 2) / H),
               ncol=1, frameon=False, fontsize=S["legend_size"], **cc.LEG)
    fig.text(0.5 + 0.5 * x0 / W, 1 - 0.04 / H, title, ha="center", va="top", fontsize=S["title_size"])
    _save(fig, out_stem, formats)


# =========================================================================================== #
#  Driver
# =========================================================================================== #
def fig1_figures(a, C, plotdir, figdir, case_tag, plotfiles=None, frames=None):
    """a: argparse namespace (exp_shift, sim_shift, time, nproc, stem, formats).  plotfiles: list of 12 plotfiles
    to use in place of the time lookup (tests)."""
    E = load_fig1(case_tag)
    S = dict(cc.FIG)
    _apply_rc(S)
    toff = (-a.exp_shift if getattr(a, "time", "paper") == "paper" else -cc.EXP_SHIFT_US) + a.sim_shift
    if frames is None and plotfiles is None:
        fs = cc._plotfiles(plotdir)
        tp = np.array([G.plotfile_time(pf) for pf in fs]) * 1e6
        dtp = np.median(np.diff(tp)) if len(tp) > 1 else 0.05
        plotfiles = []
        for t in E["t"]:
            ts = t - toff
            i = int(np.argmin(np.abs(tp - ts))) if len(tp) else -1
            ok = i >= 0 and abs(tp[i] - ts) <= 0.5 * dtp + 1e-6
            plotfiles.append(fs[i] if ok else None)
            print("  [fig1] t = %4.1f us -> t_sim %.3f us: %s" % (t, ts, os.path.basename(fs[i]) + " (t_sim %.3f)" % tp[i]
                                                              if ok else "no plotfile (run ends at %.3f us)" % (tp.max() if len(tp) else 0)))
    levels = tuple(G.GIF["iso_levels"])
    half = 8.0e-6                                             # surface box: 20 um frames, bubble well inside
    if frames is None:
        todo = sorted({pf for pf in plotfiles if pf is not None})
        got = dict(zip(todo, _pool_map(_side_frame, [(pf, half, G.GIF["side_azim"], levels, F1["sil_res"]) for pf in todo],
                                       max(1, a.nproc)))) if todo else {}
        frames = [got.get(pf) if pf is not None else None for pf in plotfiles]
    formats = a.formats.split(",") if getattr(a, "formats", None) else list(cc.FIG["formats"])
    title = cc.paper_title(C)
    outs = []
    for lv in levels:
        tag = G._iso_tag(lv)
        color = G.GIF["iso_surface"].get(lv, S["bubble_color"][True])
        st = os.path.join(figdir, a.stem + "_fig1" + tag)
        fig_compare(E, frames, lv, color, title, st, S, formats)
        st2 = os.path.join(figdir, a.stem + "_fig1_overlay" + tag)
        fig_overlay(E, frames, lv, title, st2, S, formats)
        outs += [st, st2]
    # size check: equivalent-circle radius of the silhouette vs the experimental ring radius
    for k, fr in enumerate(frames):
        if fr is None or fr["lv"].get(0.5) is None:
            continue
        r = [np.sqrt(np.abs(0.5 * np.sum(s[:-1, 0] * s[1:, 1] - s[1:, 0] * s[:-1, 1])) / np.pi) for s in fr["lv"][0.5]["segs"]]
        print("  [fig1] %4.1f us: experiment ring r %.2f um, Num. silhouette (eta 0.5) equivalent r %.2f um"
              % (E["t"][k], E["rad"][k] / E["px_per_um"], max(r) if r else np.nan))
    return outs
