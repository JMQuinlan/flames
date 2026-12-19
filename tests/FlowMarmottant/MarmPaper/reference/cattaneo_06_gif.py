#!/usr/bin/env python3
"""
cattaneo_06_gif -- animated GIFs for the MarmPaper 06 analysis (cattaneo_06_common.main --gif).

Outputs (<figdir>/<stem>...):
  _bubble.gif     cross-section through the bubble centre, coloured by p - p_inf (blue-red diverging
                  colormap, symmetric-log scale), eta = 0.5 interface drawn as a black contour.
  _bubble_R.gif   the same panel (left) next to R(t) (right): experiment, Cattaneo et al. model and the
                  simulation R_vol, with a marker and a vertical line at the frame time.
  _bubble3d.gif   (--gif-3d, octant / full only) eta = 0.5 isosurface.
  _bubble3d_cut.gif (--gif-3d) the same isosurface cut open along the cross-section plane through the
                  bubble centre: the half towards the viewer is removed and the cut face shows the liquid
                  coloured by p - p_inf (gas left open, eta = 0.5 contour in black), so the inside of the
                  cavity (jet, re-entrant shapes) is visible.  Cut face +-3 R0 (--gif-cut-half).
  _bubble3d_cutshell.gif (--gif-3d) the same cut-open shell with no field: only the eta = 0.5 contour on the cut.
  _bubble_pcut.gif (kind pcut, 06Exp default instead of 3dcut) the 2-D version of the cut: the same slice through
                  the bubble centre coloured by p - p_inf, eta contour, flipped up-down when the run has a substrate
                  (06Exp) so the substrate is at the BOTTOM as in the 3-D side view; substrate shaded with its edge.
                  Much faster to render than 3dcut and the pressure is not hidden behind the shell.
  _bubble_ucut.gif (kind ucut, 06Exp default) the pcut slice coloured by the speed |u| [m/s] (light -> dark YlGnBu,
                  0 .. 99.5th percentile over all frames, --gif-umax), streamlines of the in-plane velocity with arrows
                  (thin, dark), eta contour (thick, white-cased), substrate at the bottom: the flow into the jet and
                  along the wall.
  _bubble3d_side.gif (--gif-3d, full only) level side view, substrate at the bottom (06Exp).
  GIFs and the comparison figures (fig1, v0076, ed3) are drawn at the eta = 0.5 interface (GIF iso_levels; adding
  0.35 there writes the gas-side band level too, blue, files ending _eta035).
  Frames are kept as PNG and EPS in <figdir>/<stem>_gif_frames/<name>/
  (both go into the results tar, marmpaper_bundle).  --sim-shift moves the simulation time (frame times, R_vol curve) only.

Cross-section per geometry (cattaneo_06_common.geometry):
  slab    RADIAL slab: the axis-row profile p(r), eta(r) revolved into a disk.
  octant  the x-z (default) symmetry plane, first cell layer, mirrored to the full disk.
  full    no symmetry assumed.  --gif-frame wall (default): lab frame, every frame is centred on the FIRST frame's
          gas centroid, so the substrate stays fixed on screen and the bubble's migration shows; --gif-frame
          centroid: each frame centred on its own gas centroid (weight (1 - eta) dV over cells with eta < 0.95,
          leaf cells only; the substrate moves).  The actual 2-D slice through that point is shown; cells outside
          the domain are drawn grey (walls).
Field frames are the plotfiles (every --gif-every); the R(t) curve and marker come from thermo.dat
(gas volume every ~1 ns), R = R0 V/V0 (slab) or R0 (V/V0)^(1/3) (octant/full), as thermo_radius().
For a restarted run V0 is taken from the first row of the thermo.dat of the run it restarted from
(followed through <output>/metadata 'restart = ...'), or from --gif-thermo-v0.  Without a usable
thermo.dat the plotfile R_vol is used.
Time axis: --gif-time paper (default; t_fig = t_sim - exp_shift = t_sim + 1.57 us, Cattaneo Fig. 2a)
or sim (t = 0 at the start of the burst, as the static figure).
GIF assembly: ffmpeg palettegen + paletteuse (no banding); Pillow fallback.
"""
import glob
import os
import re
import shutil
import subprocess

import numpy as np
import matplotlib
from matplotlib.colors import SymLogNorm, to_rgb

import cattaneo_06_common as cc
from sch20_analysis import _yt, _pool_map, _apply_rc, plt

FIELD_P = ("boxlib", "pressure")
FIELD_E = ("boxlib", "eta")
FIELD_U = tuple(("boxlib", "velocity" + c) for c in "xyz")
_PLANES = {"xz": (0, 2, 1), "xy": (0, 1, 2), "yz": (1, 2, 0)}     # (horizontal, vertical, normal) axes
_AX = "xyz"

# GIF look on top of cattaneo_06_common.FIG (fonts, colours, legend size).
# [2026-12-19] size_bubble 4.3 -> 5.4 in wide: the pcut/ucut/bubble colour-bar ticks and label ran off the right edge
#   (the bar ends at 3.87 in); the frames are cropped to their content afterwards (crop_pad), so no extra margin.
GIF = dict(cmap="RdBu_r", bad="0.72", iface_color="k", iface_lw=2.0, p_contour_lw=0.5,
           size_bubble=(5.4, 3.9), size_pair=(9.8, 4.0), size_3d=(4.0, 4.0), size_3dcut=(4.9, 4.2), dpi=150,
           font=12.0,            # every GIF text (titles, time stamp, axes, ticks, legend, colour bar); FIG is 9 pt
           crop_pad=10,          # px kept around the union of all frames' content (one crop for every frame)
           side_elev=0.0, side_azim=45.0, wall_color="0.80", wall_edge="0.35",
           # interface levels drawn by the GIFs and comparison figures: eta = 0.5 (the interface, coated-bubble
           # orange / black contour); (0.5, 0.35) adds the gas side of the diffuse band (blue; files end in _eta035)
           iso_levels=(0.5,), iso_surface={0.35: "#3D7FD6"}, iso_contour={0.35: "#0B4FA8"},
           # ucut (2-D velocity cut): speed |u| on a light-to-dark sequential map (prints as a grey ramp), in-plane
           # streamlines with arrows (thin, dark) and the eta contour (thick, white-cased) on top
           u_cmap="YlGnBu", u_cmap_range=(0.0, 0.92), stream_lw=0.55, stream_color="0.10", stream_density=1.25,
           stream_arrow=0.75)


def _iso_tag(level):
    """'' for the eta = 0.5 interface, else '_eta035' style suffix."""
    return "" if abs(level - 0.5) < 1e-9 else "_eta%03d" % int(round(level * 100))


# =========================================================================================== #
#  Thermo radius with the right V0 for restarted runs
# =========================================================================================== #
def _read_thermo(path):
    d = np.loadtxt(path, skiprows=1, ndmin=2)
    if not len(d):
        return None
    # restarts / repeated rows: keep the last sample of each time, in time order
    t = d[:, 0]
    keep = np.ones(len(t), bool)
    keep[:-1] = t[:-1] < t[1:]
    d = d[keep]
    return d[np.argsort(d[:, 0], kind="stable")]


def restart_v0(plotdir, depth=10):
    """V0 (gas volume at t = 0) of a restarted run: follow <dir>/metadata 'restart = <dir'>/NNNcell'
    to the run that started at t = 0.  Returns (V0, thermo path) or None."""
    d = plotdir
    for _ in range(depth):
        f = os.path.join(d, "metadata")
        src = None
        if os.path.isfile(f):
            with open(f) as fh:
                for line in fh:
                    m = re.match(r"^\s*restart\s*=\s*(\S+)", line)
                    if m:
                        src = m.group(1)
        if not src:
            return None
        d = os.path.dirname(os.path.normpath(src))
        th = os.path.join(d, "thermo.dat")
        if os.path.isfile(th):
            T = _read_thermo(th)
            if T is not None and abs(T[0, 0]) < 1e-12:
                return float(T[0, 1]), th
    return None


def thermo_series(plotdir, R0, geom, v0=None):
    """(t, R, note) from thermo.dat; v0: None = auto (t = 0 row of this run, else the restart chain),
    a float (gas volume) or a path to a reference thermo.dat (first row)."""
    f = os.path.join(plotdir, "thermo.dat")
    if not os.path.isfile(f):
        return None
    T = _read_thermo(f)
    if T is None or len(T) < 2:
        return None
    if v0 is None:
        if abs(T[0, 0]) < 1e-12:
            V0, note = T[0, 1], "V0 from this run (t = 0)"
        else:
            r = restart_v0(plotdir)
            if r is None:
                print("  [gif] thermo.dat starts at t = %.3f us and no restart chain found; "
                      "use --gif-thermo-v0 (falling back to plotfile R_vol)" % (T[0, 0] * 1e6))
                return None
            V0, note = r[0], "V0 from %s (restart chain)" % r[1]
    elif os.path.isfile(str(v0)):
        V0, note = _read_thermo(str(v0))[0, 1], "V0 from %s" % v0
    else:
        V0, note = float(v0), "V0 = %g (command line)" % float(v0)
    q = T[:, 1] / V0
    return T[:, 0], R0 * (q if geom == "slab" else np.cbrt(q)), note


# =========================================================================================== #
#  Per-frame field extraction (runs in the worker pool)
# =========================================================================================== #
def plotfile_time(pf):
    """Simulation time of an AMReX plotfile from its Header (no yt load)."""
    with open(os.path.join(pf, "Header")) as fh:
        fh.readline()
        nv = int(fh.readline())
        for _ in range(nv + 1):            # variable names, then the dimension
            fh.readline()
        return float(fh.readline())


def _finest_dx(ds):
    return np.array([float(ds.domain_width[d]) / ds.domain_dimensions[d] / 2 ** ds.index.max_level
                     for d in range(3)])


def substrate_z(ds):
    """[2026-12-17] z [m] of the substrate surface.  Rigid 06Exp runs: the top face z_hi.  Soft-substrate (_Tissue)
    runs: the gel surface species.ic.expression.constant.zs read from the run's metadata (the box then extends into
    the gel above it, see make_06Exp_Tissue_decks.py).  Falls back to z_hi when there is no metadata or no gel."""
    zhi = float(ds.domain_right_edge[2])
    d = os.path.abspath(str(ds.directory))        # yt: the plotfile's parent directory (the run's plot_file dir)
    md = next((m for m in (os.path.join(d, "metadata"), os.path.join(os.path.dirname(d), "metadata"))
               if os.path.isfile(m)), None)
    try:
        kv = {}
        for line in (open(md) if md else ()):
            if "=" in line:
                k, v = line.split("=", 1)
                kv[k.strip()] = v.strip()
        names = kv.get("species.phase0.names", "").split() + kv.get("species.phase1.names", "").split()
        if kv.get("elastic.on", "0").split()[0] == "1" and "gel" in names and "species.ic.expression.constant.zs" in kv:
            return float(kv["species.ic.expression.constant.zs"].split()[0])
    except (OSError, ValueError):
        pass
    return zhi


def gas_centroid(ds):
    """Gas-volume centroid from eta over the leaf cells: weight (1 - eta) dV, cells with eta < 0.95
    only (trace gas in the liquid would bias it).  Domain centre if there is no gas."""
    ad = ds.all_data()
    eta = np.clip(ad[FIELD_E].d, 0.0, 1.0)
    w = np.where(eta < 0.95, 1.0 - eta, 0.0) * ad["index", "cell_volume"].d
    if w.sum() <= 0:
        return np.array([float(v) for v in ds.domain_center])
    return np.array([np.sum(w * ad["index", a].d) / w.sum() for a in _AX])


class _Padded(dict):
    """field -> array, filled by _cgrid."""


def _cgrid(ds, lev, c0, dims, fields):
    """Covering grid of level `lev` from cell index c0 with `dims` cells, for `fields` (dict field -> ndarray).
    A box that ends on the upper domain face makes yt fail by round-off ("read outside the boundaries of a
    non-periodic domain"); there the last layer is not read but copied from its neighbour (zero gradient,
    as at a wall)."""
    dle = np.array([float(v) for v in ds.domain_left_edge])
    dx = _finest_dx(ds) * 2 ** (ds.index.max_level - lev)
    nf = np.array(ds.domain_dimensions) * 2 ** lev
    c0 = np.asarray(c0, int); dims = np.asarray(dims, int)
    cut = (c0 + dims >= nf) & (dims > 2)
    dread = dims - cut.astype(int)
    cg = ds.covering_grid(lev, left_edge=dle + c0 * dx, dims=dread)
    out = _Padded()
    for f in fields:
        A = np.asarray(cg[f].d, float)
        out[f] = np.pad(A, [(0, int(c)) for c in cut], mode="edge") if cut.any() else A
    return out


def _plane_cut(ds, geom, plane, half, centre):
    """p, eta and the velocity (in-plane components along plane[0], plane[1] and the normal one) on the
    finest-level plane through `centre` (normal axis plane[2]), a (2m x 2m) canvas
    of cell-centred samples at offsets (i - m + 0.5) dx from the centre; NaN outside the domain.
    Octant: the first cell layer of the symmetry plane, mirrored."""
    iu, iv, inn = _PLANES[plane]
    dx = _finest_dx(ds)
    dle = np.array([float(v) for v in ds.domain_left_edge])
    nf = np.array(ds.domain_dimensions) * 2 ** ds.index.max_level
    lev = ds.index.max_level
    if geom == "octant":
        mu, mv = (int(min(np.ceil(half / dx[a]), nf[a])) for a in (iu, iv))
        lo = dle.copy()
        dims = [2, 2, 2]               # >= 2 along the normal: yt treats a 1-cell extent as a reduced dimension
        dims[iu], dims[iv] = mu, mv
        cg = ds.covering_grid(lev, left_edge=lo, dims=dims)
        P, E, Vu, Vv, Vn = (np.take(np.asarray(cg[f].d, float), 0, axis=inn)
                            for f in (FIELD_P, FIELD_E, FIELD_U[iu], FIELD_U[iv], FIELD_U[inn]))   # axes in index order
        if iu > iv:
            P, E, Vu, Vv, Vn = P.T, E.T, Vu.T, Vv.T, Vn.T
        def mir(A, su=1.0, sv=1.0):    # mirror about both symmetry planes; the normal velocity changes sign
            A = np.concatenate([su * A[::-1], A], 0)
            return np.concatenate([sv * A[:, ::-1], A], 1)
        P, E, Vu, Vv, Vn = mir(P), mir(E), mir(Vu, su=-1.0), mir(Vv, sv=-1.0), mir(Vn)
        u = (np.arange(-mu, mu) + 0.5) * dx[iu]
        v = (np.arange(-mv, mv) + 0.5) * dx[iv]
        return u, v, P, E, Vu, Vv, Vn
    # full: canvas around the cell containing the centre, clipped to the domain
    ic = np.floor((centre - dle) / dx).astype(int)
    m = [int(np.ceil(half / dx[a])) + 1 for a in range(3)]
    i0 = {a: ic[a] - m[a] for a in (iu, iv)}
    i1 = {a: ic[a] + m[a] + 1 for a in (iu, iv)}
    c0 = {a: max(i0[a], 0) for a in (iu, iv)}
    c1 = {a: min(i1[a], nf[a]) for a in (iu, iv)}
    u = dle[iu] + (np.arange(i0[iu], i1[iu]) + 0.5) * dx[iu] - centre[iu]
    v = dle[iv] + (np.arange(i0[iv], i1[iv]) + 0.5) * dx[iv] - centre[iv]
    P, E, Vu, Vv, Vn = (np.full((len(u), len(v)), np.nan) for _ in range(5))
    if c1[iu] > c0[iu] and c1[iv] > c0[iv]:
        lo = dle.copy()
        dims = [2, 2, 2]               # >= 2 along the normal: yt treats a 1-cell extent as a reduced dimension
        kn = min(max(ic[inn], 0), nf[inn] - 1)                    # the cell layer containing the centre
        k0 = min(kn, nf[inn] - 2)
        lo[iu], lo[iv] = dle[iu] + c0[iu] * dx[iu], dle[iv] + c0[iv] * dx[iv]
        lo[inn] = dle[inn] + k0 * dx[inn]
        dims[iu], dims[iv] = c1[iu] - c0[iu], c1[iv] - c0[iv]
        cg = _cgrid(ds, lev, np.rint((lo - dle) / dx).astype(int), dims, (FIELD_P, FIELD_E, FIELD_U[iu], FIELD_U[iv], FIELD_U[inn]))
        su = slice(c0[iu] - i0[iu], c1[iu] - i0[iu]); sv = slice(c0[iv] - i0[iv], c1[iv] - i0[iv])
        for A, f in ((P, FIELD_P), (E, FIELD_E), (Vu, FIELD_U[iu]), (Vv, FIELD_U[iv]), (Vn, FIELD_U[inn])):
            x = np.take(cg[f], kn - k0, axis=inn)   # axes (iu, iv) in index order
            A[su, sv] = x if iu < iv else x.T
    return u, v, P, E, Vu, Vv, Vn


def _surface(ds, geom, half, centre, level=0.5):
    """eta = level (default 0.5) isosurface triangles (ntri, 3, 3) relative to the centre: marching cubes (yt's
    march_cubes_grid; skimage is not needed) on the finest-level eta of a box +-half around the centre,
    cell centres as lattice points.  Octant: the eta box is mirrored before meshing (closed surface).
    Full: the box is clipped to the domain and padded with liquid (eta = 1) outside it.  None if there is no surface."""
    from yt.utilities.lib.marching_cubes import march_cubes_grid
    dx = _finest_dx(ds)
    dle = np.array([float(v) for v in ds.domain_left_edge])
    nf = np.array(ds.domain_dimensions) * 2 ** ds.index.max_level
    lev = ds.index.max_level
    m = np.array([int(np.ceil(half / dx[a])) + 1 for a in range(3)])
    if geom == "octant":
        m = np.minimum(m, nf)
        E = np.asarray(ds.covering_grid(lev, left_edge=dle, dims=m)[FIELD_E].d, float)
        for a in range(3):
            E = np.concatenate([np.flip(E, a), E], a)
        x0 = -(m - 0.5) * dx
    else:
        ic = np.floor((centre - dle) / dx).astype(int)
        i0, i1 = ic - m, ic + m + 1
        c0, c1 = np.maximum(i0, 0), np.minimum(i1, nf)
        if np.any(c1 - c0 < 2):
            return None
        E = _cgrid(ds, lev, c0, c1 - c0, (FIELD_E,))[FIELD_E]
        # outside the domain is wall/far field, not fluid: pad with liquid (eta = 1) so the surface closes on the
        # domain face.  Edge padding copied the wall-row gas outward and drew a gas column through the wall.
        E = np.pad(E, [(c0[a] - i0[a], i1[a] - c1[a]) for a in range(3)], mode="constant", constant_values=1.0)
        x0 = dle + (i0 + 0.5) * dx - centre
    E = np.ascontiguousarray(np.clip(E, 0.0, 1.0))
    if not (E.min() < level < E.max()):
        return None
    mask = np.ones(tuple(n - 1 for n in E.shape), np.uint8)
    V = np.asarray(march_cubes_grid(float(level), E, mask, np.asarray(x0, float), np.asarray(dx, float)), float)
    return V.reshape(-1, 3, 3).astype(np.float32) if V.size else None


def _extract(args):
    """args (pf, geom, plane, half, want3d[, fixed]): fixed = a 3-vector [m] puts every frame on that point (lab
    frame: the substrate stays put and the bubble moves), None centres each frame on its own gas centroid."""
    pf, geom, plane, half, want3d = args[:5]
    fixed = args[5] if len(args) > 5 else None
    ds = _yt().load(pf)
    t = float(ds.current_time)
    if geom == "slab":
        cg = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)
        x = cg["index", "x"].d[:, 0, 0]
        y0 = cg["index", "y"].d[0, 0, 0]
        r = np.sqrt(x ** 2 + 2 * y0 ** 2)
        return dict(t=t, kind="radial", r=r, p=cg[FIELD_P].d[:, 0, 0].copy(), eta=cg[FIELD_E].d[:, 0, 0].copy(),
                    centre=np.zeros(3), tri=None)
    centroid = gas_centroid(ds) if geom == "full" else np.zeros(3)
    centre = np.asarray(fixed, float) if (fixed is not None and geom == "full") else centroid
    u, v, P, E, Vu, Vv, Vn = _plane_cut(ds, geom, plane, half, centre)
    tris = {lv: _surface(ds, geom, half, centre, lv) for lv in GIF["iso_levels"]} if want3d else {}
    # substrate (top face z_hi, or the gel surface of a _Tissue run) above the gas centroid; full 3-D runs only (06Exp)
    wall = substrate_z(ds) - centre[2] if geom == "full" else None
    return dict(t=t, kind="plane", u=u, v=v, P=P, E=E, Vu=Vu.astype(np.float32), Vv=Vv.astype(np.float32),
                Sp=np.sqrt(Vu ** 2 + Vv ** 2 + Vn ** 2).astype(np.float32),
                centre=centre, centroid=centroid, tri=tris.get(0.5), tris=tris, wall=wall)


# =========================================================================================== #
#  Drawing
# =========================================================================================== #
def _centroid_of(pf):
    return gas_centroid(_yt().load(pf))


def _nice_up(x):
    """Smallest 1/2/5 x 10^k >= x."""
    if not np.isfinite(x) or x <= 0:
        return 1.0
    e = np.floor(np.log10(x))
    for f in (1.0, 2.0, 5.0, 10.0):
        if f * 10 ** e >= x * (1 - 1e-9):
            return f * 10 ** e
    return 10 ** (e + 1)


def _field_grid(fr, half, n=401):
    """(u, v, P, E) on the drawing grid; slab profiles revolved onto an n x n grid."""
    if fr["kind"] == "plane":
        return fr["u"], fr["v"], fr["P"], fr["E"]
    a = np.linspace(-half, half, n)
    rr = np.hypot(*np.meshgrid(a, a, indexing="ij"))
    out = rr > fr["r"].max()
    P = np.interp(rr, fr["r"], fr["p"]); E = np.interp(rr, fr["r"], fr["eta"])
    P[out] = np.nan; E[out] = np.nan
    return a, a, P, E


def _pressure_scale(frames, half, p_inf, pmax=None, plin=None):
    """(vmax, linthresh) [kPa]: 99.5th percentile of |p - p_inf| in the view over all frames, rounded up."""
    if pmax is None:
        vals = []
        for fr in frames:
            u, v, P, _ = _field_grid(fr, half, n=161)
            vals.append(np.abs(P[np.isfinite(P)] - p_inf) / 1e3)
        vals = np.concatenate(vals) if vals else np.array([1.0])
        pmax = _nice_up(np.percentile(vals, 99.5))
    if plin is None:
        plin = pmax / 100.0
    return float(pmax), float(plin)


def _cbar_ticks(vmax, lin):
    k = [lin * 10 ** j for j in range(0, 8) if lin * 10 ** j <= vmax * (1 + 1e-9)]
    return sorted([-x for x in k] + [0.0] + k)


def _fmt_kpa(x, _pos=None):
    """Colourbar tick label: plain numbers in 0.01 .. 1e4, otherwise m x 10^k (mathtext)."""
    if x == 0:
        return "0"
    a = abs(x)
    if 0.01 <= a < 1e4:
        s = "%g" % a
    else:
        k = int(np.floor(np.log10(a) + 1e-9)); mant = a / 10 ** k
        s = (r"$10^{%d}$" % k) if abs(mant - 1) < 1e-6 else (r"$%g\times10^{%d}$" % (round(mant, 3), k))
    return ("\u2212" if x < 0 else "") + s


def _draw_field(ax, fr, half, ctx):
    S = ctx["S"]
    u, v, P, E = _field_grid(fr, half)
    wall = fr.get("wall")
    flip = bool(ctx.get("flip")) and wall is not None and np.isfinite(wall)
    if flip:                                   # z -> -z: substrate (z_hi, above the centroid) drawn at the bottom
        v, P, E = -v[::-1], P[:, ::-1], E[:, ::-1]
    um = 1e6
    cmap = matplotlib.colormaps[ctx["cmap"]].copy()
    cmap.set_bad(GIF["bad"])
    D = (P - ctx["p_inf"]) / 1e3
    du, dv = (u[1] - u[0]) * um, (v[1] - v[0]) * um
    im = ax.imshow(np.ma.masked_invalid(D).T, origin="lower", cmap=cmap, norm=ctx["norm"],
                   extent=(u[0] * um - du / 2, u[-1] * um + du / 2, v[0] * um - dv / 2, v[-1] * um + dv / 2),
                   interpolation="bilinear" if fr["kind"] == "radial" else "nearest", rasterized=True)
    # sign of p - p_inf without colour (B&W print, the two ends of RdBu_r print at the same grey): thin contours at the
    # colour-bar ticks, solid where p > p_inf, dashed where p < p_inf (the colour bar carries the same marks)
    pl = [x for x in _cbar_ticks(ctx["vmax"], ctx["lin"]) if x != 0 and abs(x) < ctx["vmax"] * (1 - 1e-9)]
    if pl and np.isfinite(D).any():
        Dm = np.ma.masked_invalid(D)
        ax.contour(u * um, v * um, Dm.T, levels=sorted(pl), colors="0.12", linewidths=GIF["p_contour_lw"],
                   linestyles=["--" if x < 0 else "-" for x in sorted(pl)], zorder=2)
    Ef = np.where(np.isfinite(E), E, 1.0)
    lv = ctx["iso"]
    if np.nanmin(E) < lv < np.nanmax(E):
        cs = ax.contour(u * um, v * um, Ef.T, levels=[lv], colors=ctx["iface_color"], linewidths=GIF["iface_lw"])
        if ctx["iface_color"] != "k":       # coloured contour on the diverging map: thin white halo
            import matplotlib.patheffects as pe
            cs.set(path_effects=[pe.Stroke(linewidth=GIF["iface_lw"] + 1.4, foreground="white"), pe.Normal()])
    h = half * um
    if flip and -wall * um > -h:              # substrate: beyond the domain face (NaN cells), shaded + edge line
        zw = -wall * um
        ax.axhspan(-h, zw, color=GIF["wall_color"], lw=0, zorder=3)
        ax.axhline(zw, color=GIF["wall_edge"], lw=1.4, zorder=4)
    ax.set_xlim(-h, h); ax.set_ylim(-h, h); ax.set_aspect("equal")
    ax.set_facecolor(GIF["bad"])
    iu, iv, _ = _PLANES[ctx["plane"]]
    if ctx["geom"] == "slab":
        lu, lv = r"$x$", r"$z$"
    elif ctx["geom"] == "full":
        lu, lv = (r"$%s - %s_\mathrm{c}$" % (_AX[i], _AX[i]) for i in (iu, iv))
        if flip:
            lv = r"$%s_\mathrm{c} - %s$" % (_AX[iv], _AX[iv])
    else:
        lu, lv = (r"$%s$" % _AX[i] for i in (iu, iv))
    ax.set_xlabel(lu + "  [µm]"); ax.set_ylabel(lv + "  [µm]")
    stamp = r"$t$ = %.2f µs" % (fr["t"] * um + ctx["toff_sim"]) + ctx.get("iso_note", "")
    if flip:      # pcut: time inside the panel, so the paper can crop the single title line above it cleanly
        ax.text(0.03, 0.97, stamp, transform=ax.transAxes, ha="left", va="top", fontsize=S["label_size"], zorder=6,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    else:
        ax.set_title(stamp, fontsize=S["label_size"], pad=4)
    return im


def _speed_scale(frames, half, umax=None):
    """|u| colour limit [m/s]: 99.5th percentile of the speed in the view over all frames, rounded up (1/2/5)."""
    if umax is not None:
        return float(umax)
    h = half
    vals = [fr["Sp"][np.ix_(np.abs(fr["u"]) <= h, np.abs(fr["v"]) <= h)].ravel() for fr in frames
            if fr.get("kind") == "plane" and fr.get("Sp") is not None]
    vals = np.concatenate(vals) if vals else np.array([1.0])
    vals = vals[np.isfinite(vals)]
    return float(_nice_up(np.percentile(vals, 99.5))) if vals.size else 1.0


def _draw_velocity(ax, fr, half, ctx):
    """ucut: the pcut slice (same plane, centre, flip and substrate) coloured by the speed |u| (all three components),
    with streamlines of the in-plane velocity (direction arrows) and the eta contour.  Returns the image."""
    S = ctx["S"]
    u, v, E = fr["u"], fr["v"], fr["E"]
    Vu, Vv, Sp = (np.asarray(fr[k], float) for k in ("Vu", "Vv", "Sp"))
    wall = fr.get("wall")
    flip = wall is not None and np.isfinite(wall)
    if flip:                                   # z -> -z (substrate at the bottom); the vertical velocity flips too
        v, E, Vu, Vv, Sp = -v[::-1], E[:, ::-1], Vu[:, ::-1], -Vv[:, ::-1], Sp[:, ::-1]
    um = 1e6
    lo, hi = GIF["u_cmap_range"]
    base = matplotlib.colormaps[GIF["u_cmap"]]
    cmap = matplotlib.colors.ListedColormap(base(np.linspace(lo, hi, 256)))
    cmap.set_bad(GIF["bad"])
    du, dv = (u[1] - u[0]) * um, (v[1] - v[0]) * um
    im = ax.imshow(np.ma.masked_invalid(Sp).T, origin="lower", cmap=cmap, vmin=0.0, vmax=ctx["umax"],
                   extent=(u[0] * um - du / 2, u[-1] * um + du / 2, v[0] * um - dv / 2, v[-1] * um + dv / 2),
                   interpolation="nearest", rasterized=True)
    h = half * um
    # streamlines of the in-plane velocity on the (uniform) cut grid, cropped to the view
    ku = np.abs(u) <= half * 1.02; kv = np.abs(v) <= half * 1.02
    U = np.ma.masked_invalid(Vu[np.ix_(ku, kv)].T); V = np.ma.masked_invalid(Vv[np.ix_(ku, kv)].T)
    if np.ma.count(U) > 4 and float(np.ma.max(np.hypot(U, V))) > 0:
        ax.streamplot(u[ku] * um, v[kv] * um, U, V, density=GIF["stream_density"], color=GIF["stream_color"],
                      linewidth=GIF["stream_lw"], arrowsize=GIF["stream_arrow"], arrowstyle="-|>", minlength=0.15,
                      broken_streamlines=True, zorder=2)
    Ef = np.where(np.isfinite(E), E, 1.0)
    lv = ctx["iso"]
    if np.nanmin(E) < lv < np.nanmax(E):
        import matplotlib.patheffects as pe
        cs = ax.contour(u * um, v * um, Ef.T, levels=[lv], colors=ctx["iface_color"], linewidths=GIF["iface_lw"],
                        zorder=3)
        cs.set(path_effects=[pe.Stroke(linewidth=GIF["iface_lw"] + 1.6, foreground="white"), pe.Normal()])
    if flip and -wall * um > -h:
        zw = -wall * um
        ax.axhspan(-h, zw, color=GIF["wall_color"], lw=0, zorder=4)
        ax.axhline(zw, color=GIF["wall_edge"], lw=1.4, zorder=5)
    ax.set_xlim(-h, h); ax.set_ylim(-h, h); ax.set_aspect("equal")
    ax.set_facecolor(GIF["bad"])
    iu, iv, _ = _PLANES[ctx["plane"]]
    if ctx["geom"] == "full":
        lu = r"$%s - %s_\mathrm{c}$" % (_AX[iu], _AX[iu])
        lvl = (r"$%s_\mathrm{c} - %s$" if flip else r"$%s - %s_\mathrm{c}$") % (_AX[iv], _AX[iv])
    else:
        lu, lvl = (r"$%s$" % _AX[i] for i in (iu, iv))
    ax.set_xlabel(lu + "  [µm]"); ax.set_ylabel(lvl + "  [µm]")
    stamp = r"$t$ = %.2f µs" % (fr["t"] * um + ctx["toff_sim"]) + ctx.get("iso_note", "")
    ax.text(0.03, 0.97, stamp, transform=ax.transAxes, ha="left", va="top", fontsize=S["label_size"], zorder=6,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    return im


def _colorbar_speed(fig, cax, im, ctx):
    cb = fig.colorbar(im, cax=cax)
    cb.ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    cb.ax.tick_params(labelsize=ctx["S"]["tick_size"], direction="out", right=True, left=False)
    cb.set_label(r"$|\mathbf{u}|$  [m/s]", fontsize=ctx["S"]["label_size"])
    cb.outline.set_linewidth(ctx["S"]["axes_width"])
    return cb


def _colorbar(fig, cax, im, ctx, marks=True):
    cb = fig.colorbar(im, cax=cax, ticks=_cbar_ticks(ctx["vmax"], ctx["lin"]))
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_fmt_kpa))
    cb.ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    cb.ax.tick_params(labelsize=ctx["S"]["tick_size"], direction="out", right=True, left=False)
    cb.set_label(r"$p - p_\infty$  [kPa]", fontsize=ctx["S"]["label_size"])
    cb.outline.set_linewidth(ctx["S"]["axes_width"])
    pl = [x for x in _cbar_ticks(ctx["vmax"], ctx["lin"]) if x != 0 and abs(x) < ctx["vmax"] * (1 - 1e-9)]
    for x in (pl if marks else []):            # the contour styles on the colour bar: solid > 0, dashed < 0
        cb.ax.axhline(x, color="0.12", lw=GIF["p_contour_lw"] + 0.3, ls="--" if x < 0 else "-")
    return cb


def _draw_R(ax, ctx, t_now):
    S = ctx["S"]; um = 1e6; off = ctx["toff"]; offs = ctx["toff_sim"]     # experiment/model, simulation
    w0, w1 = ctx["window"]
    inw = lambda t: (t * um + off >= w0 - 0.05) & (t * um + off <= w1 + 0.05)
    te, Re = ctx["exp"]
    m = inw(te)
    if len(te):                                                            # R0 sweep: no measured R(t)
        ax.plot(te[m] * um + off, Re[m] * um, "o", color=S["c_exp"], mfc=S["c_exp"] if ctx["hi"] else "white", mew=0.9,
                ms=S["ms_exp"] + 0.6, label="Experiment", zorder=5)
    tc, Rc = ctx["catt"]
    m = inw(tc)
    ax.plot(tc[m] * um + off, Rc[m] * um, "-.", color=S["c_catt"], lw=1.2, label=ctx.get("model_label", "Cattaneo model"))
    ts, Rs = ctx["Rsim"]
    m = (ts * um + offs >= w0 - 0.05) & (ts * um + offs <= w1 + 0.05)
    ax.plot(ts[m] * um + offs, Rs[m] * um, "-", color=S["c_vol"], lw=1.5, zorder=4, label=r"Num. $R_\mathrm{vol}$")
    x = t_now * um + offs
    ax.axvline(x, color="0.35", lw=0.9, ls="--", zorder=2)
    ax.plot([x], [np.interp(t_now, ts, Rs) * um], "o", color=S["c_vol"], ms=6.5, mec="white", mew=1.0, zorder=6)
    ax.set_xlim(w0, w1); ax.set_ylim(*ctx["ylim"])
    ax.grid(True, which="major", color="0.88", lw=0.6, zorder=0); ax.set_axisbelow(True)
    ax.set_xlabel("Time  [µs]"); ax.set_ylabel(r"$R$  [µm]")


def _render(args):
    kind, fr, ctx, png = args
    S = ctx["S"]
    _apply_rc(S)
    if kind == "ucut":
        W, H = GIF["size_bubble"]
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0.80 / W, 0.55 / H, 2.85 / W, 2.85 / H])
        cax = fig.add_axes([3.75 / W, 0.55 / H, 0.12 / W, 2.85 / H])
        im = _draw_velocity(ax, fr, ctx["half"], ctx)
        _colorbar_speed(fig, cax, im, ctx)
        fig.text(0.5, 1.0 - 0.12 / H, ctx["title_short"], ha="center", va="top", fontsize=S["label_size"])
    elif kind in ("bubble", "pcut"):
        W, H = GIF["size_bubble"]
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0.80 / W, 0.55 / H, 2.85 / W, 2.85 / H])
        cax = fig.add_axes([3.75 / W, 0.55 / H, 0.12 / W, 2.85 / H])
        im = _draw_field(ax, fr, ctx["half"], dict(ctx, flip=(kind == "pcut")))
        _colorbar(fig, cax, im, ctx)
        fig.text(0.5, 1.0 - 0.12 / H, ctx["title_short"], ha="center", va="top", fontsize=S["label_size"])
    elif kind == "pair":
        W, H = GIF["size_pair"]
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0.75 / W, 0.55 / H, 2.85 / W, 2.85 / H])
        cax = fig.add_axes([3.70 / W, 0.55 / H, 0.12 / W, 2.85 / H])
        axr = fig.add_axes([5.45 / W, 0.55 / H, 4.10 / W, 2.85 / H])
        im = _draw_field(ax, fr, ctx["half"], ctx)
        _colorbar(fig, cax, im, ctx)
        _draw_R(axr, ctx, fr["t"])
        axr.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=S["legend_size"], frameon=False,
                   **cc.LEG)
        fig.text(0.5, 1.0 - 0.12 / H, ctx["title"], ha="center", va="top", fontsize=S["label_size"])
    elif kind == "3dcutshell":
        W, H = GIF["size_3d"]
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0.0, 0.0, 1.0, 0.86], projection="3d")
        _draw_3d_cut(ax, fr, ctx, field=False)
        fig.text(0.5, 1.0 - 0.12 / H, ctx["title_short"], ha="center", va="top", fontsize=S["label_size"])
        fig.text(0.5, 1.0 - 0.42 / H, r"$t$ = %.2f µs" % (fr["t"] * 1e6 + ctx["toff_sim"]) + ctx.get("iso_note", ""), ha="center", va="top",
                 fontsize=S["label_size"])
    elif kind == "3dcut":
        W, H = GIF["size_3dcut"]
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0.0, 0.0, 3.95 / W, 0.86], projection="3d")
        cax = fig.add_axes([4.05 / W, 0.55 / H, 0.12 / W, 2.75 / H])
        im = _draw_3d_cut(ax, fr, ctx)
        _colorbar(fig, cax, im, ctx, marks=False)          # the 3-D cut face has no sign contours
        fig.text(0.5, 1.0 - 0.12 / H, ctx["title_short"], ha="center", va="top", fontsize=S["label_size"])
        fig.text(0.5, 1.0 - 0.42 / H, r"$t$ = %.2f µs" % (fr["t"] * 1e6 + ctx["toff_sim"]) + ctx.get("iso_note", ""), ha="center", va="top",
                 fontsize=S["label_size"])
    elif kind == "3dside":
        W, H = GIF["size_3d"]
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0.0, 0.0, 1.0, 0.86], projection="3d")
        _draw_3d_side(ax, fr, ctx)
        fig.text(0.5, 1.0 - 0.12 / H, ctx["title_short"], ha="center", va="top", fontsize=S["label_size"])
        fig.text(0.5, 1.0 - 0.42 / H, r"$t$ = %.2f µs" % (fr["t"] * 1e6 + ctx["toff_sim"]) + ctx.get("iso_note", ""), ha="center", va="top",
                 fontsize=S["label_size"])
    else:   # 3d
        W, H = GIF["size_3d"]
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0.0, 0.0, 1.0, 0.86], projection="3d")
        _draw_3d(ax, fr, ctx)
        fig.text(0.5, 1.0 - 0.12 / H, ctx["title_short"], ha="center", va="top", fontsize=S["label_size"])
        fig.text(0.5, 1.0 - 0.42 / H, r"$t$ = %.2f µs" % (fr["t"] * 1e6 + ctx["toff_sim"]) + ctx.get("iso_note", ""), ha="center", va="top",
                 fontsize=S["label_size"])
    fig.savefig(png, dpi=ctx["dpi"])             # fixed canvas (no tight bbox): identical frame sizes
    fig.savefig(os.path.splitext(png)[0] + ".eps")   # every frame kept as PNG and EPS (bundled in the results tar)
    plt.close(fig)
    return png


def _draw_3d(ax, fr, ctx):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    h = ctx["lim3d"] * 1e6
    elev, azim = 22.0, 35.0
    tri = fr.get("tri")
    if tri is not None and len(tri):
        T = tri.astype(float) * 1e6
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
        # outward normals (winding is not consistent across the octant mirrors): point away from the centre
        n *= np.where(np.einsum("ij,ij->i", n, T.mean(1)) < 0, -1.0, 1.0)[:, None]
        e, az = np.radians(elev), np.radians(azim)
        view = np.array([np.cos(e) * np.cos(az), np.cos(e) * np.sin(az), np.sin(e)])
        L = view + np.array([-0.35, 0.25, 0.75]); L /= np.linalg.norm(L)          # key light, upper left of the viewer
        lam = np.clip(n @ L, 0.0, 1.0)
        spec = np.clip(n @ ((L + view) / np.linalg.norm(L + view)), 0.0, 1.0) ** 40
        base = np.array(to_rgb(ctx["bubble_color"]))
        fc = np.clip(base[None, :] * (0.30 + 0.70 * lam)[:, None] + 0.35 * spec[:, None], 0, 1)
        ax.add_collection3d(Poly3DCollection(T, facecolors=fc, edgecolors=fc, linewidths=0.15))   # edges close AA seams
    else:
        ax.text2D(0.5, 0.5, "no $\\eta = %g$ surface" % ctx["iso"], transform=ax.transAxes, ha="center")
    ax.set_xlim(-h, h); ax.set_ylim(-h, h); ax.set_zlim(-h, h)
    ax.set_box_aspect((1, 1, 1), zoom=1.35)
    ax.view_init(elev, azim)
    ax.set_axis_off()


def _draw_3d_side(ax, fr, ctx):
    """Side view for comparison with the experimental imagery (06Exp, full 3-D): camera level with the bubble
    (elevation GIF side_elev = 0, so the top of the bubble flattened against the substrate is seen edge-on, not
    from above) at azimuth GIF side_azim = 45 deg (between x and y; the drive is along neither view axis),
    orthographic like the microscope image, and flipped up-down (z -> -z) so the substrate is at the BOTTOM,
    drawn as a grey band with its edge line.  Same shading and fixed box as _draw_3d."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    h = ctx["lim3d"] * 1e6
    elev, azim = GIF["side_elev"], GIF["side_azim"]
    e, az = np.radians(elev), np.radians(azim)
    view = np.array([np.cos(e) * np.cos(az), np.cos(e) * np.sin(az), np.sin(e)])
    side = np.array([-np.sin(az), np.cos(az), 0.0])               # horizontal screen direction
    ax.computed_zorder = False
    wall = fr.get("wall")
    if wall is not None and np.isfinite(wall):
        zw = -wall * 1e6                                           # flipped: substrate below the bubble
        if zw > -h:
            a, b = -1.2 * h * side, 1.2 * h * side
            q = np.array([a + [0, 0, zw], b + [0, 0, zw], b + [0, 0, -1.2 * h], a + [0, 0, -1.2 * h]])
            ax.add_collection3d(Poly3DCollection([q], facecolors=GIF["wall_color"], edgecolors="none", zorder=0))
            ax.plot([a[0], b[0]], [a[1], b[1]], [zw, zw], color=GIF["wall_edge"], lw=1.4, zorder=3)
    tri = fr.get("tri")
    if tri is not None and len(tri):
        T = tri.astype(float) * 1e6
        T[:, :, 2] *= -1.0                                         # up-down flip
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
        n *= np.where(np.einsum("ij,ij->i", n, T.mean(1)) < 0, -1.0, 1.0)[:, None]   # outward
        L = view + 0.6 * side + np.array([0.0, 0.0, 0.75]); L /= np.linalg.norm(L)      # key light, upper left
        lam = np.clip(n @ L, 0.0, 1.0)
        spec = np.clip(n @ ((L + view) / np.linalg.norm(L + view)), 0.0, 1.0) ** 40
        base = np.array(to_rgb(ctx["bubble_color"]))
        fc = np.clip(base[None, :] * (0.30 + 0.70 * lam)[:, None] + 0.35 * spec[:, None], 0, 1)
        ax.add_collection3d(Poly3DCollection(T, facecolors=fc, edgecolors=fc, linewidths=0.15, zorder=2))
    else:
        ax.text2D(0.5, 0.5, "no $\\eta = %g$ surface" % ctx["iso"], transform=ax.transAxes, ha="center")
    ax.set_proj_type("ortho")
    ax.set_xlim(-h, h); ax.set_ylim(-h, h); ax.set_zlim(-h, h)
    ax.set_box_aspect((1, 1, 1), zoom=1.35)
    ax.view_init(elev, azim)
    ax.set_axis_off()


def _crop_frames(fdir, dpi, pad):
    """Crop every frame of one GIF (PNG and EPS) to the union of the frames' non-white content plus `pad` px:
    the same crop for every frame, so the GIF does not jump.  EPS: %%BoundingBox / %%HiResBoundingBox moved
    onto the same rectangle (the canvas is identical in every frame)."""
    from PIL import Image
    pngs = sorted(glob.glob(os.path.join(fdir, "frame_*.png")))
    if not pngs:
        return
    box = None
    for p in pngs:
        im = np.asarray(Image.open(p).convert("RGB"), np.int16)
        ink = np.any(im < 250, axis=2)
        if not ink.any():
            continue
        ys, xs = np.where(ink)
        b = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
        box = b if box is None else [min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3])]
    if box is None:
        return
    W, H = Image.open(pngs[0]).size
    x0, y0 = max(0, box[0] - pad), max(0, box[1] - pad)
    x1, y1 = min(W, box[2] + pad), min(H, box[3] + pad)
    for p in pngs:
        Image.open(p).crop((x0, y0, x1, y1)).save(p, dpi=(dpi, dpi))   # keep the dpi tag: LaTeX sizes (and trims) the PNG by it
        e = os.path.splitext(p)[0] + ".eps"
        if not os.path.isfile(e):
            continue
        k = 72.0 / dpi                                              # px -> pt
        with open(e, "rb") as fh:
            raw = fh.read()
        def bb(m, hires):
            llx, lly, urx, ury = (float(v) for v in m.group(2).split())
            nb = (llx + x0 * k, ury - y1 * k, llx + x1 * k, ury - y0 * k)
            if hires:
                return m.group(1) + (" ".join("%.3f" % v for v in nb)).encode()
            return m.group(1) + (" ".join(str(int(np.floor(v)) if i < 2 else int(np.ceil(v)))
                                          for i, v in enumerate(nb))).encode()
        raw = re.sub(rb"(%%HiResBoundingBox: )([-\d. ]+)", lambda m: bb(m, True), raw, count=1)
        raw = re.sub(rb"(%%BoundingBox: )([-\d. ]+)", lambda m: bb(m, False), raw, count=1)
        with open(e, "wb") as fh:
            fh.write(raw)


def _clip_halfspace(T, axis):
    """Triangles (n, 3, 3) clipped to coordinate[axis] <= 0 (Sutherland-Hodgman, one plane): a list of
    3- or 4-vertex polygons, so the cut edge follows the plane exactly."""
    out = []
    for tri in T:
        s = tri[:, axis]
        if np.all(s <= 0.0):
            out.append(tri); continue
        if np.all(s > 0.0):
            continue
        poly = []
        for k in range(3):
            a, b = tri[k], tri[(k + 1) % 3]; sa, sb = a[axis], b[axis]
            if sa <= 0.0:
                poly.append(a)
            if (sa <= 0.0) != (sb <= 0.0):
                w = sa / (sa - sb); q = a + w * (b - a); q[axis] = 0.0; poly.append(q)
        if len(poly) >= 3:
            out.append(np.array(poly))
    return out


def _draw_3d_cut(ax, fr, ctx, field=True):
    """eta = 0.5 isosurface cut open along the cross-section plane through the centre.  The half on the
    viewer's side of the plane is dropped (triangles whose centroid lies there); the cut face is drawn in
    the plane from the same finest-level slice as _bubble.gif: liquid (eta >= 0.5) coloured by p - p_inf,
    gas transparent so the inner wall of the cavity shows, eta = 0.5 contour in black.  Two-sided shading
    (the inner wall is seen from inside).  Returns a ScalarMappable for the colour bar."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    hc = ctx["cut_half"] * 1e6                                   # cut-face half-width (--gif-cut-half, default 3 R0)
    h = max(ctx["lim3d"] * 1e6, hc) if field else ctx["lim3d"] * 1e6
    iu, iv, inn = _PLANES[ctx["plane"]]
    # viewer on the + side of the plane normal, looking slightly down onto the cut face
    elev = 20.0
    azim = {0: 0.0, 1: 60.0, 2: 0.0}[inn]
    if inn == 2:
        elev = 65.0
    e, az = np.radians(elev), np.radians(azim)
    view = np.array([np.cos(e) * np.cos(az), np.cos(e) * np.sin(az), np.sin(e)])
    tri = fr.get("tri")
    if tri is not None and len(tri):
        T = tri.astype(float) * 1e6
        T = _clip_halfspace(T, inn)                               # the half behind the cut plane, clipped exactly
        if len(T):
            n = np.array([np.cross(q[1] - q[0], q[2] - q[0]) for q in T])
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
            n *= np.where(n @ view < 0, -1.0, 1.0)[:, None]       # two-sided: face the viewer
            L = view + np.array([-0.35, 0.25, 0.75]); L /= np.linalg.norm(L)
            lam = np.clip(n @ L, 0.0, 1.0)
            spec = np.clip(n @ ((L + view) / np.linalg.norm(L + view)), 0.0, 1.0) ** 40
            base = np.array(to_rgb(ctx["bubble_color"]))
            fc = np.clip(base[None, :] * (0.30 + 0.70 * lam)[:, None] + 0.35 * spec[:, None], 0, 1)
            ax.add_collection3d(Poly3DCollection(T, facecolors=fc, edgecolors=fc, linewidths=0.15, zorder=1))
    # cut face: the slice itself (cell centres, relative to the centre), clipped to the 3-D box
    u, v, P, E = fr["u"] * 1e6, fr["v"] * 1e6, fr["P"], fr["E"]
    ku = np.abs(u) <= (hc if field else h); kv = np.abs(v) <= (hc if field else h)
    u, v, P, E = u[ku], v[kv], P[np.ix_(ku, kv)], E[np.ix_(ku, kv)]
    cmap = matplotlib.colormaps[ctx["cmap"]]
    sm = matplotlib.cm.ScalarMappable(norm=ctx["norm"], cmap=cmap)
    lv = ctx["iso"]
    if not field and len(u) > 1 and len(v) > 1 and np.nanmin(E) < lv < np.nanmax(E):
        # shell only: just the eta = 0.5 contour along the cut
        cs = matplotlib.pyplot.figure().add_subplot().contour(u, v, np.where(np.isfinite(E), E, 1.0).T, levels=[lv])
        for seg in cs.allsegs[0]:
            Y = [None, None, None]; Y[iu], Y[iv], Y[inn] = seg[:, 0], seg[:, 1], np.full(len(seg), 0.01 * h)
            ax.plot(Y[0], Y[1], Y[2], color=ctx["iface_color"], lw=GIF["iface_lw"], zorder=3)
        matplotlib.pyplot.close(cs.axes.figure)
    elif len(u) > 1 and len(v) > 1:
        U, V = np.meshgrid(u, v, indexing="ij")
        X = [None, None, None]; X[iu], X[iv], X[inn] = U, V, np.zeros_like(U)
        rgba = cmap(ctx["norm"](np.nan_to_num((P - ctx["p_inf"]) / 1e3)))
        # facecolors per quad: average of its four corners; a quad is liquid (opaque) where its mean eta >= 0.5,
        # gas and cells outside the domain stay open
        fcq = 0.25 * (rgba[:-1, :-1] + rgba[1:, :-1] + rgba[:-1, 1:] + rgba[1:, 1:])
        Eq = 0.25 * (E[:-1, :-1] + E[1:, :-1] + E[:-1, 1:] + E[1:, 1:])
        fcq[..., 3] = np.where(np.isfinite(Eq) & (Eq >= lv), 1.0, 0.0)
        ax.plot_surface(X[0], X[1], X[2], facecolors=fcq, rstride=1, cstride=1, linewidth=0, shade=False,
                        antialiased=False, zorder=2)
        # outline of the cut face (near p_inf the face is white on white)
        bu = np.array([u[0], u[-1], u[-1], u[0], u[0]]); bv = np.array([v[0], v[0], v[-1], v[-1], v[0]])
        B = [None, None, None]; B[iu], B[iv], B[inn] = bu, bv, np.zeros(5)
        ax.plot(B[0], B[1], B[2], color="0.55", lw=0.8, zorder=3)
        if np.nanmin(E) < lv < np.nanmax(E):
            cs = matplotlib.pyplot.figure().add_subplot().contour(u, v, np.where(np.isfinite(E), E, 1.0).T, levels=[lv])
            for seg in cs.allsegs[0]:
                Y = [None, None, None]; Y[iu], Y[iv], Y[inn] = seg[:, 0], seg[:, 1], np.full(len(seg), 0.01 * h)
                ax.plot(Y[0], Y[1], Y[2], color=ctx["iface_color"], lw=GIF["iface_lw"], zorder=3)
            matplotlib.pyplot.close(cs.axes.figure)
    ax.computed_zorder = False         # draw order: back half-shell, then the cut face, then its contour
    ax.set_xlim(-h, h); ax.set_ylim(-h, h); ax.set_zlim(-h, h)
    ax.set_box_aspect((1, 1, 1), zoom=1.3)
    ax.view_init(elev, azim)
    ax.set_axis_off()
    return sm


# =========================================================================================== #
#  GIF assembly
# =========================================================================================== #
def assemble_gif(frame_dir, out, fps):
    pngs = sorted(glob.glob(os.path.join(frame_dir, "frame_*.png")))
    if not pngs:
        return False
    ff = shutil.which("ffmpeg")
    if ff:
        pal = os.path.join(frame_dir, "_palette.png")
        pat = os.path.join(frame_dir, "frame_%04d.png")
        try:
            subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", pat,
                            "-vf", "palettegen=max_colors=256:stats_mode=full", pal], check=True)
            subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", pat, "-i", pal,
                            "-lavfi", "paletteuse=dither=sierra2_4a", "-loop", "0", out], check=True)
            os.remove(pal)
            return True
        except (subprocess.CalledProcessError, OSError) as e:
            print("  [gif] ffmpeg failed (%s); using Pillow" % e)
    from PIL import Image
    rgb = [Image.open(p).convert("RGB") for p in pngs]
    pick = rgb[::max(1, len(rgb) // 16)]
    strip = Image.new("RGB", (pick[0].width, pick[0].height * len(pick)))
    for k, im in enumerate(pick):
        strip.paste(im, (0, k * pick[0].height))
    pal = strip.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    imgs = [im.quantize(palette=pal, dither=Image.Dither.FLOYDSTEINBERG) for im in rgb]
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=int(round(1000.0 / fps)), loop=0)
    return True


# =========================================================================================== #
#  Driver
# =========================================================================================== #
def make_gifs(a, C, case_tag, plotdir, figdir, geom, sim=None, model=None, exp=None):
    """a: the argparse namespace of cattaneo_06_common.main (gif_* options, exp_shift, nproc, stem,
    rvol_norm).  sim: sim_radii() dict if already computed (fallback R(t) without thermo.dat).
    model: (label, t [s], R [m]) of the model curve on the R(t) panel (default the Cattaneo et al. model);
    exp: (t [s], R [m]) of the measured radius (default the Fig. 2a Source Data of case_tag)."""
    S = dict(cc.FIG)
    S.update(font_size=GIF["font"], label_size=GIF["font"], tick_size=GIF["font"], legend_size=GIF["font"],
             title_size=GIF["font"])
    _apply_rc(S)
    nproc = max(1, a.nproc)
    toff = -a.exp_shift if a.gif_time == "paper" else 0.0          # display t [us] = t_sim [us] + toff
    toff_sim = toff + getattr(a, "sim_shift", 0.0)                  # simulation curves / frame times (06Exp: -0.25)
    fs = cc._plotfiles(plotdir)
    if getattr(a, "gif_tmax", None) is not None:                    # last frame on the display axis
        fs = [pf for pf in fs if plotfile_time(pf) * 1e6 + toff_sim <= a.gif_tmax + 1e-9]
    fs = fs[::max(1, a.gif_every)]
    if not fs:
        print("  [gif] no plotfiles"); return
    want3d = bool(a.gif_3d) and geom != "slab"
    if a.gif_3d and geom == "slab":
        print("  [gif] --gif-3d: RADIAL slab has no 3-D bubble, skipped")
    um = 1e6
    print("  [gif] %s geometry, %d frames (every %d), time axis: %s%s"
          % (geom, len(fs), a.gif_every, a.gif_time, " (t_fig = t_sim %+g us)" % toff if toff else ""))

    # ---- R(t): thermo.dat, else plotfile R_vol ---------------------------------------------- #
    th = thermo_series(plotdir, C.R0, geom, a.gif_thermo_v0)
    if th is not None:
        Rsim = (th[0], th[1]); print("  [gif] R(t) from thermo.dat, %s" % th[2])
    else:
        if sim is None:
            sim = cc.sim_radii(plotdir, a.input, geom=geom, nproc=nproc, figdir=figdir, stem=a.stem)
        Rv = sim["R_vol"] * (C.R0 / sim["R_vol"][0] if a.rvol_norm else 1.0)
        Rsim = (sim["t"], Rv); print("  [gif] R(t) from plotfile R_vol")

    # ---- frames -------------------------------------------------------------------------------- #
    Rmax = float(np.nanmax(Rsim[1]))
    half = (a.gif_half * 1e-6) if a.gif_half else max(1.6 * C.R0, 1.3 * Rmax)
    fixed = None
    if geom == "full" and getattr(a, "gif_frame", "wall") == "wall":
        # lab frame: every frame on the first frame's gas centroid, so the substrate stays put and the bubble's
        # migration shows; the view is widened by the centroid travel between the first and last frames
        c01 = _pool_map(_centroid_of, [fs[0], fs[-1]], min(2, nproc))
        fixed = c01[0]
        drift = float(np.linalg.norm(c01[1] - c01[0]))
        if not a.gif_half:
            half += drift
        print("  [gif] lab frame (substrate fixed): view centre = first-frame gas centroid (%.3f, %.3f, %.3f) um, "
              "centroid travel to the last frame %.3f um" % (*(fixed * 1e6), drift * 1e6))
    cut_half = a.gif_cut_half * C.R0
    # the 3-D cut face needs the slice out to cut_half; the 2-D views are cropped to `half` again (_field_grid)
    frames = _pool_map(_extract, [(pf, geom, a.gif_plane, max(half, cut_half) if want3d else half, want3d, fixed)
                                  for pf in fs], nproc)
    frames.sort(key=lambda f: f["t"])
    tf = np.array([f["t"] for f in frames])
    if geom == "full":
        c = np.array([f["centroid"] for f in frames]) * um
        print("  [gif] bubble centroid [um]: first (%.3f, %.3f, %.3f), last (%.3f, %.3f, %.3f)" % (*c[0], *c[-1]))

    p_inf = C.liq.p_inf
    vmax, lin = _pressure_scale(frames, half, p_inf, a.gif_pmax, a.gif_plin)
    print("  [gif] view half-width %.2f um; colour scale p - p_inf in +-%g kPa, linear below %g kPa"
          % (half * um, vmax, lin))

    # ---- right panel: model, experiment, window --------------------------------------------- #
    t_end = max(tf.max(), Rsim[0].max()) + 0.3e-6
    if model is None:
        model = ("Cattaneo model",) + tuple(cc.solve_cattaneo(C.pa, cc.Envelope(), t_end, P=dict(R0=C.R0)))
    model_label, catt = model[0], tuple(model[1:])
    if exp is None:
        exp = cc.load_experiment(case_tag, a.exp_shift)
    if a.gif_window:
        window = tuple(a.gif_window)
    else:
        w0, w1 = tf.min() * um + toff_sim, tf.max() * um + toff_sim
        if w1 - w0 < 1.0:
            w1 = w0 + 1.0
        pad = 0.02 * (w1 - w0)
        window = (round(w0 - pad, 2), round(w1 + pad, 2))
    sel = lambda t, o=toff: (t * um + o >= window[0]) & (t * um + o <= window[1])
    ys = [y[sel(t, o)] for (t, y), o in ((Rsim, toff_sim), (catt, toff), (exp, toff)) if np.any(sel(t, o))]
    ys = np.concatenate(ys) * um if ys else np.array([C.R0 * um])
    span = np.nanmax(ys) - np.nanmin(ys)
    ylim = (max(0.0, np.nanmin(ys) - 0.06 * span - 0.05), np.nanmax(ys) + 0.06 * span + 0.05)

    ctx = dict(S=S, geom=geom, plane=a.gif_plane, half=half, p_inf=p_inf, cmap=a.gif_cmap, vmax=vmax, lin=lin,
               norm=SymLogNorm(linthresh=lin, linscale=1.0, vmin=-vmax, vmax=vmax, base=10),
               toff=toff, toff_sim=toff_sim, window=window, ylim=ylim, catt=catt, model_label=model_label, exp=exp, Rsim=Rsim, hi=case_tag == "hi",
               dpi=a.gif_dpi, bubble_color=S["bubble_color"][True], iso=0.5, iface_color=GIF["iface_color"],
               title=cc.paper_title(C), title_short=cc.paper_title(C))

    if getattr(a, "gif_kinds", None) is None or "ucut" in a.gif_kinds.split(","):
        ctx["umax"] = _speed_scale(frames, half, getattr(a, "gif_umax", None))
        print("  [gif] ucut colour scale |u| 0 .. %g m/s" % ctx["umax"])
    ext = [float(np.abs(T).max()) for f in frames for T in f.get("tris", {}).values() if T is not None]
    ctx["lim3d"] = 1.04 * max(ext) if ext else half                   # fixed 3-D box: size changes stay visible
    ctx["cut_half"] = cut_half

    root = os.path.join(figdir, a.stem + "_gif_frames")
    outs = []
    todo = (("bubble", "_bubble"), ("pair", "_bubble_R"), ("pcut", "_bubble_pcut"), ("ucut", "_bubble_ucut")) \
        + ((("3d", "_bubble3d"), ("3dcut", "_bubble3d_cut"), ("3dcutshell", "_bubble3d_cutshell")) if want3d else ()) \
        + ((("3dside", "_bubble3d_side"),) if (want3d and geom == "full") else ())
    if getattr(a, "gif_kinds", None):
        keep = set(a.gif_kinds.split(","))
        todo = tuple(k for k in todo if k[0] in keep)
    for (kind, suffix0), lv in [(k, lv) for lv in GIF["iso_levels"] for k in todo]:
        suffix = suffix0 + _iso_tag(lv)
        cx = dict(ctx, iso=lv, iso_note=(r",  $\eta$ = %g" % lv) if _iso_tag(lv) else "", bubble_color=GIF["iso_surface"].get(lv, ctx["bubble_color"]),
                  iface_color=GIF["iso_contour"].get(lv, GIF["iface_color"]))
        fl = [dict(fr, tri=fr.get("tris", {}).get(lv)) for fr in frames]
        fdir = os.path.join(root, suffix.lstrip("_"))
        os.makedirs(fdir, exist_ok=True)
        for old in glob.glob(os.path.join(fdir, "frame_*.png")) + glob.glob(os.path.join(fdir, "frame_*.eps")):
            os.remove(old)
        _pool_map(_render, [(kind, fr, cx, os.path.join(fdir, "frame_%04d.png" % k)) for k, fr in enumerate(fl)],
                  nproc)
        _crop_frames(fdir, a.gif_dpi, GIF["crop_pad"])               # one tight crop for every frame
        out = os.path.join(figdir, a.stem + suffix + ".gif")
        if assemble_gif(fdir, out, a.gif_fps):
            outs.append(out)
            print("  wrote %s (%d frames, %g fps; PNG + EPS frames in %s/)" % (out, len(frames), a.gif_fps, fdir))
    return outs


def add_args(ap):
    g = ap.add_argument_group("animated GIFs (cattaneo_06_gif.py)")
    g.add_argument("--gif", action="store_true", help="also write <stem>_bubble.gif and <stem>_bubble_R.gif")
    g.add_argument("--gif-only", action="store_true", help="GIFs only (skip the static figure and peak table)")
    g.add_argument("--gif-fps", type=float, default=10.0, help="frames per second (default 10)")
    g.add_argument("--gif-every", type=int, default=1, metavar="N", help="use every N-th plotfile (default 1)")
    g.add_argument("--gif-time", choices=("paper", "sim"), default="paper",
                   help="time axis: paper = Cattaneo Fig. 2a (t_sim - exp_shift, default) or sim (burst start = 0)")
    g.add_argument("--gif-window", type=float, nargs=2, default=None, metavar=("T0", "T1"),
                   help="R(t) panel window [us] on the chosen time axis (default: the frame span)")
    g.add_argument("--gif-plane", choices=tuple(_PLANES), default="xz", help="cross-section plane (octant/full)")
    g.add_argument("--gif-half", type=float, default=None,
                   help="view half-width [um] (default max(1.6 R0, 1.3 max R))")
    g.add_argument("--gif-pmax", type=float, default=None, help="colour limit |p - p_inf| [kPa] (default auto)")
    g.add_argument("--gif-plin", type=float, default=None, help="symlog linear range [kPa] (default pmax/100)")
    g.add_argument("--gif-cmap", default=GIF["cmap"], help="diverging colormap (default %s)" % GIF["cmap"])
    g.add_argument("--gif-3d", action="store_true", help="also <stem>_bubble3d.gif (eta = 0.5 isosurface) and <stem>_bubble3d_cut.gif (cut open along the cross-section plane; octant/full)")
    g.add_argument("--gif-cut-half", type=float, default=3.0, metavar="N",
                   help="half-width of the pressure cut face in the cut 3-D GIF, in R0 (default 3)")
    g.add_argument("--gif-tmax", type=float, default=None, metavar="T",
                   help="last frame time [us] on the --gif-time axis (default: every plotfile)")
    g.add_argument("--gif-kinds", default=None, metavar="LIST",
                   help="comma list of GIFs to write from bubble,pair,pcut,ucut,3d,3dcut,3dcutshell,3dside (default: all enabled; "
                        "pcut = 2-D pressure cut, substrate at the bottom; ucut = the same cut coloured by |u| with streamlines; 3dside = level side view, substrate at the bottom, full 3-D runs only)")
    g.add_argument("--gif-frame", choices=("wall", "centroid"), default="wall",
                   help="full 3-D runs: wall = lab frame, every frame on the first frame's gas centroid so the substrate "
                        "stays fixed and the bubble migrates (default); centroid = each frame centred on its own gas "
                        "centroid (the substrate moves)")
    g.add_argument("--gif-umax", type=float, default=None, help="ucut colour limit |u| [m/s] (default auto, 99.5th percentile)")
    g.add_argument("--gif-dpi", type=int, default=GIF["dpi"], help="frame dpi (default %d)" % GIF["dpi"])
    g.add_argument("--gif-thermo-v0", default=None, metavar="V0|THERMO",
                   help="gas volume at t = 0 for the thermo.dat radius (number, or a reference thermo.dat whose "
                        "first row is used); default: this run's t = 0 row, else the restart chain in metadata")
    return g
