#!/usr/bin/env python3
"""
gallery_07exp -- analysis of the MarmPaper 07Exp run (../input_07Exp_Gallery_V0076): the APS Gallery of Fluid Motion
V0076 bubble (Cattaneo, Presse, Shakya, Supponen), uncoated air, R0 = 36 um, under a glass substrate (top face of the
domain), 30 kPa at 100 kHz.  The same analysis as the 06Exp runs (cattaneo_06exp.py), against the video instead of
Cattaneo et al. (2025); used by analyze_07Exp_Gallery_V0076.py.

Experiment: the V0076 clip (gallery_v0076.npz, make_gallery_v0076.py): frames 2 us apart and the projected-area
radius R_A = sqrt(A/pi) of the bubble shadow in every camera frame, 41 drive cycles.  The clip starts inside the burst,
so its absolute time is unknown: video and simulation are ALIGNED ON THE FIRST JET.
  * video: camera frame 116, the deepest conical collapse just before the first jet hits the substrate (t_video = 0);
  * simulation (--v0076-jet T [us] overrides): the first plotfile with liquid at the gas centroid is the first jet
    through the bubble; the jet time is the minimum of the simulated R_A in the drive cycle before it (the deepest
    collapse, as the video frame).  Without a jet in the run the video curves and the V0076 figures are skipped.
Video and simulation have the same size and drive (one to one: no scaling, time in us).

Simulation radii (one pass over the plotfiles, about the moving gas centroid):
  R_A     projected-area radius: gas column (eta < 0.5 anywhere along y) projected on the x-z plane, A = its area
          (finest level, box +-proj_half R0 about the centroid; the video's measure, side view)
  R_vol   (3 V_gas / 4 pi)^(1/3), V_gas = sum (1 - eta) dV;  R(eta = 0.5) along +x from the centroid
Models: uncoated Keller-Miksis / Rayleigh-Plesset (cattaneo_06_common.solve_coated with no shell: sigma = 0.0728, no
shell viscosity), the deck's drive envelope (gallery_v0076_envelope.dat), polytropic eos1.gamma gas, FREE FIELD (no
substrate) -- a reference for the radial dynamics only.

Outputs (<figdir>/<stem>..., .png + .eps; time = simulation time, burst start = 0):
  _R, _R_full (+ _noKM)   R(t): video R_A, Num. R_A, Num. R_vol, KM / RP; (b) of _R zooms on the first jet
  _modes_time, _modes_total, _modes_rebounds/   spherical-harmonic shape modes (sch20_analysis, uncoated)
  _pmap, _pmap_compact    p - p_inf against time and distance from the bubble centre (-z, +x rays; cattaneo_06exp)
  _spectrum, _spectrum_heatmap, _spectrum_wire, _spectrum_surface   |R/R0| spectra against f/f_d (f_d = 100 kHz) over
                          the common window of video and simulation (cattaneo_06_spectrum); up to 2.5 f_d, the
                          Nyquist frequency of the 500k FPS video
  _v0076, _v0076_overlay   video frames against the simulation at the same time about the jet, one to one
                          (cattaneo_06_v0076)
  GIFs (cattaneo_06_gif): _bubble3d, _bubble_pcut, _bubble_ucut, _bubble3d_cutshell, _bubble3d_side (eta = 0.5 only)
Not made here: the Cattaneo et al. Fig. 1 / Extended Data Fig. 3 frame comparisons and the Cattaneo-model curves
(a coated 2.95 um bubble at 1 MHz; not this bubble), the gas-thermodynamics figure.
Video frames: APS Gallery of Fluid Motion V0076 -- credit the authors; check the licence before publication.
"""
import argparse
import os
import re
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import cattaneo_06_common as cc          # noqa: E402  (also puts sch20_analysis on the path)
import cattaneo_06_gif as G              # noqa: E402
import cattaneo_06exp as x06             # noqa: E402
import cattaneo_06_fig1 as F1            # noqa: E402
import cattaneo_06_spectrum as SP        # noqa: E402
import cattaneo_06_v0076 as VV           # noqa: E402
import sch20_analysis                    # noqa: E402
from sch20_analysis import _pool_map, _apply_rc, plt   # noqa: E402

DECK = os.path.normpath(os.path.join(_HERE, "..", "input_07Exp_Gallery_V0076"))
ENVELOPE = os.path.join(_HERE, "gallery_v0076_envelope.dat")
DEFAULT_OUTPUT = "/mmfs1/home/ttryon/flames/bin/tests/FlowMarmottant/MarmPaper/output_07Exp_Gallery_V0076"
STEM = "07Exp_Gallery_V0076"
cc.TITLE = "Gallery V0076 (air, %(R0_um).0f µm, %(pa_kPa).0f kPa, 100 kHz) Comparison"
LAB = dict(exp=r"Experiment (V0076, $R_A$)", RA=r"Num. $R_A$", Rv=r"Num. $R_\mathrm{vol}$", km="KM (free field)",
           rp="RP (free field)")
STY = dict(exp=dict(color=cc.FIG["c_exp"], ls="none", marker="o", mfc="white"),
           RA=dict(color=cc.FIG["c_vol"], ls="-"),
           Rv=dict(color=cc.FIG["c_eta"], ls="--"),
           km=dict(color=cc.FIG["c_km"], ls="-."),
           rp=dict(color=cc.FIG["c_km"], ls=":"))


def drive_frequency(deck, plotdir):
    """f [Hz] of the nonzero NSCBC drive (deck, overridden by the run's metadata)."""
    kv = cc._M.parse_input(deck)
    kv.update(cc.read_metadata(plotdir) if plotdir and os.path.isdir(plotdir) else {})
    fs = {float(str(v).split()[0]) / (2.0 * np.pi) for k, v in kv.items()
          if re.match(r"nscbc\.\w+\.drive_omega$", k) and float(str(kv.get(k.replace("omega", "amp"), 0)).split()[0]) != 0}
    if len(fs) != 1:
        raise ValueError("expected one drive frequency, got %s" % fs)
    return fs.pop()


# =========================================================================================== #
#  Frame pass (worker): centroid, gas volume, rays (cattaneo_06exp), projected area, centroid phase
# =========================================================================================== #
def _frame(args):
    pf, rmax, half = args
    ds = sch20_analysis._yt().load(pf)
    c = G.gas_centroid(ds)
    ad = ds.all_data()
    eta = np.clip(ad[x06.F_E].d, 0.0, 1.0)
    out = dict(t=float(ds.current_time), centre=c, dx=float(G._finest_dx(ds).min()),
               V_gas=float(np.sum((1.0 - eta) * ad["index", "cell_volume"].d)))
    for key, axis, sgn, _ in x06.RAYS:
        out[key] = x06._ray(ds, c, axis, sgn, rmax)
    E, _, dx = F1._eta_box(ds, half, c)
    gas = E < 0.5
    out["A_proj"] = float(gas.any(axis=1).sum() * dx[0] * dx[2])            # seen along y, on the x-z plane
    out["box_hit"] = bool(gas[[0, -1]].any() or gas[:, [0, -1]].any() or gas[:, :, 0].any())  # not the wall side
    e = out["mz"][2]
    out["eta_c"] = float(e[0]) if len(e) else np.nan                         # eta at the gas centroid
    return out


def frames(a, C, plotdir):
    if getattr(a, "_x06_frames", None) is None:
        fs = cc._plotfiles(plotdir)
        F = _pool_map(_frame, [(pf, a.pmap_rmax * C.R0, a.proj_half * C.R0) for pf in fs], max(1, a.nproc))
        F.sort(key=lambda f: f["t"])
        hit = [f["t"] * 1e6 for f in F if f["box_hit"]]
        if hit:
            print("  [07Exp] WARNING gas on the projection box face (--proj-half %g R0) at %d frames, t = %.1f .. %.1f us;"
                  " R_A is low there" % (a.proj_half, len(hit), hit[0], hit[-1]))
        a._x06_frames = F                                     # cattaneo_06exp.radii / pressure_map reuse the pass
    return a._x06_frames


def first_jet(t, RA, eta_c, f):
    """(t_jet, t_pierce) [s]: first frame with liquid at the gas centroid after the drive starts (t_pierce), and the
    R_A minimum in the drive cycle before it (t_jet); (None, None) if the run has no jet."""
    k = np.nonzero((eta_c >= 0.5) & (t > 0.0))[0]
    if not len(k):
        return None, None
    i = k[0]
    m = (t >= t[i] - 1.0 / f - 1e-12) & (t <= t[i]) & np.isfinite(RA)
    j = np.nonzero(m)[0][int(np.argmin(RA[m]))]
    return float(t[j]), float(t[i])


def load_video_radius():
    E = VV.load_video()
    m = np.isfinite(E["RA_um"])
    return E["t_all_us"][m] * 1e-6, E["RA_um"][m] * 1e-6, E


# =========================================================================================== #
#  R(t) figure and table
# =========================================================================================== #
def r_figure(C, curves, out_stem, xlim, zoom, formats, single=False, jet=None):
    """curves: [(key, t [s], R [m])] with key in LAB."""
    S = dict(cc.FIG)
    _apply_rc(S)
    if single:
        fig, ax = plt.subplots(1, 1, figsize=S["size_single"]); axs, wins = [ax], (xlim,)
    else:
        fig, axs = plt.subplots(2, 1, figsize=S["size"], gridspec_kw=dict(height_ratios=S["height_ratios"]))
        wins = (xlim, zoom)
    um = 1e6
    for ax, (t0, t1) in zip(axs, wins):
        for key, t, R in curves:
            m = (t * um >= t0 - 1.0) & (t * um <= t1 + 1.0)
            st = dict(STY[key])
            if key == "exp":
                st.update(ms=S["ms_exp"] if (t1 - t0) < 150 else 1.4, mew=0.6, zorder=5)
            else:
                st.update(lw=S["lw_sim"] if key in ("RA", "Rv") else S["lw_model"], zorder=4 if key == "RA" else 3)
            ax.plot(t[m] * um, R[m] * um, label=LAB[key], **st)
        if jet is not None:
            ax.axvline(jet * um, color="0.45", lw=0.6, ls=(0, (1.5, 1.5)), zorder=1)
        ax.set_xlim(t0, t1)
        ax.grid(True, which="major", color="0.88", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlabel("Time  [µs]"); ax.set_ylabel(r"$R$  [µm]")
    if not single:
        axs[0].axvspan(zoom[0], zoom[1], color="0.93", lw=0, zorder=0)
        for ax, s in zip(axs, ("(a)", "(b)")):
            ax.text(0.015, 0.955, s, transform=ax.transAxes, ha="left", va="top", fontsize=S["label_size"])
    leg = axs[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=S["legend_size"],
                        frameon=False, **cc.LEG)
    fig.tight_layout()
    fig.canvas.draw()
    bb = leg.get_window_extent().transformed(fig.transFigure.inverted())
    fig.text(0.5 * (bb.x0 + bb.x1), bb.y1 + 0.01, cc.paper_title(C), ha="center", va="bottom", fontsize=S["title_size"])
    for fmt in formats:
        fig.savefig(out_stem + "." + fmt, dpi=S["dpi"], bbox_inches="tight", pad_inches=S["pad_inches"])
    plt.close(fig)
    print("  wrote", out_stem + ".png")


def print_cycles(tv, Rv, ts, Rs, jet, f):
    """Per drive cycle about the jet (window [k - 1/2, k + 1/2) T about t_jet): max / min of R_A, video vs simulation."""
    T = 1.0 / f
    ks = range(int(np.ceil((max(tv[0], ts[0]) - jet) / T + 0.5)), int(np.floor((min(tv[-1], ts[-1]) - jet) / T - 0.5)) + 1)
    print("\n  R_A per drive cycle about the first jet [um] (window [k - 1/2, k + 1/2) T; % = simulation vs video)")
    print("  %5s %9s %9s %8s   %9s %9s %8s" % ("k", "video max", "sim max", "gap", "video min", "sim min", "gap"))
    for k in ks:
        a, b = jet + (k - 0.5) * T, jet + (k + 0.5) * T
        mv, ms = (tv >= a) & (tv < b), (ts >= a) & (ts < b)
        if mv.sum() < 3 or ms.sum() < 3:
            continue
        v1, v0, s1, s0 = Rv[mv].max(), Rv[mv].min(), Rs[ms].max(), Rs[ms].min()
        print("  %+5d %9.2f %9.2f %+7.1f%%   %9.2f %9.2f %+7.1f%%"
              % (k, v1 * 1e6, s1 * 1e6, 100 * (s1 - v1) / v1, v0 * 1e6, s0 * 1e6, 100 * (s0 - v0) / v0))


# =========================================================================================== #
#  Driver
# =========================================================================================== #
def parse_args():
    ap = argparse.ArgumentParser(description=sys.modules["__main__"].__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plotdir", nargs="?", default=None, help="plotfile directory (same as --output)")
    ap.add_argument("--output", default=None, help="plotfile directory (default: the deck's plot_file)")
    ap.add_argument("--input", default=DECK, help="input deck (overridden by <output>/metadata)")
    ap.add_argument("--figdir", default=None, help="image directory (default ./Images next to this script)")
    ap.add_argument("--stem", default=STEM)
    ap.add_argument("--nproc", type=int, default=8, help="worker processes for frames and GIFs (default 8)")
    ap.add_argument("--formats", default=None, help="comma list, default %s" % ",".join(cc.FIG["formats"]))
    ap.add_argument("--geom", choices=("full",), default="full", help=argparse.SUPPRESS)
    g = ap.add_argument_group("07Exp (gallery_07exp.py)")
    g.add_argument("--tmax", type=float, default=None, help="R(t) / pressure-map axis end [us] (default: last frame)")
    g.add_argument("--zoom", type=float, nargs=2, default=None, metavar=("T0", "T1"),
                   help="zoom panel of <stem>_R [us] (default: the first jet -3 .. +3 cycles)")
    g.add_argument("--proj-half", type=float, default=2.5, metavar="N",
                   help="half-width of the R_A projection box in R0 (default 2.5)")
    g.add_argument("--pmap-rmax", type=float, default=4.0, metavar="N", help="pressure-map radius range in R0 (default 4)")
    g.add_argument("--no-pmap", action="store_true", help="skip the pressure map")
    g.add_argument("--no-modes", action="store_true", help="skip the shape-mode figures")
    g.add_argument("--no-spectrum", action="store_true", help="skip the spectrum figures")
    g.add_argument("--spec-window", type=float, nargs=2, default=None, metavar=("T0", "T1"),
                   help="spectrum window [us] (default: where video and simulation overlap, after the 2-cycle ramp)")
    g.add_argument("--no-gif", dest="gif", action="store_false", help="skip the GIFs")
    g.add_argument("--fig-register", choices=("wall", "centroid"), default="wall",
                   help="Fig. 1 / V0076 comparisons: wall = lab frame, registered once, substrate fixed and the bubble "
                        "migrating (default); centroid = every frame on the experimental bubble centre")
    VV.add_args(g)                                                 # --no-v0076, --v0076-jet (the jet time, us)
    G.add_args(ap)
    ap.set_defaults(gif=True, gif_3d=True, gif_kinds="3d,pcut,ucut,3dcutshell,3dside", gif_time="sim")
    a = ap.parse_args()
    # cattaneo_06 conventions: the 'paper' axis IS the simulation axis here (no experiment offset, no shift)
    a.time, a.exp_shift, a.sim_shift, a.rvol_norm = "paper", 0.0, 0.0, False
    return a


def main():
    a = parse_args()
    F1.F1["register"] = a.fig_register
    kv = cc._M.parse_input(a.input)
    plotdir = a.plotdir or a.output or kv.get("plot_file") or DEFAULT_OUTPUT
    figdir = a.figdir or os.path.join(_HERE, "Images")
    os.makedirs(figdir, exist_ok=True)
    fmts = a.formats.split(",") if a.formats else list(cc.FIG["formats"])
    C = cc.load_case(a.input, plotdir)
    f = drive_frequency(a.input, plotdir)
    print("  deck   %s\n  output %s" % (a.input, plotdir))
    print("  p_a %.4g Pa  f %.4g Hz  R0 %.4g m  sigma %.4g N/m  kappa_s %.3g (uncoated)  gas gamma %.3g"
          % (C.pa, f, C.R0, C.shell.sigma_water, C.shell.kappa_s, C.gas.kappa_g))
    for k, (v0, v1) in C.overrides.items():
        print("  run override from metadata: %s = %s (deck %s)" % (k, v1, v0))

    # ---- simulation radii, jet ----------------------------------------------------------------- #
    F = frames(a, C, plotdir)
    if not F:
        raise SystemExit("no plotfiles in %s" % plotdir)
    sim = x06.radii(a, C, plotdir, figdir)                          # t, R_vol, R_eta about the centroid
    t = sim["t"]
    RA = np.sqrt(np.array([fr["A_proj"] for fr in F]) / np.pi)
    eta_c = np.array([fr["eta_c"] for fr in F])
    if a.v0076_jet is not None:
        jet, pierce = a.v0076_jet * 1e-6, None
        print("  first jet (--v0076-jet): %.2f us" % a.v0076_jet)
    else:
        jet, pierce = first_jet(t, RA, eta_c, f)
        if jet is None:
            print("  [07Exp] no jet in the run (gas at the centroid in every frame): video alignment skipped "
                  "(--v0076-jet T sets it)")
        else:
            print("  first jet: liquid at the gas centroid from t = %.2f us; deepest collapse before it (R_A min) "
                  "t_jet = %.2f us" % (pierce * 1e6, jet * 1e6))

    # ---- video on the simulation axis -------------------------------------------------------- #
    if jet is not None:
        tv, Rvid, E = load_video_radius()
        tv = tv + jet
        print("  video R_A: %d camera frames, t = %.1f .. %.1f us on the simulation axis" % (len(tv), tv[0] * 1e6, tv[-1] * 1e6))
    else:
        tv, Rvid = np.array([]), np.array([])

    # ---- models ------------------------------------------------------------------------------ #
    t_last = float(t[-1])
    t_end = (a.tmax * 1e-6) if a.tmax else t_last
    env = cc.Envelope(path=ENVELOPE, f=f, ncp=1e-3 * f)
    te = np.arange(0.0, t_end + 0.5 / f, 1.0 / (200.0 * f))
    models = {m: cc.solve_coated(C, env, te[-1], model=m, t_eval=te, max_step=1.0 / (1000.0 * f)) for m in ("km", "rpe")}

    # ---- R(t) -------------------------------------------------------------------------------- #
    xlim = (0.0, t_end * 1e6)
    zoom = tuple(a.zoom) if a.zoom else ((jet * 1e6 - 30.0, jet * 1e6 + 30.0) if jet is not None
                                         else (max(0.0, t_end * 1e6 - 60.0), t_end * 1e6))
    base = [("RA", t, RA), ("Rv", t, sim["R_vol"])] + ([("exp", tv, Rvid)] if len(tv) else [])
    for theory, suf in ((True, ""), (False, "_noKM")):
        cur = base + ([("km", *models["km"]), ("rp", *models["rpe"])] if theory else [])
        r_figure(C, cur, os.path.join(figdir, a.stem + "_R" + suf), xlim, zoom, fmts, jet=jet)
        r_figure(C, cur, os.path.join(figdir, a.stem + "_R_full" + suf), xlim, zoom, fmts, single=True, jet=jet)
    if len(tv):
        print_cycles(tv, Rvid, t, RA, jet, f)

    # ---- shape modes ------------------------------------------------------------------------- #
    if not a.no_modes:
        try:
            A = sch20_analysis.Sch20Analysis(a.input, plotdir, case="Driven", coated=False, stem=a.stem + "_sch20",
                                             out_dir=figdir, nproc=a.nproc, verbose=False, style=dict(cc.MODES_STYLE))
            cc.shape_mode_figures(a, plotdir, figdir, dict(sim, A=A), toff=0.0, C=C)
        except Exception:                                             # keep the other figures going
            import traceback
            print("  [modes] FAILED, the other figures continue:"); traceback.print_exc()

    # ---- comparison figures, each on its own (a failure prints its traceback, the rest still run) ---- #
    def _pmap():
        Fp = [fr for fr in F if fr["t"] <= t_end + 1e-12]
        x06.pressure_map(Fp, C, a.pmap_rmax * C.R0, 0.0, os.path.join(figdir, a.stem + "_pmap"), fmts, xlim=xlim)

    def _spectrum():
        SP.SPEC.update(fmax=2.5, marks=(0.5, 1.0, 1.5, 2.0))           # 500k FPS video: Nyquist 2.5 f_d
        sig = []
        if len(tv):
            sig.append(("Experiment", tv, Rvid / C.R0, dict(_name=LAB["exp"])))
        sig.append(("Num. R_A", t, RA / C.R0, dict(_name=LAB["RA"], **STY["RA"])))
        th = cc.thermo_radius(plotdir, C.R0, "full")
        tr, Rr = (th if th is not None else (t, sim["R_vol"]))
        sig.append(("Num. R_vol", tr, Rr / C.R0, dict(_name=LAB["Rv"], **STY["Rv"])))
        sig.append(("KM", models["km"][0], models["km"][1] / C.R0, dict(_name=LAB["km"], **STY["km"])))
        if a.spec_window:
            a.spec_window = tuple(a.spec_window)
        else:
            w0 = max(2.0 / f, tv[0] if len(tv) else 0.0, t[0])
            a.spec_window = (w0 * 1e6, min(t_end, tv[-1] if len(tv) else t_end) * 1e6)
        SP.spectrum_figures(a, C, plotdir, figdir, None, signals=sig, fd=f)

    def _v0076():
        if jet is None:
            print("  [v0076] no jet time: skipped (--v0076-jet T)"); return
        VV.V["f_sim"] = f
        a.v0076_jet = jet * 1e6
        VV.v0076_figures(a, C, plotdir, figdir)

    if not a.no_pmap:
        x06._stage("pmap", _pmap)
    if not a.no_spectrum:
        x06._stage("spectrum", _spectrum)
    if not a.no_v0076:
        x06._stage("v0076", _v0076)

    # ---- GIFs -------------------------------------------------------------------------------- #
    import marmpaper_bundle
    if a.gif:                                         # bundle what exists now (the GIFs are the long part); the final
        marmpaper_bundle.bundle(figdir, a.stem, [plotdir])          # bundle below replaces it
        G.make_gifs(a, C, None, plotdir, figdir, "full", sim=sim, model=(LAB["km"],) + tuple(models["km"]),
                    exp=(tv, Rvid))
    marmpaper_bundle.bundle(figdir, a.stem, [plotdir])
