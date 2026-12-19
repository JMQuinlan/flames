#!/usr/bin/env python3
"""
cattaneo_06_common -- shared analysis for the MarmPaper 06 validation decks
(input_06_Cattaneo_HighPa / input_06_Cattaneo_LowPa) against Cattaneo et al.,
Nature Physics 21:590 (2025), Fig. 2a.  Used by analyze_06_Cattaneo_{HighPa,LowPa}.py.

Curves on the figure (R in um vs t in us; t = 0 at the start of the burst, as in the deck):
  * Coated Keller-Miksis and coated Rayleigh-Plesset (Marmottant shell, polytropic gas), the
    same equations as tests/FlowMarmottant/reference/marmottant_rpe_km.py (solve_km / solve_rpe),
    re-integrated here with the MEASURED pulse envelope (that module only takes a constant-
    amplitude sine) and, when the run has shell.kappa_s_alpha > 0, the run's Cross-law shell
    viscosity kappa_eff = kappa_s / (1 + alpha |Rdot|/R).  With envelope = 1 and alpha = 0 they
    reduce exactly to solve_km / solve_rpe (checked by `python3 cattaneo_06_common.py`).
  * Cattaneo et al.'s own model: modified Rayleigh-Plesset (Keller-type R/c dp/dt term) with
    the Marmottant shell (constant kappa_s) and Zhou's heat-conducting three-layer gas
    (ModifiedRayleighPlesset_MarmottantZhou.m in github.com/cttnmrc/jetting-enables-sonoporation),
    Python port; paper parameters.
  * Experiment: the paper's Source Data for Fig. 2a (cattaneo2025_experimental.h5, /fig2a/{hi,lo}Pa, built by
    make_cattaneo2025_h5.py from 41567_2025_2785_MOESM19_ESM.xlsx), t in figure time, shifted by
    EXP_SHIFT_US = -1.57 us (paper t_delay) onto the simulation time axis.  Without h5py the older digitized
    markers (cattaneo2025_fig2a_exp_{hi,lo}Pa.dat, within 0.03 um of the source data) are used.
  * Simulation: volumetric radius R_vol and the eta = 0.5 radius along +x.
      RADIAL slab (n_cell N x 2 x 2): the cell row next to the axis, r = sqrt(x^2 + 2 y0^2),
          R_vol = (3 sum (1 - eta) r^2 dr)^(1/3), R(eta=0.5) by linear interpolation.
      Octant / full 3D: Sch20Analysis (tests/FlowRayleighPlesset/reference/sch20_analysis.py)
          'R_vol' (gas volume in a box around the bubble) and 'R_ray' (eta = 0.5 along +x).
"""
import glob
import os
import re
import sys
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

_HERE = os.path.dirname(os.path.abspath(__file__))
_TESTS = os.path.normpath(os.path.join(_HERE, "..", "..", ".."))           # .../tests
_RP_REF = os.path.join(_TESTS, "FlowRayleighPlesset", "reference")
_M_REF = os.path.join(_TESTS, "FlowMarmottant", "reference")
for _p in (_RP_REF, _M_REF, os.path.join(_M_REF, "Debug")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sch20_analysis                                                       # noqa: E402  (style, octant reader)
from sch20_analysis import STYLE, _apply_rc, plt                            # noqa: E402
import marmottant_sch20_common as _M                                        # noqa: E402  (deck parser)
from marmottant_rpe_km import Shell, Liquid, Gas                            # noqa: E402

ENVELOPE = os.path.join(_HERE, "cattaneo2025_envelope.dat")
EXP_H5 = os.path.join(_HERE, "cattaneo2025_experimental.h5")          # paper Source Data (make_cattaneo2025_h5.py)
EXP = {"hi": os.path.join(_HERE, "cattaneo2025_fig2a_exp_hiPa.dat"),   # digitized fallback (no h5py)
       "lo": os.path.join(_HERE, "cattaneo2025_fig2a_exp_loPa.dat")}
EXP_SHIFT_US = -1.57    # experiment t_fig -> simulation t (burst start at t = 0); paper code t_delay = 1.57 us (BubbleRadiusDisplacementImpulseStress.m)
F_DRIVE = 1.0e6         # Hz (paper)
NCP = 40                # burst length in cycles (envelope file covers 0..40 us)
CYCLE_T0 = -0.4e-6      # peak-table cycle windows [k - 0.4, k + 0.6) us

# Figure look: the Sch20Analysis STYLE, plus the colours of the extra curves here.
FIG = dict(STYLE)
# Colour-blind-safe set (Okabe-Ito; min pair separation dE_OK 8.6 under protan/deutan/tritan simulation, and every
# curve also differs by dash or marker): theory blue (KM solid / RPE dashed, they overlap), Cattaneo model black,
# R_vol deep purple (drawn on top), R(eta=.5) mustard, experiment red (every pair >= 15 under every CVD type).
FIG.update(c_km="#0072B2", c_rp="#0072B2", c_catt="k", c_vol="#4B2C7F", c_eta="#D4A017", c_exp="#CB181D",
           size=(6.5, 5.6), height_ratios=(1.0, 1.0))
# Paper figures are drawn at their printed size: half the 6.5 in text width of the 11 pt article (3.25 in), every
# text element (title, axis labels, ticks, legend, panel labels, colour bars, GIFs) at FONT pt, so nothing is
# scaled when the figure is placed at 0.5\textwidth.  Line widths and markers sized for that width.
FONT = 9.0
WIDTH = 3.25
FIG.update(font_size=FONT, label_size=FONT, tick_size=FONT, legend_size=FONT, title_size=FONT,
           size=(WIDTH, 4.9), size_single=(WIDTH, 2.85), size_thermo=(WIDTH, 2.6),
           line_width=1.1, axes_width=0.6, lw_model=0.9, lw_sim=1.1, ms_sim=2.2, ms_exp=2.6)
# legend handle geometry shared by every 06 figure (compact, two columns fit in WIDTH at FONT pt)
LEG = dict(columnspacing=0.9, handlelength=1.8, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.2)


TITLE = None               # title format override (06Exp R0 sweep), keys pa_kPa, R0_um


def paper_title(C):
    """Figure title of every 06 figure, e.g. 'Cattaneo et al. (2025), 142 kPa Comparison'."""
    if TITLE:
        return TITLE % dict(pa_kPa=C.pa / 1e3, R0_um=C.R0 * 1e6)
    return "Cattaneo et al. (2025), %.0f kPa Comparison" % (C.pa / 1e3)


def _rc_fonts():
    """rc overrides that put plain-matplotlib figures (thermo) on the FIG text size."""
    return {"font.size": FONT, "axes.labelsize": FONT, "axes.titlesize": FONT, "legend.fontsize": FONT,
            "xtick.labelsize": FONT, "ytick.labelsize": FONT, "legend.title_fontsize": FONT}


# =========================================================================================== #
#  Drive: measured pulse envelope, applied as the deck / their MATLAB does
# =========================================================================================== #
class Envelope:
    """p_ac(t) = pa sin(w t) * (up(t) if sin > 0 else lo(t)), 0 outside 0..NCP/f."""

    def __init__(self, path=ENVELOPE, f=F_DRIVE, ncp=NCP):
        E = np.loadtxt(path)
        self.t, self.up, self.lo = E[:, 0], E[:, 1], E[:, 2]
        self.dup, self.dlo = np.gradient(self.up, self.t), np.gradient(self.lo, self.t)
        self.w, self.tend = 2.0 * np.pi * f, ncp / f

    def p(self, t, pa):
        if t < 0.0 or t > self.tend:
            return 0.0
        s = np.sin(self.w * t)
        return pa * s * np.interp(t, self.t, self.up if s > 0 else self.lo, right=0.0)

    def dpdt(self, t, pa):
        if t < 0.0 or t > self.tend:
            return 0.0
        s, c = np.sin(self.w * t), np.cos(self.w * t)
        e, de = ((self.up, self.dup) if s > 0 else (self.lo, self.dlo))
        return pa * (self.w * c * np.interp(t, self.t, e, right=0.0) + s * np.interp(t, self.t, de, right=0.0))


# =========================================================================================== #
#  Deck (+ the run's own metadata, which carries command-line overrides)
# =========================================================================================== #
_META_KEYS = re.compile(r"^(shell\.kappa_s|shell\.kappa_s_alpha|shell\.mu_s|marmottant(\.\w+)?|mu0|sigma|"
                        r"apply_surface_tension|eos[01]\.\w+|stop_time|nscbc\.\w+\.drive_(amp|omega)|"
                        r"thermal\.(conduction|exchange))$")


def read_metadata(plotdir):
    """Physics parameters from <plotdir>/metadata (last assignment wins, as the solver sees it)."""
    out = {}
    f = os.path.join(plotdir, "metadata")
    if not os.path.isfile(f):
        return out
    with open(f) as fh:
        for line in fh:
            line = line.strip()
            m = re.match(r"^([\w.]+)\(nvals\s*=\s*\d+\)\s*::\s*\[(.*)\]$", line)
            if m:
                k, v = m.group(1), m.group(2)
            elif "=" in line and not line.startswith("#"):
                k, v = (s.strip() for s in line.split("=", 1))
            else:
                continue
            if _META_KEYS.match(k):
                out[k] = v
    return out


@dataclass
class Case:
    R0: float
    pa: float
    shell: Shell
    liq: Liquid
    gas: Gas
    alpha: float            # Cross-law time constant [s] (0 = constant kappa_s)
    stop_time: float
    meta: dict
    overrides: dict


def load_case(deck, plotdir=None):
    kv = _M.parse_input(deck)
    ov = read_metadata(plotdir) if plotdir else {}
    changed = {k: (kv.get(k), v) for k, v in ov.items() if k in kv and _f(kv[k]) != _f(v)}
    kv.update(ov)
    shell, liq, gas, meta = _M.build_case(kv, deck)
    amps = {float(v) for k, v in kv.items() if re.match(r"nscbc\.\w+\.drive_amp$", k) and float(v) != 0.0}
    if len(amps) != 1:
        raise ValueError("expected one nonzero nscbc.*.drive_amp, got %s" % amps)
    return Case(R0=meta["R0"], pa=amps.pop(), shell=shell, liq=liq, gas=gas,
                alpha=float(_M._num(kv, "shell.kappa_s_alpha", 0.0)), stop_time=meta["stop_time"],
                meta=meta, overrides=changed)


def _f(v):
    try:
        return float(str(v).split()[0])
    except ValueError:
        return v


# =========================================================================================== #
#  Coated KM / RPE with the enveloped drive (marmottant_rpe_km equations)
# =========================================================================================== #
def _pB(R, Rd, C):
    """p_B = p_g - 2 sigma/R - 4 mu Rd/R - 4 kappa_eff Rd/R^2, kappa_eff = kappa_s/(1 + alpha|Rd|/R);
    returns (p_B, dp_B/dR, dp_B/dRd)."""
    sh, liq, gas = C.shell, C.liq, C.gas
    pg = gas.p_g0 * (C.R0 / R) ** (3.0 * gas.kappa_g)
    sig = sh.sigma(R)
    dsig = 0.0
    if sh.chi > 0.0 and sh.R_buck < R < sh.R_rupture:
        dsig = 2.0 * sh.chi * R / sh.R_buck ** 2
    D = R * R + C.alpha * abs(Rd) * R                       # 4 kappa Rd / D  is the shell term
    pB = pg - 2.0 * sig / R - 4.0 * liq.mu * Rd / R - 4.0 * sh.kappa_s * Rd / D
    dR = (-3.0 * gas.kappa_g * pg / R - 2.0 * (dsig / R - sig / R ** 2) + 4.0 * liq.mu * Rd / R ** 2
          + 4.0 * sh.kappa_s * Rd * (2.0 * R + C.alpha * abs(Rd)) / D ** 2)
    dRd = -4.0 * liq.mu / R - 4.0 * sh.kappa_s * R * R / D ** 2
    return pB, dR, dRd


def solve_coated(C, env, t_end, model="km", t_eval=None, envelope=True, max_step=2e-9):
    """Coated Keller-Miksis ('km') or Rayleigh-Plesset ('rpe') from rest at R0, t = 0..t_end.
    envelope=False drives with the constant-amplitude sine (the marmottant_rpe_km drive)."""
    liq, pa = C.liq, C.pa
    if envelope:
        pac, dpac = (lambda t: env.p(t, pa)), (lambda t: env.dpdt(t, pa))
    else:
        w = env.w
        pac, dpac = (lambda t: pa * np.sin(w * t)), (lambda t: pa * w * np.cos(w * t))

    def rhs(t, y):
        R, Rd = y
        pB, dR, dRd = _pB(R, Rd, C)
        if model == "rpe":
            return [Rd, (pB - liq.p_inf - pac(t)) / (liq.rho * R) - 1.5 * Rd ** 2 / R]
        A = (1.0 - Rd / liq.c) * R - (R / (liq.rho * liq.c)) * dRd
        B = (-1.5 * (1.0 - Rd / (3.0 * liq.c)) * Rd ** 2
             + (1.0 + Rd / liq.c) * (pB - liq.p_inf - pac(t)) / liq.rho
             + (R / (liq.rho * liq.c)) * (dR * Rd - dpac(t)))
        return [Rd, B / (A + 1e-30)]

    te = np.linspace(0.0, t_end, int(round(t_end / 2e-9)) + 1) if t_eval is None else t_eval
    s = solve_ivp(rhs, (0.0, t_end), [C.R0, 0.0], method="LSODA", t_eval=te, rtol=1e-9, atol=1e-12,
                  max_step=max_step)
    return s.t, s.y[0]


# =========================================================================================== #
#  Cattaneo et al. (2025) model: Marmottant shell + Zhou heat-conducting gas (Python port)
# =========================================================================================== #
CATT = dict(R0=2.95e-6, p0=102200.0, c=1481.0, mu=0.000954, rho=997.8, Sw=0.0728, Gamma=1.4, chi=0.15,
            kap=5e-9, lam=0.0259, Rg=287.0, Ts=295.0, zeta=7.0)


def solve_cattaneo(pa, env, t_end, t_start=-1e-6, P=None, return_p=False):
    """Their ModifiedRayleighPlesset_MarmottantZhou: state (R, Rdot, p_gas, M1, M3) of a three-layer
    heat-conducting gas core (Zhou), sigma(R0) = 0 (R_buck = R0).  Returns (t, R) [s, m],
    or (t, R, p_gas) [s, m, Pa] with return_p=True."""
    P = dict(CATT, **(P or {}))
    R0, p0, c, mu, rho, Sw, G, chi, kap = (P[k] for k in ("R0", "p0", "c", "mu", "rho", "Sw", "Gamma", "chi", "kap"))
    Rg, Ts, z = P["Rg"], P["Ts"], P["zeta"]
    Lam = (G - 1.0) * P["lam"] / G
    y1 = z ** 2 / (z ** 2 + z + 1); y2 = (z ** 2 + z) / (z ** 2 + z + 1)
    a1 = y1 ** 3 / 3; a2 = (y2 ** 3 - y1 ** 3) / 3; a3 = (1 - y2 ** 3) / 3
    c1 = y1 ** 4 / (4 * a1); c2 = (y2 ** 4 - y1 ** 4) / (4 * a2); c3 = (1 - y2 ** 4) / (4 * a3)
    b1, b2, bs = c2 - c1, c3 - c2, 1 - c3
    Rb = R0; Rr = Rb * np.sqrt(1 + Sw / chi)
    M0 = p0 / (Rg * Ts) * R0 ** 3 / 3

    def rhs(t, x):
        R, Rd, p, M1, M3 = x
        M2 = M0 - M1 - M3
        r1 = M1 / (a1 * R ** 3); r2 = M2 / (a2 * R ** 3); r3 = M3 / (a3 * R ** 3)
        T1, T2, T3 = p / (r1 * Rg), p / (r2 * Rg), p / (r3 * Rg)
        G1 = (T2 - T1) / (b1 * R); G2 = (T3 - T2) / (b2 * R); Gs = (Ts - T3) / (bs * R)
        u1 = Lam / p * (G1 - y1 * Gs); u2 = Lam / p * (G2 - y2 * Gs)
        r1u = r1 if u1 >= 0 else r2; r2u = r2 if u2 >= 0 else r3
        sig = 0.0 if R < Rb else (chi * (R ** 2 / Rb ** 2 - 1) if R <= Rr else Sw)
        dp = 3 * G / R * (Lam * Gs - p * Rd)
        Rdd = (((p + R / c * dp - 2 * sig / R - 4 * mu * Rd / R - 4 * kap * Rd / R ** 2 - (p0 + env.p(t, pa)))
                / rho) - 1.5 * Rd ** 2) / R
        return [Rd, Rdd, dp, -y1 ** 2 * r1u * u1 * R ** 2, y2 ** 2 * r2u * u2 * R ** 2]

    s = solve_ivp(rhs, (t_start, t_end), [R0, 0, p0, 3 * a1 * M0, 3 * a3 * M0], method="LSODA",
                  max_step=1e-9, rtol=1e-8, atol=1e-14)
    return (s.t, s.y[0], s.y[2]) if return_p else (s.t, s.y[0])


# =========================================================================================== #
#  Experiment
# =========================================================================================== #
def load_experiment(which, shift_us=EXP_SHIFT_US, quantity="radius"):
    """(t [s], R [m]) of the Fig. 2a Source Data on the simulation time axis (which = "hi" | "lo").
    quantity="displacement" returns the Fig. 2c centroid displacement instead.  which = None: no experiment (empty
    arrays; the 06Exp R0 sweep bubbles have no measured R(t))."""
    if which is None:
        return np.array([]), np.array([])
    case = "hiPa" if which == "hi" else "loPa"
    try:
        import h5py
        with h5py.File(EXP_H5, "r") as h:
            if quantity == "displacement":
                g = h["fig2c/" + case]; t, v = g["time_us"][:], g["displacement_um"][:]
            else:
                g = h["fig2a/" + case]; t, v = g["time_us"][:], g["radius_um"][:]
        return (t + shift_us) * 1e-6, v * 1e-6
    except (ImportError, OSError, KeyError) as e:
        if quantity != "radius":
            raise
        print("  [experiment] %s not usable (%s); digitized Fig. 2a markers used" % (os.path.basename(EXP_H5), e))
        X = np.loadtxt(EXP[which], delimiter=",", comments="#")
        return (X[:, 0] + shift_us) * 1e-6, X[:, 1] * 1e-6


# =========================================================================================== #
#  Simulation radii
# =========================================================================================== #
def _plotfiles(d):
    fs = [p for p in glob.glob(os.path.join(d, "*cell")) if os.path.isdir(p)]
    return sorted(fs, key=lambda s: int(re.search(r"(\d+)cell$", s).group(1)))


def geometry(plotdir):
    """'slab' (RADIAL 1-D slab, <= 4 cells across), 'octant' or 'full'."""
    fs = _plotfiles(plotdir)
    if not fs:
        raise FileNotFoundError("no plotfiles (*cell) in %s" % plotdir)
    yt = sch20_analysis._yt()
    ds = yt.load(fs[0])
    n = np.array(ds.domain_dimensions)
    if ds.dimensionality == 3 and n[1] <= 4 and n[2] <= 4:
        return "slab"
    return "octant" if np.all(np.array([float(v) for v in ds.domain_left_edge]) > -1e-12) else "full"


def _slab_frame(pf):
    yt = sch20_analysis._yt()
    ds = yt.load(pf)
    cg = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)
    x = cg["index", "x"].d[:, 0, 0]
    y0 = cg["index", "y"].d[0, 0, 0]
    r = np.sqrt(x ** 2 + 2 * y0 ** 2)
    dr = np.gradient(r)
    eta = np.clip(cg["boxlib", "eta"].d[:, 0, 0], 0, 1)
    Rv = (3 * np.sum((1 - eta) * r ** 2 * dr)) ** (1 / 3)
    i = int(np.argmax(eta > 0.5))
    R5 = np.nan
    if i > 0:
        w = (0.5 - eta[i - 1]) / (eta[i] - eta[i - 1])
        R5 = r[i - 1] + w * (r[i] - r[i - 1])
    return float(ds.current_time), Rv, R5


def sim_radii(plotdir, deck, geom=None, nproc=4, figdir=None, stem="06"):
    """dict(t, R_vol, R_eta, geom) from the plotfiles; raw radii [m]."""
    geom = geom or geometry(plotdir)
    if geom == "slab":
        rows = sch20_analysis._pool_map(_slab_frame, _plotfiles(plotdir), nproc)
        t, Rv, R5 = (np.array(c, float) for c in zip(*rows))
    else:
        # Sch20Analysis frame pass: R_vol from the gas volume in a box (x 8 in the octant), R_ray along +x,
        # and the eta = 0.5 surface in MODES_STYLE["n_dirs"] directions for the shape modes (shape_mode_figures).
        # Windows widened for a bubble that grows to ~2.4 R0.
        A = _sch20(deck, plotdir, figdir, stem, nproc)
        t, Rv, R5 = A.col("t"), A.col("R_vol"), A.col("R_ray")
        return dict(t=t, R_vol=Rv, R_eta=R5, geom=geom, A=A)
    return dict(t=t, R_vol=Rv, R_eta=R5, geom=geom)


# Sch20Analysis windows for the 06 bubbles (grow to ~2.4 R0): radius ray, gas-volume box and shape search to
# 3 R0; 400 surface directions (the l <= modes_lmax = 8 fit has 81 coefficients).
MODES_STYLE = dict(ray_xmax_R0=3.0, box_R0=3.0, n_dirs=400, shape_rmax_R0=3.0)


def _sch20(deck, plotdir, figdir, stem, nproc):
    return sch20_analysis.Sch20Analysis(deck, plotdir, case="Driven", coated=True, stem=stem + "_sch20",
                                        out_dir=figdir, nproc=nproc, verbose=False, style=dict(MODES_STYLE))


def shape_mode_figures(a, plotdir, figdir, sim, toff=0.0, C=None):
    """Spherical-harmonic shape modes of the eta = 0.5 surface (about the gas centroid on non-mirrored axes),
    time axis in us on the same axis as the R(t) figure (t_display = t_sim + toff):
      <stem>_modes_time      a_l(t), one line per l (when each mode appears; rebounds dashed)
      <stem>_modes_total     whole-run spectrum: max over t of a_l (bars), time-RMS (dots)
      <stem>_modes_rebounds/rebound_NN_modes   per rebound: a_l at R_min and the max over that cycle
    Octant runs: odd l vanish by symmetry (grey).  Slabs (1-D radial) have no shape modes."""
    geom = sim["geom"] if sim else (a.geom or geometry(plotdir))
    if geom == "slab":
        print("  [skip] shape modes: RADIAL slab (1-D radial, no shape)"); return
    A = (sim or {}).get("A") or _sch20(a.input, plotdir, figdir, os.path.join(a.stem), a.nproc)
    A.S["modes_time_unit"] = "us"; A.S["modes_t_offset_us"] = toff
    for k in ("font_size", "label_size", "tick_size", "legend_size", "title_size", "line_width", "axes_width",
              "pad_inches", "font"):                                    # 06 text size, line weights, colours
        A.S[k] = FIG[k]
    A.S["c_sim"] = FIG["c_vol"]
    A.S.update(size_modes_time=(WIDTH, 2.7), size_spectrum=(WIDTH, 2.5), modes_legend="top")
    _apply_rc(A.S)                                                  # rcParams for the new sizes (axis labels, ticks)
    tt = paper_title(C) if C is not None else None
    A.T = dict(A.T, modes_time=tt, modes_total=tt, modes_rebound=tt)
    if a.formats:
        A.S["formats"] = a.formats.split(",")
    A.stem = os.path.join(figdir, a.stem); A.verbose = True
    for p in ("modes_time", "modes_total", "modes_rebounds"):
        try:
            getattr(A, A.PLOTS[p])()
        except Exception as exc:                                      # keep the other figures going
            print("  [warn] %s failed: %s" % (p, exc))


def thermo_radius(plotdir, R0, geom):
    """R(t) from thermo.dat gas_volume, normalised to R0 at t = 0 (km.sim convention).
    Slab: R0 V/V0 (the slab volume is linear in R); octant/full: R0 (V/V0)^(1/3)."""
    f = os.path.join(plotdir, "thermo.dat")
    if not os.path.isfile(f):
        return None
    d = np.loadtxt(f, skiprows=1)
    q = d[:, 1] / d[0, 1]
    return d[:, 0], R0 * (q if geom == "slab" else np.cbrt(q))


# =========================================================================================== #
#  Peaks / table
# =========================================================================================== #
def cycle_extrema(t, R, ncyc, t0=CYCLE_T0, period=1.0 / F_DRIVE):
    """Max and min of R in each drive cycle [t0 + k T, t0 + (k+1) T), k = 0..ncyc-1 (NaN if not covered).
    t0 = -0.4 us puts both the expansion maximum (~k - 0.05 us) and the collapse minimum (~k + 0.3 us)
    of cycle k well inside the window."""
    mx, mn = np.full(ncyc, np.nan), np.full(ncyc, np.nan)
    edge = np.zeros((2, ncyc), bool)          # extremum on the first/last sample of the window (not a turning point)
    t, R = np.asarray(t), np.asarray(R)
    ok = np.isfinite(R)
    for k in range(ncyc):
        a, b = t0 + k * period, t0 + (k + 1) * period
        m = ok & (t >= a) & (t < b)
        if m.sum() >= 3 and t[ok].max() >= b - 0.15 * period:
            Rm = R[m]
            mx[k], mn[k] = Rm.max(), Rm.min()
            edge[0, k] = int(np.argmax(Rm)) in (0, len(Rm) - 1)
            edge[1, k] = int(np.argmin(Rm)) in (0, len(Rm) - 1)
    return mx, mn, edge


def print_table(curves, exp_name, ncyc, first=1):
    """curves: list of (name, t, R) in s, m.  Prints per-cycle peak and trough radii [um] and % gap vs experiment."""
    ext = {n: cycle_extrema(t, R, ncyc) for n, t, R in curves}
    ex_mx, ex_mn, _ = ext[exp_name]
    names = [n for n, _, _ in curves]
    w = max(len(n) for n in names) + 2
    for lab, j, ex in (("PEAK", 0, ex_mx), ("TROUGH", 1, ex_mn)):
        print("\n  %s radius per drive cycle [um]  (cycle k = [k - 0.4, k + 0.6) us; %% = gap vs experiment)" % lab)
        print("  " + "cycle".ljust(w) + "".join("%13d " % k for k in range(first, ncyc)))
        for n in names:
            v, e = ext[n][j], ext[n][2][j]
            cells = []
            for k in range(first, ncyc):
                f = "*" if e[k] else " "
                if not np.isfinite(v[k]):
                    cells.append("%14s" % "-")
                elif n == exp_name or not np.isfinite(ex[k]):
                    cells.append("%13.3f%s" % (v[k] * 1e6, f))
                else:
                    cells.append(" %6.3f(%+5.1f%%)%s" % (v[k] * 1e6, 100 * (v[k] - ex[k]) / ex[k], f))
            print("  " + n.ljust(w) + "".join(cells))
    print("  * = extremum on the edge of the cycle window (still rising/falling there, not a turning point)")



# =========================================================================================== #
#  Gas thermodynamics figure: mean gas pressure vs time against isothermal / adiabatic / their model
# =========================================================================================== #
def thermo_pressure(plotdir, geom):
    """(t, q, pbar, pbar0) from thermo.dat: q = V/V0 of the spherical bubble ((R/R0)^3; the slab gas volume
    is linear in R, so q = (V/V0)^3 there), pbar = gas_pressure_int / gas_volume (volume-weighted mean gas
    pressure), pbar0 its t = 0 value.  Restarted runs take V0, pbar0 from the t = 0 run of the restart chain."""
    import cattaneo_06_gif as _gif
    f = os.path.join(plotdir, "thermo.dat")
    if not os.path.isfile(f):
        return None
    T = _gif._read_thermo(f)
    if T is None or len(T) < 2 or T.shape[1] < 3:
        return None
    T0 = T[0]
    if abs(T[0, 0]) > 1e-12:
        r = _gif.restart_v0(plotdir)
        if r is None:
            print("  [thermo] thermo.dat starts at t = %.3f us and no restart chain found; thermo figure skipped" % (T[0, 0] * 1e6))
            return None
        T0 = _gif._read_thermo(r[1])[0]
    q = T[:, 1] / T0[1]
    q = q ** 3 if geom == "slab" else q
    return T[:, 0], q, T[:, 2] / T[:, 1], T0[2] / T0[1]


def _n_per_compression(t, q, p, k):
    """Effective polytropic exponent n (p ~ V^-n) over the compression (max V -> next min V) in cycle k."""
    m = (t >= (k + 0.5) * 1e-6) & (t < (k + 1.6) * 1e-6)
    if m.sum() < 5 or t[-1] < (k + 1.6) * 1e-6:
        return np.nan
    V, P = q[m], p[m]; i0 = int(np.argmax(V)); i1 = i0 + int(np.argmin(V[i0:]))
    return np.nan if i1 <= i0 + 3 else -np.polyfit(np.log(V[i0:i1 + 1]), np.log(P[i0:i1 + 1]), 1)[0]


def make_thermo_figure(case_tag, C, plotdir, geom, t_end, out_stem, exp_shift=EXP_SHIFT_US, formats=None, sim_shift=0.0):
    """Mean gas pressure / p_g(0) vs time (Fig. 2a time axis, t_fig = t - exp_shift) for the present model, with
    isothermal (p V = const) and adiabatic (p V^gamma = const) compression along the simulated radius and the
    Cattaneo et al. heat-conducting-gas model.  Also prints the effective exponent per compression."""
    import matplotlib.ticker as mt
    th = thermo_pressure(plotdir, geom)
    if th is None:
        print("  [thermo] no usable thermo.dat in %s; thermo figure skipped" % plotdir)
        return
    t, q, pg, pg0 = th
    G = getattr(C, "gamma_gas", C.gas.kappa_g)      # the run's gas gamma (eos1.gamma), not --kappa-g
    tm, Rm, pm = solve_cattaneo(C.pa, Envelope(), t_end + 0.2e-6, P=dict(R0=C.R0), return_p=True)
    SH = -exp_shift * 1e-6
    SHs = SH + sim_shift * 1e-6                       # simulation curves: + sim_shift [us] (06Exp)
    um = 1e6
    rc = {"font.family": "serif", "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42, "ps.fonttype": 42}
    rc.update(_rc_fonts())
    with plt.rc_context(rc):
        _apply_rc(FIG)
        fig, ax = plt.subplots(figsize=FIG["size_thermo"])
        ax.plot((t + SHs) * um, q ** -G, "--", color="#de2d26", lw=FIG["lw_model"], label=r"Adiabatic ($p_gV^{\gamma}$)")
        ax.plot((t + SHs) * um, 1.0 / q, "--", color="#3182bd", lw=FIG["lw_model"], label=r"Isothermal ($p_gV$)")
        mk = tm >= 0
        ax.plot((tm[mk] + SH) * um, pm[mk] / pm[0], "-.", color="k", lw=FIG["lw_model"], label="Cattaneo model")
        ax.plot((t + SHs) * um, pg / pg0, "-", color=FIG["c_vol"], lw=FIG["lw_sim"], label="Num.")
        ax.set_yscale("log")
        x1 = (t[-1] + SHs) * um
        ax.set_xlim(0.0, 12.0 if x1 >= 12.0 else x1)
        lo, hi = ((0.05, 2e3) if case_tag == "hi" else (0.25, 12.0))
        dmin = min(np.nanmin(pg / pg0), np.nanmin(pm[mk] / pm[0])); dmax = max(np.nanmax(pg / pg0), np.nanmax(pm[mk] / pm[0]))
        ax.set_ylim(min(lo, 0.8 * dmin), max(hi, 1.3 * dmax))
        ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: "%g" % v))
        if case_tag != "hi":
            ax.yaxis.set_minor_formatter(mt.FuncFormatter(lambda v, _: ("%g" % v) if v in (0.3, 0.5, 2, 3, 5) else ""))
        ax.grid(True, which="major", color="0.88", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xlabel("Time  [µs]")
        ax.set_ylabel(r"$\bar p_g / p_0$")
        leg = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, **LEG)
        fig.tight_layout()
        fig.canvas.draw()
        bb = leg.get_window_extent().transformed(fig.transFigure.inverted())
        fig.text(0.5 * (bb.x0 + bb.x1), bb.y1 + 0.01, paper_title(C), ha="center", va="bottom", fontsize=FONT)
        for fmt in (formats or FIG["formats"]):
            fig.savefig(out_stem + "." + fmt, dpi=FIG["dpi"], bbox_inches="tight", pad_inches=FIG["pad_inches"])
        plt.close(fig)
    print("  wrote", out_stem + ".png")
    ks = range(2, 11)
    ns = [_n_per_compression(t, q, pg, k) for k in ks]
    nm = [_n_per_compression(tm, (Rm / C.R0) ** 3, pm, k) for k in ks]
    print("  effective exponent n per compression (p ~ V^-n; 1 isothermal, %.2f adiabatic), sim-axis cycles 2..10:" % G)
    print("    present model  " + " ".join("%5.3f" % v for v in ns))
    print("    Cattaneo model " + " ".join("%5.3f" % v for v in nm))


# =========================================================================================== #
#  Figure
# =========================================================================================== #
def make_figure(case_tag, C, sim, models, exp, out_stem, xlim, zoom, rvol_norm=False, thermo=None,
                show_thermo=False, formats=None, single=False, toff=0.0, theory=True, sim_shift=0.0):
    """single=True: one full-run panel only (no zoom), same width, about half the height.
    toff [us]: display time = t_sim + toff (toff = -EXP_SHIFT_US = 1.57 puts everything on the paper's Fig. 2a axis);
    xlim and zoom are on the display axis.  theory=False: without the coated Keller-Miksis / Rayleigh-Plesset
    curves (experiment, Cattaneo model and simulation only).  sim_shift [us]: added to the simulation curves only
    (06Exp: -0.25, see analyze_06Exp_*)."""
    S = FIG
    _apply_rc(S)
    if single:
        fig, ax1 = plt.subplots(1, 1, figsize=S["size_single"])
        axs, windows = [ax1], (xlim,)
    else:
        fig, axs = plt.subplots(2, 1, figsize=S["size"], gridspec_kw=dict(height_ratios=S["height_ratios"]))
        windows = (xlim, zoom)
    um = 1e6
    hi = case_tag == "hi"
    Rv = sim["R_vol"] * (C.R0 / sim["R_vol"][0] if rvol_norm else 1.0)
    for k, (ax, (t0, t1)) in enumerate(zip(axs, windows)):
        mk = lambda t: (t * um + toff >= t0 - 0.05) & (t * um + toff <= t1 + 0.05)
        X = lambda t: t * um + toff
        Xs = lambda t: t * um + toff + sim_shift                              # simulation curves
        mks = lambda t: (Xs(t) >= t0 - 0.05) & (Xs(t) <= t1 + 0.05)
        tk, Rk = models["km"]; tr, Rr = models["rpe"]; tc, Rc = models["catt"]
        if theory:
            ax.plot(X(tk[mk(tk)]), Rk[mk(tk)] * um, "-", color=S["c_km"], lw=S["lw_model"], label="Coated KM")
            ax.plot(X(tr[mk(tr)]), Rr[mk(tr)] * um, "--", color=S["c_rp"], lw=S["lw_model"], label="Coated RP")
        ax.plot(X(tc[mk(tc)]), Rc[mk(tc)] * um, "-.", color=S["c_catt"], lw=S["lw_model"], label="Cattaneo model")
        if show_thermo and thermo is not None:
            th, Rh = thermo
            ax.plot(Xs(th[mks(th)]), Rh[mks(th)] * um, ":", color=S["c_vol"], lw=S["lw_model"],
                    label=r"Num. $R_\mathrm{vol}$ (thermo)")
        ts = sim["t"]; m = mks(ts)
        # markers about every 0.1 us (the camera rate) whatever the plot_dt, so dense frame sets stay readable
        dtf = float(np.median(np.diff(ts))) if len(ts) > 1 else 1e-7
        me = max(1, int(round(1e-7 / dtf))) if dtf > 0 else 1
        ax.plot(Xs(ts[m]), Rv[m] * um, "-s", color=S["c_vol"], lw=S["lw_sim"], ms=S["ms_sim"], zorder=4, markevery=me,
                label=r"Num. $R_\mathrm{vol}$")
        ax.plot(Xs(ts[m]), sim["R_eta"][m] * um, "-^", color=S["c_eta"], lw=S["lw_sim"], ms=S["ms_sim"] + 0.2, zorder=3,
                markevery=me, label=r"Num. $R(\eta = 0.5)$")
        te, Re = exp; m = mk(te)
        if len(te):
            ax.plot(X(te[m]), Re[m] * um, "o", color=S["c_exp"], mfc=S["c_exp"] if hi else "white", mew=0.7,
                    ms=S["ms_exp"], label="Experiment", zorder=5)
        ax.set_xlim(t0, t1)
        ax.grid(True, which="major", color="0.88", lw=0.5, zorder=0)   # light background grid
        ax.set_axisbelow(True)
        ax.set_xlabel("Time  [µs]")
        ax.set_ylabel(r"$R$  [µm]")
    if not single and (zoom[0] > xlim[0] or zoom[1] < xlim[1]):   # zoom window marked in (a)
        axs[0].axvspan(zoom[0], zoom[1], color="0.93", lw=0, zorder=0)
    h, l = axs[0].get_legend_handles_labels()
    leg = axs[0].legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=S["legend_size"],
                        frameon=False, **LEG)
    for ax, s in zip(axs if not single else [], ("(a)", "(b)")):
        ax.text(0.015, 0.955, s, transform=ax.transAxes, ha="left", va="top", fontsize=S["label_size"])
    fig.tight_layout()
    # title above the legend (the legend sits above panel (a))
    fig.canvas.draw()
    bb = leg.get_window_extent().transformed(fig.transFigure.inverted())
    fig.text(0.5 * (bb.x0 + bb.x1), bb.y1 + 0.01, paper_title(C), ha="center", va="bottom", fontsize=S["title_size"])
    for fmt in (formats or S["formats"]):
        fig.savefig(out_stem + "." + fmt, dpi=S["dpi"], bbox_inches="tight", pad_inches=S["pad_inches"])
    plt.close(fig)
    print("  wrote", out_stem + ".png")


# =========================================================================================== #
#  Driver shared by the two scripts
# =========================================================================================== #
def main(case_tag, deck, default_output, stem, zoom_default, add_args=None, post=None, radii=None):
    """add_args(ap): extra command-line options (e.g. 06Exp); post(a, C, plotdir, figdir, sim): extra analysis run
    after the figures and GIFs, before the results are bundled; radii(a, C, plotdir, figdir): returns the
    simulation radii dict (t, R_vol, R_eta, geom) in place of sim_radii()."""
    import argparse
    ap = argparse.ArgumentParser(description=sys.modules["__main__"].__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plotdir", nargs="?", default=None, help="plotfile directory (same as --output)")
    ap.add_argument("--output", default=None, help="plotfile directory (default: the deck's plot_file)")
    ap.add_argument("--input", default=deck, help="input deck (models; overridden by <output>/metadata)")
    ap.add_argument("--figdir", default=None, help="image directory (default ./Images next to this script)")
    ap.add_argument("--stem", default=stem)
    ap.add_argument("--time", choices=("paper", "sim"), default="paper",
                    help="R(t) time axis: paper = Cattaneo Fig. 2a time (t_sim - exp_shift, axis 0..12 us, default) "
                         "or sim (burst start = 0)")
    ap.add_argument("--tmax", type=float, default=None,
                    help="full-panel end time [us] on the chosen axis (default: 12 on the paper axis, last frame on sim)")
    ap.add_argument("--zoom", type=float, nargs=2, default=zoom_default, metavar=("T0", "T1"),
                    help="zoom-panel window [us] on the chosen axis (default %s %s; paper time)" % tuple(zoom_default))
    ap.add_argument("--sim-shift", type=float, default=0.0,
                    help="shift of the SIMULATION time only [us], display t = t_sim + shift (06Exp scripts: -0.25; "
                         "experiment and models unchanged)")
    ap.add_argument("--exp-shift", type=float, default=EXP_SHIFT_US,
                    help="experiment time shift [us], t_sim = t_fig + shift (default %g)" % EXP_SHIFT_US)
    ap.add_argument("--kappa-g", type=float, default=None,
                    help="polytropic exponent of the KM/RPE gas (default: deck eos1.gamma; 1 = isothermal)")
    ap.add_argument("--rvol-norm", action="store_true", help="rescale R_vol so R_vol(0) = R0")
    ap.add_argument("--thermo", action="store_true", help="also draw R_vol from thermo.dat (km.sim measure)")
    ap.add_argument("--geom", choices=("slab", "octant", "full"), default=None, help="override geometry detection")
    ap.add_argument("--no-thermo-fig", action="store_true", help="skip the gas-thermodynamics figure (<stem>_thermo)")
    ap.add_argument("--no-modes", action="store_true",
                    help="skip the shape-mode figures (<stem>_modes_time, _modes_total, _modes_rebounds/)")
    ap.add_argument("--nproc", type=int, default=8, help="worker processes for frames and GIFs (default 8)")
    ap.add_argument("--formats", default=None, help="comma list, default %s" % ",".join(FIG["formats"]))
    import cattaneo_06_gif as _gif
    _gif.add_args(ap)
    if add_args is not None:
        add_args(ap)
    a = ap.parse_args()
    a.gif = a.gif or a.gif_only

    kv = _M.parse_input(a.input)
    plotdir = a.plotdir or a.output or kv.get("plot_file") or default_output
    figdir = a.figdir or os.path.join(_HERE, "Images")
    os.makedirs(figdir, exist_ok=True)

    C = load_case(a.input, plotdir)
    C.gamma_gas = C.gas.kappa_g                       # deck / run eos1.gamma, kept for the thermo figure
    if a.kappa_g is not None:
        C.gas.kappa_g = a.kappa_g
    print("  deck   %s\n  output %s" % (a.input, plotdir))
    print("  p_a %.4g Pa  R0 %.4g m  kappa_s %.3g kg/s  Cross alpha %.3g s  chi %.3g  kappa_g(KM/RPE) %.3g"
          % (C.pa, C.R0, C.shell.kappa_s, C.alpha, C.shell.chi, C.gas.kappa_g))
    for k, (v0, v1) in C.overrides.items():
        print("  run override from metadata: %s = %s (deck %s)" % (k, v1, v0))

    sim = None
    if not a.gif_only:
        if radii is not None:                         # caller's own radii (06Exp: about the moving bubble)
            sim = radii(a, C, plotdir, figdir)
        else:
            sim = sim_radii(plotdir, a.input, geom=a.geom, nproc=a.nproc, figdir=figdir, stem=os.path.join(a.stem))
        print("  geometry %s, %d frames, t = %.3f .. %.3f us"
              % (sim["geom"], len(sim["t"]), sim["t"][0] * 1e6, sim["t"][-1] * 1e6))
        toff = -a.exp_shift if a.time == "paper" else 0.0                 # display t [us] = t_sim [us] + toff
        if a.time == "paper":
            x1 = a.tmax if a.tmax else 12.0                                 # Fig. 2a axis ends at 12 us
            xlim = (0.0, x1)
            t_end = min(float(np.nanmax(sim["t"])), (x1 - toff) * 1e-6)
        else:
            t_end = (a.tmax * 1e-6) if a.tmax else float(np.nanmax(sim["t"]))
            xlim = (-0.3, round(t_end * 1e6, 2))
        t_mod = max(xlim[1] - toff, a.zoom[1] - toff) * 1e-6 + 0.2e-6

        env = Envelope()
        models = {}
        for m in ("km", "rpe"):
            models[m] = solve_coated(C, env, t_mod, model=m)
        models["catt"] = solve_cattaneo(C.pa, env, t_mod, P=dict(R0=C.R0))   # deck R0 (60 kPa: 3.10 um, as the paper)
        exp = load_experiment(case_tag, a.exp_shift)
        th = thermo_radius(plotdir, C.R0, sim["geom"])

        Rv = sim["R_vol"] * (C.R0 / sim["R_vol"][0] if a.rvol_norm else 1.0)
        ss = a.sim_shift * 1e-6                                           # simulation time shift [s]
        if a.sim_shift:
            print("  simulation time shifted by %+.3f us (experiment and models unchanged)" % a.sim_shift)
        curves = [("Experiment", *exp),
                  ("Num. R_vol", sim["t"] + ss, Rv),
                  ("Num. R(eta=0.5)", sim["t"] + ss, sim["R_eta"])]
        if th is not None:
            curves.append(("Num. thermo.dat (km.sim)", th[0] + ss, th[1]))
        curves += [("Coated KM", *models["km"]), ("Coated RPE", *models["rpe"]), ("Cattaneo model", *models["catt"])]
        ncyc = int(np.floor(t_end * F_DRIVE - CYCLE_T0 * F_DRIVE - 0.85 + 1e-9)) + 1   # last window ends <= t_end + 0.15 T
        print("\n  R_vol(t=0) = %.4f um (%s)" % (Rv[0] * 1e6, "rescaled to R0" if a.rvol_norm else "raw; diffuse-band offset"))
        print_table(curves, "Experiment", max(ncyc, 2), first=1)

        # <stem>_R (two panels) and <stem>_R_full (compact, full run only), each also without the coated KM / RPE
        # curves (<stem>_R_noKM, <stem>_R_full_noKM)
        for theory, suf in ((True, ""), (False, "_noKM")):
            make_figure(case_tag, C, sim, models, exp, os.path.join(figdir, a.stem + "_R" + suf), xlim, tuple(a.zoom),
                        rvol_norm=a.rvol_norm, thermo=th, show_thermo=a.thermo, toff=toff, theory=theory,
                        sim_shift=a.sim_shift, formats=a.formats.split(",") if a.formats else None)
            make_figure(case_tag, C, sim, models, exp, os.path.join(figdir, a.stem + "_R_full" + suf), xlim,
                        tuple(a.zoom), rvol_norm=a.rvol_norm, thermo=th, show_thermo=a.thermo, theory=theory,
                        sim_shift=a.sim_shift, formats=a.formats.split(",") if a.formats else None, single=True,
                        toff=toff)
        if not a.no_thermo_fig:
            make_thermo_figure(case_tag, C, plotdir, sim["geom"], t_end, os.path.join(figdir, a.stem + "_thermo"),
                               exp_shift=a.exp_shift, formats=a.formats.split(",") if a.formats else None,
                               sim_shift=a.sim_shift)
        if not a.no_modes:
            shape_mode_figures(a, plotdir, figdir, sim, toff=toff + a.sim_shift, C=C)
    if post is not None:                              # comparison figures before the (long) GIFs, so a GIF failure or
        post(a, C, plotdir, figdir, sim)              # a job killed while rendering them cannot take them out
    import marmpaper_bundle
    if a.gif:                                         # bundle what exists now; the final bundle below replaces it
        marmpaper_bundle.bundle(figdir, a.stem, [plotdir])
        _gif.make_gifs(a, C, case_tag, plotdir, figdir, sim["geom"] if sim else (a.geom or geometry(plotdir)), sim=sim)
    marmpaper_bundle.bundle(figdir, a.stem, [plotdir])


# =========================================================================================== #
#  Self-check: envelope-free, alpha = 0 coated KM / RPE == marmottant_rpe_km.solve_km / solve_rpe
# =========================================================================================== #
if __name__ == "__main__":
    from marmottant_rpe_km import solve_km, solve_rpe
    deck = os.path.normpath(os.path.join(_HERE, "..", "input_06_Cattaneo_HighPa"))
    C = load_case(deck)
    C.alpha = 0.0
    env = Envelope()
    te = np.linspace(0.0, 3e-6, 3001)
    for name, ref in (("km", solve_km), ("rpe", solve_rpe)):
        t1, R1 = solve_coated(C, env, te[-1], model=name, t_eval=te, envelope=False)
        t2, R2, _ = ref(C.R0, 0.0, (0.0, te[-1]), C.shell, C.liq, C.gas, drive=(C.pa, env.w), t_eval=te)
        print("  %s: max |R - %s| / R0 = %.2e" % (name, ref.__name__, np.max(np.abs(R1 - R2)) / C.R0))
