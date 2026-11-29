#!/usr/bin/env python3
"""
cattaneo_06_modes_R0 -- shape mode against equilibrium radius for the 06Exp runs (06Exp HighPa, R0 2.95 um, and the
R0 sweep input_06Exp_Cattaneo_R0_*), against Cattaneo et al. (2025) Fig. 3g (cattaneo2025_fig3g.dat, built by
make_cattaneo2025_fig3.py).  One figure, half text width (3.25 in, FONT pt), PNG + EPS:

  <figdir>/<stem>.{png,eps}   (default stem 06Exp_modes_R0)
    (a) as Fig. 3g: shape-mode wavenumber l against R0, the experimental bubbles (grey open circles) and each run's
        dominant mode (filled); the paper's resonant radius (3.50 um) dashed.
    (b) the amplitudes behind it: per run (column, R0 on the axis) and l = 1 .. 8 (row), colour = amplitude.
  <figdir>/<stem>.dat          the table (R0, dominant l, every amplitude, window).

Measures (simulation), over the window = the last --window us (default 3) of each run, ending at most at the end of
the experimental record (t_sim 10.43 us):
  l >= 2   a_l = time-RMS of the spherical-harmonic amplitude of the eta = 0.5 surface about the gas centroid
           (sch20_analysis shape_modes: sqrt(sum_m c_lm^2 / 4 pi) of r/<r> - 1, l <= 8, 400 directions).
  l = 1    the paper's l = 1 mode is an alternating rigid-body translation (their Fig. 3a), which the centroid-based
           fit removes.  It is measured as the half-harmonic (0.5 MHz, the Faraday response) Fourier amplitude of the
           gas-centroid displacement d (fit with the 1 MHz drive harmonic and a quadratic drift removed; needs a
           window of at least 2 us, one shape-mode period), expressed as the a_1 that a rigid shift by d gives the fit
           (r/R0 - 1 = (d/R0) cos(theta) -> a_1 = d / (sqrt(3) R0)), so it is on the a_l scale.  The l = 1 shape term
           of the centroid fit is reported (a1shape) but not used.
  dominant l = argmax over {l = 1 (translation), a_2 .. a_8}.  Runs whose largest amplitude is below --floor
           (default 0.01) are marked 'spherical' (hollow marker at l = 0).
Data: each run's Sch20Analysis frame cache (<figdir>/<stem of the run>_sch20 pickle, written by its analyze script
or here); the gas centroid is in frames read after 2026-11-29 (sch20_analysis 'cen'); older caches give no l = 1.

    python3 cattaneo_06_modes_R0.py RUN_DIR [RUN_DIR ...] --figdir FIG_DIR
        RUN_DIR = .../output_06Exp_Cattaneo_HighPa or .../output_06Exp_Cattaneo_R0_4p46 (deck from the name,
        --deck RUN_DIR=DECK to override)
    python3 cattaneo_06_modes_R0.py --root /mmfs1/home/ttryon/flames/bin/tests/FlowMarmottant/MarmPaper
        (every output_06Exp_Cattaneo_HighPa / _R0_* directory under ROOT)
"""
import argparse
import glob
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import cattaneo_06_common as cc                       # noqa: E402
from sch20_analysis import _apply_rc, plt             # noqa: E402

FIG3G = os.path.join(_HERE, "cattaneo2025_fig3g.dat")
R_RES = 3.497                                          # um, their resonant radius line (Fig. 3g)
T_EXP_END = 10.43e-6                                   # s, end of the experimental record on the simulation axis
LMAX = 8


def _deck_for(run, overrides):
    if run in overrides:
        return overrides[run]
    stem = os.path.basename(os.path.normpath(run))
    stem = stem[len("output_"):] if stem.startswith("output_") else stem
    d = os.path.normpath(os.path.join(_HERE, "..", "input_" + stem))
    if not os.path.isfile(d):
        sys.exit("no deck for %s (expected %s; use --deck RUN=DECK)" % (run, d))
    return d, stem


def translation_amp(t, cen, R0, f=0.5e6):
    """Half-harmonic (f = 0.5 MHz) Fourier amplitude of the centroid displacement [m] (vector magnitude), from a least
    squares fit per component of  a cos + b sin (f)  +  cos + sin (2 f, the drive: breathing-driven motion)  +  a
    quadratic drift (the Bjerknes approach to the wall).  NaN when the samples span less than one period 1/f (the
    drift and the half harmonic cannot be told apart) or the centroid is missing (old caches)."""
    if cen is None or len(t) < 12 or not np.all(np.isfinite(cen)) or np.ptp(t) < 1.0 / f - 1e-12:
        return np.nan
    w = 2 * np.pi * f
    s = t - t.mean()
    M = np.stack([np.cos(w * t), np.sin(w * t), np.cos(2 * w * t), np.sin(2 * w * t), np.ones_like(t), s, s * s], 1)
    A = 0.0
    for k in range(cen.shape[1]):
        c = np.linalg.lstsq(M, cen[:, k] - cen[:, k].mean(), rcond=None)[0]
        A += c[0] ** 2 + c[1] ** 2
    return float(np.sqrt(A))


def run_modes(run, deck, stem, figdir, window, nproc):
    A = cc._sch20(deck, run, figdir, stem, nproc)
    A.verbose = True
    C = cc.load_case(deck, run)
    t = A.col("t")
    a = A.shape_modes()                                 # (nt, LMAX + 1)
    cen = np.array([f.get("cen", [np.nan] * 3) for f in A.frames], float)
    t1 = min(np.nanmax(t), T_EXP_END)
    m = (t <= t1 + 1e-12) & (t >= t1 - window * 1e-6) & np.all(np.isfinite(a[:, 2:]), 1)
    if m.sum() < 4:
        print("  [warn] %s: %d frames in the window" % (stem, m.sum()))
    rms = np.sqrt(np.nanmean(a[m] ** 2, 0)) if m.any() else np.full(LMAX + 1, np.nan)
    d = translation_amp(t[m], cen[m], C.R0) if m.any() else np.nan
    trans = d / (np.sqrt(3.0) * C.R0) if np.isfinite(d) else np.nan   # a_1 of a rigid shift by d
    amp = np.r_[np.nan, trans, rms[2:LMAX + 1]]          # index = l
    return dict(stem=stem, R0=C.R0 * 1e6, pa=C.pa, t0=float(t[m].min() * 1e6) if m.any() else np.nan, t1=t1 * 1e6,
                n=int(m.sum()), amp=amp, a1_shape=rms[1], d_trans=d * 1e6 if np.isfinite(d) else np.nan)


def dominant(amp, floor):
    v = np.where(np.isfinite(amp), amp, -1.0)
    l = int(np.argmax(v))
    return (l if v[l] >= floor else 0), float(v[l])


def figure(res, exp, out_stem, floor, formats):
    S = dict(cc.FIG)
    _apply_rc(S)
    W = cc.WIDTH
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(W, 4.6), gridspec_kw=dict(height_ratios=(1.15, 1.0), hspace=0.55))
    # (a) Fig. 3g
    ax.axvline(R_RES, color="0.45", lw=0.8, dashes=(4, 2), zorder=1)
    ax.text(R_RES - 0.08, 3.9, "Resonant radius", fontsize=S["label_size"], color="0.35", rotation=90, ha="right",
            va="center")
    ax.plot(exp[:, 0], exp[:, 1], "o", mfc="white", mec="0.45", mew=0.7, ms=3.6, label="Experiment (Fig. 3g)", zorder=2)
    Rs = np.array([r["R0"] for r in res])
    Ls = np.array([dominant(r["amp"], floor)[0] for r in res])
    sph = Ls == 0
    ax.plot(Rs[~sph], Ls[~sph], "s", color=S["c_vol"], ms=5.0, label="Num. dominant mode", zorder=4)
    if sph.any():
        ax.plot(Rs[sph], Ls[sph], "s", mfc="white", mec=S["c_vol"], ms=5.0, label="Num. spherical", zorder=4)
    ax.set_xlim(1, 9); ax.set_ylim(-0.4 if sph.any() else 0.5, 6.9)
    ax.set_yticks(range(0 if sph.any() else 1, 7))
    ax.set_xlabel(r"Equilibrium radius $R_0$  [µm]"); ax.set_ylabel(r"Shape mode $l$")
    ax.grid(True, color="0.9", lw=0.5); ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=S["legend_size"], **cc.LEG)
    ax.text(0.015, 0.955, "(a)", transform=ax.transAxes, ha="left", va="top", fontsize=S["label_size"])
    # (b) amplitudes
    o = np.argsort(Rs)
    Amat = np.array([res[i]["amp"][1:LMAX + 1] for i in o]).T          # rows l = 1..LMAX
    im = bx.imshow(Amat, origin="lower", aspect="auto", cmap="Purples", extent=(-0.5, len(o) - 0.5, 0.5, LMAX + 0.5),
                   vmin=0.0, vmax=max(np.nanmax(Amat), floor) if np.isfinite(Amat).any() else 1.0)
    for j, i in enumerate(o):
        l = Ls[i]
        if l > 0:
            bx.plot(j, l, "s", mfc="none", mec="#D4A017", mew=1.2, ms=7)
    bx.set_xticks(range(len(o))); bx.set_xticklabels(["%.2f" % Rs[i] for i in o], rotation=45, ha="right")
    bx.set_yticks(range(1, LMAX + 1))
    bx.set_xlabel(r"$R_0$  [µm]"); bx.set_ylabel(r"$l$")
    cb = fig.colorbar(im, ax=bx, pad=0.02, fraction=0.06)
    cb.set_label(r"Amplitude $a_l$", fontsize=S["label_size"]); cb.ax.tick_params(labelsize=S["tick_size"])
    cb.outline.set_linewidth(S["axes_width"])
    bx.text(-0.16, 1.04, "(b)", transform=bx.transAxes, ha="left", va="bottom", fontsize=S["label_size"])
    pa = sorted({round(r["pa"] / 1e3) for r in res})
    fig.suptitle("Cattaneo et al. (2025) Fig. 3g, %s kPa Comparison" % "/".join("%d" % p for p in pa),
                 fontsize=S["title_size"], y=0.995)
    for f in formats:
        fig.savefig(out_stem + "." + f, dpi=S["dpi"], bbox_inches="tight", pad_inches=S["pad_inches"])
    plt.close(fig)
    print("  wrote %s.{%s}" % (out_stem, ",".join(formats)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run (plotfile) directories")
    ap.add_argument("--root", default=None, help="take every output_06Exp_Cattaneo_HighPa / _R0_* directory under ROOT")
    ap.add_argument("--deck", action="append", default=[], metavar="RUN=DECK", help="deck for a run (default from the name)")
    ap.add_argument("--figdir", default=os.path.join(_HERE, "Images"))
    ap.add_argument("--stem", default="06Exp_modes_R0")
    ap.add_argument("--window", type=float, default=3.0, help="averaging window [us] at the end of each run (default 3)")
    ap.add_argument("--floor", type=float, default=0.01, help="amplitude below which a run counts as spherical")
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--formats", default=None)
    a = ap.parse_args()
    runs = list(a.runs)
    if a.root:
        runs += sorted(glob.glob(os.path.join(a.root, "output_06Exp_Cattaneo_HighPa")) +
                       glob.glob(os.path.join(a.root, "output_06Exp_Cattaneo_R0_*")))
    if not runs:
        ap.error("no runs (give RUN_DIRs or --root)")
    ov = {}
    for s in a.deck:
        r, d = s.split("=", 1)
        ov[r] = (d, os.path.basename(os.path.normpath(r)).replace("output_", ""))
    os.makedirs(a.figdir, exist_ok=True)
    res = []
    for r in runs:
        deck, stem = _deck_for(r, ov)
        print("  run %s  (deck %s)" % (r, os.path.basename(deck)))
        res.append(run_modes(r, deck, stem, a.figdir, a.window, a.nproc))
    exp = np.loadtxt(FIG3G)
    out = os.path.join(a.figdir, a.stem)
    with open(out + ".dat", "w") as f:
        f.write("# 06Exp shape modes against R0 (cattaneo_06_modes_R0.py); amplitudes time-RMS over [t0, t1] us (sim time)\n"
                "# l=1: half-harmonic centroid translation d / (sqrt(3) R0) (= a_1 of a rigid shift); l>=2: a_l of the eta=0.5 surface\n")
        f.write("# %-26s %6s %4s %7s %7s %3s %8s %8s " % ("run", "R0_um", "l", "t0", "t1", "n", "d1_um", "a1shape")
                + " ".join("%8s" % ("a%d" % l) for l in range(1, LMAX + 1)) + "\n")
        for r in sorted(res, key=lambda r: r["R0"]):
            l, v = dominant(r["amp"], a.floor)
            f.write("  %-26s %6.2f %4d %7.3f %7.3f %3d %8.4f %8.4f " % (r["stem"], r["R0"], l, r["t0"], r["t1"], r["n"],
                                                                     r["d_trans"], r["a1_shape"])
                    + " ".join("%8.4f" % x for x in r["amp"][1:]) + "\n")
            print("  R0 %5.2f um: dominant l = %d (amplitude %.4f), translation %.3f um, window %.2f .. %.2f us (%d frames)"
                  % (r["R0"], l, v, r["d_trans"], r["t0"], r["t1"], r["n"]))
    print("  wrote", out + ".dat")
    figure(res, exp, out, a.floor, a.formats.split(",") if a.formats else list(cc.FIG["formats"]))


if __name__ == "__main__":
    main()
