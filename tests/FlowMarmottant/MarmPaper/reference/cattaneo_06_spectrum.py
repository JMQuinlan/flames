#!/usr/bin/env python3
"""
cattaneo_06_spectrum -- frequency content of the bubble radius for the MarmPaper 06 runs (hook of cattaneo_06exp.post).

  <stem>_spectrum          amplitude spectrum |R/R0| against f/f_d (f_d = 1 MHz) over one common driven window
                           (paper time, --spec-window, default 3-12 us, cut to the shortest record): experiment
                           (Fig. 2a Source Data, every 100 ns), simulation (R_vol from thermo.dat, ~1 ns) and the
                           Cattaneo et al. model.  Major grid at the harmonics, dashed minor grid at the sub-/ultra-
                           harmonics (n + 1/2), tick marks every quarter harmonic.
  <stem>_spectrum_heatmap  simulation spectra resolved in time (Hann window of 3 drive cycles centred on every
                           experiment frame time), log10|R/R0| in colour, decade contours (grey-scale key).
  <stem>_spectrum_wire     the same as a 3-D wireframe coloured by time.
  <stem>_spectrum_surface  the same as a 3-D solid surface coloured by amplitude.
  All one JASA column wide, Computer Modern text (the paper's font).  |R/R0| at n f_d/2 is printed for every signal.

Method (all signals the same): R/R0 on a uniform grid at the record's own spacing (no decimation of the 1 ns
simulation record, so collapse spikes cannot alias), linear detrend over the window, Hann window, zero padding (x16,
smooth curve only -- the resolution is 1/T of the window), amplitude calibrated so a sinusoid of relative amplitude a
gives a peak of height a (2 |X| / sum w).
"""
import os

import numpy as np
import matplotlib

import cattaneo_06_common as cc
from sch20_analysis import _apply_rc, plt

FD = cc.F_DRIVE
SPEC = dict(fmax=4.0, pad=16, marks=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5))
_FRAC = {0.5: r"$\frac{1}{2}$", 1.0: "1", 1.5: r"$\frac{3}{2}$", 2.0: "2", 2.5: r"$\frac{5}{2}$", 3.0: "3",
         3.5: r"$\frac{7}{2}$"}


def _uniform(t, R, t0, t1):
    """R on a uniform grid inside [t0, t1] at the record's median spacing."""
    m = np.isfinite(t) & np.isfinite(R)
    t, R = np.asarray(t)[m], np.asarray(R)[m]
    o = np.argsort(t); t, R = t[o], R[o]
    dt = float(np.median(np.diff(t)))
    # the grid starts on the record's first sample inside the window: a grid offset from the samples would
    # interpolate linearly between them and damp a component at f by cos(pi f dt) (-19 % at 5 samples per period)
    s0 = t[np.searchsorted(t, t0 - 1e-6 * dt)] if t0 > t[0] else t[0]
    n = int(np.floor((min(t1, t[-1]) - s0) / dt + 1e-9)) + 1
    tu = s0 + dt * np.arange(n)
    return tu, np.interp(tu, t, R), dt


def amplitude_spectrum(t, x, pad=None):
    """(f [Hz], amplitude) of x(t) (uniform t): linear detrend, Hann, zero pad, 2|X|/sum(w)."""
    pad = pad or SPEC["pad"]
    dt = t[1] - t[0]
    x = x - np.polyval(np.polyfit(t, x, 1), t)
    w = np.hanning(len(x))
    nfft = int(2 ** np.ceil(np.log2(len(x) * pad)))
    X = np.fft.rfft(x * w, nfft)
    return np.fft.rfftfreq(nfft, dt), 2.0 * np.abs(X) / w.sum()


def _peak_at(f, a, fr, half=0.1):
    m = np.abs(f / FD - fr) <= half
    return float(a[m].max()) if m.any() else np.nan


def _signals(a, C, plotdir, case_tag):
    """[(label, t_sim [s], R/R0, style)] of the experiment, the simulation and the Cattaneo model."""
    ss = getattr(a, "sim_shift", 0.0) * 1e-6
    out = []
    te, Re = cc.load_experiment(case_tag, a.exp_shift)
    if len(te):
        out.append(("Experiment", te, Re / C.R0, dict(color=cc.FIG["c_exp"], ls="--", lw=1.0, marker="o", ms=2.6,
                                                         mfc="white", mew=0.8, dashes=(3.0, 1.6))))
    th = cc.thermo_radius(plotdir, C.R0, "full")
    if th is not None:
        out.append((r"Num. $R_\mathrm{vol}$", th[0] + ss, th[1] / C.R0,
                    dict(color=cc.FIG["c_vol"], ls="-", lw=1.2)))
    t_end = max(o[1][-1] for o in out) + 0.5e-6 if out else 12e-6
    tc, Rc = cc.solve_cattaneo(C.pa, cc.Envelope(), t_end, P=dict(R0=C.R0))
    out.append(("Cattaneo model", tc, Rc / C.R0, dict(color=cc.FIG["c_catt"], ls="-.", lw=1.0)))
    return out


STYLE = dict(width=3.125, label=10, tick=9, legend=8.5,             # one JASA column, pt
             spec_height=2.45, heat_height=2.45, d3_height=2.9, decades_spec=3.0, decades_map=3.0,
             win_cycles=3.0, cmap_amp="viridis", cmap_time="plasma", wire_df=0.05, wire_fcol=0.25,
             elev=26, azim=-58,
             sim=dict(color="#4B2C7F", ls="-", lw=1.3),
             exp=dict(color="#CB181D", ls="--", lw=1.0, dashes=(3.2, 1.6), marker="o", ms=3.0, mfc="white", mew=0.8),
             mod=dict(color="k", ls="-.", lw=1.0))
ZLAB = r"$\log_{10}|R/R_0|$"


def _rc():
    """Computer Modern text and maths (the paper's font), column-width sizes."""
    return {"font.size": STYLE["tick"], "axes.labelsize": STYLE["label"], "xtick.labelsize": STYLE["tick"],
            "ytick.labelsize": STYLE["tick"], "legend.fontsize": STYLE["legend"], "axes.linewidth": 0.6,
            "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True, "xtick.major.size": 3,
            "ytick.major.size": 3, "ytick.minor.size": 1.5, "pdf.fonttype": 42, "ps.fonttype": 42,
            "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True, "axes.unicode_minus": False}


def _save(fig, stem, fmts, pad=0.03):
    for fmt in fmts:
        fig.savefig(stem + "." + fmt, dpi=300, bbox_inches="tight", pad_inches=pad)
    plt.close(fig)
    print("  wrote %s.{%s}" % (stem, ",".join(fmts)))


def _zlabel_beside(fig, ax, s, size, gap=24.0):
    """z-axis label beside the z axis (mplot3d places its own too far out at column width and reports wrong
    tick-label extents): project the four vertical box edges, take the rightmost (where the z ticks are drawn) and
    put a rotated label gap pt to its right, centred in height."""
    from mpl_toolkits.mplot3d import proj3d
    fig.canvas.draw()
    (x0, x1), (y0, y1), (z0, z1) = ax.get_xlim(), ax.get_ylim(), sorted(ax.get_zlim())
    best = None
    for X in (x0, x1):
        for Y in (y0, y1):
            p = [ax.transData.transform(proj3d.proj_transform(X, Y, Z, ax.get_proj())[:2]) for Z in (z0, z1)]
            xm = 0.5 * (p[0][0] + p[1][0])
            if best is None or xm > best[0]:
                best = (xm, 0.5 * (p[0][1] + p[1][1]))
    fx, fy = fig.transFigure.inverted().transform((best[0] + gap * fig.dpi / 72.0, best[1]))
    fig.text(fx, fy, s, rotation=90, ha="left", va="center", fontsize=size)


def _spectrum_figure(sig, t0, t1, stem, fmts):
    """Amplitude spectra of experiment, simulation and model over one window, harmonic grid (major: harmonics,
    minor dashed: sub-/ultraharmonics), quarter-harmonic ticks."""
    from matplotlib.ticker import MultipleLocator
    key = {"Experiment": "exp", "Cattaneo model": "mod"}
    name = {"exp": "Experiment", "mod": "Cattaneo model", "sim": "Simulation"}
    fig, ax = plt.subplots(figsize=(STYLE["width"], STYLE["spec_height"]))
    amax = 0.0; rows = []
    for lab, t, x, sst in sig:
        k = key.get(lab, "sim"); st = dict(STYLE[k]); nm = name[k]
        if sst and "_name" in sst:            # caller's own legend name and style (07Exp); else the 06 set
            st.update({q: v for q, v in sst.items() if q != "_name"}); nm = sst["_name"]
        tu, xu, dt = _uniform(t, x, t0, t1)
        f, A = amplitude_spectrum(tu, xu)
        m = f / FD <= SPEC["fmax"] + 1e-9
        if st.get("marker"):      # markers only at the harmonic peaks (grey-scale key)
            st["markevery"] = [int(np.argmax(np.where(np.abs(f[m] / FD - h) <= 0.1, A[m], -1))) for h in (1, 2, 3)]
        ax.semilogy(f[m] / FD, A[m], label=nm, **st)
        amax = max(amax, A[m][f[m] > 0.2 * FD].max())
        rows.append((nm, [_peak_at(f, A, fr) for fr in SPEC["marks"]], dt))
    ax.xaxis.set_major_locator(MultipleLocator(1.0)); ax.xaxis.set_minor_locator(MultipleLocator(0.25))
    ax.tick_params(axis="x", which="minor", length=1.8)
    ax.grid(True, axis="x", which="major", color="0.72", lw=0.7, ls="-", zorder=0)
    for h in np.arange(0.5, SPEC["fmax"], 1.0):
        ax.axvline(h, color="0.80", lw=0.5, ls=(0, (2.0, 1.5)), zorder=0)
    ax.set_xlim(0.0, SPEC["fmax"]); ax.set_ylim(amax * 10 ** -STYLE["decades_spec"], amax * 3)
    ax.set_xlabel(r"Frequency, $f/f_\mathrm{d}$"); ax.set_ylabel(r"$|R/R_0|$")
    top = ax.secondary_xaxis("top"); top.set_ticks(list(SPEC["marks"]))
    top.set_xticklabels([_FRAC[m] for m in SPEC["marks"]]); top.tick_params(length=2, pad=1)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="none", handlelength=2.2,
              borderaxespad=0.3, labelspacing=0.25)
    _save(fig, stem, fmts, pad=0.02)
    return rows


def _stft_at(t, x, centres, win):
    """Short-time amplitude spectra centred on `centres` (here: the experiment frame times)."""
    tu, xu, dt = _uniform(t, x, t[0], t[-1])
    nw = int(round(win / dt)); S = []
    for c in centres:
        i0 = int(round((c - win / 2 - tu[0]) / dt))
        f, A = amplitude_spectrum(tu[i0:i0 + nw], xu[i0:i0 + nw], pad=8); S.append(A)
    return f, np.array(S)


def _time_figures(ts, xs, te, toff, t0, stem, fmts):
    """Simulation short-time spectra centred on the experiment frame times: 2-D heatmap, 3-D wireframe (coloured by
    time), 3-D surface (coloured by amplitude)."""
    from matplotlib.ticker import MultipleLocator
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    W = STYLE["win_cycles"] / FD
    cen = te[(te - W / 2 >= max(ts[0], t0 - W / 2)) & (te + W / 2 <= ts[-1])]
    if len(cen) < 3:
        print("  [spectrum] fewer than 3 full %g-cycle windows in the simulation record, time figures skipped"
              % STYLE["win_cycles"]); return
    f, S = _stft_at(ts, xs, cen, W)
    m = f / FD <= SPEC["fmax"]; f = f[m] / FD
    L = np.log10(np.maximum(S[:, m], 1e-30)); hi = L[:, f > 0.2].max(); lo = hi - STYLE["decades_map"]
    L = np.clip(L, lo, None); T = cen * 1e6 + toff
    print("  [spectrum] time-resolved: %d spectra at the experiment frame times, %.2f-%.2f us, %g-cycle Hann window"
          % (len(T), T[0], T[-1], STYLE["win_cycles"]))

    # ---- 2-D heatmap
    fig, ax = plt.subplots(figsize=(STYLE["width"], STYLE["heat_height"]))
    im = ax.pcolormesh(T, f, L.T, shading="gouraud", cmap=STYLE["cmap_amp"], vmin=lo, vmax=hi, rasterized=True)
    lev = list(range(int(np.ceil(lo)), int(np.floor(hi)) + 1))          # whole decades: grey-scale key
    ax.contour(T, f, L.T, levels=lev, colors="k", linewidths=0.45, alpha=0.7)
    for h in np.arange(1, SPEC["fmax"] + 0.01):
        ax.axhline(h, color="white", lw=0.6, alpha=0.75)
    for h in np.arange(0.5, SPEC["fmax"], 1.0):
        ax.axhline(h, color="white", lw=0.45, alpha=0.6, ls=(0, (2.0, 1.5)))
    ax.set_ylim(0, SPEC["fmax"]); ax.set_xlim(T[0], T[-1])
    ax.yaxis.set_major_locator(MultipleLocator(1)); ax.yaxis.set_minor_locator(MultipleLocator(0.25))
    ax.set_ylabel(r"$f/f_\mathrm{d}$"); ax.set_xlabel(r"Time ($\mu$s)")
    cb = fig.colorbar(im, ax=ax, pad=0.03, fraction=0.06); cb.set_label(ZLAB, labelpad=2)
    cb.ax.tick_params(labelsize=STYLE["tick"] - 1, length=2)
    for k in lev:
        cb.ax.axhline(k, color="k", lw=0.6)
    _save(fig, stem + "_heatmap", fmts)

    def axes3d():
        fig = plt.figure(figsize=(STYLE["width"], STYLE["d3_height"]))
        ax = fig.add_axes([0, 0, 0.9, 1], projection="3d")
        ax.set_xlim(0, SPEC["fmax"]); ax.set_ylim(T[0], T[-1]); ax.set_zlim(lo, hi + 0.05)
        ax.set_xlabel(r"$f/f_\mathrm{d}$", labelpad=-6); ax.set_ylabel(r"Time ($\mu$s)", labelpad=-4)
        ax.set_zlabel(""); ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_zticks([k for k in range(int(np.ceil(lo)), int(np.floor(hi)) + 1)])
        ax.tick_params(pad=-3, labelsize=STYLE["tick"] - 1)
        ax.view_init(elev=STYLE["elev"], azim=STYLE["azim"]); ax.set_box_aspect((1.3, 1.7, 0.75))
        for p in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            p.set_facecolor((1, 1, 1, 0)); p.set_edgecolor("0.8")
        return fig, ax

    # ---- 3-D wireframe, coloured by time
    fig, ax = axes3d()
    fw = np.arange(0, SPEC["fmax"] + 1e-9, STYLE["wire_df"])
    Lw = np.array([np.interp(fw, f, row) for row in L])
    cmt = plt.get_cmap(STYLE["cmap_time"]); tn = (T - T[0]) / (T[-1] - T[0])
    segs, cols = [], []
    for i in range(len(T)):                                               # one line along f per experiment frame
        p = np.c_[fw, np.full_like(fw, T[i]), Lw[i]]
        segs += list(zip(p[:-1], p[1:])); cols += [cmt(0.9 * tn[i])] * (len(fw) - 1)
    step = int(round(STYLE["wire_fcol"] / STYLE["wire_df"]))
    for j in range(0, len(fw), step):                                     # lines along time, every quarter harmonic
        p = np.c_[np.full_like(T, fw[j]), T, Lw[:, j]]
        segs += list(zip(p[:-1], p[1:])); cols += [cmt(0.9 * 0.5 * (tn[k] + tn[k + 1])) for k in range(len(T) - 1)]
    ax.add_collection3d(Line3DCollection(segs, colors=cols, linewidths=0.45))
    sm = plt.cm.ScalarMappable(cmap=matplotlib.colors.ListedColormap(cmt(np.linspace(0, 0.9, 256))),
                               norm=plt.Normalize(T[0], T[-1]))
    cb = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.24, aspect=16); cb.set_label(r"Time ($\mu$s)", labelpad=2)
    cb.ax.tick_params(labelsize=STYLE["tick"] - 1, length=2)
    _zlabel_beside(fig, ax, ZLAB, STYLE["label"])
    _save(fig, stem + "_wire", fmts, pad=0.04)

    # ---- 3-D solid surface, coloured by amplitude
    fig, ax = axes3d()
    F, TT = np.meshgrid(f, T)
    ax.plot_surface(F, TT, L, cmap=STYLE["cmap_amp"], vmin=lo, vmax=hi, rstride=1, cstride=2, linewidth=0,
                    antialiased=False, shade=False, rasterized=True)
    sm = plt.cm.ScalarMappable(cmap=STYLE["cmap_amp"], norm=plt.Normalize(lo, hi))
    cb = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.24, aspect=18)    # colour = z: the z label names it
    cb.ax.tick_params(labelsize=STYLE["tick"] - 1, length=2)
    _zlabel_beside(fig, ax, ZLAB, STYLE["label"])
    _save(fig, stem + "_surface", fmts, pad=0.04)


def spectrum_figures(a, C, plotdir, figdir, case_tag, signals=None, fd=None):
    """<stem>_spectrum, <stem>_spectrum_heatmap, <stem>_spectrum_wire, <stem>_spectrum_surface (EPS + PNG by default).
    signals: [(label, t_sim [s], R/R0, style)] in place of the 06 set (experiment first if any, then the simulation);
    fd: drive frequency [Hz] (f_d of every axis; default cc.F_DRIVE)."""
    global FD
    FD = fd or cc.F_DRIVE
    fmts = a.formats.split(",") if a.formats else list(cc.FIG["formats"])
    toff = -a.exp_shift                                          # paper t [us] = t_sim [us] + toff
    w0, w1 = (x - toff for x in a.spec_window)                   # window on the simulation axis [us]
    with plt.rc_context(_rc()):
        sig = signals if signals is not None else _signals(a, C, plotdir, case_tag)
        t1 = min(min(s[1][-1] for s in sig), w1 * 1e-6)          # common window: cut to the shortest record
        t0 = w0 * 1e-6
        if t1 - t0 < 3.0 / FD:
            print("  [spectrum] common window %.2f-%.2f us is under 3 drive cycles, skipped" % (t0 * 1e6, t1 * 1e6))
            return
        print("  [spectrum] window paper t = %.2f .. %.2f us (%.1f drive cycles; resolution %.3f f_d)"
              % (t0 * 1e6 + toff, t1 * 1e6 + toff, (t1 - t0) * FD, 1.0 / ((t1 - t0) * FD)))
        stem = os.path.join(figdir, a.stem + "_spectrum")
        rows = _spectrum_figure(sig, t0, t1, stem, fmts)
        print("  [spectrum] |R/R0| at n f_d/2 (peak within +-0.1 f_d):")
        print("    %-16s " % "f/f_d" + " ".join("%8s" % ("%g" % m) for m in SPEC["marks"]))
        for lab, v, dt in rows:
            print("    %-16s " % lab + " ".join("%8.2e" % x for x in v) + "   (record dt %g ns)" % (dt * 1e9))
        d = {s[0]: s for s in sig}
        sim = [s for s in sig if s[0] not in ("Experiment", "Cattaneo model")]
        if sim and "Experiment" in d:
            _time_figures(sim[0][1], sim[0][2], d["Experiment"][1], toff, t0, stem, fmts)


def add_args(g):
    g.add_argument("--no-spectrum", action="store_true", help="skip the R(t) spectrum and spectrogram figures")
    g.add_argument("--spec-window", type=float, nargs=2, default=(3.0, 12.0), metavar=("T0", "T1"),
                   help="analysis window on the paper time axis [us] (default 3 12; cut to the shortest record)")
