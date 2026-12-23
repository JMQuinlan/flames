#!/usr/bin/env python3
"""T1-a: standing shear wave in a Kelvin-Voigt tissue strip (tests/FlowTissue/input_T1a_ShearWave).  [2026-12-16]

  python3 t1a_shear_check.py <run_dir> [<run_dir> ...] [--csv out.csv]

The modal amplitude a(t) = 2/N sum v_y sin(k x) obeys  a'' + 2 gamma a' + w0^2 a = 0  (Kelvin-Voigt,
gamma = mu k^2/(2 rho), w0^2 = G k^2/rho), a(0) = V, a'(0) = -2 gamma V (no initial strain).  Fitted gamma, w0 give
    mu_eff = 2 rho gamma / k^2,     G_eff = rho w0^2 / k^2.
Reads G, mu, L, N from the run's input + log ("args:" line written by t1a_run.sh).
"""
import os, sys, glob, re
import numpy as np
from scipy.optimize import least_squares
import yt
yt.funcs.mylog.setLevel(40)
RHO = 1060.0


def mode(t, A, g, w02):
    s = np.sqrt(complex(g * g - w02))
    s1, s2 = -g + s, -g - s
    if abs(s1 - s2) < 1e-9 * abs(g + 1e-30):
        return A * np.exp(-g * t) * (1 - g * t)
    return np.real(A * (s1 * np.exp(s1 * t) - s2 * np.exp(s2 * t)) / (s1 - s2))


def series(d):
    T = []
    for pf in sorted(glob.glob(os.path.join(d, "plt", "*cell"))):
        ds = yt.load(pf)
        cg = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)
        n = ds.domain_dimensions[0]
        L = float(ds.domain_right_edge[0] - ds.domain_left_edge[0])
        x = (np.arange(n) + 0.5) * L / n
        vy = np.asarray(cg[("boxlib", "velocityy")]).mean(axis=1)[:, 0]
        T.append((float(ds.current_time), 2.0 / n * np.sum(vy * np.sin(2 * np.pi * x / L)), L, n))
    T = np.array(T)
    return T[np.argsort(T[:, 0])]


def density(d):
    pf = sorted(glob.glob(os.path.join(d, "plt", "*cell")))[0]
    ds = yt.load(pf)
    return float(np.mean(ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)[("boxlib", "density")]))


def fit(d):
    RHO = density(d)
    T = series(d)
    t, a, L, n = T[:, 0], T[:, 1], T[0, 2], int(T[0, 3])
    k = 2 * np.pi / L
    args = open(os.path.join(d, "log")).read()
    m = re.search(r"G=(\S+) mu=(\S+)", args)
    G, mu = float(m.group(1)), float(m.group(2))
    w02 = G * k * k / RHO
    g0 = mu * k * k / (2 * RHO) + 1e3
    r = least_squares(lambda p: (mode(t, p[0], p[1], p[2]) - a) / a[0], x0=(a[0], g0, max(w02, 1.0)),
                      bounds=([0, 0, 0], [np.inf, np.inf, np.inf]), x_scale=(a[0], g0, max(w02, 1.0)))
    A, g, w2 = r.x
    return dict(dir=d, N=n, dx=L / n, L=L, G=G, mu=mu, gamma=g, w02=w2, mu_eff=2 * RHO * g / k ** 2,
                G_eff=RHO * w2 / k ** 2, rms=np.sqrt(np.mean(r.fun ** 2)), t=t, a=a, A=A)


if __name__ == "__main__":
    dirs = [x for x in sys.argv[1:] if not x.startswith("--")]
    csv = sys.argv[sys.argv.index("--csv") + 1] if "--csv" in sys.argv else None
    rows = []
    for d in dirs:
        if d == csv: continue
        f = fit(d); rows.append(f)
        print(f"{os.path.basename(d):18s} N={f['N']:4d} dx={f['dx']*1e6:5.2f}um G={f['G']:.3g} mu={f['mu']:.3g}  "
              f"mu_eff={f['mu_eff']:.4g} Pa s  G_eff={f['G_eff']:.4g} Pa  fit rms={f['rms']:.2e}")
    if csv:
        with open(csv, "w") as fo:
            fo.write("run,N,dx_m,G,mu,mu_eff,G_eff,fit_rms\n")
            for f in rows:
                fo.write(f"{os.path.basename(f['dir'])},{f['N']},{f['dx']:.4g},{f['G']:.4g},{f['mu']:.4g},{f['mu_eff']:.5g},{f['G_eff']:.5g},{f['rms']:.3g}\n")
