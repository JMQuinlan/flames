#!/usr/bin/env python3
"""[2026-12-23] T4: large-amplitude bubble release in neo-Hookean / Favrie tissue (3D radial slab) vs Keller-Miksis
with the SAME constitutive law's exact elastic stress integral (bench/rp_tissue.py), and T5: damage-front extent vs
the incompressible kinematics of Mancia et al. 2019 (Eq. 11): r0_D^3 = (Rmax^3 - R0^3) / (exp(1.5 eps_u) - 1).
usage: t4_check.py <run_dir> ... [--csv out.csv] [--npz out.npz]"""
import os, sys, glob, re, json
import numpy as np, yt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rp_tissue as rp
yt.set_log_level(50)
R0, RHO, C, KAP, P0 = 10e-6, 1060.0, 1580.0, 1.4, 1.0e5

def series(d, want_dmg=False):
    out = []
    for pf in sorted(glob.glob(os.path.join(d, "plt", "*cell")), key=lambda s: int(re.findall(r"(\d+)cell", s)[0])):
        ds = yt.load(pf); ds.force_periodicity()
        dx = float(ds.domain_width[0] / ds.domain_dimensions[0])
        cg = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)
        e = np.asarray(cg[("boxlib", "eta")])[:, 0, 0]
        R = np.sum(1.0 - np.clip(e, 0, 1)) * dx
        row = [float(ds.current_time), R]
        if want_dmg:
            dd = np.asarray(cg[("boxlib", "damage_d")])[:, 0, 0]
            x = (np.arange(len(dd)) + 0.5) * dx
            ii = np.where(dd > 0.5)[0]
            row.append(x[ii[-1]] + 0.5 * dx if len(ii) else 0.0)
        out.append(row)
    return np.array(out)

def params(d):
    s = open(os.path.join(d, "log")).read()
    m = re.search(r"law=(\d) G=(\S+) PB=(\S+)", s); law, G, PB = int(m.group(1)), float(m.group(2)), float(m.group(3))
    e = re.search(r"elastic.damage.strain0=(\S+)", s)
    return law, G, PB, (float(e.group(1)) if e else None)

if __name__ == "__main__":
    dirs = [a for a in sys.argv[1:] if not a.startswith("--") and os.path.isdir(a)]
    rows, store = [], {}
    for d in dirs:
        law, G, PB, eps = params(d); tag = os.path.basename(d)
        T = series(d, want_dmg=eps is not None)
        t, R = T[:, 0], T[:, 1]
        name = "neoHooke" if law == 1 else "favrie"
        o = rp.run(R0=R0, f=1e6, pa=0.0, ncyc=0, medium=dict(G=G, mu=0.0), law=name if G > 0 else "none", kappa=KAP, p0=P0,
                   sigma=0.0, pv=0.0, rho=RHO, c=C, pb0=PB, tend=t[-1], nout=2000)
        Rk = np.interp(t, o["t"], o["R"])
        i, ik = np.argmax(R), np.argmax(o["R"])
        r = dict(run=tag, law=law, G=G, PB=PB, Rmax_num=R[i] / R0, Rmax_KM=o["R"][ik] / R0,
                 Rmax_err_pct=100 * (R[i] / o["R"][ik] - 1), tmax_num_us=t[i] * 1e6, tmax_KM_us=o["t"][ik] * 1e6,
                 L2_pct=100 * np.sqrt(np.mean((R - Rk) ** 2)) / np.sqrt(np.mean(Rk ** 2)))
        # the other law's KM for contrast
        if G > 0:
            oo = rp.run(R0=R0, f=1e6, pa=0.0, ncyc=0, medium=dict(G=G, mu=0.0), law="favrie" if law == 1 else "neoHooke", kappa=KAP,
                        p0=P0, sigma=0.0, pv=0.0, rho=RHO, c=C, pb0=PB, tend=t[-1], nout=2000)
            r["Rmax_KM_otherlaw"] = oo["R"].max() / R0
        else:
            oo = None
        if eps is not None:
            rD = T[:, 2]; Rm = R[i]
            r0D_num = np.cbrt(np.maximum(rD[-1] ** 3 - R[-1] ** 3 + R0 ** 3, 0.0))
            r0D_ex = np.cbrt((Rm ** 3 - R0 ** 3) / (np.exp(1.5 * eps) - 1.0))
            r.update(eps_u=eps, r0D_num_um=r0D_num * 1e6, r0D_exact_um=r0D_ex * 1e6, r0D_err_pct=100 * (r0D_num / r0D_ex - 1),
                     rD_at_Rmax_um=rD[i] * 1e6)
        rows.append(r); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))
        store[tag] = dict(t=t, R=R, tk=o["t"], Rk=o["R"], to=(oo["t"] if oo else None), Ro=(oo["R"] if oo else None),
                          rD=(T[:, 2] if eps is not None else None), meta=r)
    if "--csv" in sys.argv:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        with open(sys.argv[sys.argv.index("--csv") + 1], "w") as fo:
            fo.write(",".join(keys) + "\n")
            for r in rows: fo.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
    if "--npz" in sys.argv:
        np.save(sys.argv[sys.argv.index("--npz") + 1], store, allow_pickle=True)
