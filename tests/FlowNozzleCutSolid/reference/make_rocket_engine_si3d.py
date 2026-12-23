#!/usr/bin/env python3
"""[2026-12-22] THE 3-D ROUND rocket-engine deck (defaults = input_Rocket_Engine_3D: 2 m x 0.533 m x 0.533 m quarter,
2.083 mm finest, 4 AMR levels, max_grid_size 16, 4 nodes) in SI units (quarter domain y >= 0, z >= 0, symmetry on ylo / zlo),
plus a Slurm job file.  Same engine as input_Rocket_Engine_SI (make_rocket_engine_si.py) but axisymmetric:

    python3 tests/FlowNozzleCutSolid/reference/make_rocket_engine_si3d.py [--ht 12] [--nodes 8] [--stop 0.02] ...

Design (quasi-1-D, the same p0 40 atm / T0 3300 K / R 378 / gamma 1.2 / 5 cm throat DIAMETER / p_e = 1.3 p_a): the
flow relations are those of the planar design (rocket_design.py); only the geometry changes, A ~ r^2:
  throat radius rt; chamber rc = rt sqrt(CR) (CR = chamber/throat AREA, default 3 = same chamber Mach 0.20 as 2-D);
  exit re = rt sqrt(Ae/A*); cosine contours with max wall angles 30 deg (converging) / 18 deg (diverging), exit angle 0;
  mass flow = choked flux x pi rt^2, ideal thrust = mdot u_e + (p_e - p_a) pi re^2;
  fully expanded jet radius rj = rt sqrt(A_j/A*); shock-cell length (Prandtl-Pack, round jet, as quoted in
  rocket_design.py): L_s ~ 1.31 D_j sqrt(M_j^2 - 1).
Walls: CutSolid level set phi from the signed distance to the wall of revolution, r = sqrt(y^2 + z^2).  Injector:
CIRCULAR NSCBC patch (nscbc.xlo.patch.radius = rc, new 2026-12-22) with the Rayleigh fresh state; flame holder box
x = 10..60 cells (covers the quarter chamber; outside the chamber there is no Fuel to burn).  Right-face sponge as
the 2-D run settled on: whole face, relax_u = 2 (inflow-only velocity damping), relax_Y = 0.
NOT RUN YET in 3-D: the deck is the 2-D settings carried over; gate it with --box short on a few nodes first.
"""
import argparse, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rocket_design as RD

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--p0-atm", type=float, default=40.0); ap.add_argument("--T0", type=float, default=3300.0)
ap.add_argument("--Tf", type=float, default=300.0); ap.add_argument("--Ta", type=float, default=300.0)
ap.add_argument("--pa", type=float, default=101325.0); ap.add_argument("--R", type=float, default=378.0)
ap.add_argument("--gamma", type=float, default=1.2)
ap.add_argument("--throat", type=float, default=0.05, help="throat DIAMETER (m)")
ap.add_argument("--ht", type=float, default=12.0, help="throat RADIUS in cells")
ap.add_argument("--pe", type=float, default=1.3); ap.add_argument("--cr", type=float, default=3.0, help="chamber/throat AREA ratio")
ap.add_argument("--Lc", type=float, default=None, help="chamber length (cells; default 6 rt = 0.15 m)")
ap.add_argument("--theta-div", type=float, default=18.0); ap.add_argument("--theta-cv", type=float, default=30.0)
ap.add_argument("--cells", type=float, default=2.5, help="shock cells in the box")
ap.add_argument("--rmax", type=float, default=256.0, help="box half-width in y and z (cells)")
ap.add_argument("--xmax", type=float, default=960.0)
ap.add_argument("--box", default="full", choices=("full", "short"))
ap.add_argument("--stop", type=float, default=0.02); ap.add_argument("--plot-dt", type=float, default=2.5e-4)
ap.add_argument("--hold", type=float, nargs=2, default=None, help="flame-holder x range (cells; default (10, 60) x rt/12)"); ap.add_argument("--tau-hold", type=float, default=15.0)
ap.add_argument("--nodes", type=int, default=4); ap.add_argument("--ntasks-per-node", type=int, default=128)
ap.add_argument("--walltime", default="500:00:00")
ap.add_argument("--repo", default="/home/ttryon/flames", help="flames checkout on the cluster")
ap.add_argument("--outdir", default=None, help="run directory on the cluster (default FLAMES_out/<deck name>)")
ap.add_argument("--out", default=None)
ap.add_argument("--max-level", type=int, default=4, help="AMR levels above the base (ratio 2); --ht sets the FINEST dx")
ap.add_argument("--bf", default="4 8 8 8 8", help="amr.blocking_factor per level, e.g. '2 4 8 8 8' (default 8)")
ap.add_argument("--mgs", type=int, default=16, help="amr.max_grid_size")
ap.add_argument("--refine-rho", type=float, default=0.02, help="refine where the density jump across a cell > this (kg/m^3)")
ap.add_argument("--refine-p", type=float, default=5.0e3, help="refine where the pressure jump > this (Pa)")
ap.add_argument("--refine-u", type=float, default=30.0, help="refine where the velocity jump > this (m/s)")
a = ap.parse_args()
SC = a.ht / 12.0                      # physical lengths of the 2-D deck scale with the throat radius in cells
if a.Lc is None: a.Lc = 72.0 * SC
if a.hold is None: a.hold = (10.0 * SC, 60.0 * SC)

g = a.gamma
RD.G, RD.CP, RD.CV = g, g / (g - 1), 1 / (g - 1); RD.R = RD.CP - RD.CV
RD.Q = RD.CP * (a.T0 - a.Tf) / a.Ta
TS, PS, RS = a.Ta, 10.0 * a.pa, a.R; US = math.sqrt(RS * TS); RHOS = PS / (RS * TS)
L = a.throat / (2 * a.ht); TSTAR = L / US
p0 = a.p0_atm * 101325.0 / PS
# planar design for the gas-dynamic states (chamber Mach from the AREA ratio cr; Rayleigh fresh state; exit state)
d = RD.design(pe_ratio=a.pe, ht=a.ht, cr=a.cr, p0=p0, p_a=0.1, T_a=1.0, T_fresh0=a.Tf / a.Ta, theta_div=a.theta_div)
rt = a.ht; rc = rt * math.sqrt(a.cr); re = rt * math.sqrt(d["area_ratio_exit"]); W = 6.0
Lc = a.Lc; Lcv = 0.5 * math.pi * (rc - rt) / math.tan(math.radians(a.theta_cv))
Ld = 0.5 * math.pi * (re - rt) / math.tan(math.radians(a.theta_div)); xt = Lc + Lcv; xe = xt + Ld
# [2026-12-22] exit plane on a CELL FACE: with x_e on a cell centre the whole flat-lip column has phi = 0.5 exactly
#   (sliver cut cells; one drained to rho 9e-6 kg/m^3 / T 3e7 K in the 2-D eng_SI5 run).  Shift the lip by < 0.5 cell.
xe = float(round(xe)); Ld = xe - xt
geo = dict(hc=rc, ht=rt, he=re, Lc=Lc, Lcv=Lcv, Ld=Ld)            # RD.contour takes these keys (radius here)
Mj = d["Mj"]; rj = rt * math.sqrt(RD.area_ratio(Mj)); Ls = 1.31 * 2 * rj * math.sqrt(Mj * Mj - 1)
mdot_full = RD.mdot_per_throat(p0, d["T0_burnt"]) * math.pi * rt * rt          # scaled, whole engine
F_full = mdot_full * d["ue"] + (d["pe"] - 0.1) * math.pi * re * re
CF = F_full / (p0 * math.pi * rt * rt)
grow = d["mixing_growth"]
XMAX = a.xmax if a.xmax is not None else xe + a.cells * Ls + 80
# start-up vortex RING: 2-D caps grew to ~0.7 x their travel; a ring grows less -- size for ~0.35 x the travel
RMAX = a.rmax if a.rmax is not None else max(3.0 * (rj + grow * a.cells * Ls), 0.35 * (XMAX - xe) + rc + W, rc + W + 60) + 20
if a.box == "short":
    XMAX = xe + 0.6 * Ls + 40; RMAX = max(2.2 * rj, rc + W + 40) + 20
XMAX = 8 * int(XMAX / 8 + 0.999); RMAX = 8 * int(RMAX / 8 + 0.999)
NX, NR = int(XMAX), int(RMAX)
# [2026-12-22] AMR: --ht is the FINEST level; the base grid is 2^max_level coarser and every level's domain must be
#   divisible by that level's blocking factor
LV = a.max_level; RF = 2 ** LV
BF = [int(q) for q in a.bf.split()] if a.bf else [8] * (LV + 1)
if len(BF) < LV + 1: BF = BF + [BF[-1]] * (LV + 1 - len(BF))
for l in range(LV + 1):
    nl = [n * 2 ** l // RF for n in (NX, NR, NR)]
    if any(n * 2 ** l % RF for n in (NX, NR, NR)) or any(q % BF[l] for q in nl):
        sys.exit("level %d domain %s not divisible by blocking factor %d: choose --xmax/--rmax multiples of %d" % (l, nl, BF[l], RF * max(BF)))
NXB, NRB = NX // RF, NR // RF

m = lambda v: v * L; P = lambda v: v * PS; K = lambda v: v * TS; U = lambda v: v * US; T = lambda v: v * TSTAR
CP_SI, CV_SI = RD.CP * RS, RD.CV * RS; Q_SI = RD.Q * US * US
PI = "3.14159265358979"
R_ = "sqrt(y*y + z*z)"
s1 = "min(max((x-%.10g)/%.10g,0.0),1.0)" % (m(Lc), m(Lcv))
s2 = "min(max((x-%.10g)/%.10g,0.0),1.0)" % (m(xt), m(Ld))
H = "((x<=%.10g)*%.10g + (x>%.10g)*(x<=%.10g)*(%.10g+%.10g*0.5*(1.0+cos(%s*%s))) + (x>%.10g)*(%.10g+%.10g*0.5*(1.0-cos(%s*%s))))" % (
    m(Lc), m(rc), m(Lc), m(xt), m(rt), m(rc - rt), PI, s1, m(xt), m(rt), m(re - rt), PI, s2)
DH = "((x>%.10g)*(x<=%.10g)*(-%.10g*0.5*%s/%.10g*sin(%s*%s)) + (x>%.10g)*(%.10g*0.5*%s/%.10g*sin(%s*%s)))" % (
    m(Lc), m(xt), m(rc - rt), PI, m(Lcv), PI, s1, m(xt), m(re - rt), PI, m(Ld), PI, s2)
DIST = "((%s - %s)/sqrt(1.0 + %s*%s))" % (H, R_, DH, DH)
PHI = "0.5*(1.0 + tanh(max(max(%s, -(%s) - %.10g), x - %.10g)/%.10g))" % (DIST, DIST, m(W), m(xe), m(1.5))
INSIDE = "((x <= %.10g)*((%s) >= 0))" % (m(xe), DIST)
FRESH = "(%s*(x < %.10g))" % (INSIDE, m(12.0 * SC))
def _fit(xs, sup, s):
    hh, _ = RD.contour(xs, geo)
    Mv = np.array([RD.M_from_area((float(h_) / rt) ** 2, sup) for h_ in hh])
    c = np.polynomial.polynomial.polyfit(s, Mv, 10)
    return c, np.max(np.abs(np.polynomial.polynomial.polyval(s, c) - Mv) / Mv)
def _horner(c, var):
    e = "%.10e" % c[-1]
    for q in c[-2::-1]: e = "(%.10e + %s*%s)" % (q, var, e)
    return e
xs1 = np.linspace(Lc, xt, 400); xs2 = np.linspace(xt, xe, 400)
c1, e1 = _fit(xs1, False, (xs1 - Lc) / Lcv); c2, e2 = _fit(xs2, True, (xs2 - xt) / Ld)
assert e1 < 2e-3 and e2 < 2e-3, (e1, e2)
MX = "((x <= %.10g)*%.10e + (x > %.10g)*(x <= %.10g)*%s + (x > %.10g)*%s)" % (
    m(Lc), d["M_chamber_burnt"], m(Lc), m(xt), _horner(c1, s1), m(xt), _horner(c2, s2))
TT = "(1.0/(1.0 + %.10g*%s*%s))" % (0.5 * (g - 1), MX, MX)
T_B = "(%.10g*%s)" % (K(d["T0_burnt"]), TT)
P_B = "(%.10g*%s^%.10g)" % (P(d["p0"]), TT, g / (g - 1))
U_B = "(%s*sqrt(%.10g*%.10g*%s))" % (MX, g, RS, T_B)
pf, Tf, uf = P(d["p_fresh"]), K(d["T_fresh"]), U(d["u_fresh"])
P_A, T_A = P(0.1), K(1.0)
T_IC = "(%s*((1-%s)*%s + %s*%.10g) + %.10g*(1-%s))" % (INSIDE, FRESH, T_B, FRESH, Tf, T_A, INSIDE)
P_IC = "(%s*((1-%s)*%s + %s*%.10g) + %.10g*(1-%s))" % (INSIDE, FRESH, P_B, FRESH, pf, P_A, INSIDE)
RHO_IC = "(%s/(%.10g*%s))" % (P_IC, RS, T_IC)
UX_IC = "(%s*((1-%s)*%s + %s*%.10g))" % (INSIDE, FRESH, U_B, FRESH, uf)
UY_IC = "(%s*(1-%s)*%s*%s*y/%s)" % (INSIDE, FRESH, U_B, DH, H)
UZ_IC = "(%s*(1-%s)*%s*%s*z/%s)" % (INSIDE, FRESH, U_B, DH, H)
MDOT = d["mdot_injector"] * RHOS * US
RHO_IN = d["rho_fresh"] * RHOS; RHO_AIR = P_A / (RS * T_A)
XLO_LO = rc + W + 20
Isp = F_full / mdot_full * US / 9.80665
CELLS = NX * NR * NR
DT = 0.46 * 0.3 * L / ((d["ue"] + d["ce"]) * US)    # 0.46: measured dt / this estimate in the 2-D eng_SI run
steps = a.stop / DT
corehours = CELLS * steps * 70e-6 / 3600.0            # ~70 us per cell-step per core (2-D measured 35 us, x2 for 3-D)
ntask = a.nodes * a.ntasks_per_node
frame_gb = CELLS * 30 * 8 / 1e9
deck = f"""#@ [3d]
#@ exe=hydro2
#@ dim=3
#@
# ============================================================================
# [2026-12-22] FlowNozzleCutSolid / ROUND ROCKET ENGINE, 3-D QUARTER DOMAIN, SI UNITS{' (SHORT BOX)' if a.box == 'short' else ''}
# Written by reference/make_rocket_engine_si3d.py (do not edit by hand):
#   --p0-atm {a.p0_atm:g} --T0 {a.T0:g} --R {a.R:g} --gamma {g:g} --throat {a.throat:g} --ht {a.ht:g} --pe {a.pe:g} --cr {a.cr:g}
#   --theta-div {a.theta_div:g} --cells {a.cells:g} --stop {a.stop:g}
# Gas: ideal, gamma {g:g}, R {RS:g} J/(kg K), cp {CP_SI:.6g}, cv {CV_SI:.6g}; Fuel -> Product, Q {Q_SI:.6g} J/kg; Air the same gas.
# Grid: dx = {L * 1e3:.5g} mm (throat diameter {a.throat * 100:g} cm = {2 * rt:g} cells); box {NX} x {NR} x {NR} = {CELLS / 1e6:.1f} M cells,
#   {m(NX):.3f} x {m(NR):.3f} x {m(NR):.3f} m (quarter of the engine: y >= 0, z >= 0 symmetry planes).
# Engine of revolution about the x axis: chamber 0..{m(Lc):.4g} m, radius {m(rc) * 100:.4g} cm (A_c/A* {a.cr:g}); throat radius
#   {m(rt) * 100:.4g} cm at x = {m(xt):.4g} m; bell (cosine, max {a.theta_div:g} deg, exit angle 0) to radius {m(re) * 100:.4g} cm at x = {m(xe):.4g} m
#   (A_e/A* {d['area_ratio_exit']:.3f}); {W:g}-cell CutSolid shell (slip) with a flat lip.
# Design: p0 {a.p0_atm:g} atm, T0 {a.T0:g} K, exit M {d['Me']:.4f}, p_e {a.pe:g} p_a, u_e {U(d['ue']):.0f} m/s; WHOLE engine: mdot
#   {mdot_full * RHOS * US * L * L:.4g} kg/s, ideal thrust {F_full * PS * L * L / 1e3:.4g} kN, C_F {CF:.4f}, Isp ~{Isp:.0f} s;
#   jet M_j {Mj:.4f}, radius {m(rj) * 100:.2f} cm, shock cell ~{m(Ls):.3f} m (Prandtl-Pack).
# Injector: CIRCULAR patch r <= {m(rc) * 100:.4g} cm on x = 0, rho u = {MDOT:.6g} kg/(m^2 s), T = {Tf:.6g} K, Fuel.
# Cost estimate: dt ~{DT:.2e} s -> {steps:.3g} steps to {a.stop * 1e3:g} ms, ~{corehours / 1e3:.0f}k core-hours
#   (~{corehours / ntask:.0f} h on {a.nodes} nodes x {a.ntasks_per_node}); plot file ~{frame_gb:.1f} GB each, {int(a.stop / a.plot_dt)} frames.
# NOT YET RUN IN 3-D: gate with --box short first.
# ============================================================================
plot_file = output

amr.plot_dt          = {a.plot_dt:.6g}
amr.max_grid_size    = {a.mgs}
amr.blocking_factor  = {" ".join(str(q) for q in BF)}
amr.regrid_int       = 10
amr.grid_eff         = 0.8
amr.max_level        = {LV}
amr.ref_ratio        = 2
amr.n_cell           = {NXB} {NRB} {NRB}        # BASE grid: dx = {L * RF:.10g} m; finest (level {LV}) dx = {L:.10g} m = {NX} x {NR} x {NR}
amr.n_error_buf      = 4

geometry.prob_lo     = 0.0 0.0 0.0
geometry.prob_hi     = {m(NX):.10g} {m(NR):.10g} {m(NR):.10g}
geometry.is_periodic = 0 0 0

timestep            = {T(1e-4):.6g}
dynamictimestep.on  = 1
dynamictimestep.verbose = 0
dynamictimestep.max = {T(5e-2):.6g}
dynamictimestep.min = {T(1e-9):.6g}
cfl                 = 0.3
cfl_v               = 0.3
nghost              = 4
stop_time           = {a.stop:.6g}

### ENGINE WALLS = CUTSOLID, slip ###
cutsolid.on = 1
cutsolid.slip = 1
cutsolid.wall_fix = 2
cutsolid.phi.ic.type = expression
cutsolid.phi.ic.expression.region0 = "{PHI}"
cutsolid.density.ic.type = constant
cutsolid.density.ic.constant.value = {RHOS:.10g}
cutsolid.momentum.ic.type = constant
cutsolid.momentum.ic.constant.value = 0.0 0.0 0.0
cutsolid.pressure.ic.type = constant
cutsolid.pressure.ic.constant.value = {PS:.10g}
phi_refinement_criterion = 0.1

### PHASES (phase 0 a trace of the same gas) ###
eta.ic.type = constant
eta.ic.constant.value = 1.0e-6
eos0.gamma = {g:g}
eos0.p0    = 0.0
eos0.cp = {CP_SI:.10g}
eos0.cv = {CV_SI:.10g}
mu0 = 0.0
mu0_b = 0.0
eos1.gamma = {g:g}
eos1.p0    = 0.0
eos1.cp = {CP_SI:.10g}
eos1.cv = {CV_SI:.10g}
mu1 = 0.0
mu1_b = 0.0
thermal.conduction = 0
thermal.Pr = 0.75

density0.ic.type = expression
density0.ic.expression.region0 = "{RHO_IC}"
velocity0.ic.type = expression
velocity0.ic.expression.region0 = "{UX_IC}"
velocity0.ic.expression.region1 = "{UY_IC}"
velocity0.ic.expression.region2 = "{UZ_IC}"
pressure0.ic.type = expression
pressure0.ic.expression.region0 = "{P_IC}"
density1.ic.type = expression
density1.ic.expression.region0 = "{RHO_IC}"
velocity1.ic.type = expression
velocity1.ic.expression.region0 = "{UX_IC}"
velocity1.ic.expression.region1 = "{UY_IC}"
velocity1.ic.expression.region2 = "{UZ_IC}"
pressure1.ic.type = expression
pressure1.ic.expression.region0 = "{P_IC}"

epsilon = {0.1 * L:.10g}
sigma   = 0.0
Dv      = 0.0
pref    = 0.0
small   = {1e-6 * RHOS:.6g}
ghost_rho_consistent = 1
grav    = 0.0

### BOUNDARY CONDITIONS (ylo, zlo: symmetry planes of the quarter engine) ###
nscbc.supersonic_outflow = 1
nscbc.supersonic_mach = 0.9
nscbc.xlo.type     = outflow
nscbc.xlo.target_p = {P_A:.10g}
nscbc.xlo.target_u = 0.0
nscbc.xlo.target_v = 0.0
nscbc.xlo.sigma    = 0.5
nscbc.xlo.beta     = 0.5
nscbc.xlo.patch.on     = 1
nscbc.xlo.patch.lo     = {m(-1):.10g} {m(-1):.10g} {m(-1):.10g}
nscbc.xlo.patch.hi     = {m(1):.10g} {m(rc):.10g} {m(rc):.10g}
nscbc.xlo.patch.radius = {m(rc):.10g}
nscbc.xlo.patch.center = 0.0 0.0 0.0
nscbc.xlo.patch.mdot   = {MDOT:.10g}
nscbc.xlo.patch.T      = {Tf:.10g}
nscbc.yhi.type     = outflow
nscbc.yhi.target_p = {P_A:.10g}
nscbc.yhi.target_u = 0.0
nscbc.yhi.target_v = 0.0
nscbc.yhi.sigma    = 0.5
nscbc.yhi.beta     = 0.5
nscbc.zhi.type     = outflow
nscbc.zhi.target_p = {P_A:.10g}
nscbc.zhi.target_u = 0.0
nscbc.zhi.target_v = 0.0
nscbc.zhi.sigma    = 0.5
nscbc.zhi.beta     = 0.5
nscbc.xhi.type     = outflow
nscbc.xhi.target_p = {P_A:.10g}
nscbc.xhi.target_u = 0.0
nscbc.xhi.target_v = 0.0
nscbc.xhi.sigma    = 0.5
nscbc.xhi.beta     = 0.5
# sponges: top (yhi) and side (zhi) faces everywhere; right face everywhere with p/T only + inflow-only velocity
#   damping and no composition relaxation (the 2-D eng_SI settings); left face above the engine wall (y >= {m(XLO_LO):.4g} m)
sponge.on = 1
sponge.faces = yhi zhi xhi xlo
sponge.width = {m(20):.10g}
sponge.strength = {0.5 / TSTAR:.10g}
sponge.p = {P_A:.10g}
sponge.T = {T_A:.10g}
sponge.u = 0 0 0
sponge.Y1 = 0 0 1
sponge.xhi.lo = 0 0 0
sponge.xhi.hi = 1e9 1e9 1e9
sponge.xhi.relax_u = 2
sponge.xhi.relax_Y = 0
sponge.xlo.lo = 0 {m(XLO_LO):.10g} 0
sponge.xlo.hi = 1e9 1e9 1e9
eta.bc.type.xlo = neumann
eta.bc.type.xhi = neumann
eta.bc.type.ylo = REFLECT_EVEN
eta.bc.type.yhi = neumann
eta.bc.type.zlo = REFLECT_EVEN
eta.bc.type.zhi = neumann
density.bc.type.xlo  = nscbc_outflow
density.bc.type.xhi  = nscbc_outflow
density.bc.type.ylo  = REFLECT_EVEN
density.bc.type.yhi  = nscbc_outflow
density.bc.type.zlo  = REFLECT_EVEN
density.bc.type.zhi  = nscbc_outflow
density0.bc.type.xlo = neumann
density0.bc.type.xhi = neumann
density0.bc.type.ylo = REFLECT_EVEN
density0.bc.type.yhi = neumann
density0.bc.type.zlo = REFLECT_EVEN
density0.bc.type.zhi = neumann
density1.bc.type.xlo = neumann
density1.bc.type.xhi = neumann
density1.bc.type.ylo = REFLECT_EVEN
density1.bc.type.yhi = neumann
density1.bc.type.zlo = REFLECT_EVEN
density1.bc.type.zhi = neumann
energy.bc.type.xlo   = nscbc_outflow
energy.bc.type.xhi   = nscbc_outflow
energy.bc.type.ylo   = REFLECT_EVEN
energy.bc.type.yhi   = nscbc_outflow
energy.bc.type.zlo   = REFLECT_EVEN
energy.bc.type.zhi   = nscbc_outflow
momentum.bc.type.xlo = nscbc_outflow nscbc_outflow nscbc_outflow
momentum.bc.val.xlo  = {MDOT:.10g} 0.0 0.0
momentum.bc.type.xhi = nscbc_outflow nscbc_outflow nscbc_outflow
momentum.bc.type.ylo = REFLECT_EVEN REFLECT_ODD REFLECT_EVEN
momentum.bc.type.yhi = nscbc_outflow nscbc_outflow nscbc_outflow
momentum.bc.type.zlo = REFLECT_EVEN REFLECT_EVEN REFLECT_ODD
momentum.bc.type.zhi = nscbc_outflow nscbc_outflow nscbc_outflow
# species (PARTIAL DENSITIES rho Y_k, kg/m^3): Fuel through the circular injector, Air on the rest of the left face
species.bc.type.xlo = dirichlet
species.bc.val.xlo  = "({R_} <= {m(rc):.10g})*{RHO_IN:.10g}" "0.0" "({R_} > {m(rc):.10g})*{RHO_AIR:.10g}"
species.bc.type.xhi = neumann
species.bc.type.ylo = REFLECT_EVEN
species.bc.type.yhi = neumann
species.bc.type.zlo = REFLECT_EVEN
species.bc.type.zhi = neumann

eta_refinement_criterion   = 1e10
omega_refinement_criterion = 1e10
gradu_refinement_criterion = {a.refine_u if LV else 1e10:g}       # m/s jump across a cell{"" if LV else " (no AMR)"}
p_refinement_criterion     = {a.refine_p if LV else 1e10:g}       # Pa jump
rho_refinement_criterion   = {a.refine_rho if LV else 1e10:g}       # kg/m^3 jump
cutoff = 1e-16

m0.ic.constant.value = 0.0
u0.ic.constant.value = 0.0
q.ic.constant.value  = 0.0

apply_surface_tension = 0
apply_weight          = 0
apply_vaporization    = 0
ablation.on = 0

integration.type    = RungeKutta
integration.rk.type = 3
Riemann_Solver.type = hllc
Limiter.type        = muscl2

### SPECIES / CHEMISTRY ###
species.on = 1
species.phase1.names = Fuel Product Air
species.ic.type = expression
species.ic.expression.region0 = "{FRESH}"
species.ic.expression.region1 = "({INSIDE} - {FRESH})"
species.ic.expression.region2 = "(1 - {INSIDE})"
chem.on = 1
chem.reactant = Fuel
chem.product  = Product
chem.A  = {16.439737879300335 / TSTAR:.10g}
chem.Ta = {K(20.0):.10g}
chem.Q  = {Q_SI:.10g}
chem.T_min = 1.0e9
chem.pilot.on  = 1
chem.pilot.lo  = {m(a.hold[0]):.10g} 0.0 0.0
chem.pilot.hi  = {m(a.hold[1]):.10g} {m(rc):.10g} {m(rc):.10g}
chem.pilot.tau = {T(a.tau_hold):.10g}
"""
name = "input_Rocket_Engine_3D" + ("_Short" if a.box == "short" else "") + ("" if a.ht == 12 else "_ht%g" % a.ht) 
out = a.out or os.path.join(HERE, "..", name)
open(out, "w").write(deck)
if a.outdir is None: a.outdir = "/mmfs1/home/ttryon/FLAMES_out/" + os.path.basename(out).replace("input_", "")
rel = os.path.relpath(os.path.abspath(out), os.path.join(HERE, "..", "..", ".."))
slurm = f"""#!/bin/bash

#SBATCH --job-name=RE3D{'s' if a.box == 'short' else ''}{int(a.ht)}
#SBATCH -o /mmfs1/home/ttryon/FLAMES_out/flame_%j_stdout
#SBATCH -e /mmfs1/home/ttryon/FLAMES_out/err_flame_%j_stdout
#SBATCH -N {a.nodes}
#SBATCH --ntasks-per-node={a.ntasks_per_node}
#SBATCH --exclusive
#SBATCH --partition=compute-long
#SBATCH -t {a.walltime}

# 3-D round rocket engine (40 atm / 3300 K / 5 cm throat), quarter domain, SI units, to {a.stop * 1e3:g} ms.
# Deck: {rel}  (generated by tests/FlowNozzleCutSolid/reference/make_rocket_engine_si3d.py).
# {CELLS / 1e6:.1f} M cells at the finest dx, ~{steps:.3g} steps: ~{corehours / ntask:.0f} h on {ntask} ranks IF THE WHOLE BOX WERE REFINED (upper bound);
#   with {LV} AMR levels only the engine, jet and shocks sit on the finest level -- expect a fraction of that (not yet measured).
#   If the walltime runs out, resubmit with restart= (below).  ~{frame_gb:.1f} GB per plot file at full refinement.
# Needs a hydro2-3d-g++ built from this branch (nscbc patch.radius, sponge relax_u / relax_Y: 2026-12-21/22).
# Restart after a stop: add  restart={a.outdir}/plt/<last NNNNNcell>  to the srun line.

module purge
module load gnu9 mpich

mkdir -p {a.outdir}
cd {a.outdir}
srun --mpi=pmi2 {a.repo}/bin/hydro2-3d-g++ {a.repo}/{rel} plot_file={a.outdir}/plt
"""
sout = out.replace("input_", "slurm_") + ".sh" if "input_" in os.path.basename(out) else out + ".slurm.sh"
open(sout, "w").write(slurm)
print("wrote", os.path.relpath(out), "and", os.path.relpath(sout))
print("  AMR: max_level %d, base %d x %d x %d (dx %.4g mm), blocking factor %s, max_grid_size %d" % (LV, NXB, NRB, NRB, L * RF * 1e3, BF, a.mgs))
print("  box %d x %d x %d = %.1f M cells (%.3f x %.3f x %.3f m), dx %.4g mm, stop %g s, plot_dt %g s"
      % (NX, NR, NR, CELLS / 1e6, m(NX), m(NR), m(NR), L * 1e3, a.stop, a.plot_dt))
print("  engine: rc %.2f cm, rt %.2f cm, re %.2f cm, x_t %.3f m, x_e %.3f m; mdot %.3f kg/s, F %.2f kN, C_F %.3f, Isp %.0f s, L_s %.3f m"
      % (m(rc) * 100, m(rt) * 100, m(re) * 100, m(xt), m(xe), mdot_full * RHOS * US * L * L, F_full * PS * L * L / 1e3, CF, Isp, m(Ls)))
print("  cost: dt %.2e s, %.3g steps, ~%.0fk core-h, ~%.0f h on %d ranks; %.1f GB/plot file x %d"
      % (DT, steps, corehours / 1e3, corehours / ntask, ntask, frame_gb, int(a.stop / a.plot_dt)))
