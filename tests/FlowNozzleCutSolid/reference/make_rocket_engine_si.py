#!/usr/bin/env python3
"""[2026-12-21] DIMENSIONAL (SI) rocket-engine deck: m, s, Pa, K, kg/m^3, J/kg.

    python3 tests/FlowNozzleCutSolid/reference/make_rocket_engine_si.py [options]   (--help for all)

Same engine layout and numerics as make_rocket_engine_deck.py (planar, half domain y >= 0, CutSolid slip walls,
injector patch + Rayleigh fresh state, flame holder, steady quasi-1-D start, NSCBC + sponges), but:
  * every number in the deck is SI;
  * the design inputs are physical: chamber stagnation pressure (atm), burnt T0 (K), fresh/ambient T (K), gas
    constant R (J/(kg K), i.e. the exhaust molecular weight), gamma, throat width (m), exit pressure ratio.
Defaults = a "realistic" small pressure-fed engine (user request 2026-12-21): p0 40 atm, T0 3300 K (hydrocarbon /
oxygen class), M = 22 g/mol (R = 378), gamma 1.2, 5 cm throat, p_e = 1.3 p_a at sea level (p_a 1 atm, 300 K).

How it works: the quasi-1-D design (rocket_design.py, solver units: gamma, R = 1, T_a = 1, p_a = 0.1) is done in
scaled units and every deck quantity is converted with
    L  = throat / (2 ht)  (m per cell)     T* = T_a     p* = 10 p_a     R* = R     u* = sqrt(R T*)
    rho* = p*/(R T*)      t* = L/u*        energy/mass: u*^2      rate: 1/t*
so a deck written for the OLD solver-unit design (--p0-atm 10 --T0 2800 --theta-div 12 --xhi-lo 104 ...) is the
same flow as input_Rocket_Engine_Short in SI (the unit-consistency test, reference/si_check.py).

Limitations kept from the solver-unit engine (see the 2026-12-21 realism notes): planar (slot) geometry, one gas
for exhaust AND air (gamma, R the same), forced-burn flame holder instead of chemistry.  --dim 3 (round engine,
quarter domain) is NOT written yet: it needs a circular injector patch (the NSCBC patch is a box).
"""
import argparse, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rocket_design as RD

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--p0-atm", type=float, default=40.0, help="burnt-gas stagnation pressure (atm)")
ap.add_argument("--T0", type=float, default=3300.0, help="burnt-gas stagnation temperature (K)")
ap.add_argument("--Tf", type=float, default=300.0, help="fresh (injected) stagnation temperature (K)")
ap.add_argument("--Ta", type=float, default=300.0, help="ambient temperature (K)")
ap.add_argument("--pa", type=float, default=101325.0, help="ambient pressure (Pa)")
ap.add_argument("--R", type=float, default=378.0, help="gas constant J/(kg K)  (8314/M; 378 = 22 g/mol)")
ap.add_argument("--gamma", type=float, default=1.2)
ap.add_argument("--throat", type=float, default=0.05, help="throat full width (m)")
ap.add_argument("--ht", type=float, default=12.0, help="throat half-width in cells")
ap.add_argument("--pe", type=float, default=1.3, help="exit pressure / ambient")
ap.add_argument("--cr", type=float, default=3.0, help="chamber / throat half-width (planar contraction ratio)")
ap.add_argument("--theta-div", type=float, default=18.0, help="max wall angle of the diverging section (deg)")
ap.add_argument("--cells", type=float, default=1.0, help="shock cells (linear theory) in the box")
ap.add_argument("--box", default="full", choices=("full", "short"))
ap.add_argument("--cold", action="store_true")
ap.add_argument("--stop", type=float, default=None, help="stop time (s)")
ap.add_argument("--plot-dt", type=float, default=None, help="plot interval (s); default 4 t*")
ap.add_argument("--xmax", type=float, default=None, help="box length (cells)")
ap.add_argument("--ymax", type=float, default=None, help="box half-height (cells)")
ap.add_argument("--xhi-lo", type=float, default=None, help="right-face sponge lower edge (cells)")
ap.add_argument("--xhi-relax-u", type=int, default=0, help="sponge.xhi.relax_u (0: p/T only; -1: omit the line)")
ap.add_argument("--hold", type=float, nargs=2, default=(10.0, 60.0), help="flame-holder x range (cells)")
ap.add_argument("--tau-hold", type=float, default=15.0, help="flame-holder burn time (t* units)")
ap.add_argument("--dim", type=int, default=2, choices=(2, 3))
ap.add_argument("--out", default=None)
a = ap.parse_args()
if a.dim == 3:
    sys.exit("--dim 3 is not written yet: a round engine needs a circular injector patch (nscbc patch is a box)")

# ---------------------------------------------------------------- scaled design
g = a.gamma
RD.G, RD.CP, RD.CV = g, g / (g - 1), 1 / (g - 1); RD.R = RD.CP - RD.CV
RD.Q = RD.CP * (a.T0 - a.Tf) / a.Ta                    # T0 = T0_fresh + Q/cp  (scaled)
TS, PS, RS = a.Ta, 10.0 * a.pa, a.R                     # T*, p*, R*
US = math.sqrt(RS * TS); RHOS = PS / (RS * TS)
L = a.throat / (2 * a.ht); TSTAR = L / US
d = RD.design(pe_ratio=a.pe, ht=a.ht, cr=a.cr, p0=a.p0_atm * 101325.0 / PS, p_a=0.1, T_a=1.0, T_fresh0=a.Tf / a.Ta,
              theta_div=a.theta_div, n_cells=a.cells)
# [2026-12-22] exit plane on a CELL FACE (x_e on a cell centre made the flat-lip column phi = 0.5 slivers; eng_SI5)
d["x_exit"] = float(round(d["x_exit"])); d["Ld"] = d["x_exit"] - d["x_throat"]
hc, ht, he, Lc, Lcv, Ld = d["hc"], d["ht"], d["he"], d["Lc"], d["Lcv"], d["Ld"]
xt, xe, W = d["x_throat"], d["x_exit"], d["wall"]
XMAX, YMAX = d["xmax"], d["ymax"]
XMAX = 8 * int(XMAX / 8 + 0.999)
YMAX = max(YMAX, 8 * int((0.45 * (XMAX - xe) + 40) / 8 + 1))  # start-up cap grows to ~0.42 x its travel (eng_Tall/Big)
if a.box == "short":                                            # same rule as make_rocket_engine_deck.py --box short
    XMAX = 8 * int((xe + d["shock_cell_length"] + 40) / 8 + 1)
    YMAX = 8 * int((max(d["hj"] * 2.5, hc + W + 40) + 20) / 8 + 1)
if a.xmax is not None: XMAX = 8 * int(a.xmax / 8 + 0.999)
if a.ymax is not None: YMAX = 8 * int(a.ymax / 8 + 0.999)
NX, NY = int(XMAX), int(YMAX)

m = lambda v: v * L                        # cells -> m
P = lambda v: v * PS                       # scaled -> Pa
K = lambda v: v * TS                       # -> K
RHO = lambda v: v * RHOS                   # -> kg/m^3
U = lambda v: v * US                       # -> m/s
T = lambda v: v * TSTAR                    # -> s
# default stop: the start-up cap (front speed ~0.15 u_j in eng_Full/Tall/Big) must leave the box, then ~3 jet transits
STOP = a.stop if a.stop is not None else (T((XMAX - xe) / (0.15 * d["uj"]) + 3 * (XMAX - xe) / d["uj"]) if a.box == "full" else T(120.0))
PLOT_DT = a.plot_dt if a.plot_dt is not None else float("%.2g" % T(4.0))
CP_SI, CV_SI = RD.CP * RS, RD.CV * RS
Q_SI = RD.Q * US * US

# ---------------------------------------------------------------- geometry / IC expressions (x, y in m)
PI = "3.14159265358979"
s1 = "min(max((x-%.10g)/%.10g,0.0),1.0)" % (m(Lc), m(Lcv))
s2 = "min(max((x-%.10g)/%.10g,0.0),1.0)" % (m(xt), m(Ld))
H = "((x<=%.10g)*%.10g + (x>%.10g)*(x<=%.10g)*(%.10g+%.10g*0.5*(1.0+cos(%s*%s))) + (x>%.10g)*(%.10g+%.10g*0.5*(1.0-cos(%s*%s))))" % (
    m(Lc), m(hc), m(Lc), m(xt), m(ht), m(hc - ht), PI, s1, m(xt), m(ht), m(he - ht), PI, s2)
DH = "((x>%.10g)*(x<=%.10g)*(-%.10g*0.5*%s/%.10g*sin(%s*%s)) + (x>%.10g)*(%.10g*0.5*%s/%.10g*sin(%s*%s)))" % (
    m(Lc), m(xt), m(hc - ht), PI, m(Lcv), PI, s1, m(xt), m(he - ht), PI, m(Ld), PI, s2)
DIST = "((%s - abs(y))/sqrt(1.0 + %s*%s))" % (H, DH, DH)
PHI = "0.5*(1.0 + tanh(max(max(%s, -(%s) - %.10g), x - %.10g)/%.10g))" % (DIST, DIST, m(W), m(xe), m(1.5))
INSIDE = "((x <= %.10g)*((%s) >= 0))" % (m(xe), DIST)
X_FRESH = 12.0
if a.cold:
    T_IN, Y_IN = d["T_chamber"], ("0.0", "1.0", "0.0")
else:
    T_IN, Y_IN = d["T_fresh"], ("1.0", "0.0", "0.0")
FRESH = "(%s*(x < %.10g))" % (INSIDE, m(X_FRESH)) if not a.cold else "0.0"
def _fit(xs, sup, s):
    hh, _ = RD.contour(xs, d)
    Mv = np.array([RD.M_from_area(float(h_) / ht, sup) for h_ in hh])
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
P_A, T_A = P(d["p_a"]), K(d["T_a"])
T_IC = "(%s*((1-%s)*%s + %s*%.10g) + %.10g*(1-%s))" % (INSIDE, FRESH, T_B, FRESH, Tf, T_A, INSIDE)
P_IC = "(%s*((1-%s)*%s + %s*%.10g) + %.10g*(1-%s))" % (INSIDE, FRESH, P_B, FRESH, pf, P_A, INSIDE)
RHO_IC = "(%s/(%.10g*%s))" % (P_IC, RS, T_IC)
UX_IC = "(%s*((1-%s)*%s + %s*%.10g))" % (INSIDE, FRESH, U_B, FRESH, uf)
UY_IC = "(%s*(1-%s)*%s*%s*y/%s)" % (INSIDE, FRESH, U_B, DH, H)
YF_IC = FRESH
YP_IC = "(%s - %s)" % (INSIDE, FRESH) if not a.cold else INSIDE
YA_IC = "(1 - %s)" % INSIDE
MDOT = d["mdot_injector"] * RHOS * US
RHO_IN = RHO(d["p_chamber"] / (RD.R * d["T_chamber"]) if a.cold else d["rho_fresh"])
RHO_AIR = P_A / (RS * T_A)
XHI_LO = a.xhi_lo if a.xhi_lo is not None else 8 * int((d["hj"] + 20) / 8 + 1)
XLO_LO = hc + W + 20
XHI_RELAX = "" if a.xhi_relax_u < 0 else f"sponge.xhi.relax_u = {a.xhi_relax_u:d}           # 0: right-face sponge relaxes p/T only (outflow not braked)\n"
CHEM = "" if a.cold else f"""chem.on = 1
chem.reactant = Fuel
chem.product  = Product
chem.A  = {16.439737879300335 / TSTAR:.10g}       # 1/s (unused: chem.T_min blocks Arrhenius burning)
chem.Ta = {K(20.0):.10g}
chem.Q  = {Q_SI:.10g}                  # J/kg: T0 = {a.Tf:g} K + Q/cp = {a.T0:g} K
chem.T_min = 1.0e9                    # K: no Arrhenius burning anywhere: the mixture burns only in the flame holder
chem.pilot.on  = 1                    # FLAME HOLDER: forced burn 1/tau, full chamber height
chem.pilot.lo  = {m(a.hold[0]):.10g} 0.0
chem.pilot.hi  = {m(a.hold[1]):.10g} {m(hc):.10g}
chem.pilot.tau = {T(a.tau_hold):.10g}
"""
Isp = d["Isp_like"] * US / 9.80665
deck = f"""#@ [2d]
#@ exe=hydro2
#@ dim=2
#@
# ============================================================================
# [2026-12-21] FlowNozzleCutSolid / PLANAR ROCKET ENGINE, SI UNITS{' (COLD NOZZLE TEST)' if a.cold else ''}{' (SHORT BOX)' if a.box == 'short' else ''}
# Written by reference/make_rocket_engine_si.py (do not edit by hand):
#   --p0-atm {a.p0_atm:g} --T0 {a.T0:g} --Tf {a.Tf:g} --R {a.R:g} --gamma {g:g} --throat {a.throat:g} --ht {a.ht:g} --pe {a.pe:g}
#   --cr {a.cr:g} --theta-div {a.theta_div:g} --cells {a.cells:g}
# Gas: ideal, gamma {g:g}, R {RS:g} J/(kg K) (M = {8314.46 / RS:.1f} g/mol), cp {CP_SI:.6g}, cv {CV_SI:.6g}; Fuel -> Product, Q {Q_SI:.6g} J/kg;
#   Air = inert third species with the SAME gas constants (one-gas model).  Ambient {a.pa:g} Pa, {a.Ta:g} K.
# Grid: dx = {L * 1e3:.5g} mm (throat full width {a.throat * 100:g} cm = {2 * a.ht:g} cells).  Scales: u* {US:.6g} m/s, t* {TSTAR * 1e6:.6g} us.
# Engine (half domain, y = 0 symmetry): chamber 0..{m(Lc):.4g} m, half-height {m(hc) * 100:.4g} cm; throat half-width {m(ht) * 100:.4g} cm at
#   x = {m(xt):.4g} m; diverging (max {a.theta_div:g} deg, exit angle 0) to half-width {m(he) * 100:.4g} cm at x = {m(xe):.4g} m (A_e/A* {d['area_ratio_exit']:.3f});
#   {W:g}-cell solid shell (CutSolid, slip) with a flat lip at the exit plane; still air around it.
# Design (quasi-1-D): p0 {a.p0_atm:g} atm, T0 {a.T0:g} K, chamber M {d['M_chamber_burnt']:.4f}; exit M {d['Me']:.4f}, p_e {a.pe:g} p_a,
#   u_e {U(d['ue']):.1f} m/s; ideal thrust {d['thrust_ideal'] * PS * L / 1e3:.2f} kN per m of depth (full nozzle), C_F {d['CF']:.4f},
#   Isp ~{Isp:.0f} s, mdot {d['mdot_full'] * RHOS * US * L:.3f} kg/(s m); jet M_j {d['Mj']:.4f}, half-width {m(d['hj']) * 100:.2f} cm,
#   shock-cell length ~{m(d['shock_cell_length']):.3f} m (planar linear theory).
# Injector (x = 0, 0 <= y <= {m(hc):.5g} m): rho u = {MDOT:.6g} kg/(m^2 s), T = {Tf if not a.cold else K(T_IN):.6g} K; rest of the left face: NSCBC
#   ambient face (entrainment) with a sponge.  Start: steady quasi-1-D flow in the engine (M fit {e1:.1e}/{e2:.1e}),
#   fresh slab at the plate, still air outside.
# ============================================================================
plot_file = output

amr.plot_dt          = {PLOT_DT:.6g}
amr.max_grid_size    = 32
amr.blocking_factor  = 8
amr.regrid_int       = 10
amr.grid_eff         = 0.8
amr.max_level        = 0
amr.n_cell           = {NX} {NY}        # dx = dy = {L:.10g} m
amr.n_error_buf      = 4

geometry.prob_lo     = 0.0 0.0 0.0
geometry.prob_hi     = {m(NX):.10g} {m(NY):.10g} 0.0
geometry.is_periodic = 0 0 0

timestep            = {T(1e-4):.6g}
dynamictimestep.on  = 1
dynamictimestep.verbose = 0
dynamictimestep.max = {T(5e-2):.6g}
dynamictimestep.min = {T(1e-9):.6g}
cfl                 = 0.3
cfl_v               = 0.3
nghost              = 4
stop_time           = {STOP:.6g}

### ENGINE WALLS = CUTSOLID, slip ###
cutsolid.on = 1
cutsolid.slip = 1
cutsolid.wall_fix = 2
cutsolid.phi.ic.type = expression
cutsolid.phi.ic.expression.region0 = "{PHI}"
cutsolid.density.ic.type = constant
cutsolid.density.ic.constant.value = {RHOS:.10g}
cutsolid.momentum.ic.type = constant
cutsolid.momentum.ic.constant.value = 0.0 0.0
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
pressure0.ic.type = expression
pressure0.ic.expression.region0 = "{P_IC}"
density1.ic.type = expression
density1.ic.expression.region0 = "{RHO_IC}"
velocity1.ic.type = expression
velocity1.ic.expression.region0 = "{UX_IC}"
velocity1.ic.expression.region1 = "{UY_IC}"
pressure1.ic.type = expression
pressure1.ic.expression.region0 = "{P_IC}"

epsilon = {0.1 * L:.10g}
sigma   = 0.0
Dv      = 0.0
pref    = 0.0
small   = {1e-6 * RHOS:.6g}
ghost_rho_consistent = 1
grav    = 0.0

### BOUNDARY CONDITIONS ###
nscbc.supersonic_outflow = 1
nscbc.supersonic_mach = 0.9
nscbc.xlo.type     = outflow
nscbc.xlo.target_p = {P_A:.10g}
nscbc.xlo.target_u = 0.0
nscbc.xlo.target_v = 0.0
nscbc.xlo.sigma    = 0.5
nscbc.xlo.beta     = 0.5
nscbc.xlo.patch.on   = 1
nscbc.xlo.patch.lo   = {m(-1):.10g} {m(-1):.10g}
nscbc.xlo.patch.hi   = {m(1):.10g} {m(hc):.10g}
nscbc.xlo.patch.mdot = {MDOT:.10g}
nscbc.xlo.patch.T    = {K(T_IN):.10g}
nscbc.yhi.type     = outflow
nscbc.yhi.target_p = {P_A:.10g}
nscbc.yhi.target_u = 0.0
nscbc.yhi.target_v = 0.0
nscbc.yhi.sigma    = 0.5
nscbc.yhi.beta     = 0.5
nscbc.xhi.type     = outflow
nscbc.xhi.target_p = {P_A:.10g}
nscbc.xhi.target_u = 0.0
nscbc.xhi.target_v = 0.0
nscbc.xhi.sigma    = 0.5
nscbc.xhi.beta     = 0.5
# sponges: top face everywhere; right face for y >= {m(XHI_LO):.4g} m; left face for y >= {m(XLO_LO):.4g} m (above the engine wall)
sponge.on = 1
sponge.faces = yhi xhi xlo
sponge.width = {m(20):.10g}
sponge.strength = {0.5 / TSTAR:.10g}
sponge.p = {P_A:.10g}
sponge.T = {T_A:.10g}
sponge.u = 0 0
sponge.Y1 = 0 0 1
sponge.xhi.lo = 0 {m(XHI_LO):.10g}
sponge.xhi.hi = 1e9 1e9
{XHI_RELAX}sponge.xlo.lo = 0 {m(XLO_LO):.10g}
sponge.xlo.hi = 1e9 1e9
eta.bc.type.xlo = neumann
eta.bc.type.xhi = neumann
eta.bc.type.ylo = REFLECT_EVEN
eta.bc.type.yhi = neumann
density.bc.type.xlo  = nscbc_outflow
density.bc.type.xhi  = nscbc_outflow
density.bc.type.ylo  = REFLECT_EVEN
density.bc.type.yhi  = nscbc_outflow
density0.bc.type.xlo = neumann
density0.bc.type.xhi = neumann
density0.bc.type.ylo = REFLECT_EVEN
density0.bc.type.yhi = neumann
density1.bc.type.xlo = neumann
density1.bc.type.xhi = neumann
density1.bc.type.ylo = REFLECT_EVEN
density1.bc.type.yhi = neumann
energy.bc.type.xlo   = nscbc_outflow
energy.bc.type.xhi   = nscbc_outflow
energy.bc.type.ylo   = REFLECT_EVEN
energy.bc.type.yhi   = nscbc_outflow
momentum.bc.type.xlo = nscbc_outflow nscbc_outflow
momentum.bc.val.xlo  = {MDOT:.10g} 0.0
momentum.bc.type.xhi = nscbc_outflow nscbc_outflow
momentum.bc.type.ylo = REFLECT_EVEN REFLECT_ODD
momentum.bc.type.yhi = nscbc_outflow nscbc_outflow
# species (PARTIAL DENSITIES rho Y_k, kg/m^3): injector {'Product' if a.cold else 'Fuel'} over the chamber, Air above
species.bc.type.xlo = dirichlet
species.bc.val.xlo  = "{'0.0' if a.cold else '(y <= %.10g)*%.10g' % (m(hc), RHO_IN)}" "{'(y <= %.10g)*%.10g' % (m(hc), RHO_IN) if a.cold else '0.0'}" "(y > {m(hc):.10g})*{RHO_AIR:.10g}"
species.bc.type.xhi = neumann
species.bc.type.ylo = REFLECT_EVEN
species.bc.type.yhi = neumann

eta_refinement_criterion   = 1e10
omega_refinement_criterion = 1e10
gradu_refinement_criterion = 1e10
p_refinement_criterion     = 1e10
rho_refinement_criterion   = 1e10
cutoff = 1e-16

m0.ic.constant.value = 0.0
u0.ic.constant.value = 0.0 0.0
q.ic.constant.value  = 0.0 0.0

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
species.ic.expression.region0 = "{YF_IC}"
species.ic.expression.region1 = "{YP_IC}"
species.ic.expression.region2 = "{YA_IC}"
{CHEM}"""
name = "input_Rocket_Engine_SI" + ("_Cold" if a.cold else "") + ("_Short" if a.box == "short" else "")
out = a.out or os.path.join(HERE, "..", name)
open(out, "w").write(deck)
print("wrote", os.path.relpath(out), "| box %d x %d (%d cells) = %.3f x %.3f m, dx %.4g mm, stop %.4g s (%.0f t*), plot_dt %.3g s" % (
    NX, NY, NX * NY, m(NX), m(NY), L * 1e3, STOP, STOP / TSTAR, PLOT_DT))
print("  scales: L %.6g m, u* %.6g m/s, t* %.6g s, rho* %.6g kg/m3, p* %.6g Pa" % (L, US, TSTAR, RHOS, PS))
print("  design: p0 %g atm, T0 %g K, Me %.3f, Ae/A* %.3f, ue %.0f m/s, Isp %.0f s, F %.1f kN/m, mdot %.2f kg/(s m), L_s %.3f m"
      % (a.p0_atm, a.T0, d["Me"], d["area_ratio_exit"], U(d["ue"]), Isp, d["thrust_ideal"] * PS * L / 1e3,
         d["mdot_full"] * RHOS * US * L, m(d["shock_cell_length"])))
