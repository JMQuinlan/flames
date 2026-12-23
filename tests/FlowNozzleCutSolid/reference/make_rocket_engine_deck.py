#!/usr/bin/env python3
"""[2026-12-20] Write the PLANAR ROCKET ENGINE deck from the quasi-1-D design (reference/rocket_design.py).

    python3 tests/FlowNozzleCutSolid/reference/make_rocket_engine_deck.py [--pe 1.3] [--ht 12] [--cr 3] [--cells 4]
          [--box short] [--cold] [--out tests/FlowNozzleCutSolid/input_Rocket_Engine]

What changed from input_Rocket_Feed (user review 2026-12-20):
  * COMBUSTION IN THE CHAMBER at low Mach (M ~ 0.2 burnt), not at the throat: the old deck burnt at M ~ 1 (thermal
    choking) and its cold-gas injector flux needed a 3x chamber pressure to pass the hot throat -> exit 3x ambient,
    plume 2-3x the exit width.  The new injector flux is sized for the HOT throat, so p0 = 1 (10 atm) and the exit is
    --pe (1.3) x ambient: a slightly under-expanded plume.
  * The injector imposes the FRESH state: fixed mass flux (nscbc.xlo.patch.mdot), fresh temperature
    (nscbc.xlo.patch.T, new 2026-12-20) and Fuel (species.bc dirichlet expression over the injector, Air above it).
  * IGNITED START: the chamber and nozzle start in the STEADY quasi-1-D BURNT flow (a diaphragm at the exit plane),
    the fresh mixture only in the pilot box at the plate.  The old cold-fuel start blew ~460 units of
    unburnt fuel out of the nozzle before the flame held; it recirculated outside the nozzle and lit at t ~ 436.
  * Box sized for --cells shock cells (linear theory) and a plume ~1/3 of the box height, sponges kept clear of it.
--box short: a short plume box (exit + 1 shock cell) for the component tests.
--cold:      no chemistry: the injector feeds BURNT gas at the chamber state (T_chamber), so the nozzle is a pure
             isentropic test (chamber p0, exit Mach, exit pressure, thrust vs quasi-1-D theory).
"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rocket_design as RD

ap = argparse.ArgumentParser()
ap.add_argument("--pe", type=float, default=1.3)
ap.add_argument("--ht", type=float, default=12.0)
ap.add_argument("--cr", type=float, default=3.0)
ap.add_argument("--cells", type=int, default=4)
ap.add_argument("--box", default="full", choices=("full", "short"))
ap.add_argument("--cold", action="store_true")
ap.add_argument("--stop", type=float, default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--ymax", type=float, default=None)    # override the box half-height (start-up cap needs ~2x the steady plume)
ap.add_argument("--xhi-lo", type=float, default=None)
ap.add_argument("--xmax", type=float, default=None)    # override the box length
ap.add_argument("--xhi-relax-u", type=int, default=None)  # sponge.xhi.relax_u (0: right-face sponge keeps the velocity)  # override the lower edge of the right-face sponge
a = ap.parse_args()
d = RD.design(pe_ratio=a.pe, ht=a.ht, cr=a.cr, n_cells=a.cells)
PI = "3.14159265358979"
hc, ht, he, Lc, Lcv, Ld = d["hc"], d["ht"], d["he"], d["Lc"], d["Lcv"], d["Ld"]
xt, xe, W, DX = d["x_throat"], d["x_exit"], d["wall"], d["dx"]
P_A, T_A = d["p_a"], d["T_a"]
XMAX, YMAX = d["xmax"], d["ymax"]
if a.box == "short":
    XMAX = 8 * int((xe + d["shock_cell_length"] + 40) / 8 + 1)
    YMAX = 8 * int((max(d["hj"] * 2.5, hc + W + 40) + 20) / 8 + 1)
if a.xmax is not None:
    XMAX = 8 * int(a.xmax / 8 + 0.999)
if a.ymax is not None:
    YMAX = 8 * int(a.ymax / 8 + 0.999)
STOP = a.stop if a.stop is not None else (6 * d["transit_time"] if a.box == "full" else 120.0)
PLOT_DT = 2.0

# wall half-height and slope as parser expressions (same formulas as rocket_design.contour)
s1 = "min(max((x-%g)/%g,0.0),1.0)" % (Lc, Lcv)
s2 = "min(max((x-%g)/%g,0.0),1.0)" % (xt, Ld)
H = "((x<=%g)*%g + (x>%g)*(x<=%g)*(%g+%g*0.5*(1.0+cos(%s*%s))) + (x>%g)*(%g+%g*0.5*(1.0-cos(%s*%s))))" % (
    Lc, hc, Lc, xt, ht, hc - ht, PI, s1, xt, ht, he - ht, PI, s2)
DH = "((x>%g)*(x<=%g)*(-%g*0.5*%s/%g*sin(%s*%s)) + (x>%g)*(%g*0.5*%s/%g*sin(%s*%s)))" % (
    Lc, xt, hc - ht, PI, Lcv, PI, s1, xt, he - ht, PI, Ld, PI, s2)
DIST = "((%s - abs(y))/sqrt(1.0 + %s*%s))" % (H, DH, DH)          # signed normal distance to the inner wall
PHI = "0.5*(1.0 + tanh(max(max(%s, -(%s) - %g), x - %g)/%g))" % (DIST, DIST, W, xe, 1.5 * DX)
INSIDE = "((x <= %g)*((%s) >= 0))" % (xe, DIST)
X_HOLD = (10.0, 60.0)                                             # FLAME HOLDER (pilot box) x-range in the chamber
TAU_HOLD = 15.0                                                   # its burn time
# [2026-12-20] a 4-cell holder with tau 0.2 burnt each fresh CELL in a burst as it entered (fresh u 0.07 -> one cell
#   every ~14 time units): pulsed heat release, hot/cold entropy slabs 15 cells apart, chamber p rms 7 % (period
#   13-16 = the cell-entry time).  A long holder with a slow burn spreads the heat release over many cells.
X_FRESH = 12.0                                                    # fresh slab of the IC: plate .. middle of the holder
# [2026-12-20] combustion only in the flame holder (chem.T_min huge -> no Arrhenius anywhere): a flame burning ON the
#   injector plate pulsed (chamber p +-9 %, T pockets 6-15) and the injector face then saw cold fuel against hot
#   burnt gas, so its Riemann flux delivered +20 % mass.  With a fixed burn zone a little downstream the plate only
#   ever sees cold fresh gas (the case the cold test validated) and the heat is released at the chamber Mach number.
if a.cold:
    T_IN, Y_IN = d["T_chamber"], ("0.0", "1.0", "0.0")
else:
    T_IN, Y_IN = d["T_fresh"], ("1.0", "0.0", "0.0")
P_CH, T_CH = d["p_chamber"], d["T_chamber"]
FRESH = "(%s*(x < %g))" % (INSIDE, X_FRESH) if not a.cold else "0.0"
# IC = the STEADY quasi-1-D flow inside the engine (a start from rest drove a piston wave from the injector: chamber
#   p +22%, ringing for > 100 time units in the cold test).  M(x): chamber constant M_b; converging / diverging
#   sections a degree-10 polynomial fit of the isentropic area-Mach solution in s1 / s2; v = u h'(x) y / h(x).
import numpy as np
def _fit(xs, sup, s):
    hh, _ = RD.contour(xs, d)
    M = np.array([RD.M_from_area(float(h_) / ht, sup) for h_ in hh])
    c = np.polynomial.polynomial.polyfit(s, M, 10)
    return c, np.max(np.abs(np.polynomial.polynomial.polyval(s, c) - M) / M)
def _horner(c, var):
    e = "%.10e" % c[-1]
    for q in c[-2::-1]: e = "(%.10e + %s*%s)" % (q, var, e)
    return e
xs1 = np.linspace(Lc, xt, 400); xs2 = np.linspace(xt, xe, 400)
c1, e1 = _fit(xs1, False, (xs1 - Lc) / Lcv); c2, e2 = _fit(xs2, True, (xs2 - xt) / Ld)
assert e1 < 2e-3 and e2 < 2e-3, (e1, e2)
MX = "((x <= %g)*%.10e + (x > %g)*(x <= %g)*%s + (x > %g)*%s)" % (Lc, d["M_chamber_burnt"], Lc, xt, _horner(c1, s1), xt, _horner(c2, s2))
TT = "(1.0/(1.0 + %g*%s*%s))" % (0.5 * (RD.G - 1), MX, MX)              # T/T0
T_B = "(%g*%s)" % (d["T0_burnt"], TT)
P_B = "(%g*%s^%g)" % (d["p0"], TT, RD.G / (RD.G - 1))
U_B = "(%s*sqrt(%g*%g*%s))" % (MX, RD.G, RD.R, T_B)
pf, Tf, uf = d["p_fresh"], d["T_fresh"], d["u_fresh"]
T_IC = "(%s*((1-%s)*%s + %s*%g) + %g*(1-%s))" % (INSIDE, FRESH, T_B, FRESH, Tf, T_A, INSIDE)
P_IC = "(%s*((1-%s)*%s + %s*%g) + %g*(1-%s))" % (INSIDE, FRESH, P_B, FRESH, pf, P_A, INSIDE)
RHO_IC = "(%s/(%g*%s))" % (P_IC, RD.R, T_IC)
UX_IC = "(%s*((1-%s)*%s + %s*%g))" % (INSIDE, FRESH, U_B, FRESH, uf)
UY_IC = "(%s*(1-%s)*%s*%s*y/%s)" % (INSIDE, FRESH, U_B, DH, H)
YF_IC = FRESH
YP_IC = "(%s - %s)" % (INSIDE, FRESH) if not a.cold else INSIDE
YA_IC = "(1 - %s)" % INSIDE
IC_NOTE = "steady quasi-1-D flow (M fit error %.1e / %.1e)" % (e1, e2)
MDOT = d["mdot_injector"]
RHO_IN = d["p_chamber"] / (RD.R * d["T_chamber"]) if a.cold else d["rho_fresh"]

# sponge transverse limits: right face only above the plume, left face only above the engine wall
XHI_LO = 8 * int((d["plume_halfwidth_end"] + 40) / 8 + 1)
XLO_LO = hc + W + 20
XHI_RELAX = "" if a.xhi_relax_u is None else f"sponge.xhi.relax_u = {a.xhi_relax_u:d}           # 0: right-face sponge relaxes p/T only (outflow not braked)\n"
if a.xhi_lo is not None:
    XHI_LO = a.xhi_lo
CHEM = "" if a.cold else f"""chem.on = 1
chem.reactant = Fuel
chem.product  = Product
chem.A  = 16.439737879300335
chem.Ta = 20.0
chem.Q  = 50.0
chem.T_min = 1.0e6                   # no Arrhenius burning anywhere: the mixture burns only in the flame holder
chem.pilot.on  = 1                    # FLAME HOLDER: forced burn 1/tau, full chamber height
chem.pilot.lo  = {X_HOLD[0]:g} 0.0
chem.pilot.hi  = {X_HOLD[1]:g} {hc:g}
chem.pilot.tau = {TAU_HOLD:g}
"""
deck = f"""#@ [2d]
#@ exe=hydro2
#@ dim=2
#@
# ============================================================================
# [2026-12-20] FlowNozzleCutSolid / PLANAR ROCKET ENGINE{' (COLD NOZZLE TEST: no chemistry)' if a.cold else ''}{' (SHORT BOX)' if a.box == 'short' else ''}
# Written by reference/make_rocket_engine_deck.py from the quasi-1-D design reference/rocket_design.py
#   (--pe {a.pe:g} --ht {a.ht:g} --cr {a.cr:g} --cells {a.cells:d}); do not edit by hand.
# Gas: ideal, gamma 1.2, cp 6, cv 5 (R = 1); one-step Fuel -> Product, Q = 50, Ta = 20 (input_Detonation chemistry);
#   Air = inert third species, same gas constants.
# Engine (half domain, y = 0 symmetry): chamber 0 <= x <= {Lc:g}, half-height {hc:g}; cosine converging to the throat
#   half-height {ht:g} at x = {xt:.2f}; cosine diverging (max {d['theta_div_max']:g} deg, exit angle 0) to he = {he:.3f} at x = {xe:.2f};
#   {W:g}-cell solid shell (CutSolid, slip) with a flat lip at the exit plane; still 1 atm air around it.
# Design: burnt p0 = {d['p0']:g} (10 atm), T0 = {d['T0_burnt']:.4f}; chamber burnt M {d['M_chamber_burnt']:.4f}; exit M {d['Me']:.4f},
#   p_e = {d['pe_ratio']:g} p_a; ideal thrust (full nozzle, per depth) {d['thrust_ideal']:.4f}, C_F {d['CF']:.4f};
#   jet M_j {d['Mj']:.4f}, h_j {d['hj']:.3f}, shock-cell length ~{d['shock_cell_length']:.1f} (linear theory).
# Injector (x = 0, 0 <= y <= {hc:g}): rho u = {MDOT:.6f}, T = {T_IN:.6f}, {'Product' if a.cold else 'Fuel'} (fresh state from the Rayleigh
#   design, u = {d['u_fresh']:.5f}); the rest of the left face is an NSCBC ambient face (entrainment) with a sponge.
# Start: {IC_NOTE} inside the engine (burnt; fresh slab at the plate), still air outside (diaphragm at the exit).
# ============================================================================
plot_file = output

amr.plot_dt          = {PLOT_DT}
amr.max_grid_size    = 32
amr.blocking_factor  = 8
amr.regrid_int       = 10
amr.grid_eff         = 0.8
amr.max_level        = 0
amr.n_cell           = {int(XMAX / DX)} {int(YMAX / DX)}        # dx = dy = {DX:g}
amr.n_error_buf      = 4

geometry.prob_lo     = 0.0 0.0 0.0
geometry.prob_hi     = {XMAX:g} {YMAX:g} 0.0
geometry.is_periodic = 0 0 0

timestep            = 1e-4
dynamictimestep.on  = 1
dynamictimestep.verbose = 0
dynamictimestep.max = 5e-2
dynamictimestep.min = 1e-9
cfl                 = 0.3
cfl_v               = 0.3
nghost              = 4
stop_time           = {STOP:g}

### ENGINE WALLS = CUTSOLID, slip ###
cutsolid.on = 1
cutsolid.slip = 1
cutsolid.wall_fix = 2           # species at wall faces from the fluid cell, solid species frozen, species-consistent redistribution
cutsolid.phi.ic.type = expression
cutsolid.phi.ic.expression.region0 = "{PHI}"
cutsolid.density.ic.type = constant
cutsolid.density.ic.constant.value = 1.0
cutsolid.momentum.ic.type = constant
cutsolid.momentum.ic.constant.value = 0.0 0.0
cutsolid.pressure.ic.type = constant
cutsolid.pressure.ic.constant.value = 1.0
phi_refinement_criterion = 0.1

### PHASES (phase 0 a trace of the same gas) ###
eta.ic.type = constant
eta.ic.constant.value = 1.0e-6
eos0.gamma = 1.2
eos0.p0    = 0.0
eos0.cp = 6.0
eos0.cv = 5.0
mu0 = 0.0
mu0_b = 0.0
eos1.gamma = 1.2
eos1.p0    = 0.0
eos1.cp = 6.0
eos1.cv = 5.0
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

epsilon = 0.1
sigma   = 0.0
Dv      = 0.0
pref    = 0.0
small   = 1e-6
ghost_rho_consistent = 1
grav    = 0.0

### BOUNDARY CONDITIONS ###
# every open face is an NSCBC pressure outflow at p_a (entrainment may flow in); the left face carries the injector
# patch over the chamber 0 <= y <= {hc:g}; sponges (relax to still air) keep entrainment inflow slow at the faces.
nscbc.supersonic_outflow = 1
nscbc.supersonic_mach = 0.9
nscbc.xlo.type     = outflow
nscbc.xlo.target_p = {P_A:g}
nscbc.xlo.target_u = 0.0
nscbc.xlo.target_v = 0.0
nscbc.xlo.sigma    = 0.5
nscbc.xlo.beta     = 0.5
nscbc.xlo.patch.on   = 1
nscbc.xlo.patch.lo   = -1.0 -1.0
nscbc.xlo.patch.hi   = 1.0 {hc:g}
nscbc.xlo.patch.mdot = {MDOT:.8f}
nscbc.xlo.patch.T    = {T_IN:.8f}
nscbc.yhi.type     = outflow
nscbc.yhi.target_p = {P_A:g}
nscbc.yhi.target_u = 0.0
nscbc.yhi.target_v = 0.0
nscbc.yhi.sigma    = 0.5
nscbc.yhi.beta     = 0.5
nscbc.xhi.type     = outflow
nscbc.xhi.target_p = {P_A:g}
nscbc.xhi.target_u = 0.0
nscbc.xhi.target_v = 0.0
nscbc.xhi.sigma    = 0.5
nscbc.xhi.beta     = 0.5
# sponges: top face everywhere; right face only for y >= {XHI_LO:g} (plume half-width at the box end ~{d['plume_halfwidth_end']:.0f});
#   left face only for y >= {XLO_LO:g} (above the engine wall); each tapers to 0 over one width below its limit.
sponge.on = 1
sponge.faces = yhi xhi xlo
sponge.width = 20
sponge.strength = 0.5
sponge.p = {P_A:g}
sponge.T = {T_A:g}
sponge.u = 0 0
sponge.Y1 = 0 0 1
sponge.xhi.lo = 0 {XHI_LO:g}
sponge.xhi.hi = 1e9 1e9
{XHI_RELAX}sponge.xlo.lo = 0 {XLO_LO:g}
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
momentum.bc.val.xlo  = {MDOT:.8f} 0.0
momentum.bc.type.xhi = nscbc_outflow nscbc_outflow
momentum.bc.type.ylo = REFLECT_EVEN REFLECT_ODD
momentum.bc.type.yhi = nscbc_outflow nscbc_outflow
# species: the injector feeds {'Product' if a.cold else 'Fuel'} over the chamber, the rest of the left face is Air
species.bc.type.xlo = dirichlet
# (species.mf holds PARTIAL DENSITIES rho Y_k: the values are the design densities of the injected / ambient gas)
species.bc.val.xlo  = "{'0.0' if a.cold else '(y <= %g)*%.8f' % (hc, RHO_IN)}" "{'(y <= %g)*%.8f' % (hc, RHO_IN) if a.cold else '0.0'}" "(y > {hc:g})*{P_A / (RD.R * T_A):.8f}"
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
name = "input_Rocket_Engine" + ("_Cold" if a.cold else "") + ("_Short" if a.box == "short" else "")
out = a.out or os.path.join(HERE, "..", name)
open(out, "w").write(deck)
print("wrote", os.path.relpath(out), "| box %g x %g (%d cells), stop %g" % (XMAX, YMAX, int(XMAX / DX) * int(YMAX / DX), STOP))
