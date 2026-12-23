#!/usr/bin/env python3
"""[2026-12-17] Write tests/FlowNozzleCutSolid/input_Rocket: the reactive converging-diverging nozzle of input_Detonation
as a ROCKET firing into a 1 atm air block, half domain (y = 0 symmetry plane), flame held at the throat by the
chem.pilot igniter box.
    python3 tests/FlowNozzleCutSolid/reference/make_rocket_deck.py [u_in] [--long]
--long writes input_Rocket_Long instead: the Mach-diamond run (long plume box x <= 800, y <= 128, dx 1.0, t <= 250,
plot_dt 2, xhi ZERO-GRADIENT outflow -- the NSCBC outflow of run 5 blew up when the starting shock reached it).
u_in = injector (NSCBC inflow) velocity; default the cold isentropic inlet velocity (M_in 0.312).  Raising it pushes
more mixture through and pressurises the chamber.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv, _argv = sys.argv[:1], sys.argv          # make_detonation_ic prints and writes its own deck on import
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    import make_detonation_ic as D
sys.argv = _argv
LONG = "--long" in _argv
FEED = "--feed" in _argv          # [2026-12-17] finite-thickness nozzle wall, air around it fed from an NSCBC left face
LONG = LONG or FEED
_argv = [a for a in _argv if a not in ("--long", "--feed")]

G, XT, LD, HI, HT, HE = D.G, D.XT, D.LD, D.HI, D.HT, D.HE
XE = XT + LD                     # nozzle exit plane
XMAX, YMAX, DX = 320.0, 96.0, 0.5   # [run 2] YMAX 60 -> 96 (192 cells, a multiple of blocking_factor 8): the starting plume reached y = 60
STOP, PLOT_DT = 120.0, 1.0
if LONG:   # [2026-12-17] Mach diamonds: shock-cell length ~1.2 D sqrt(Mj^2 - 1) ~ 150 (D = 60, Mj 2.35) -> ~4 cells in 640
    XMAX, YMAX, DX, STOP, PLOT_DT = 800.0, 128.0, 1.0, 250.0, 2.0
if FEED:   # the t = 490 plume of input_Rocket_Long reached y ~ 110: taller box, longer firing
    YMAX, STOP = 192.0, 750.0
W_WALL = 6.0   # [feed] nozzle wall thickness (normal), 6 cells
P0, P_AMB, T_AMB = 1.0, 0.1, 1.0  # chamber stagnation 10 atm (nondim 1), ambient 1 atm, ambient T = T0
M_IN = D.Mu[0]
T_IN = 1.0 / (1.0 + 0.5 * (G - 1) * M_IN ** 2)
U_COLD = M_IN * np.sqrt(G * T_IN)
U_IN = float(_argv[1]) if len(_argv) > 1 else U_COLD
MDOT_IN = U_IN * T_IN ** (1.0 / (G - 1))     # injector mass flux rho_in u_in (rho_in = T_in^(1/(gamma-1)), p0 = rho0 = 1)

# phi: fluid inside the nozzle (|y| < h, normal-distance tanh as input) OR downstream of the exit plane
phi_in = open(os.path.join(HERE, "..", "input")).read()
expr = [l for l in phi_in.splitlines() if l.startswith("cutsolid.phi.ic.expression.region0")][0].split("=", 1)[1].strip()
inner = expr.strip('"')
assert inner.startswith("0.5*(1.0 + tanh(") and inner.endswith("/eps))")
dist = inner[len("0.5*(1.0 + tanh("):-len("/eps))")]          # signed normal distance to the nozzle wall
PHI = '"0.5*(1.0 + tanh(max(%s, x - %g)/eps))"' % (dist, XE)
if FEED:   # solid only in a shell 0 < -dist < W_WALL around the nozzle, x <= XE (flat lip at the exit plane)
    PHI = '"0.5*(1.0 + tanh(max(max(%s, -(%s) - %g), x - %g)/eps))"' % (dist, dist, W_WALL, XE)

T, RHO, P, U = D.T, D.RHO, D.P, D.U
inside = "(x <= %g)" % XE
outside = "(x > %g)" % XE
if FEED:   # nozzle gas only inside the nozzle; air everywhere else (beside the nozzle and downstream)
    import re as _re   # the IC expressions have no constants: put the numbers into the wall distance
    dist_num = _re.sub(r"\b(hi|ht|he|xt|Ld)\b", lambda m: "%g" % dict(hi=HI, ht=HT, he=HE, xt=XT, Ld=LD)[m.group(1)], dist)
    inside = "((x <= %g)*((%s) >= 0))" % (XE, dist_num)
    outside = "(1 - %s)" % inside
RHO_E = "%s*%s + %g*%s" % (RHO, inside, P_AMB / T_AMB, outside)
P_E = "%s*%s + %g*%s" % (P, inside, P_AMB, outside)
U_E = "%s*%s" % (U, inside)

NSCBC_XHI = ("# [long] xhi: zero-gradient outflow (no NSCBC)\n" if LONG and not FEED else
             "nscbc.xhi.type     = outflow\nnscbc.xhi.target_p = %g\nnscbc.xhi.target_u = 0.0\n"
             "nscbc.xhi.target_v = 0.0\nnscbc.xhi.sigma    = 0.5\nnscbc.xhi.beta     = 0.5\n" % P_AMB)
XHI = "neumann" if LONG and not FEED else "nscbc_outflow"
XLO_M = "dirichlet dirichlet" if not FEED else "nscbc_outflow nscbc_outflow"
XLO_RE = "neumann" if not FEED else "nscbc_outflow"
YHI = "neumann" if not FEED else "nscbc_outflow"
FEED_NSCBC = "" if not FEED else (
    "# [feed] every open face is an NSCBC pressure outflow at p_amb (entrainment can flow IN through it); the left face\n"
    "#   carries the fixed-mass-flux INJECTOR PATCH over the nozzle inlet 0 <= y <= hi (nscbc.xlo.patch, 2026-12-17);\n"
    "#   nscbc.supersonic_outflow: no incoming-wave relaxation where the outflow is supersonic (the starting blast)\n"
    "nscbc.supersonic_outflow = 1\n"
    "#   supersonic_mach 0.9: switch BEFORE M = 1 -- the relaxed wave is divided by (u - a) -> 0 as M -> 1 (run\n"
    "#   rocket_feed2 died at t = 444.3 with the right-face outflow at M 0.91-1.02)\n"
    "nscbc.supersonic_mach = 0.9\n"
    "nscbc.xlo.type     = outflow\nnscbc.xlo.target_p = %g\nnscbc.xlo.target_u = 0.0\nnscbc.xlo.target_v = 0.0\n"
    "nscbc.xlo.sigma    = 0.5\nnscbc.xlo.beta     = 0.5\n"
    "nscbc.xlo.patch.on   = 1\nnscbc.xlo.patch.lo   = -1.0 -1.0\nnscbc.xlo.patch.hi   = 1.0 %g\nnscbc.xlo.patch.mdot = %.6f\n"
    "nscbc.yhi.type     = outflow\nnscbc.yhi.target_p = %g\nnscbc.yhi.target_u = 0.0\nnscbc.yhi.target_v = 0.0\n"
    "nscbc.yhi.sigma    = 0.5\nnscbc.yhi.beta     = 0.5\n"
    "# [feed, 2026-12-17] SPONGE along the top face: the plume's entrainment pulled SUPERSONIC inflow through the NSCBC\n"
    "#   top (K ~ 1 - M^2 < 0 -> the face drives p away from p_amb; run rocket_feed1 went to rho 1e-5, T 5500 at y = 192).\n"
    "#   The outer 20 cells relax to still 1 atm air (sponge.*), so the NSCBC face only sees slow ambient gas.\n"
    "# [feed, 2026-12-18] ...and along the RIGHT face above the jet (sponge.xhi.lo/hi: full strength for y >= 80,\n"
    "#   tapering to 0 by y = 60): run rocket_feed3 died at t = 562.9 from runaway INFLOW (|u| 13 -> 60, rho 0.004)\n"
    "#   through the right NSCBC face at y ~ 144 in the plume's mixing layer; the jet core (y < 60) is not braked.\n"
    "#   [2026-12-19] ...and along the LEFT face above the nozzle wall (sponge.xlo.lo/hi: full strength for y >= 50, tapering\n"
    "#   to 0 by y = 30, the nozzle interior untouched): rocket_feed6/7 died at t = 335.2 from runaway entrainment INFLOW\n"
    "#   (u 1.7 -> 5, p 0.34 p_amb) through the left NSCBC face at y ~ 36; restart rocket_feed8 (t = 320) with it held u < 1.3.\n"
    "sponge.on = 1\nsponge.faces = yhi xhi xlo\nsponge.width = 20\nsponge.strength = 0.5\nsponge.p = %g\nsponge.T = %g\n"
    "sponge.u = 0 0\nsponge.Y1 = 0 0 1\nsponge.xhi.lo = 0 80\nsponge.xhi.hi = 1e9 1e9\nsponge.xlo.lo = 0 50\nsponge.xlo.hi = 1e9 1e9\n" % (P_AMB, HI, MDOT_IN, P_AMB, P_AMB, T_AMB))
NUMERICS = ("# [feed, 2026-12-18] user's validated scheme: HLLC + MUSCL2 + RK3 (HLLE/minmod run rocket_feed1-4 lost total\n"
            "#   enthalpy in the M > 2.5 plume core until p hit the floor)\n"
            "integration.type    = RungeKutta\nintegration.rk.type = 3\nRiemann_Solver.type = hllc\nLimiter.type        = muscl2\n") if FEED else \
    "Riemann_Solver.type = hlle\nLimiter.type        = minmod\n"
deck = f"""#@ [2d]
#@ exe=hydro2
#@ dim=2
#@
# ============================================================================
# [2026-12-17] FlowNozzleCutSolid / ROCKET: premixed one-step mixture injected into a chamber, lit at the THROAT by an
# igniter box (chem.pilot), the products expanding through the diverging nozzle into a 1 atm AIR block.
# Written by reference/make_rocket_deck.py (do not edit by hand).
#
# Gas + chemistry = input_Detonation / tests/FlowChemistry/input_1D_Detonation: ideal gas gamma 1.2, cv 5, R 1,
# Fuel -> Product, Q = 50, Ta = 20, A for a ZND half-reaction length of 1 (D_CJ 6.81).  Air = a third, INERT species
# with the same gas constants (one EOS everywhere: an approximation, real air has gamma 1.4).
# Nozzle: half-heights inlet {HI:g}, throat {HT:g}, exit {HE:g}; throat x = {XT:g}, exit plane x = {XE:g}; CutSolid slip walls, the wall
#   ending in a vertical lip at the exit plane; AIR BLOCK x in [{XE:g}, {XMAX:g}].  HALF DOMAIN, y = 0 symmetry plane.
#   dx = {DX:g} ({1/DX:g} cells per half-reaction length: the held flame is a deflagration, not a resolved detonation).
# Pressures: chamber stagnation p0 = 1 (= 10 atm), ambient p = {P_AMB:g} (= 1 atm), T = 1.  The cold isentropic exit
#   pressure is 0.138 p0 (slightly under-expanded).
# INJECTORS: fixed mass flux at x = 0, rho u = {MDOT_IN:.4f} (u = {U_IN:.4f} at the cold isentropic inlet state; cold value {U_COLD:.4f}).  The
#   mass flow is fixed by the injectors, so the chamber pressure rises until the hot throat passes it (a real rocket).
# IGNITION ONLY AT THE THROAT: chem.T_min = 1.5 is above every cold-gas temperature (the chamber is at T <= 1, and the
#   chamber pressure rise stays far below the shock strength that would reach 1.5), so the mixture can only be lit
#   by the igniter box |x - {XT:g}| <= 2, |y| <= {HT:g} (the whole throat), which burns whatever passes through it in
#   chem.pilot.tau = 0.2.  What is watched: does the flame stay anchored at the throat, or flash back upstream
#   (numerical-diffusion deflagration or a detonation), or blow off downstream.
# Boundaries: xhi NSCBC outflow at p_amb (non-reflecting); yhi zero-gradient outflow; ylo symmetry.
# IC: the cold isentropic nozzle flow (as input_Detonation) inside, quiescent air outside.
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
stop_time           = {STOP}

### NOZZLE WALLS = CUTSOLID, slip ###
cutsolid.on = 1
cutsolid.slip = 1
cutsolid.phi.ic.type = expression
cutsolid.phi.ic.expression.constant.hi  = {HI:g}
cutsolid.phi.ic.expression.constant.ht  = {HT:g}
cutsolid.phi.ic.expression.constant.he  = {HE:g}
cutsolid.phi.ic.expression.constant.xt  = {XT:g}
cutsolid.phi.ic.expression.constant.Ld  = {LD:g}
cutsolid.phi.ic.expression.constant.eps = {1.5 * DX:g}     # 1.5 dx
cutsolid.phi.ic.expression.region0 = {PHI}
cutsolid.density.ic.type = constant
cutsolid.density.ic.constant.value = 1.0
cutsolid.momentum.ic.type = constant
cutsolid.momentum.ic.constant.value = 0.0 0.0
cutsolid.pressure.ic.type = constant
cutsolid.pressure.ic.constant.value = 1.0
phi_refinement_criterion = 0.1

### PHASES (phase 0 a trace of the same inert gas) ###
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
density0.ic.expression.region0 = "{RHO_E}"
velocity0.ic.type = expression
velocity0.ic.expression.region0 = "{U_E}"
velocity0.ic.expression.region1 = "0.0"
pressure0.ic.type = expression
pressure0.ic.expression.region0 = "{P_E}"
density1.ic.type = expression
density1.ic.expression.region0 = "{RHO_E}"
velocity1.ic.type = expression
velocity1.ic.expression.region0 = "{U_E}"
velocity1.ic.expression.region1 = "0.0"
pressure1.ic.type = expression
pressure1.ic.expression.region0 = "{P_E}"

epsilon = 0.1
sigma   = 0.0
Dv      = 0.0
pref    = 0.0
small   = 1e-6
ghost_rho_consistent = 1   # [2026-12-19] FillGhost4BC KE from the true density (fixes the plume pressure floor)
grav    = 0.0

### BOUNDARY CONDITIONS ###
# xlo: INJECTOR PLATE = fixed mass flux rho u = {MDOT_IN:.6f} (Dirichlet momentum; density, energy, species extrapolated).
#   [run 5] runs 3-4 used an NSCBC velocity inflow: soft (relax_u 0.3) it gave way to the chamber pressure (u 0.30 ->
#   0.02, crash t = 55.8); stiff (relax_u 1, L_ref 0.1) it went unstable; xhi: NSCBC outflow at the ambient pressure; yhi: zero-gradient outflow
# (run 1 had NSCBC on yhi too: it blew up at t = 43 when the supersonic starting plume reached y = 60); ylo: symmetry
{FEED_NSCBC}{NSCBC_XHI}eta.bc.type.xlo = neumann
eta.bc.type.xhi = neumann
eta.bc.type.ylo = REFLECT_EVEN
eta.bc.type.yhi = neumann
density.bc.type.xlo  = {XLO_RE}
density.bc.type.xhi  = {XHI}
density.bc.type.ylo  = REFLECT_EVEN
density.bc.type.yhi  = {YHI}
density0.bc.type.xlo = neumann
density0.bc.type.xhi = neumann
density0.bc.type.ylo = REFLECT_EVEN
density0.bc.type.yhi = neumann
density1.bc.type.xlo = neumann
density1.bc.type.xhi = neumann
density1.bc.type.ylo = REFLECT_EVEN
density1.bc.type.yhi = neumann
energy.bc.type.xlo   = {XLO_RE}
energy.bc.type.xhi   = {XHI}
energy.bc.type.ylo   = REFLECT_EVEN
energy.bc.type.yhi   = {YHI}
momentum.bc.type.xlo = {XLO_M}
momentum.bc.val.xlo  = {MDOT_IN:.6f} 0.0
momentum.bc.type.xhi = {XHI} {XHI}
momentum.bc.type.ylo = REFLECT_EVEN REFLECT_ODD
momentum.bc.type.yhi = {YHI} {YHI}
species.bc.type.xlo = neumann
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

{NUMERICS}
### CHEMISTRY ###
species.on = 1
species.phase1.names = Fuel Product Air
species.ic.type = expression
species.ic.expression.region0 = "1.0*{inside}"
species.ic.expression.region1 = "0.0"
species.ic.expression.region2 = "1.0*{outside}"
chem.on = 1
chem.reactant = Fuel
chem.product  = Product
chem.A  = 16.439737879300335
chem.Ta = 20.0
chem.Q  = 50.0
chem.T_min = 1.5
chem.pilot.on  = 1                    # igniter box across the throat (half domain: 0 <= y <= throat half-height)
chem.pilot.lo  = {XT - 2:g} 0.0
chem.pilot.hi  = {XT + 2:g} {HT:g}
chem.pilot.tau = 0.2
"""
out = os.path.join(HERE, "..", "input_Rocket_Feed" if FEED else ("input_Rocket_Long" if LONG else "input_Rocket"))
open(out, "w").write(deck)
print(os.path.abspath(out), "u_in %.4f (cold %.4f), T_in %.4f" % (U_IN, U_COLD, T_IN))
