#!/usr/bin/env python3
"""
Chemically reacting shock / 10 um n-dodecane column decks for AIAA SciTech 2027 (2-D), and their INCLINE Slurm files.

Each deck is built FROM the existing vaporizing deck ../AIAA2027/FuelDroplet/input_C12_D10um_Ms<M>_N<N>_vap (read,
never modified) by the explicit, listed edits in edit_deck() below, so the families differ only in the physics
switches (README.md has the full deck diff):

  _vap_chem         main family: plain air carrier, film-model vaporization ON (as _vap), finite-rate chemistry of the
                    dodecane_lu mechanism (53 species, PelePhysics) ON.
  _vap_pele         control: identical to _vap_chem with chem.on = 0.  Isolates the effect of the chemistry from the
                    change of gas thermo (gamma = 1.4 air -> thermally perfect mechanism species) that chemistry forces.
  _vap_chem_premix  OPTIONAL (flagged): the same shock speed into pre-vaporised stoichiometric n-dodecane/air at 400 K
                    (the Nov 2026 det1119 carrier, where a droplet DID ignite at Ms 5).  Not a replacement for _vap_chem.

  ../../bin/tests/venv_cantera/bin/python chem_states.py    (once; writes chem_states.json, needs Cantera)
  python3 make_chem_decks.py [--flame-tag] [--legacy-defaults]  (writes input_* here, Slurm files in TryonSlurmFiles/AIAA2027_Chem)

--flame-tag adds a density-gradient refinement tag (rho_refinement_criterion = 5% of the shock density jump, the
same rule the decks use for pressure).  Hydro2 has no temperature / heat-release / species tag (TagCellsForRefinement:
eta, refine_box, phi, vorticity, grad u, grad p, grad rho only), so grad rho is the only available proxy for a flame
(and for a dense fuel-vapour cloud).  Off by default because it changes the AMR relative to the _vap decks; decks
written with it get the suffix _rtag.
--legacy-defaults pins equalize_ic_pressure, relax.trace_pT, relax.opt8, face.two_pressure to their pre-2026-11-24
defaults (suffix _legacy); see README "Comparability".
"""
import difflib, json, math, os, re, sys

sys.dont_write_bytecode = True          # do not leave a __pycache__ in ../AIAA2027/FuelDroplet
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC_DIR = os.path.join(REPO, "tests", "AIAA2027", "FuelDroplet")
SLURM_DIR = os.path.join(REPO, "TryonSlurmFiles", "AIAA2027_Chem")
INCLINE_REPO = "/home/ttryon/flames"
INCLINE_OUT = "/mmfs1/home/ttryon/flames/bin/tests/AIAA2027_Chem"
BINARY = "bin/hydro2-2d-g++-dod"        # HYDRO2_MECH=dodecane_lu build, see README.md
LEGACY = False

# the existing study's generator, imported read-only for its correlations and cost model (no files written)
import importlib.util
_spec = importlib.util.spec_from_file_location("make_fuel_decks", os.path.join(SRC_DIR, "make_fuel_decks.py"))
mfd = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mfd)
FL = mfd.FLUIDS["dodecane"]
D = 10e-6

ST = json.load(open(os.path.join(HERE, "chem_states.json")))
NAMES_GAS = ST["species"]                    # mechanism order (Hydro2 aborts on any other order)
LIQ = "C12L"

MACHS = (1.47, 2.0, 3.0, 5.0, 7.0, 10.0)
LEVELS = (2, 3)                               # finest D/dx = 100, 200 (as the existing study)
FAMILIES = {
    "chem":   dict(suffix="_vap_chem",        carrier="air",    chem=1),
    "pele":   dict(suffix="_vap_pele",        carrier="air",    chem=0),
    "premix": dict(suffix="_vap_chem_premix", carrier="premix", chem=1),
}

# ---- cost model -----------------------------------------------------------------------------------------------
# Measured 2026-12-22 (bin/opt_validation/chem1222, same binary hydro2-2d-g++-dod, Ms 5 N100, 2 ranks, wall time of
# steps 3-12 after subtracting a 2-step run): _vap 0.41 s/step, _vap_pele 2.83 s/step (6.9x), _vap_chem 3.98 s/step
# (9.7x; the whole shocked air is above chem.T_min, so the reactor already runs in every post-shock cell).  Nov 2026
# port1118/c12full (same deck + species diffusion, plot every 10 steps, 8 ranks): 17x.  Factors applied to
# make_fuel_decks.cost_hours(vap = 1), rounded up:
CHEM_FACTOR = {"chem": 12.0, "pele": 8.0, "premix": 12.0}
# allowance for burning cells, only where a phi = 1 mixture ignites within 10 run times (Nov det1119 premix Ms 5:
# per-cell cost ~10x higher once burning; a plain-air droplet burns in a small wake region at most)
BURN_FACTOR = {"chem": 1.5, "pele": 1.0, "premix": 5.0}
SCALE_EFF = 0.7                                         # extra strong-scaling loss going from 64/128 to 256/512 ranks
LAYOUT = {2: dict(nodes=2, ntasks=128), 3: dict(nodes=4, ntasks=128)}   # per node; HARD LIMIT 4 nodes (user)
WALL_CAP = 100                                          # h; longer runs restart from the last checkpoint


def film_real(s, carrier):
    """make_fuel_decks.film() (Sutherland air mu/k, Fuller Dv, Churchill-Bernstein Sh/Nu at the 1/3-rule film T),
    evaluated at the real-gas post-shock state instead of the gamma = 1.4 one.  Same correlations, same constants."""
    Ts = FL["T0"]
    T2, p2, r2, u2 = s["T2"], s["p2"], s["rho2"], s["u2"]
    Tr = Ts + (T2 - Ts) / 3.0
    mu, k = mfd.mu_air(Tr), mfd.k_air(Tr)
    Dv = mfd.fuller_D(Tr, p2, FL["W"], FL["V_fuller"])
    rho_f = p2 / (mfd.R_air * Tr)
    Re = r2 * u2 * D / mu
    Sc, Pr = mu / (rho_f * Dv), mfd.cp_air * mu / k
    Sh, Nu = mfd.churchill_bernstein(Re, Sc), mfd.churchill_bernstein(Re, Pr)
    return dict(Tr=Tr, Dv=Dv, k=k, Re=Re, Sh=Sh, Nu=Nu, delta=D / Sh, delta_T=D / Nu)


def sub1(s, pat, rep):
    """re.sub that must hit exactly once (so a change in the source deck cannot pass silently)."""
    out, n = re.subn(pat, lambda m: rep, s, flags=re.M)
    assert n == 1, (pat, n)
    return out


def edit_deck(src, name, fam, Ms, lev, flame_tag):
    f = FAMILIES[fam]
    s0 = ST[f["carrier"]][f"{Ms:g}"]
    fr = film_real(s0, f["carrier"])
    d = src
    # --- header: real-gas carrier state -----------------------------------------------------------------------
    tstar = D / s0["u2"] * math.sqrt(FL["rho"] / s0["rho2"])
    stop = float(re.search(r"(?m)^stop_time = (\S+)", d).group(1))
    carrier_txt = ("Air at rest (mechanism air, O2/N2 = 0.233/0.767 by mass)" if f["carrier"] == "air" else
                   f"Pre-vaporised stoichiometric n-dodecane/air at rest (Y_F {ST['Y_premix']['NC12H26']:.5f}, "
                   f"dew point {ST['premix_dew_K']:.0f} K)")
    eps_txt = re.search(r"(?m)^#   Case .*(epsilon = \S+ um)", d).group(1)
    d = sub1(d, r"^#   Case .*\n#   surface tension on, vaporization .*$",
             f"#   Case {name}: Ms = {Ms:g} (u_s = {s0['us']:.2f} m/s), finest D/dx = {100 * 2 ** (lev - 2)} "
             f"(base D/dx = 25, max_level = {lev}), {eps_txt},\n#   surface tension on, vaporization ON (film model), "
             f"chemistry {'ON (dodecane_lu, 53 species, PelePhysics)' if f['chem'] else 'OFF (control: species + mechanism thermo only)'}.")
    d = sub1(d, r"^#   Air at rest: .*\n#   u .*$",
             f"#   {carrier_txt}: {mfd.p1} Pa, {s0['T1']:.2f} K, rho {s0['rho1']:.5f}.  Post-shock (FROZEN real-gas\n"
             f"#   Rankine-Hugoniot, mechanism thermo, same u_s as the _vap deck): rho {s0['rho2']:.5f} kg/m3, u {s0['u2']:.3f} m/s,\n"
             f"#   p {s0['p2']:.1f} Pa, T {s0['T2']:.1f} K, flow Mach {s0['M2']:.2f}, stagnation T "
             f"{'%.0f K' % s0['T0'] if not math.isnan(s0['T0']) else 'beyond the NASA-7 fits'}; Re_D = {fr['Re']:.0f} (inviscid run).")
    d = sub1(d, r"^#   t\* = .*$",
             f"#   t* = D/u2 sqrt(rho_l/rho_g) = {tstar * 1e6:.4f} us (real-gas state); stop at {stop * 1e6:.3f} us, the SAME time as the _vap deck.")
    d = "# Generated by tests/AIAA2027_Chem/make_chem_decks.py from ../AIAA2027/FuelDroplet/input_C12_D10um_Ms%g_N%03d_vap\n" \
        "# (edit the generator, not this file).  Every change from that deck is marked AIAA2027_Chem below.\n" % (Ms, 100 * 2 ** (lev - 2)) + d
    # --- output, load balance ---------------------------------------------------------------------------------
    d = sub1(d, r"^plot_file = .*$", f"plot_file = {INCLINE_OUT}/output_{name}")
    d = sub1(d, r"^amr\.max_grid_size = .*$",
             "amr.max_grid_size = 64      # AIAA2027_Chem: 128 in _vap; smaller boxes only to spread the (cell-local) chemistry over more ranks")
    # --- initial state: real-gas carrier -------------------------------------------------------------------------
    d = sub1(d, r"^density0\.ic\.expression\.constant\.rho_air = .*$",
             f"density0.ic.expression.constant.rho_air = {s0['rho1']:.6f}     # AIAA2027_Chem: {'mechanism air at 288.06 K' if f['carrier'] == 'air' else 'premix at 400 K'}")
    d = sub1(d, r"^density0\.ic\.expression\.constant\.rho_shock = .*$",
             f"density0.ic.expression.constant.rho_shock = {s0['rho2']:.6f}   # AIAA2027_Chem: frozen real-gas RH (chem_states.py)")
    d = sub1(d, r"^velocity0\.ic\.expression\.constant\.u_shock = .*$",
             f"velocity0.ic.expression.constant.u_shock = {s0['u2']:.4f}")
    d = sub1(d, r"^pressure0\.ic\.expression\.constant\.p_shock = .*$",
             f"pressure0.ic.expression.constant.p_shock = {s0['p2']:.2f}")
    # --- film model at the real-gas state (same correlations as make_fuel_decks.film) ---------------------------
    d = sub1(d, r'^Dv = .*$', f'Dv = "{fr["Dv"]:.5e}"      # AIAA2027_Chem: Fuller at the 1/3-rule film T {fr["Tr"]:.1f} K of the real-gas state')
    d = sub1(d, r"^vaporization\.film_thickness = .*$", f"vaporization.film_thickness = {fr['delta']:.5e}")
    d = sub1(d, r"^vaporization\.film_thickness_T = .*$", f"vaporization.film_thickness_T = {fr['delta_T']:.5e}")
    d = sub1(d, r"^vaporization\.k_gas = .*$", f"vaporization.k_gas = {fr['k']:.5g}")
    tmax_old = float(re.search(r"(?m)^vaporization\.T_gas_max = (\S+)", d).group(1))
    if math.isnan(s0["T0"]):
        tcap, why = tmax_old, "kept from _vap (gamma = 1.4 stagnation T): the real-gas h0 is beyond the NASA-7 fits"
    else:
        tcap = max(s0["T0"], s0["T_ad_phi1_from_T0"])
        why = (f"max(stagnation T {s0['T0']:.0f} K, adiabatic flame T of phi = 1 fuel/air from it "
               f"{s0['T_ad_phi1_from_T0']:.0f} K): a burning film can be hotter than the stagnation T")
    d = sub1(d, r"^vaporization\.T_gas_max = .*$", f"vaporization.T_gas_max = {tcap:.1f}   # AIAA2027_Chem: {why}")
    # --- refinement -----------------------------------------------------------------------------------------------
    d = sub1(d, r"^p_refinement_criterion = .*$", f"p_refinement_criterion = {0.05 * (s0['p2'] - mfd.p1):.6g}   # AIAA2027_Chem: 5% of the real-gas jump")
    if flame_tag:
        d = sub1(d, r"^rho_refinement_criterion = .*$",
                 f"rho_refinement_criterion = {0.05 * (s0['rho2'] - s0['rho1']):.6g}   # AIAA2027_Chem --flame-tag: grad(rho)*2*dr > 5% of the shock "
                 f"density jump (flame / vapour-cloud proxy; Hydro2 has no T or heat-release tag)")
    # --- species / chemistry block ----------------------------------------------------------------------------
    Yg = dict(ST["Y_air"]) if f["carrier"] == "air" else dict(ST["Y_premix"])
    ic = "\n".join(f'species.ic.expression.region{i} = "{Yg.get(n, 0.0)}"' for i, n in enumerate(NAMES_GAS))
    ic += f'\nspecies.ic.expression.region{len(NAMES_GAS)} = "1.0"'
    d += f"""
# ==== AIAA2027_Chem: species + chemistry (everything below is new relative to the _vap deck) =====================
# Gas phase = the {len(NAMES_GAS)} species of PelePhysics dodecane_lu in mechanism order, thermally perfect (NASA-7);
# eos0 above is still read: p0 = 0 is required, and the film model and trace-phase cells use its gamma / cv.
species.on = 1
species.eos = pele
species.phase0.names = {' '.join(NAMES_GAS)}
species.phase1.names = {LIQ}
species.ic.type = expression
{ic}
species.bc.type.xlo = neumann
species.bc.type.xhi = neumann
species.bc.type.ylo = REFLECT_EVEN
species.bc.type.yhi = neumann
# the evaporated mass becomes NC12H26 vapour (otherwise it is booked on the majority gas species and is invisible to the chemistry)
vaporization.vapor_species = NC12H26
vaporization.liquid_species = {LIQ}
# far-field vapour fraction in the film model: {'0 = the constant Y_infinity = 0 of the _vap deck (plain air carrier)' if f['carrier'] == 'air' else '1 = the cell own vapour fraction (the premix carrier is not vapour-free)'}
vaporization.Y_inf_local = {0 if f['carrier'] == 'air' else 1}
# a phase whose partial density is below 1e-4 kg/m3 (100 x small) keeps eos0/eos1: in trace gas the mechanism
# closure gave gamma ~ 1.01 and 3-10 K (Nov 2026 port1118, this deck at Ms 5)
species.trace_rho = 1.0e-4
# output T = phase temperature from the phase energies (diagnostic only here: no conduction in this inviscid study)
temperature.phase_consistent = 1
chem.on = {f['chem']}
chem.backend = pele
# no reaction below 600 K: at these pressures stoichiometric n-dodecane/air has no ignition within 1 ms even at
# 1014 K (Ms 3 stagnation T, chem_states.py), >> the 0.1-1.8 us runs; saves the reactor call in cold cells
chem.T_min = 600.0
# no reaction where the gas holds < half the cell volume (gas energy in mixed cells is not reliable; Nov 2026 value)
chem.alpha_min = 0.5
"""
    if LEGACY:
        d += """
# ==== AIAA2027_Chem --legacy-defaults: pin the four numerics defaults that changed on 2026-11-24 (06 Cattaneo
# configuration) to their earlier values, so these decks run like a pre-11-24 binary ran the _vap decks.  Use only
# if the no-vap / _vap results were produced with a pre-11-24 hydro2-2d-g++ (see README).
equalize_ic_pressure = 0
relax.trace_pT = 0
relax.opt8 = 0
face.two_pressure = 0
"""
    return d, s0, fr, tstar


SLURM = """#!/bin/bash

#SBATCH --job-name=FDC_{short}
#SBATCH -o /mmfs1/home/ttryon/FLAMES_out/flame_%j_stdout
#SBATCH -e /mmfs1/home/ttryon/FLAMES_out/err_flame_%j_stdout
#SBATCH -N {nodes}
#SBATCH --ntasks-per-node={ntpn}
#SBATCH --partition=compute-long
#SBATCH -t {walltime}

# AIAA SciTech 2027 (reacting): Mach {Ms} shock on a 10 um n-dodecane column, finest D/dx = {N}, {famtxt}.
# Deck generated by tests/AIAA2027_Chem/make_chem_decks.py.  Output: {plot_file}
# Estimated {hrs:.0f} h on {ntot} ranks ({note}).
# Needs {binary} (HYDRO2_MECH = dodecane_lu build; see tests/AIAA2027_Chem/README.md).
# Restart after a timeout: add  restart={outdir}/output_{name}/<last>cell  to the srun line.

module purge
module load gnu9 mpich

mkdir -p {outdir}
srun --mpi=pmi2 {repo}/{binary} {repo}/tests/AIAA2027_Chem/input_{name}
"""

FAMTXT = {"chem": "film-model vaporization + dodecane_lu chemistry",
          "pele": "CONTROL: vaporization + mechanism species/thermo, chemistry off",
          "premix": "OPTIONAL: pre-vaporised phi = 1 dodecane/air carrier at 400 K, vaporization + chemistry"}

SUBMIT = """#!/bin/bash
# Kick off the AIAA 2027 reacting study on INCLINE (generated by tests/AIAA2027_Chem/make_chem_decks.py).
#   bash TryonSlurmFiles/AIAA2027_Chem/RunFDC_submit_all.sh            -> main family (_vap_chem), 12 jobs
#   bash TryonSlurmFiles/AIAA2027_Chem/RunFDC_submit_all.sh pele       -> chem-off control (_vap_pele), 12 jobs
#   bash TryonSlurmFiles/AIAA2027_Chem/RunFDC_submit_all.sh premix     -> OPTIONAL premix family, 12 jobs
#   bash TryonSlurmFiles/AIAA2027_Chem/RunFDC_submit_all.sh all        -> all 36
# Every job is <= 4 nodes (N100: 2 nodes, N200: 4 nodes).  Slurm queues what does not fit; to keep at most ONE job
# running at a time (4 nodes total), set SERIAL=1: each job then waits for the previous one (afterany dependency).
# Longest first.
set -e
cd "$(dirname "$0")"
fam=${{1:-chem}}
declare -A LIST
{lists}
case "$fam" in
  all) jobs="${{LIST[chem]}} ${{LIST[pele]}} ${{LIST[premix]}}" ;;
  chem|pele|premix) jobs="${{LIST[$fam]}}" ;;
  *) echo "usage: $0 [chem|pele|premix|all]"; exit 1 ;;
esac
prev=""
for j in $jobs; do
  if [ "${{SERIAL:-0}}" = 1 ] && [ -n "$prev" ]; then
    id=$(sbatch --parsable --dependency=afterany:$prev "$j")
  else
    id=$(sbatch --parsable "$j")
  fi
  echo "$id  $j"
  prev=$id
done
"""


def main():
    global LEGACY
    flame_tag = "--flame-tag" in sys.argv[1:]
    LEGACY = "--legacy-defaults" in sys.argv[1:]
    os.makedirs(SLURM_DIR, exist_ok=True)
    rows, lists = [], {k: [] for k in FAMILIES}
    for fam, f in FAMILIES.items():
        for Ms in MACHS:
            for lev in LEVELS:
                N = 100 * 2 ** (lev - 2)
                base = f"C12_D10um_Ms{Ms:g}_N{N:03d}"
                src = open(os.path.join(SRC_DIR, f"input_{base}_vap")).read()
                name = base + f["suffix"] + ("_rtag" if flame_tag else "") + ("_legacy" if LEGACY else "")
                deck, s0, fr, tstar = edit_deck(src, name, fam, Ms, lev, flame_tag)
                with open(os.path.join(HERE, f"input_{name}"), "w") as fh:
                    fh.write(deck)
                if fam == "chem" and Ms == 5.0 and lev == 2 and not (flame_tag or LEGACY):
                    diff = difflib.unified_diff(src.splitlines(), deck.splitlines(), f"input_{base}_vap", f"input_{name}", lineterm="", n=0)
                    with open(os.path.join(HERE, "deck_diff_Ms5_N100.txt"), "w") as fh:
                        fh.write("\n".join(diff) + "\n")
                # cost: the _vap estimate of make_fuel_decks x measured species/chem factor, on this layout
                nt_vap = 64 if lev <= 2 else 128
                lay = LAYOUT[lev]; ntot = lay["nodes"] * lay["ntasks"]
                h_vap = mfd.cost_hours(FL, Ms, D, lev, 1, nt_vap)
                # burning allowance only where a phi = 1 mixture would ignite within 10 run times (else chemistry is idle)
                stop = float(re.search(r"(?m)^stop_time = (\S+)", src).group(1))
                tig = min(x for x in (s0["tau_T2_phi1"], s0["tau_T0_phi1"], 1e30) if not math.isnan(x))
                hot = f["chem"] and (math.isnan(s0["T0"]) or tig < 10 * stop)
                hrs = h_vap * CHEM_FACTOR[fam] * (BURN_FACTOR[fam] if hot else 1.0) * nt_vap / ntot / SCALE_EFF
                wall_h = min(WALL_CAP, max(8, math.ceil(2.0 * hrs)))
                note = "fits one job" if 2.0 * hrs <= WALL_CAP else f"allow ~{math.ceil(2.0 * hrs / WALL_CAP)} x {WALL_CAP} h jobs, restarting from the last checkpoint"
                sh = SLURM.format(short=name.replace("C12_D10um_", ""), nodes=lay["nodes"], ntpn=lay["ntasks"],
                                  walltime=f"{wall_h}:00:00", Ms=f"{Ms:g}", N=N, famtxt=FAMTXT[fam],
                                  plot_file=f"{INCLINE_OUT}/output_{name}", hrs=hrs, ntot=ntot, note=note,
                                  binary=BINARY, outdir=INCLINE_OUT, name=name, repo=INCLINE_REPO)
                p = os.path.join(SLURM_DIR, f"RunFDC_{name}.sh")
                with open(p, "w") as fh:
                    fh.write(sh)
                os.chmod(p, 0o755)
                lists[fam].append((hrs, os.path.basename(p)))
                rows.append((name, s0, fr, tstar, hrs, wall_h, ntot))
                print(f"{name:42s} T2 {s0['T2']:7.1f} K  p2 {s0['p2'] / 1e5:6.2f} bar  u2 {s0['u2']:7.1f}  t* {tstar * 1e6:6.4f} us  "
                      f"delta {fr['delta'] * 1e6:5.3f} um  est {hrs:6.1f} h on {ntot} (wall {wall_h} h, {note})")
    lst = "\n".join(f'LIST[{k}]="' + " ".join(n for _, n in sorted(v, reverse=True)) + '"' for k, v in lists.items())
    tag = ("_rtag" if flame_tag else "") + ("_legacy" if LEGACY else "")
    p = os.path.join(SLURM_DIR, f"RunFDC_submit_all{tag}.sh")
    with open(p, "w") as fh:
        fh.write(SUBMIT.format(lists=lst).replace("RunFDC_submit_all.sh", f"RunFDC_submit_all{tag}.sh"))
    os.chmod(p, 0o755)
    with open(os.path.join(HERE, f"chem_params{tag}.txt"), "w") as fh:
        fh.write("# name  rho1  rho2  p2  T2  u2  M2  T0  t*[us]  film_T  Dv  k_gas  delta  delta_T  tau_ign(T2,phi1)[us]  tau_ign(T0,phi1)[us]  est_h  wall_h  ranks\n")
        for name, s0, fr, ts, hrs, wh, nt in rows:
            fh.write(f"{name} {s0['rho1']:.5f} {s0['rho2']:.5f} {s0['p2']:.1f} {s0['T2']:.1f} {s0['u2']:.2f} {s0['M2']:.3f} "
                     f"{s0['T0']:.1f} {ts * 1e6:.4f} {fr['Tr']:.1f} {fr['Dv']:.4e} {fr['k']:.4g} {fr['delta']:.5e} "
                     f"{fr['delta_T']:.5e} {s0['tau_T2_phi1'] * 1e6:.4g} {s0['tau_T0_phi1'] * 1e6:.4g} {hrs:.1f} {wh} {nt}\n")


if __name__ == "__main__":
    main()
