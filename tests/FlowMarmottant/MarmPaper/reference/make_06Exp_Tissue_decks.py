#!/usr/bin/env python3
"""[2026-12-16] Write input_06Exp_Cattaneo_{HighPa,LowPa}_Tissue from input_06Exp_Cattaneo_{HighPa,LowPa}.

The rigid no-slip top wall (the substrate the bubble rests against) becomes a SOFT ELASTIC SUBSTRATE: the PEG
hydrogel of Cattaneo et al. 2025 (Nat. Phys. 21:590, "thick soft substrate", Methods "PEG hydrogel substrate
preparation" and Extended Data Fig. 7): apparent compression modulus E = 0.53 +- 0.07 kPa (AFM, Poisson ratio taken
as 0.5 in their Hertz fit), slab thickness 2 mm.  Incompressible: G = E / (2 (1 + nu)) = E / 3 = 177 Pa.

Everything else (bubble, shell, gas, drive, numerics, AMR) is unchanged, and the gel surface sits where the rigid wall
was (same water gap to the bubble), so the rigid-wall and tissue runs differ only by the substrate.

    python3 tests/FlowMarmottant/MarmPaper/reference/make_06Exp_Tissue_decks.py
"""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
DECKS = os.path.dirname(HERE)

E_GEL = 0.53e3            # Pa, Cattaneo 2025 Methods (AFM, n = 3)
NU_GEL = 0.5              # their assumption
G_GEL = E_GEL / (2.0 * (1.0 + NU_GEL))
DX0 = 1.84375e-6          # base dx of the 06Exp decks
N_GEL = 8                 # coarse cells of gel added above the old wall: 14.75 um of the 2 mm slab

HEADER = """# ===== 06Exp {tag}_Tissue (2026-12-16): the 06Exp {tag} deck with the rigid substrate replaced by a SOFT ELASTIC
#   SUBSTRATE, the PEG hydrogel of Cattaneo et al. 2025 (their "thick soft substrate", Fig. 3 / Extended Data Figs 3-5,7).
#   Written by reference/make_06Exp_Tissue_decks.py; everything not listed here is the 06Exp {tag} deck (header below).
# Gel (paper Methods): apparent compression modulus E = 0.53 +- 0.07 kPa (AFM, Hertz fit with Poisson ratio 0.5),
#   slab 2 mm thick.  Incompressible -> shear modulus G = E/3 = {G:.1f} Pa.
#   NOT in the paper (assumed): gel density and sound speed = water's (PEG hydrogel is mostly water; same stiffened
#   gas, so the NSCBC drive sees one EOS), gel viscosity at MHz = water's 0.954 mPa s.
# Model: water and gel are SPECIES of the liquid phase (species.eos = mixture, identical EOS constants);
#   the gel species carries the shear modulus (elastic.species.mu, Favrie-Gavrilyuk-Saurel cobasis, hllc_elastic) with the
#   NEO-HOOKEAN tissue law (elastic.law = 1, 2026-12-23; dissertation sec:solid_tissue: the default Favrie energy is far
#   too stiff at the O(1) strains next to a cavitating bubble),
#   per-species Kelvin-Voigt viscosity elastic.visc (water cells stay fluid for the Riemann shear coupling).
#   Gel surface at z = {zs:.2f} um (where the rigid wall was: same 0.60 um water film to the bubble), tanh profile of width
#   epsilon.  The box is extended {ng} base cells ({th:.2f} um of gel) above it; the gel is acoustically water, so the
#   top face is a 6th DRIVEN NSCBC face (transparent thick substrate) instead of the rigid wall.
# Sonoporation diagnostics (S1) ON for the gel surface: see the SONOPORATION block (thresholds Helfield 2016, Marmottant &
#   Hilgenfeldt 2003).
# Tearing (D1 strain-threshold damage) is OFF: the paper gives no failure strain for its PEG.  To test it, uncomment
#   the elastic.damage block below and set a failure strain (e.g. 0.38, liver, Mancia et al. 2019).
# CHECK FIRST: the elastic solid has been unit-tested single-level only (T1/T2/D1, T4/T5 2026-12-23); this deck runs it with AMR
#   (max_level 4) -- run the short gate (stop_time 2e-7) and look at the cobasis/stress fields near the bubble.
#
"""

TISSUE_BLOCK = """
### SOFT SUBSTRATE: PEG hydrogel (Cattaneo 2025), species of the liquid phase (2026-12-16) ###
Riemann_Solver.type = hllc_elastic     # (was hllc) elastic shear waves in the gel; = hllc where no shear modulus
species.on = 1
species.eos = mixture
species.order = 2
species.phase0.names   = water gel
species.phase0.gamma   = 2.35 2.35                 # = eos0 (gel acoustically water: assumed)
species.phase0.cv      = 2343.6161 2343.6161       # = eos0
species.phase0.pinf    = 9.311895e+08 9.311895e+08 # = eos0.p0
species.phase0.rho_ref = 997.8 997.8               # gel density = water (assumed)
species.ic.type = expression
species.ic.expression.constant.zs      = {zs:.6e}
species.ic.expression.constant.epsilon = 2.304688e-07
species.ic.expression.region0 = "0.5*(1-tanh((z-zs)/epsilon))"    # water
species.ic.expression.region1 = "0.5*(1+tanh((z-zs)/epsilon))"    # gel
species.bc.type.xlo = neumann
species.bc.type.xhi = neumann
species.bc.type.ylo = neumann
species.bc.type.yhi = neumann
species.bc.type.zlo = neumann
species.bc.type.zhi = neumann
elastic.on         = 1
elastic.mu0        = {G:.4e}       # gel shear modulus G = E/3, E = 0.53 kPa (Cattaneo 2025 Methods)
elastic.rhoref0    = 997.8
elastic.species.mu = 0.0 {G:.4e}   # water, gel
elastic.law        = 1              # [2026-12-23] neo-Hookean Kelvin-Voigt tissue (S = mu dev(Gt^-1)); 0 = Favrie 2009 energy
elastic.visc.on    = 1
elastic.visc.mu    = 9.54e-04 9.54e-04   # water (paper); gel = water (assumed, no MHz value for PEG)

### SONOPORATION DIAGNOSTICS on the gel surface (S1, plot/log only, does not change the flow) ###
# Log: <plot_file>_sonopor.dat; plot fields sonopor_* (shear, tn, tension, dAA_hyd, dAA_kin, flag, first-exceedance times).
sonopor.on        = 1
sonopor.target    = species
sonopor.species   = gel
sonopor.include_elastic = 1      # wall traction includes the gel's elastic deviator
sonopor.band_lo   = 0.1          # surface band 0.1 <= f_gel <= 0.9
sonopor.band_hi   = 0.9
sonopor.kin_fmin  = 0.5          # kinematic areal stretch of the gel where f_gel >= 0.5
sonopor.cycles    = 20           # Cattaneo 2025: 1 MHz, 20 cycles -> Helfield 2016 tau_th = 37.4 N^-0.47 f^1.195 = 9.1 kPa
sonopor.freq      = 1.0e+06
sonopor.R_cell    = 10.0e-6      # membrane tension tau_mem = mu G R_cell (Marmottant & Hilgenfeldt 2003); default
sonopor.K_A       = 0.24         # membrane area expansion modulus [N/m] (ibid.); lysis at dA/A = 0.03
sonopor.areal_strain_crit = 0.03
sonopor.t_start   = 0.0
sonopor.log_int   = 1
# --- D1 tearing (off: no PEG failure strain in the paper) ---
# elastic.damage.on = 1
# elastic.damage.species.strain = 0.0 0.38      # water never fails; gel ultimate Hencky von Mises strain
# elastic.damage.visc = 9.54e-04                # [2026-12-23] torn gel takes the water viscosity (Movahed 2016)
"""


def make(tag):
    src = os.path.join(DECKS, f"input_06Exp_Cattaneo_{tag}")
    s = open(src).read()
    mg = re.search(r"^geometry\.prob_hi\s*=\s*(\S+)\s+(\S+)\s+(\S+)", s, re.M)
    zs = float(mg.group(3))
    ztop = zs + N_GEL * DX0
    m = re.search(r"^amr\.n_cell\s*=\s*(\d+)\s+(\d+)\s+(\d+)", s, re.M)
    nz = int(m.group(3)) + N_GEL

    def sub(pat, rep):
        nonlocal s
        s, n = re.subn(pat, rep, s, count=1, flags=re.M)
        assert n == 1, pat

    sub(r"^geometry\.prob_hi\s*=.*$",
        f"geometry.prob_hi     = {mg.group(1)} {mg.group(2)} {ztop:.6e}   "
        f"# top face inside the gel, {N_GEL} base cells above the gel surface z = {zs:.6e}")
    sub(r"^amr\.n_cell\s*=.*$",
        f"amr.n_cell           = {m.group(1)} {m.group(2)} {nz}     # base dx 1.84375e-06; +{N_GEL} z cells of gel")
    sub(r"^plot_file\s*=\s*(\S+)", lambda mm: f"plot_file = {mm.group(1)}_Tissue")
    sub(r"^Riemann_Solver\.type\s*=.*$", "# Riemann_Solver.type: see the SOFT SUBSTRATE block")
    # [2026-12-23] WENO5: MUSCL2 over-damps the elastic bubble response (~10-12% low R(t) at R0/dx = 10, first-order
    # convergent); WENO5 is within 1% of Keller-Miksis (dissertation sec:val_tissue, tests/FlowTissue T4/T4w)
    sub(r"^Limiter\.type\s*=.*$", "Limiter.type        = weno5     # [2026-12-23] tissue decks: WENO5 (MUSCL2 over-damps the elastic gel; sec:val_tissue)")
    # top face: rigid wall -> 6th driven NSCBC face (copy of the zlo block)
    zlo = re.search(r"^(nscbc\.zlo\..*\n)+", s, re.M).group(0)
    sub(r"^nscbc\.zhi\.type\s*=.*$", zlo.replace("nscbc.zlo.", "nscbc.zhi.").rstrip("\n")
        + "   # gel top face: driven, non-reflecting")
    sub(r"^eta\.bc\.type\.zhi\s*=.*$", "eta.bc.type.zhi = neumann")
    sub(r"^eta\.contact_angle\.zhi.*\n(^\s+#.*\n)*", "# (eta.contact_angle.zhi removed: no wall)\n")
    for f in ("density", "energy"):
        sub(rf"^{f}\.bc\.type\.zhi\s*=.*$", f"{f}.bc.type.zhi = nscbc_outflow")
    sub(r"^momentum\.bc\.type\.zhi\s*=.*$", "momentum.bc.type.zhi = nscbc_outflow nscbc_outflow nscbc_outflow")
    sub(r"^### BOUNDARY CONDITIONS.*$", "### BOUNDARY CONDITIONS -- 6 driven NSCBC faces (zhi inside the gel) ###")
    s = s.rstrip("\n") + "\n" + TISSUE_BLOCK.format(zs=zs, G=G_GEL)
    s = HEADER.format(tag=tag, G=G_GEL, zs=zs * 1e6, ng=N_GEL, th=N_GEL * DX0 * 1e6) + s
    out = os.path.join(DECKS, f"input_06Exp_Cattaneo_{tag}_Tissue")
    open(out, "w").write(s)
    print(out, f"zs {zs*1e6:.2f} um, top {ztop*1e6:.2f} um, nz {nz}, G {G_GEL:.1f} Pa")


for tag in ("HighPa", "LowPa"):
    make(tag)
