#ifndef INTEGRATOR_HYDRO2_SOLID_H
#define INTEGRATOR_HYDRO2_SOLID_H
#include <algorithm>
#include <cmath>
#include "Set/Base.H"
#include "BC/BC.H"
#include "IC/IC.H"
#include "IC/Constant.H"
#include "IC/Expression.H"
#include "BC/Constant.H"
#include "IO/ParmParse.H"
#include "Solver/Local/FluidRiemann/Riemann.H"
namespace Integrator {
// Hydro2_Solid.H -- everything Hydro2 needs for DEFORMING solids, so that Hydro2.cpp stays a
// fluid solver: parameters and parsing, the cobasis field and its boundary / initial
// conditions, the stress and elastic energy, the face states handed to the hllc_elastic
// Riemann solver, the cobasis transport row and the fluid-cell reset.  Hydro2 owns one
// ElasticSolid (`elastic`) and calls into it; nothing here runs unless elastic.on = 1.
// (The non-deforming embedded solid is EmbeddedSolid.H; ablation is Ablation.H.)
//
// DEFORMING (hyperelastic) SOLID PHASE for Hydro2 -- default OFF (elastic.on = 0).
//
// Model: N. Favrie, S. L. Gavrilyuk, R. Saurel, "Solid-fluid diffuse interface
// model in cases of extreme deformations", JCP 228 (2009) 6037-6077.  One of the
// two phases of the 6-equation model is a solid (or both are, sharing one
// deformation field -- e.g. an Al|Cu contact):
//   * hydrodynamic part: the phase's own stiffened-gas EOS (unchanged),
//   * elastic part: e^e = mu_s / (4 rho_s0) tr((Gt - I)^2),  Gt = G / |G|^(1/3)   (eqs. 9, 11)
//     with G = sum_b E^b (x) E^b the averaged Finger tensor built from the
//     averaged cobasis E^b = alpha_s^(1/3) grad X_b                             (eq. 22)
//   * cobasis transport  dE^b/dt + grad(E^b . v) = -rot E^b ^ v                 (eq. 21 / 39a)
//       i.e.  d_t E_i + v_k d_k E_i + E_k d_i v_k = 0
//   * mixture stress  sigma = -p I + S,  S = alpha_s dev(sigma_s)               (eq. 12, App. C)
//       S = -mu_s (alpha_s rho_s / rho_s0) dev(Gt^2 - Gt)
//     (App. C writes the prefactor as mu_s |G|^(1/2); |G|^(1/2) = alpha_s rho_s / rho_s0 by eq. 22.
//      The transported phase mass is used so a trace of solid in the fluid carries no stress.
//      With two solid phases the prefactor is sum_k mu_k alpha_k rho_k / rho_k0.)
//   * elastic energy per volume  W = (alpha_s rho_s / rho_s0) (mu_s / 4) tr((Gt - I)^2)   (eq. 46)
//     is part of the conserved total energy; the hydrodynamic internal energy is
//     rho E - kinetic - W.
// Small-strain check: E = I - grad(u)  ->  G ~ I - 2 eps,  S ~ 2 mu dev(eps)  (Hooke).
//
// Storage of the cobasis field (NEB components):
//   3D: comp 3 b + i = E^b_i.
//   2D (plane strain): E^1 = (c0, c1), E^2 = (c2, c3), E^3 = (0, 0, c4).  c4 is carried
//       because E^3_z = alpha_s^(1/3) is not 1 across a diffuse interface.
class ElasticSolid {
public:
    int          on = 0;                  // 1 = hyperelastic solid phase(s) on
    Set::Scalar  mu[2] = {0.0, 0.0};      // shear modulus of phase 0 (eta = 1) and phase 1 (eta = 0); 0 = fluid
    Set::Scalar  rho0[2] = {1.0, 1.0};    // reference (unstrained) density of each solid phase
    // [2026-10-06] SEVERAL SOLIDS IN ONE PHASE (species stage 2b).  When one phase carries solid SPECIES
    // (species.eos = mixture with species.phaseK.pinf / rho_ref) and elastic.species.mu is given, the material
    // constants of that phase are evaluated per cell from the species partial densities m_i, weighted with the
    // reference volumes v_i = m_i / rho_ref,i:
    //     1/rho0 = sum v_i / sum m_i,   mu = sum mu_i v_i / sum v_i,   sigma_y, K_y likewise
    // so that  mu m/rho0 = sum mu_i m_i/rho_ref,i  (the prefactor of the stress) is exact.  Mat is that set of
    // constants for one cell; with no solid species it is the per-phase input and the code is unchanged.
    struct Mat { Set::Scalar mu[2], rho0[2], sigma_y[2], Ky[2], chi[2], gtn[2], deps[2], dlam[2]; int law = 0; };
    // [2026-12-23] ELASTIC LAW (elastic.law, default 0 = bit-identical):
    //   0 = Favrie, Gavrilyuk & Saurel 2009 energy  e^e = mu/(4 rho0) tr((Gt - I)^2),  S = -mu (m/rho0) dev(Gt^2 - Gt)
    //   1 = NEO-HOOKEAN in the same cobasis framework (Shams, Bidi & Gavaises 2024, Eqs. 10, 13; Mancia et al. 2019 for the
    //       bubble form):  Bbar = Gt^-1 (isochoric left Cauchy-Green tensor, det Gt = 1 -> Gt^-1 = adj Gt),
    //       e^e = mu/(2 rho0) (tr Bbar - 3),  S = mu (m/rho0) dev(Bbar).
    //   Both reduce to Hooke, S = 2 mu dev(eps), at small strain (same wave speeds); for the spherical field around a
    //   bubble (hoop stretch l) law 0 gives tau_rr - tau_tt = -mu (l^8 - l^4 - l^-4 + l^-2), law 1 mu (l^-4 - l^2):
    //   at R/R0 = 1.5 law 0 gives a 10x larger wall stress and a 3.2x larger restoring pressure on the bubble, which
    //   suppresses inertial cavitation in tissue (bin/ElasticTissue report).  Law 0 is therefore NOT used for tissue: the
    //   tissue models (elastic.visc.on, elastic.damage.on) abort unless elastic.law = 1 (Hydro2.cpp Parse).
    int          law = 0;
    // [2026-10-06] COMPACTION ENERGY AND GTN YIELD FUNCTION (elastic.compaction = 1, default 0 = bit-identical).
    // Favrie & Schmidmayer, CMAME 455 (2026) 118880, Secs. 2 - 3, for ONE solid phase (phase 0, eta = alpha_s) and
    // a fluid (phase 1) in its pores.  The paper's configuration variable lambda^e enters only through
    //     xi = rho_r lambda^e / rho_s,   and   alpha_ref := alpha_s / xi   obeys   d(alpha_ref)/dt = -alpha_ref r'
    // (material derivative; from their eqs. 3 and 16).  alpha_ref -- the plastically accommodated solid fraction --
    // is carried by the solver's advected colour function `cfun` (same discretisation as the alpha row), which starts
    // equal to alpha_s (xi = 1) and is changed only by the plastic source.
    //   compaction energy per unit solid mass (eqs. 41, 54):  kappa = (chi/rho_r) f(alpha_s) |xi - 1|^n,
    //        f = alpha_s^n_kappa / (1 + a_kappa (1 - alpha_s))
    //        [ASSUMPTION: the paper gives chi in Pa and kappa in J/kg; the 1/rho_r is mine, cf. their eq. 53]
    //   energy per volume  W_c = (alpha_s rho_s/rho_r) chi f |xi - 1|^n                (added to the elastic energy)
    //   pi_s = rho_r xi dkappa/dxi  (eq. 27);   P_c = rho_s xi dkappa/dxi + alpha_s rho_s dkappa/dalpha_s
    //   equilibrium (eq. 11):  p_fluid = p_solid - P_c.  Realised WITHOUT touching the relaxation solver: the solid's
    //   stiffness is shifted per cell, pi_hat = pi + P_c/gamma, so the solver's "solid pressure" is the effective
    //   pressure p_s - P_c = -A_s (eq. 24) and its relaxation equalises A_s and A_f; the true -alpha_s p_s of the
    //   mixture stress (eq. 9) is restored by adding -alpha_s P_c to the normal stress of the face states.
    //   P_c is evaluated from the state at the start of a stage (lagged, like the species constants).
    // GTN yield function (eq. 60), porosity = 1 - alpha_s:
    //     g = sigma_y [ (sigma_eq/sigma_y)^2 + 2 q1 (1 - alpha_s) cosh(3 q2 rho_s pi_s/(2 sigma_y rho_r)) - 1 - q3 (1 - alpha_s)^2 ]
    //   Perzyna rate gamma' = <g>/K_y (eq. 64, N_y = 1).  FLOW RULE: the paper's Sec. 2.2.4 is EMPTY in the available
    //   version; the associated rule of the generalised-standard-material framework is used here,
    //     R' = gamma' dg/dtau (deviatoric part 3 S/sigma_y, eq. 62),    r' = -gamma' dg/dpi_s
    //   (the sign that makes -pi_s r' >= 0), so alpha_ref <- alpha_ref exp(dgamma dg/dpi_s).  The spherical part of
    //   R' is not applied to the cobasis: only its isochoric part enters the stress here.
    // NOT implemented: finite-rate pressure relaxation (the paper gives no value of its coefficient omega), the
    // porosity dependence of the shear modulus (the paper also sets mu_alpha = mu_s), more than one solid phase.
    int          comp_on = 0;
    Set::Scalar  chi[2] = {0.0, 0.0};     // compaction modulus of phase 0 / 1 (only phase 0 may be the solid)
    int          gtn[2] = {0, 0};         // 1 = GTN yield function for that phase (else von Mises)
    Set::Scalar  comp_n = 2.0, comp_nk = 0.5, comp_ak = 1.8e5;      // n_k, n_kappa, a_kappa
    Set::Scalar  q1 = 1.0, q2 = 1.0, q3 = 1.0;
    Set::Scalar  sp_chi[24] = {}, sp_gtn[24] = {};
    struct Comp { Set::Scalar W, Pc, pis; };
    // compaction state of a cell.  as = solid volume fraction, m0 = alpha_s rho_s, aref = cfun
    AMREX_GPU_HOST_DEVICE Comp compaction(const Mat &M, Set::Scalar as, Set::Scalar m0, Set::Scalar aref) const
    {
        Comp c; c.W = 0.0; c.Pc = 0.0; c.pis = 0.0;
        if (!comp_on || !(M.chi[0] > 0.0) || !(as > 1.0e-6) || !(aref > 1.0e-6) || !(m0 > 0.0)) return c;
        as = std::min(as, 1.0);
        const Set::Scalar xi = as / aref, d = xi - 1.0, ad = std::abs(d), sg = (d >= 0.0) ? 1.0 : -1.0;
        const Set::Scalar den = 1.0 + comp_ak * (1.0 - as), an = std::pow(as, comp_nk);
        const Set::Scalar f = an / den, fp = comp_nk * an / (as * den) + an * comp_ak / (den * den);
        const Set::Scalar pw = std::pow(ad, comp_n), pw1 = (ad > 0.0) ? sg * comp_n * std::pow(ad, comp_n - 1.0) : 0.0;
        const Set::Scalar rv = m0 / M.rho0[0];                     // alpha_s rho_s / rho_r
        c.W = rv * M.chi[0] * f * pw;
        c.pis = M.chi[0] * f * xi * pw1;
        c.Pc = (rv / as) * c.pis + rv * M.chi[0] * fp * pw;
        return c;
    }
    static constexpr int SPMAX = 24;
    int          sp_on = 0, sp_ph = 0, sp_c0 = 0, sp_n = 0;
    Set::Scalar  sp_mu[SPMAX] = {}, sp_r0[SPMAX] = {}, sp_sy[SPMAX] = {}, sp_ky[SPMAX] = {};
    // [2026-12-16] PER-SPECIES KELVIN-VOIGT VISCOSITY (elastic.visc.on = 1, default 0 = unchanged).  Each species of
    // the elastic.species.mu phase gets its own shear viscosity elastic.visc.mu (e.g. water 1e-3, tissue 1e-2 Pa s).
    // The phase viscosity of the sub-cycled bulk viscous operator becomes, per cell,
    //     mu_ph = sum mu_i v_i / sum v_i,   v_i = m_i / rho_ref,i
    // -- the weighting of the shear modulus in matAt: the species share one strain rate (in parallel), so each is a
    // Kelvin-Voigt element  sigma_i = 2 G_i dev(eps) + 2 mu_i D  and the stresses add by volume.
    int          visc_on = 0;
    Set::Scalar  sp_visc[SPMAX] = {};
    template <class SP>
    AMREX_GPU_HOST_DEVICE Set::Scalar phaseVisc(const SP &sp, int i, int j, int k, Set::Scalar mu_ph) const
    {
        Set::Scalar sv = 0.0, a = 0.0;
        for (int s = 0; s < sp_n; ++s)
        {
            const Set::Scalar vi = std::max(sp(i, j, k, sp_c0 + s), 0.0) / sp_r0[s];
            sv += vi; a += vi * sp_visc[s];
        }
        return (sv > 1.0e-300) ? a / sv : mu_ph;     // no mass of the phase: its input viscosity
    }
    // [2026-12-16] STRAIN-THRESHOLD DAMAGE / TEARING (elastic.damage.on, default 0 = bit-identical).
    // Mancia et al. 2019 PMB 64:225001 (tissue fails where the Hencky von Mises equivalent strain exceeds the
    // ultimate true strain) and Movahed et al. 2016 JASA 140:1374 (failed solid -> fluid, G = 0).
    //   * d in [0,1] is carried as component NEB of the cobasis field and transported like it (and like alpha):
    //     d_t d + u.grad d = 0, upwinded on u*, MC slope inside the solid.  Irreversible: only DamageUpdate raises d.
    //   * criterion: G = sum E^b (x) E^b = alpha^(2/3) B^-1 (B = F F^T), so the isochoric Hencky strain is
    //     dev h = -(1/2) ln Gt;  eps_eq = sqrt(2/3 dev h : dev h);  lambda_max = max eig(Gt)^(-1/2).
    //     Threshold per phase (strain0/1, stretch0/1) or per species (reference-volume weighted over the
    //     shear-carrying species/phases, like sigma_y); <= 0: never fails.
    //   * effect: mu -> (1 - d) mu in stress, energy, elastic sound speed; d = 1 is fluid (no shear coupling).
    //   * energy: rho E is untouched, so the released W becomes internal energy at the next re-initialisation
    //     (total energy conserved; damage.energy = 1 instead removes it as fracture work).
    int          dmg_on = 0, dmg_energy = 0, dmg_verbose = 1;
    Set::Scalar  dmg_eps[2] = {0.0, 0.0}, dmg_lam[2] = {0.0, 0.0}, dmg_rate = 0.0;
    // [2026-12-23] elastic.damage.visc (Pa s, default -1 = off, bit-identical): viscosity of FAILED material.  With
    // elastic.visc.on the species-weighted phase viscosity becomes (1 - d) mu_ph + d mu_fail, so a torn region is
    // a liquid in both its elasticity (G -> 0) and its viscosity (Movahed et al. 2016: failed tissue = fluid).
    Set::Scalar  dmg_visc = -1.0;
    Set::Scalar  sp_deps[SPMAX] = {}, sp_dlam[SPMAX] = {};
    Set::Field<Set::Scalar> damage_mf;        // plot: d, eps_eq, lambda_max
    Set::Scalar  dmg_released = 0.0;          // cumulative released elastic energy [J (2D: J/m)]
    long         dmg_cells = 0;               // cumulative number of cell failure events
    int          NC() const { return NEB + (dmg_on ? 1 : 0); }
    // [2026-12-16] RADIAL slab (Hydro2 radial_bc): ghost cobasis = a r^r^ + b (I - r^r^) from the axis row
    int          radial = 0;
    Set::Scalar  fluid_cut = 0.1;         // cells with a solid volume fraction below this are fluid: cobasis reset to isotropic (<= 0: never)
    Set::Scalar  reconstruct_cut = 0.99;  // ... only where the cell and both neighbours have a solid volume fraction above this
    int          objective_shear = 1;     // 1 = shear dissipation of the Riemann solver acts on the symmetric velocity gradient (no drag on rigid rotation)
    int          reconstruct = 1;         // 1 = limited (MC) linear reconstruction of the cobasis inside the solid (2nd order); 0 = zero slope (Favrie App. B)
    Set::Scalar  solid_cut = 0.5;         // a face transmits shear only if the solid volume fraction > solid_cut on both sides (Favrie Sec. 5.6)
    // [2026-10-06] ELASTO-VISCOPLASTICITY (elastic.plastic = 1, default 0 = hyperelastic, bit-identical).
    // Favrie & Schmidmayer, CMAME 455 (2026) 118880: the elastic deformation relaxes when the yield function is
    // exceeded,  dF_e^-1/dt + F_e^-1 grad u = F_e^-1 R',  R' = gamma' dg/dtau  (their eqs. 18, 62-64).  Implemented:
    // von Mises  g = sigma_eq - sigma_y  (eq. 61),  dg/dtau = 3 S/(2 sigma_eq)  (eq. 63),  Perzyna rate
    // gamma' = <g>/K_y  (eq. 64 with N_y = 1).  The GTN yield function and the compaction energy are a separate option
    // (elastic.compaction, struct Comp above); several solids go in as species (struct Mat).  NOT implemented: the
    // finite-rate pressure relaxation of that paper.
    int          plastic = 0;
    Set::Scalar  sigma_y[2] = {0.0, 0.0}; // yield stress of phase 0 / 1 (<= 0: that phase never yields)
    Set::Scalar  Ky[2] = {0.0, 0.0};      // plastic viscosity K_y [stress x time]; 0 = rate-independent (perfect plasticity)
    Set::Field<Set::Scalar> plastic_mf;   // plot: plastic strain rate of the last step, von Mises stress of the solid

    static constexpr int NEB = (AMREX_SPACEDIM == 2) ? 5 : 9;
    Set::Field<Set::Scalar> ebasis_mf, ebasis_old_mf;
    Set::Field<Set::Scalar> stress_mf;        // plot only: S_xx, S_yy, S_zz, S_xy, S_xz, S_yz, W
    BC::BC<Set::Scalar>* bc = nullptr;
    // optional pre-strain: the solid's own cobasis e^b_i = dX_b/dx_i at t = 0 (components in the
    // storage order above; identity if absent).  det(e) should equal rho_s / rho_s0.
    IC::IC<Set::Scalar>* cobasis_ic = nullptr;

    ~ElasticSolid() { delete bc; delete cobasis_ic; }

    // cobasis components of one cell -> Em[b][i]
    template <class A>
    AMREX_GPU_HOST_DEVICE static void load(const A &eb, int i, int j, int k, Set::Scalar Em[3][3])
    {
#if AMREX_SPACEDIM == 2
        Em[0][0] = eb(i, j, k, 0); Em[0][1] = eb(i, j, k, 1); Em[0][2] = 0.0;
        Em[1][0] = eb(i, j, k, 2); Em[1][1] = eb(i, j, k, 3); Em[1][2] = 0.0;
        Em[2][0] = 0.0;            Em[2][1] = 0.0;            Em[2][2] = eb(i, j, k, 4);
#else
        for (int b = 0; b < 3; ++b)
            for (int d = 0; d < 3; ++d) Em[b][d] = eb(i, j, k, 3 * b + d);
#endif
    }
    // component index of E^b_i (2D: only b, i < 2, and (2,2))
    AMREX_GPU_HOST_DEVICE static int comp(int b, int i)
    {
#if AMREX_SPACEDIM == 2
        return (b == 2) ? 4 : 2 * b + i;
#else
        return 3 * b + i;
#endif
    }

    // monotonized-central limited slope from the backward (a) and forward (b) differences
    AMREX_GPU_HOST_DEVICE static Set::Scalar mc(Set::Scalar a, Set::Scalar b)
    {
        if (a * b <= 0.0) return 0.0;
        const Set::Scalar s = (a > 0.0) ? 1.0 : -1.0;
        return s * std::min(std::min(2.0 * std::abs(a), 2.0 * std::abs(b)), 0.5 * std::abs(a + b));
    }
    // material constants of the two phases (no solid species: the inputs)
    AMREX_GPU_HOST_DEVICE Mat baseMat() const
    {
        Mat M;
        for (int p = 0; p < 2; ++p) { M.mu[p] = mu[p]; M.rho0[p] = rho0[p]; M.sigma_y[p] = sigma_y[p]; M.Ky[p] = Ky[p]; M.chi[p] = chi[p]; M.gtn[p] = gtn[p]; M.deps[p] = dmg_eps[p]; M.dlam[p] = dmg_lam[p]; }
        M.law = law;
        return M;
    }
    // ... of one cell: the phase that carries solid species gets the reference-volume weighted constants
    template <class SP>
    AMREX_GPU_HOST_DEVICE Mat matAt(const SP &sp, int i, int j, int k) const
    {
        Mat M = baseMat();
        if (!sp_on) return M;
        // [2026-10-10] The yield stress and the plastic viscosity are averaged over the species that CARRY SHEAR
        // (mu_i > 0) only.  A fluid species of the phase (mu_i = 0, e.g. an explosive next to its confiner) has no
        // deviatoric stress and no yield surface: counted as "never yields" (1e300) it switched plasticity off in every
        // cell that held any trace of it -- the copper of the explosive-filled vessel carried 7 GPa of von Mises
        // stress against a yield stress of 0.07 GPa.  With all species solid the average is unchanged.
        Set::Scalar sm = 0.0, sv = 0.0, vs = 0.0, a = 0.0, b = 0.0, c = 0.0, e = 0.0, h = 0.0;
        for (int s = 0; s < sp_n; ++s)
        {
            const Set::Scalar mi = std::max(sp(i, j, k, sp_c0 + s), 0.0), vi = mi / sp_r0[s];
            sm += mi; sv += vi; a += vi * sp_mu[s];
            if (sp_mu[s] > 0.0) { vs += vi; b += vi * ((sp_sy[s] > 0.0) ? sp_sy[s] : 1.0e300); c += vi * sp_ky[s]; }
            e += vi * sp_chi[s]; h += vi * sp_gtn[s];
        }
        if (!(sv > 1.0e-300)) return M;
        M.mu[sp_ph] = a / sv; M.rho0[sp_ph] = sm / sv; M.Ky[sp_ph] = (vs > 1.0e-300) ? c / vs : 0.0;
        M.chi[sp_ph] = e / sv; M.gtn[sp_ph] = h / sv;
        M.sigma_y[sp_ph] = (vs > 1.0e-300 && b / vs < 1.0e299) ? b / vs : 0.0;
        if (dmg_on)     // [2026-12-16] damage thresholds: averaged over the shear-carrying species (<= 0: never)
        {
            Set::Scalar te = 0.0, tl = 0.0;
            for (int s = 0; s < sp_n; ++s)
            {
                if (!(sp_mu[s] > 0.0)) continue;
                const Set::Scalar vi = std::max(sp(i, j, k, sp_c0 + s), 0.0) / sp_r0[s];
                te += vi * ((sp_deps[s] > 0.0) ? sp_deps[s] : 1.0e300); tl += vi * ((sp_dlam[s] > 0.0) ? sp_dlam[s] : 1.0e300);
            }
            M.deps[sp_ph] = (vs > 1.0e-300 && te / vs < 1.0e299) ? te / vs : 0.0;
            M.dlam[sp_ph] = (vs > 1.0e-300 && tl / vs < 1.0e299) ? tl / vs : 0.0;
        }
        return M;
    }
    // [2026-12-16] damage of a cell.  Component NEB of the cobasis field carries q = m_s d, m_s = mass of the solid
    // phase(s) (alpha rho of the phases with mu > 0), so d = q/m_s follows the solid mass: gas crossing the diffuse
    // interface carries no damage and does not dilute it.  0 with damage off.
    AMREX_GPU_HOST_DEVICE Set::Scalar smass(Set::Scalar m0v, Set::Scalar m1v) const
    {
        return ((mu[0] > 0.0) ? std::max(m0v, 0.0) : 0.0) + ((mu[1] > 0.0) ? std::max(m1v, 0.0) : 0.0);
    }
    template <class A>
    AMREX_GPU_HOST_DEVICE Set::Scalar dAt(const A &eb, int i, int j, int k, Set::Scalar m0v, Set::Scalar m1v) const
    {
        if (!dmg_on) return 0.0;
        const Set::Scalar ms = smass(m0v, m1v);
        return (ms > 1.0e-300) ? std::min(std::max(eb(i, j, k, NEB) / ms, 0.0), 1.0) : 0.0;
    }
    // ... and the material constants with the damaged shear modulus (1 - d) mu (identical to matAt with damage off)
    template <class SP, class A>
    AMREX_GPU_HOST_DEVICE Mat matAtD(const SP &sp, const A &eb, int i, int j, int k, Set::Scalar m0v, Set::Scalar m1v) const
    {
        Mat M = matAt(sp, i, j, k);
        if (!dmg_on) return M;
        const Set::Scalar f = 1.0 - dAt(eb, i, j, k, m0v, m1v);
        M.mu[0] *= f; M.mu[1] *= f;
        return M;
    }
    // eigenvalues of a symmetric 3x3 matrix (closed form)
    AMREX_GPU_HOST_DEVICE static void eigSym3(const Set::Scalar A[3][3], Set::Scalar ev[3])
    {
        const Set::Scalar p1 = A[0][1] * A[0][1] + A[0][2] * A[0][2] + A[1][2] * A[1][2];
        const Set::Scalar q = (A[0][0] + A[1][1] + A[2][2]) / 3.0;
        const Set::Scalar p2 = (A[0][0] - q) * (A[0][0] - q) + (A[1][1] - q) * (A[1][1] - q) + (A[2][2] - q) * (A[2][2] - q) + 2.0 * p1;
        if (!(p2 > 1.0e-28 * q * q)) { ev[0] = A[0][0]; ev[1] = A[1][1]; ev[2] = A[2][2]; return; }
        const Set::Scalar p = std::sqrt(p2 / 6.0);
        Set::Scalar B[3][3];
        for (int a = 0; a < 3; ++a) for (int c = 0; c < 3; ++c) B[a][c] = (A[a][c] - ((a == c) ? q : 0.0)) / p;
        const Set::Scalar r = 0.5 * (B[0][0] * (B[1][1] * B[2][2] - B[1][2] * B[2][1]) - B[0][1] * (B[1][0] * B[2][2] - B[1][2] * B[2][0])
                                     + B[0][2] * (B[1][0] * B[2][1] - B[1][1] * B[2][0]));
        const Set::Scalar phi = std::acos(std::min(std::max(r, -1.0), 1.0)) / 3.0;
        ev[0] = q + 2.0 * p * std::cos(phi);
        ev[2] = q + 2.0 * p * std::cos(phi + 2.0943951023931955);
        ev[1] = 3.0 * q - ev[0] - ev[2];
    }
    // [2026-12-16] isochoric Hencky von Mises equivalent strain and max principal stretch of a cobasis.
    // G = alpha^(2/3) B^-1, Gt = G/|G|^(1/3) = Bbar^-1:  eig(Bbar) = 1/g_i,  h_i = -(1/2) ln g_i (sum h_i = 0).
    AMREX_GPU_HOST_DEVICE static void strainMeasure(const Set::Scalar Em[3][3], Set::Scalar &eps, Set::Scalar &lmax)
    {
        eps = 0.0; lmax = 1.0;
        Set::Scalar G[3][3];
        for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c)
                G[a][c] = Em[0][a] * Em[0][c] + Em[1][a] * Em[1][c] + Em[2][a] * Em[2][c];
        const Set::Scalar detE = Em[0][0] * (Em[1][1] * Em[2][2] - Em[1][2] * Em[2][1])
                               - Em[0][1] * (Em[1][0] * Em[2][2] - Em[1][2] * Em[2][0])
                               + Em[0][2] * (Em[1][0] * Em[2][1] - Em[1][1] * Em[2][0]);
        if (!(detE * detE > 1.0e-300)) return;
        const Set::Scalar s = 1.0 / std::cbrt(detE * detE);
        for (int a = 0; a < 3; ++a) for (int c = 0; c < 3; ++c) G[a][c] *= s;
        Set::Scalar g[3]; eigSym3(G, g);
        Set::Scalar h[3], hm = 0.0;
        for (int n = 0; n < 3; ++n) { g[n] = std::max(g[n], 1.0e-30); h[n] = -0.5 * std::log(g[n]); hm += h[n] / 3.0; }
        Set::Scalar q = 0.0;
        for (int n = 0; n < 3; ++n) { q += (h[n] - hm) * (h[n] - hm); lmax = std::max(lmax, 1.0 / std::sqrt(g[n])); }
        eps = std::sqrt(2.0 / 3.0 * q);
    }
    // mu-weighted reference volume fraction of solid: sum_k mu_k (alpha_k rho_k) / rho_k0
    AMREX_GPU_HOST_DEVICE static Set::Scalar prefactor(const Mat &M, Set::Scalar m0, Set::Scalar m1)
    {
        return M.mu[0] * std::max(m0, 0.0) / M.rho0[0] + M.mu[1] * std::max(m1, 0.0) / M.rho0[1];
    }
    // reference volume fraction of solid (phases with mu > 0): sum_k (alpha_k rho_k) / rho_k0
    AMREX_GPU_HOST_DEVICE static Set::Scalar refvol(const Mat &M, Set::Scalar m0, Set::Scalar m1)
    {
        return ((M.mu[0] > 0.0) ? std::max(m0, 0.0) / M.rho0[0] : 0.0) + ((M.mu[1] > 0.0) ? std::max(m1, 0.0) / M.rho0[1] : 0.0);
    }
    // volume fraction occupied by solid phases, from alpha of phase 0
    AMREX_GPU_HOST_DEVICE Set::Scalar solidfrac(Set::Scalar a0) const
    {
        return ((mu[0] > 0.0) ? a0 : 0.0) + ((mu[1] > 0.0) ? 1.0 - a0 : 0.0);
    }
    // S = sum_k alpha_k dev(sigma_k) and elastic energy per volume W from the cobasis.
    // m0, m1 = (alpha rho)_k, the transported phase masses.
    AMREX_GPU_HOST_DEVICE static void stress(const Mat &M, const Set::Scalar Em[3][3], Set::Scalar m0, Set::Scalar m1,
                                             Set::Scalar S[3][3], Set::Scalar &W)
    {
        const Set::Scalar pre = prefactor(M, m0, m1);
        Set::Scalar G[3][3];
        for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c)
                G[a][c] = Em[0][a] * Em[0][c] + Em[1][a] * Em[1][c] + Em[2][a] * Em[2][c];
        const Set::Scalar detE = Em[0][0] * (Em[1][1] * Em[2][2] - Em[1][2] * Em[2][1])
                               - Em[0][1] * (Em[1][0] * Em[2][2] - Em[1][2] * Em[2][0])
                               + Em[0][2] * (Em[1][0] * Em[2][1] - Em[1][1] * Em[2][0]);
        const Set::Scalar detG = detE * detE;
        for (int a = 0; a < 3; ++a) for (int c = 0; c < 3; ++c) S[a][c] = 0.0;
        W = 0.0;
        if (!(detG > 1.0e-300) || !(pre > 0.0)) return;
        const Set::Scalar s = 1.0 / std::cbrt(detG);
        Set::Scalar Gt[3][3], Gt2[3][3];
        for (int a = 0; a < 3; ++a) for (int c = 0; c < 3; ++c) Gt[a][c] = s * G[a][c];
        for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c)
                Gt2[a][c] = Gt[a][0] * Gt[0][c] + Gt[a][1] * Gt[1][c] + Gt[a][2] * Gt[2][c];
        if (M.law == 1)      // [2026-12-23] neo-Hookean: Bbar = Gt^-1 = adj(Gt) (det Gt = 1)
        {
            Set::Scalar Bb[3][3];
            Bb[0][0] = Gt[1][1] * Gt[2][2] - Gt[1][2] * Gt[2][1];
            Bb[0][1] = Gt[0][2] * Gt[2][1] - Gt[0][1] * Gt[2][2];
            Bb[0][2] = Gt[0][1] * Gt[1][2] - Gt[0][2] * Gt[1][1];
            Bb[1][0] = Gt[1][2] * Gt[2][0] - Gt[1][0] * Gt[2][2];
            Bb[1][1] = Gt[0][0] * Gt[2][2] - Gt[0][2] * Gt[2][0];
            Bb[1][2] = Gt[0][2] * Gt[1][0] - Gt[0][0] * Gt[1][2];
            Bb[2][0] = Gt[1][0] * Gt[2][1] - Gt[1][1] * Gt[2][0];
            Bb[2][1] = Gt[0][1] * Gt[2][0] - Gt[0][0] * Gt[2][1];
            Bb[2][2] = Gt[0][0] * Gt[1][1] - Gt[0][1] * Gt[1][0];
            const Set::Scalar I1 = Bb[0][0] + Bb[1][1] + Bb[2][2];
            for (int a = 0; a < 3; ++a)
                for (int c = 0; c < 3; ++c)
                    S[a][c] = pre * (Bb[a][c] - ((a == c) ? I1 / 3.0 : 0.0));
            W = 0.5 * pre * (I1 - 3.0);
            return;
        }
        const Set::Scalar J1 = Gt[0][0] + Gt[1][1] + Gt[2][2];
        const Set::Scalar J2 = Gt2[0][0] + Gt2[1][1] + Gt2[2][2];
        for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c)
                S[a][c] = -pre * (Gt2[a][c] - Gt[a][c] - ((a == c) ? (J2 - J1) / 3.0 : 0.0));
        W = 0.25 * pre * (J2 - 2.0 * J1 + 3.0);
    }
    // elastic part of the squared longitudinal speed: sum_k Y_k (4/3) mu_k / rho_k = (4/3) sum_k mu_k alpha_k / rho
    AMREX_GPU_HOST_DEVICE static Set::Scalar c2(const Mat &M, Set::Scalar a0, Set::Scalar rho)
    {
        return (4.0 / 3.0) * (M.mu[0] * a0 + M.mu[1] * (1.0 - a0)) / std::max(rho, 1.0e-300);
    }

    // ---------------------------------------------------------------------------------------
    // Input.  Called from Hydro2::Parse.
    // ---------------------------------------------------------------------------------------
    static void Parse(ElasticSolid &value, IO::ParmParse &pp, amrex::Vector<amrex::Geometry> &geom)
    {
        // [2026-10-05] DEFORMING SOLID PHASE (default off).  A phase with elastic.mu<k> > 0 of the
        // 6-equation model becomes a hyperelastic solid (Favrie, Gavrilyuk & Saurel, JCP 228,
        // 2009): its stiffened-gas EOS is the hydrodynamic part, elastic.mu<k> the shear modulus,
        // elastic.rhoref<k> the unstrained density.  Adds the cobasis field `ebasis` and the
        // hllc_elastic Riemann solver.  Not combined with the embedded rigid solid (solid.*) and
        // single-level only so far.
        pp_query_default("elastic.on", value.on, 0);
        pp_query_default("elastic.law", value.law, 0);   // [2026-12-23] 0 = Favrie 2009 energy (default), 1 = neo-Hookean
        if (value.law < 0 || value.law > 1) Util::Abort(INFO, "elastic.law must be 0 (Favrie 2009) or 1 (neo-Hookean)");
        if (value.law == 1) Util::Message(INFO, "elastic.law = 1: neo-Hookean deviatoric stress mu (m/rho0) dev(Gt^-1)");
        if (!value.on) return;
        pp_query_default("elastic.mu0", value.mu[0], 0.0);        // shear modulus of phase 0 (eta = 1); 0 = fluid
        pp_query_default("elastic.mu1", value.mu[1], 0.0);        // shear modulus of phase 1 (eta = 0); 0 = fluid
        pp_query_default("elastic.rhoref0", value.rho0[0], 1.0);  // unstrained density of phase 0 (used if mu0 > 0)
        pp_query_default("elastic.rhoref1", value.rho0[1], 1.0);  // unstrained density of phase 1 (used if mu1 > 0)
        // optional pre-strained initial state: elastic.cobasis.ic.type = expression with
        // region0.. = e^1_x, e^1_y, e^2_x, e^2_y, e^3_z (2D) or the 9 components e^b_i (3D)
        if (pp.contains("elastic.cobasis.ic.type"))
            pp.select<IC::Constant,IC::Expression>("elastic.cobasis.ic", value.cobasis_ic, geom);
        pp_query_default("elastic.fluid_cut", value.fluid_cut, 0.1); // solid volume fraction below which a cell is fluid: its cobasis is reset to isotropic (<= 0 disables)
        pp_query_default("elastic.solid_cut", value.solid_cut, 0.5); // shear is transmitted across a face only if the solid volume fraction > this on both sides
        // 1 = second order: MC-limited linear reconstruction of the cobasis at faces where the cell
        // and both neighbours along the face normal are solid; 0 = zero slope everywhere (Favrie App. B)
        pp_query_default("elastic.reconstruct", value.reconstruct, 1);
        // 1 = the upwind shear dissipation at solid|solid faces acts on d(v)/dx + d(u)/dy instead of
        // d(v)/dx alone, so it does not brake a rigid rotation (see HLLC_Elastic.H); 0 = paper's 1D form
        pp_query_default("elastic.objective_shear", value.objective_shear, 1);
        // the reconstruction is per component, which is not rotation invariant where |E| varies
        // (E ~ alpha_s^(1/3) across the smeared surface): keep it to (nearly) pure solid cells
        pp_query_default("elastic.reconstruct_cut", value.reconstruct_cut, 0.99);
        // [2026-10-06] von Mises / Perzyna plastic relaxation of the elastic deformation (Favrie & Schmidmayer 2026)
        pp_query_default("elastic.plastic", value.plastic, 0);
        if (value.plastic)
        {
            pp_query_default("elastic.sigma_y0", value.sigma_y[0], 0.0);   // yield stress of phase 0 (<= 0: never yields)
            pp_query_default("elastic.sigma_y1", value.sigma_y[1], 0.0);   // yield stress of phase 1
            pp_query_default("elastic.Ky0", value.Ky[0], 0.0);             // plastic viscosity of phase 0 [stress x time]; 0 = perfect plasticity
            pp_query_default("elastic.Ky1", value.Ky[1], 0.0);             // plastic viscosity of phase 1
            // Compaction energy and GTN yield function of Favrie & Schmidmayer (2026); the solid must be phase 0
            pp_query_default("elastic.compaction", value.comp_on, 0);
            if (value.comp_on)
            {
                pp_query_default("elastic.chi0", value.chi[0], 0.0);       // compaction modulus of the solid [pressure]
                pp_query_default("elastic.gtn0", value.gtn[0], 0);         // 1 = GTN yield function, 0 = von Mises
                pp_query_default("elastic.comp.n", value.comp_n, 2.0);     // exponent n_k of (xi - 1)
                pp_query_default("elastic.comp.nkappa", value.comp_nk, 0.5);   // n_kappa
                pp_query_default("elastic.comp.akappa", value.comp_ak, 1.8e5); // a_kappa
                pp_query_default("elastic.gtn.q1", value.q1, 1.0);         // GTN pore-geometry parameters
                pp_query_default("elastic.gtn.q2", value.q2, 1.0);
                pp_query_default("elastic.gtn.q3", value.q3, 1.0);
            }
        }

        // [2026-12-16] strain-threshold damage (Mancia 2019 / Movahed 2016); see the members above
        pp_query_default("elastic.damage.on", value.dmg_on, 0);
        if (value.dmg_on)
        {
            pp_query_default("elastic.damage.strain0", value.dmg_eps[0], 0.0);  // ultimate Hencky VM strain of phase 0 (<= 0: never)
            pp_query_default("elastic.damage.strain1", value.dmg_eps[1], 0.0);  // ... of phase 1
            pp_query_default("elastic.damage.stretch0", value.dmg_lam[0], 0.0); // max principal (isochoric) stretch of phase 0 (<= 0: unused)
            pp_query_default("elastic.damage.stretch1", value.dmg_lam[1], 0.0); // ... of phase 1
            pp_query_default("elastic.damage.rate", value.dmg_rate, 0.0);       // softening rate [1/s] once the threshold is exceeded; 0 = sharp (d -> 1 at once)
            pp_query_default("elastic.damage.energy", value.dmg_energy, 0);     // 0 = released W -> internal energy (conservative); 1 = removed from rho E
            pp_query_default("elastic.damage.verbose", value.dmg_verbose, 1);   // 1 = report failures and released energy each step that has any
            pp_query_default("elastic.damage.visc", value.dmg_visc, -1.0);      // [2026-12-23] viscosity of failed material [Pa s]; < 0 = keep the intact viscosity
            // (the check that elastic.damage.visc needs elastic.visc.on is in Hydro2.cpp, after elastic.visc.on is read)
        }
        // cobasis BC: zero-gradient on physical boundaries, periodic where the domain is
        // (BC::Constant does not look at the geometry, so say so explicitly)
        amrex::Vector<int> is_per(AMREX_SPACEDIM, 0);
        { amrex::ParmParse ppg("geometry"); ppg.queryarr("is_periodic", is_per, 0, AMREX_SPACEDIM); }
        amrex::Vector<std::string> el_bstr;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) el_bstr.push_back(is_per[d] ? "periodic" : "neumann");
        amrex::Vector<amrex::Real> el_z(value.NC(), 0.0);
        value.bc = new BC::Constant(value.NC(), el_bstr, el_bstr, AMREX_D_DECL(el_z, el_z, el_z), AMREX_D_DECL(el_z, el_z, el_z));
    }
    std::vector<std::string> cobasisNames() const
    {
#if AMREX_SPACEDIM == 2
        std::vector<std::string> n = { "1x", "1y", "2x", "2y", "3z" };
#else
        std::vector<std::string> n = { "1x", "1y", "1z", "2x", "2y", "2z", "3x", "3y", "3z" };
#endif
        if (dmg_on) n.push_back("_d");
        return n;
    }

    // ---------------------------------------------------------------------------------------
    // Field operations (one level).
    // ---------------------------------------------------------------------------------------
    // cobasis ghost cells: same-level / periodic exchange + the physical BC
    void FillGhosts(int lev, const amrex::Geometry &geom, Set::Scalar time)
    {
        bc->define(geom);
        ebasis_mf[lev]->FillBoundary(geom.periodicity());
        bc->FillBoundary(*ebasis_mf[lev], 0, ebasis_mf[lev]->nComp(), time, 0);
        if (radial) RadialFill(lev, geom);
    }
    // [2026-12-16] RADIAL slab (cylindrical in 2D, spherical in 3D about the origin; see Hydro2 RadialGhostFill):
    // every ghost outside the domain except beyond xhi gets the radially symmetric cobasis of the axis row,
    //   E = a r^ (x) r^ + b (I - r^ (x) r^)   (2D: in-plane a r^r^ + b t^t^, E_zz = c),  d(r) likewise,
    // a = r^.E.r^, b = hoop component, sampled at the ghost radius (linear in x, even through the centre).
    // A Neumann cobasis there drops the shear stress S_xy ~ (S_rr - S_tt) y/r that carries the hoop force.
    // Level 0 only (the elastic solid is single-level).
    void RadialFill(int lev, const amrex::Geometry &geom)
    {
        const amrex::Box dom = geom.Domain();
        const Set::Scalar *DX = geom.CellSize();
        const int ilo = dom.smallEnd(0), ihi = dom.bigEnd(0), nx = dom.length(0), jax = dom.smallEnd(1);
        const int kax = (AMREX_SPACEDIM == 3) ? dom.smallEnd(2) : 0;
        const Set::Scalar y0 = 0.5 * DX[1], z0 = (AMREX_SPACEDIM == 3) ? 0.5 * DX[2] : 0.0;
        const int nq = 4;
        std::vector<Set::Scalar> prof((size_t)nx * nq, 0.0), w((size_t)nx, 0.0);
        amrex::MultiFab &mf = *ebasis_mf[lev];
        for (amrex::MFIter mfi(mf, false); mfi.isValid(); ++mfi)
        {
            const amrex::Box &vb = mfi.validbox();
            if (jax < vb.smallEnd(1) || jax > vb.bigEnd(1)) continue;
#if AMREX_SPACEDIM == 3
            if (kax < vb.smallEnd(2) || kax > vb.bigEnd(2)) continue;
#endif
            auto a = mf.const_array(mfi);
            for (int i = vb.smallEnd(0); i <= vb.bigEnd(0); ++i)
            {
                const int ii = i - ilo;
                const Set::Scalar x = (ii + 0.5) * DX[0], r = std::sqrt(x * x + y0 * y0 + z0 * z0);
                const Set::Scalar n[3] = { x / r, y0 / r, z0 / r };
                Set::Scalar Em[3][3]; load(a, i, jax, kax, Em);
                Set::Scalar ar = 0.0;
                for (int b = 0; b < 3; ++b) for (int c = 0; c < 3; ++c) ar += n[b] * Em[b][c] * n[c];
#if AMREX_SPACEDIM == 2
                const Set::Scalar t[2] = { -n[1], n[0] };
                Set::Scalar bt = 0.0;
                for (int b = 0; b < 2; ++b) for (int c = 0; c < 2; ++c) bt += t[b] * Em[b][c] * t[c];
                const Set::Scalar cz = Em[2][2];
#else
                const Set::Scalar bt = 0.5 * (Em[0][0] + Em[1][1] + Em[2][2] - ar), cz = 0.0;
#endif
                prof[(size_t)ii * nq + 0] += ar; prof[(size_t)ii * nq + 1] += bt; prof[(size_t)ii * nq + 2] += cz;
                prof[(size_t)ii * nq + 3] += dmg_on ? a(i, jax, kax, NEB) : 0.0;
                w[ii] += 1.0;
            }
        }
        amrex::ParallelDescriptor::ReduceRealSum(prof.data(), (int)prof.size());
        amrex::ParallelDescriptor::ReduceRealSum(w.data(), (int)w.size());
        for (int ii = 0; ii < nx; ++ii) if (w[ii] > 0.0) for (int q = 0; q < nq; ++q) prof[(size_t)ii * nq + q] /= w[ii];
        const Set::Scalar off2 = y0 * y0 + z0 * z0;
        auto sample = [&](int q, Set::Scalar r) -> Set::Scalar {
            const Set::Scalar s = std::sqrt(std::max(r * r - off2, 0.0)) / DX[0] - 0.5;
            const int i0 = (int)std::floor(s); const Set::Scalar t = s - i0;
            auto at = [&](int i) { if (i < 0) i = -1 - i; if (i > nx - 1) i = nx - 1; return prof[(size_t)i * nq + q]; };
            return (1.0 - t) * at(i0) + t * at(i0 + 1);
        };
        const int jlo = dom.smallEnd(1), jhi = dom.bigEnd(1);
#if AMREX_SPACEDIM == 3
        const int klo = dom.smallEnd(2), khi = dom.bigEnd(2);
#endif
        const int dmg = dmg_on;
        for (amrex::MFIter mfi(mf, false); mfi.isValid(); ++mfi)
        {
            auto a = mf.array(mfi);
            amrex::LoopOnCpu(mf[mfi].box(), [&](int i, int j, int k) {
                if (i > ihi) return;
                bool out = (i < ilo) || (j < jlo) || (j > jhi);
#if AMREX_SPACEDIM == 3
                out = out || (k < klo) || (k > khi);
#endif
                if (!out) return;
                const Set::Scalar x = (i - ilo + 0.5) * DX[0], y = (j - jlo + 0.5) * DX[1];
#if AMREX_SPACEDIM == 3
                const Set::Scalar z = (k - klo + 0.5) * DX[2];
#else
                const Set::Scalar z = 0.0;
#endif
                const Set::Scalar r = std::max(std::sqrt(x * x + y * y + z * z), 1.0e-300);
                const Set::Scalar n[3] = { x / r, y / r, z / r };
                const Set::Scalar ar = sample(0, r), bt = sample(1, r);
                Set::Scalar Em[3][3];
                for (int b = 0; b < 3; ++b) for (int c = 0; c < 3; ++c) Em[b][c] = (ar - bt) * n[b] * n[c] + ((b == c) ? bt : 0.0);
#if AMREX_SPACEDIM == 2
                a(i, j, k, 0) = Em[0][0]; a(i, j, k, 1) = Em[0][1]; a(i, j, k, 2) = Em[1][0]; a(i, j, k, 3) = Em[1][1];
                a(i, j, k, 4) = sample(2, r);
#else
                for (int b = 0; b < 3; ++b) for (int c = 0; c < 3; ++c) a(i, j, k, 3 * b + c) = Em[b][c];
#endif
                if (dmg) a(i, j, k, NEB) = sample(3, r);
            });
        }
    }
    // Unstrained cobasis: E^b = (sum_solid alpha_s rho_s / rho_s0)^(1/3) e_b, i.e. an isotropic
    // <G> with rho_s0 |<G>|^(1/2) = alpha_s rho_s (Favrie 2009 eq. 22).  Only
    // <G>/|<G>|^(1/3) enters the stress, so the initial stress is zero everywhere -- unless a
    // pre-strain elastic.cobasis.ic is given, whose elastic energy is then added to rho E.
    void Init(int lev, const amrex::Geometry &geom, const amrex::MultiFab &m0_mf, const amrex::MultiFab &m1_mf,
              amrex::MultiFab &E_mf, amrex::MultiFab &Eold_mf, const amrex::MultiFab *sp_mf = nullptr)
    {
        if (cobasis_ic) cobasis_ic->Initialize(lev, ebasis_mf, 0.0);
        const bool have_ic = cobasis_ic != nullptr;
        for (amrex::MFIter mfi(*ebasis_mf[lev], false); mfi.isValid(); ++mfi)
        {
            const amrex::Box bx = mfi.validbox();
            auto eb = ebasis_mf[lev]->array(mfi);
            auto m0 = m0_mf.const_array(mfi);
            auto m1 = m1_mf.const_array(mfi);
            amrex::Array4<const Set::Scalar> sp; if (sp_mf) sp = sp_mf->const_array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                const Set::Scalar rv = std::max(refvol(matAt(sp, i, j, k), m0(i, j, k), m1(i, j, k)), 1.0e-12);
                if (have_ic)
                {
                    // E^b = alpha_s^(1/3) e^b with rho_s0 |<G>|^(1/2) = alpha_s rho_s:  E = e (refvol / det e)^(1/3)
                    Set::Scalar Em[3][3];
                    load(eb, i, j, k, Em);
                    const Set::Scalar det = Em[0][0] * (Em[1][1] * Em[2][2] - Em[1][2] * Em[2][1])
                                          - Em[0][1] * (Em[1][0] * Em[2][2] - Em[1][2] * Em[2][0])
                                          + Em[0][2] * (Em[1][0] * Em[2][1] - Em[1][1] * Em[2][0]);
                    if (det > 1.0e-12)
                    {
                        const Set::Scalar sc = std::cbrt(rv / det);
                        for (int n = 0; n < NEB; ++n) eb(i, j, k, n) *= sc;
                        return;
                    }
                }
                const Set::Scalar lam = std::cbrt(rv);
                for (int n = 0; n < NEB; ++n) eb(i, j, k, n) = 0.0;
                for (int b = 0; b < 3; ++b) eb(i, j, k, comp(b, b)) = lam;
            });
        }
        if (dmg_on) { ebasis_mf[lev]->setVal(0.0, NEB, 1, ebasis_mf[lev]->nGrow()); damage_mf[lev]->setVal(0.0); }   // [2026-12-16] intact at t = 0
        FillGhosts(lev, geom, 0.0);
        amrex::MultiFab::Copy(*ebasis_old_mf[lev], *ebasis_mf[lev], 0, 0, NC(), ebasis_mf[lev]->nGrow());
        // A pre-strained solid stores elastic energy: rho E (set in Mix from p and u) must carry it.
        if (have_ic)
            for (amrex::MFIter mfi(*ebasis_mf[lev], false); mfi.isValid(); ++mfi)
            {
                const amrex::Box bx = mfi.validbox();
                auto eb = ebasis_mf[lev]->const_array(mfi);
                auto m0 = m0_mf.const_array(mfi);
                auto m1 = m1_mf.const_array(mfi);
                auto E  = E_mf.array(mfi);
                auto Eo = Eold_mf.array(mfi);
                amrex::Array4<const Set::Scalar> sp; if (sp_mf) sp = sp_mf->const_array(mfi);
                amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                    E(i, j, k) += energy(eb, i, j, k, m0(i, j, k), m1(i, j, k), sp);  Eo(i, j, k) = E(i, j, k);
                });
            }
        stress_mf[lev]->setVal(0.0);
    }
    // FLUID CELLS HAVE NO DEFORMATION MEMORY.  The cobasis is transported everywhere, and in
    // the fluid it is stretched and rotated without bound by shear layers and vortices (measured
    // on the shock / cylinder test: |E| x25 and rotated by ~180 deg in the gas next to the
    // body); upwinding then feeds that garbage into the solid's surface cells (S and rho blow up
    // there, dt collapses).  Reset it to the unstrained isotropic value wherever the solid volume
    // fraction is below elastic.fluid_cut -- an instantaneous shear relaxation in the fluid.  W of
    // those cells (~mu alpha_s) returns to internal energy through the conserved rho E at the
    // next reinit.
    void ResetFluidCells(int lev, const amrex::MultiFab &eta_mf, const amrex::MultiFab &m0_mf, const amrex::MultiFab &m1_mf, const amrex::MultiFab *sp_mf = nullptr)
    {
        if (!(fluid_cut > 0.0)) return;
        const Set::Scalar fcut = fluid_cut;
        for (amrex::MFIter mfi(*ebasis_mf[lev], false); mfi.isValid(); ++mfi)
        {
            const amrex::Box bx = mfi.validbox();
            auto eb = ebasis_mf[lev]->array(mfi);
            auto et = eta_mf.const_array(mfi);
            auto m0 = m0_mf.const_array(mfi);
            auto m1 = m1_mf.const_array(mfi);
            amrex::Array4<const Set::Scalar> sp; if (sp_mf) sp = sp_mf->const_array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                const Set::Scalar a0 = std::min(std::max(et(i, j, k), 0.0), 1.0);
                if (solidfrac(a0) >= fcut) return;
                const Set::Scalar lam = std::cbrt(std::max(refvol(matAt(sp, i, j, k), m0(i, j, k), m1(i, j, k)), 1.0e-12));
                for (int n = 0; n < NEB; ++n) eb(i, j, k, n) = 0.0;
                for (int b = 0; b < 3; ++b) eb(i, j, k, comp(b, b)) = lam;
            });
        }
    }

    // PLASTIC RELAXATION (elastic.plastic), operator split, once per step after the flow update.
    // In every cell that holds solid: Kirchhoff-type deviator of the solid  tau = -mu dev(Gt^2 - Gt)  (the mixture S
    // divided by the reference solid volume fraction: independent of how much solid the cell holds), von Mises stress
    // sigma_eq = sqrt(3/2 tau:tau).  If sigma_eq > sigma_y the cobasis is rotated-stretched back toward the yield
    // surface along the flow direction N = 3 tau/(2 sigma_eq) (traceless: volume preserving, det E is kept exactly):
    //     E <- E exp(dgamma N),      dgamma = dt <sigma_eq(dgamma) - sigma_y>/K_y     (backward Euler: the radial return
    // of rate-independent plasticity when K_y -> 0).  dgamma is found by a secant iteration on the true non-linear
    // sigma_eq(dgamma), started from the small-strain value (sigma_eq - sigma_y)/(3 mu + K_y/dt).
    // Material constants in a cell with two solids are weighted with their reference volume fractions.
    // ENERGY: the elastic energy W removed here stays in the conserved rho E and reappears as internal energy of the
    // phases at the next re-initialisation (rho E - kinetic - W): plastic work heats the solid, nothing is lost.
    void PlasticRelax(int lev, Set::Scalar dt, const amrex::MultiFab &eta_mf, const amrex::MultiFab &m0_mf, const amrex::MultiFab &m1_mf, const amrex::MultiFab *sp_mf = nullptr, amrex::MultiFab *cf_mf = nullptr)
    {
        if (!plastic) return;
        for (amrex::MFIter mfi(*ebasis_mf[lev], false); mfi.isValid(); ++mfi)
        {
            auto eb = ebasis_mf[lev]->array(mfi); auto pd = plastic_mf[lev]->array(mfi);
            auto et = eta_mf.const_array(mfi); auto m0 = m0_mf.const_array(mfi); auto m1 = m1_mf.const_array(mfi);
            amrex::Array4<const Set::Scalar> sp; if (sp_mf) sp = sp_mf->const_array(mfi);
            amrex::Array4<Set::Scalar> cf; if (cf_mf && comp_on) cf = cf_mf->array(mfi);
            const bool do_comp = comp_on && cf_mf;
            amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                pd(i, j, k, 0) = 0.0; pd(i, j, k, 1) = 0.0;
                const Mat M = matAtD(sp, eb, i, j, k, m0(i, j, k), m1(i, j, k));
                const Set::Scalar v0 = (M.mu[0] > 0.0) ? std::max(m0(i, j, k), 0.0) / M.rho0[0] : 0.0;      // reference volume fractions
                const Set::Scalar v1 = (M.mu[1] > 0.0) ? std::max(m1(i, j, k), 0.0) / M.rho0[1] : 0.0;
                const Set::Scalar vs = v0 + v1;
                if (!(vs > 1.0e-12)) return;
                const Set::Scalar a0 = std::min(std::max(et(i, j, k), 0.0), 1.0);
                if (fluid_cut > 0.0 && solidfrac(a0) < fluid_cut) return;                                // fluid cell: reset elsewhere
                const Set::Scalar w0 = v0 / vs, w1 = v1 / vs;
                const Set::Scalar mus = w0 * M.mu[0] + w1 * M.mu[1];
                // a phase that never yields (sigma_y <= 0) makes the mixture cell rigid-plastic-free only if it is alone
                const Set::Scalar sy = w0 * ((M.sigma_y[0] > 0.0) ? M.sigma_y[0] : 1.0e300) + w1 * ((M.sigma_y[1] > 0.0) ? M.sigma_y[1] : 1.0e300);
                const Set::Scalar ky = w0 * M.Ky[0] + w1 * M.Ky[1];
                if (!(sy < 1.0e299)) return;
                Set::Scalar Em[3][3], S[3][3], W;
                load(eb, i, j, k, Em);
                const Set::Scalar pre = prefactor(M, m0(i, j, k), m1(i, j, k));
                if (!(pre > 0.0)) return;
                // mixture S = -pre dev(Gt^2 - Gt), pre = sum_k mu_k v_k.  The solid's own Kirchhoff-type deviator is
                // tau = -mus dev(Gt^2 - Gt) = S / vs  (vs = reference solid volume fraction = alpha_s rho_s / rho_s0):
                // it does not depend on how much solid the cell holds, and in a pure solid it is (rho_0/rho) x Cauchy.
                const Set::Scalar scale = 1.0 / vs;
                auto seq = [&](const Set::Scalar E_[3][3], Set::Scalar T_[3][3]) {
                    Set::Scalar S_[3][3], W_; stress(M, E_, m0(i, j, k), m1(i, j, k), S_, W_);
                    Set::Scalar q = 0.0;
                    for (int a = 0; a < 3; ++a) for (int c = 0; c < 3; ++c) { T_[a][c] = scale * S_[a][c]; q += T_[a][c] * T_[a][c]; }
                    return std::sqrt(1.5 * q);
                };
                Set::Scalar tau[3][3];
                const Set::Scalar s0 = seq(Em, tau);
                pd(i, j, k, 1) = s0;
                if (do_comp && M.gtn[0] > 0.5 && v0 > 0.0)
                {
                    // GTN yield function with Perzyna viscosity (see struct Comp).  One unknown, dgamma >= 0:
                    //   E <- E exp(dgamma 3 tau/sigma_y),  alpha_ref <- alpha_ref exp(dgamma dg/dpi),
                    //   K_y dgamma/dt = g(E, alpha_ref)   (backward Euler; g decreases along the return)
                    const Set::Scalar as = std::min(std::max(a0, 1.0e-6), 1.0), por = 1.0 - as, rsr = v0 / as;    // porosity, rho_s/rho_r
                    const Set::Scalar ar0 = cf(i, j, k), cq = 1.5 * q2 * rsr / sy;
                    auto gval = [&](Set::Scalar se, Set::Scalar ar, Set::Scalar *dgdpi) {
                        const Set::Scalar x = std::min(std::max(cq * compaction(M, as, m0(i, j, k), ar).pis, -50.0), 50.0);
                        if (dgdpi) *dgdpi = 2.0 * q1 * por * 1.5 * q2 * rsr * std::sinh(x);
                        return sy * ((se / sy) * (se / sy) + 2.0 * q1 * por * std::cosh(x) - 1.0 - q3 * por * por);
                    };
                    Set::Scalar dgp;
                    const Set::Scalar g0v = gval(s0, ar0, &dgp);
                    if (!(g0v > 0.0)) return;
                    Set::Scalar Ng[3][3];
                    for (int a = 0; a < 3; ++a) for (int c = 0; c < 3; ++c) Ng[a][c] = 3.0 * tau[a][c] / sy;
                    const Set::Scalar detg = Em[0][0] * (Em[1][1] * Em[2][2] - Em[1][2] * Em[2][1]) - Em[0][1] * (Em[1][0] * Em[2][2] - Em[1][2] * Em[2][0])
                                           + Em[0][2] * (Em[1][0] * Em[2][1] - Em[1][1] * Em[2][0]);
                    auto applyg = [&](Set::Scalar g, Set::Scalar En[3][3]) {
                        Set::Scalar P[3][3], T[3][3], A[3][3];
                        for (int a = 0; a < 3; ++a) for (int c = 0; c < 3; ++c) { A[a][c] = g * Ng[a][c]; P[a][c] = ((a == c) ? 1.0 : 0.0) + A[a][c]; T[a][c] = A[a][c]; }
                        for (int n = 2; n <= 10; ++n)
                        {
                            Set::Scalar T2[3][3];
                            for (int a = 0; a < 3; ++a) for (int c = 0; c < 3; ++c) T2[a][c] = (T[a][0] * A[0][c] + T[a][1] * A[1][c] + T[a][2] * A[2][c]) / n;
                            for (int a = 0; a < 3; ++a) for (int c = 0; c < 3; ++c) { T[a][c] = T2[a][c]; P[a][c] += T2[a][c]; }
                        }
                        for (int b = 0; b < 3; ++b) for (int c = 0; c < 3; ++c) En[b][c] = Em[b][0] * P[0][c] + Em[b][1] * P[1][c] + Em[b][2] * P[2][c];
                        const Set::Scalar det = En[0][0] * (En[1][1] * En[2][2] - En[1][2] * En[2][1]) - En[0][1] * (En[1][0] * En[2][2] - En[1][2] * En[2][0])
                                              + En[0][2] * (En[1][0] * En[2][1] - En[1][1] * En[2][0]);
                        const Set::Scalar f = (det * detg > 0.0) ? std::cbrt(detg / det) : 1.0;
                        for (int b = 0; b < 3; ++b) for (int c = 0; c < 3; ++c) En[b][c] *= f;
                    };
                    const Set::Scalar kd = ky / dt;
                    Set::Scalar En[3][3], T_[3][3];
                    auto resg = [&](Set::Scalar g) {       // kd g - g_GTN(g): increasing in g, negative at g = 0
                        applyg(g, En);
                        const Set::Scalar ar = ar0 * std::exp(std::min(std::max(g * dgp, -1.0), 1.0));
                        return kd * g - gval(seq(En, T_), ar, nullptr);
                    };
                    // bracket [0, gmax]: gmax = sigma_y/(6 mu) is where the deviator has relaxed to zero (linearised:
                    // tau <- tau (1 - 6 mu dgamma/sigma_y)); beyond it the fixed direction would REVERSE the deviator and
                    // the residual is no longer monotone.  With viscosity the explicit value g/kd is a tighter bound.
                    Set::Scalar ga = 0.0, gb = sy / (6.0 * std::max(mus, 1.0e-300));
                    if (kd > 0.0) gb = std::min(gb, g0v / kd);
                    Set::Scalar rb = resg(gb);
                    if (rb > 0.0)
                        for (int it = 0; it < 60; ++it)
                        {
                            const Set::Scalar gm = 0.5 * (ga + gb), rm = resg(gm);
                            if (rm > 0.0) gb = gm; else ga = gm;
                            if (gb - ga <= 1.0e-12 * gb) break;
                        }
                    const Set::Scalar gsol = (rb > 0.0) ? 0.5 * (ga + gb) : gb;
                    applyg(gsol, En);
#if AMREX_SPACEDIM == 2
                    eb(i, j, k, 0) = En[0][0]; eb(i, j, k, 1) = En[0][1]; eb(i, j, k, 2) = En[1][0]; eb(i, j, k, 3) = En[1][1]; eb(i, j, k, 4) = En[2][2];
#else
                    for (int b = 0; b < 3; ++b) for (int c = 0; c < 3; ++c) eb(i, j, k, 3 * b + c) = En[b][c];
#endif
                    cf(i, j, k) = std::min(ar0 * std::exp(std::min(std::max(gsol * dgp, -1.0), 1.0)), 1.0);
                    pd(i, j, k, 0) = gsol / dt;
                    pd(i, j, k, 1) = seq(En, T_);
                    return;
                }
                if (!(s0 > sy)) return;
                Set::Scalar N[3][3];
                for (int a = 0; a < 3; ++a) for (int c = 0; c < 3; ++c) N[a][c] = 1.5 * tau[a][c] / s0;
                // E exp(g N), exp by its series (g N is a strain increment, << 1), then det restored exactly
                const Set::Scalar det0 = Em[0][0] * (Em[1][1] * Em[2][2] - Em[1][2] * Em[2][1]) - Em[0][1] * (Em[1][0] * Em[2][2] - Em[1][2] * Em[2][0])
                                       + Em[0][2] * (Em[1][0] * Em[2][1] - Em[1][1] * Em[2][0]);
                auto apply = [&](Set::Scalar g, Set::Scalar En[3][3]) {
                    Set::Scalar P[3][3], T[3][3], A[3][3];
                    for (int a = 0; a < 3; ++a) for (int c = 0; c < 3; ++c) { A[a][c] = g * N[a][c]; P[a][c] = ((a == c) ? 1.0 : 0.0) + A[a][c]; T[a][c] = A[a][c]; }
                    for (int n = 2; n <= 8; ++n)
                    {
                        Set::Scalar T2[3][3];
                        for (int a = 0; a < 3; ++a) for (int c = 0; c < 3; ++c) T2[a][c] = (T[a][0] * A[0][c] + T[a][1] * A[1][c] + T[a][2] * A[2][c]) / n;
                        for (int a = 0; a < 3; ++a) for (int c = 0; c < 3; ++c) { T[a][c] = T2[a][c]; P[a][c] += T2[a][c]; }
                    }
                    for (int b = 0; b < 3; ++b) for (int c = 0; c < 3; ++c) En[b][c] = Em[b][0] * P[0][c] + Em[b][1] * P[1][c] + Em[b][2] * P[2][c];
                    const Set::Scalar det = En[0][0] * (En[1][1] * En[2][2] - En[1][2] * En[2][1]) - En[0][1] * (En[1][0] * En[2][2] - En[1][2] * En[2][0])
                                          + En[0][2] * (En[1][0] * En[2][1] - En[1][1] * En[2][0]);
                    const Set::Scalar f = (det * det0 > 0.0) ? std::cbrt(det0 / det) : 1.0;
                    for (int b = 0; b < 3; ++b) for (int c = 0; c < 3; ++c) En[b][c] *= f;
                };
                // residual r(g) = g - dt <sigma_eq(g) - sigma_y>/K_y   (K_y = 0: r = sigma_eq(g) - sigma_y, scaled)
                const Set::Scalar kd = ky / dt;
                auto res = [&](Set::Scalar g, Set::Scalar En[3][3]) {
                    Set::Scalar T_[3][3]; apply(g, En); const Set::Scalar s = seq(En, T_);
                    return (3.0 * mus + kd) * g - (s - sy) - 3.0 * mus * g;        // = kd g - (sigma_eq(g) - sy)
                };
                Set::Scalar En[3][3];
                Set::Scalar g1 = (s0 - sy) / (3.0 * mus + kd), r1 = res(g1, En);
                Set::Scalar g0 = 0.0, r0 = -(s0 - sy);
                for (int it = 0; it < 12 && std::abs(r1) > 1.0e-10 * sy; ++it)
                {
                    const Set::Scalar d = (r1 - r0);
                    if (!(std::abs(d) > 0.0)) break;
                    const Set::Scalar g2 = std::max(g1 - r1 * (g1 - g0) / d, 0.0);
                    g0 = g1; r0 = r1; g1 = g2; r1 = res(g1, En);
                }
                apply(g1, En);
#if AMREX_SPACEDIM == 2
                eb(i, j, k, 0) = En[0][0]; eb(i, j, k, 1) = En[0][1]; eb(i, j, k, 2) = En[1][0]; eb(i, j, k, 3) = En[1][1]; eb(i, j, k, 4) = En[2][2];
#else
                for (int b = 0; b < 3; ++b) for (int c = 0; c < 3; ++c) eb(i, j, k, 3 * b + c) = En[b][c];
#endif
                pd(i, j, k, 0) = g1 / dt;
                Set::Scalar T_[3][3]; pd(i, j, k, 1) = seq(En, T_);
            });
        }
    }

    // [2026-12-16] DAMAGE UPDATE (elastic.damage.on), operator split, once per step after the flow update (before the
    // plastic relaxation).  Per cell holding solid (solid fraction >= fluid_cut): d is clipped to [0,1], the isochoric
    // Hencky von Mises strain eps_eq and the max principal stretch lambda_max are computed from the cobasis, and where
    // eps_eq >= strain or lambda_max >= stretch (reference-volume weighted thresholds) d jumps to 1 (damage.rate > 0:
    // d += rate dt).  Released elastic energy W(d_old) - W(d_new): kept in rho E (-> internal energy at the next
    // re-initialisation, total energy conserved; dp ~ (gamma - 1) W) or, damage.energy = 1, removed from rho E.
    // [2026-12-16] Failed cells keep their cobasis (a reset option lagged the front 5.6 % on D1-c and was removed).  Plot: damage_d, _eps, _lmax.
    void DamageUpdate(int lev, Set::Scalar dt, const amrex::Geometry &geom, const amrex::MultiFab &eta_mf, const amrex::MultiFab &m0_mf,
                      const amrex::MultiFab &m1_mf, const amrex::MultiFab *sp_mf, amrex::MultiFab &E_mf, Set::Scalar time)
    {
        if (!dmg_on) return;
        const Set::Scalar *DX = geom.CellSize();
        Set::Scalar dvol = 1.0;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) dvol *= DX[d];
        Set::Scalar rel_sum = 0.0, rel_max = 0.0, eps_max = 0.0;
        long nflip = 0;
        for (amrex::MFIter mfi(*ebasis_mf[lev], false); mfi.isValid(); ++mfi)
        {
            auto eb = ebasis_mf[lev]->array(mfi); auto dg = damage_mf[lev]->array(mfi); auto E = E_mf.array(mfi);
            auto et = eta_mf.const_array(mfi); auto m0 = m0_mf.const_array(mfi); auto m1 = m1_mf.const_array(mfi);
            amrex::Array4<const Set::Scalar> sp; if (sp_mf) sp = sp_mf->const_array(mfi);
            amrex::LoopOnCpu(mfi.validbox(), [&](int i, int j, int k) {
                const Set::Scalar ms = smass(m0(i, j, k), m1(i, j, k));
                eb(i, j, k, NEB) = std::min(std::max(eb(i, j, k, NEB), 0.0), ms);        // 0 <= d <= 1
                const Set::Scalar d0 = dAt(eb, i, j, k, m0(i, j, k), m1(i, j, k));
                dg(i, j, k, 0) = d0; dg(i, j, k, 1) = 0.0; dg(i, j, k, 2) = 1.0;
                const Mat M = matAt(sp, i, j, k);
                const Set::Scalar v0 = (M.mu[0] > 0.0) ? std::max(m0(i, j, k), 0.0) / M.rho0[0] : 0.0;
                const Set::Scalar v1 = (M.mu[1] > 0.0) ? std::max(m1(i, j, k), 0.0) / M.rho0[1] : 0.0;
                const Set::Scalar vs = v0 + v1;
                if (!(vs > 1.0e-12)) return;
                const Set::Scalar a0 = std::min(std::max(et(i, j, k), 0.0), 1.0);
                if (fluid_cut > 0.0 && solidfrac(a0) < fluid_cut) return;
                Set::Scalar Em[3][3], eps, lmax;
                load(eb, i, j, k, Em);
                strainMeasure(Em, eps, lmax);
                dg(i, j, k, 1) = eps; dg(i, j, k, 2) = lmax;
                eps_max = std::max(eps_max, eps);
                if (d0 >= 1.0) return;
                auto thr = [&](const Set::Scalar t[2]) {
                    const Set::Scalar s = v0 * ((t[0] > 0.0) ? t[0] : 1.0e300) + v1 * ((t[1] > 0.0) ? t[1] : 1.0e300);
                    return s / vs;
                };
                const Set::Scalar te = thr(M.deps), tl = thr(M.dlam);
                const bool hit = (te < 1.0e299 && eps >= te) || (tl < 1.0e299 && lmax >= tl);
                if (!hit) return;
                const Set::Scalar d1 = (dmg_rate > 0.0) ? std::min(1.0, d0 + dmg_rate * dt) : 1.0;
                Set::Scalar S[3][3], W0, W1;
                Mat Md = M; Md.mu[0] *= (1.0 - d0); Md.mu[1] *= (1.0 - d0);
                stress(Md, Em, m0(i, j, k), m1(i, j, k), S, W0);
                Md = M; Md.mu[0] *= (1.0 - d1); Md.mu[1] *= (1.0 - d1);
                stress(Md, Em, m0(i, j, k), m1(i, j, k), S, W1);
                eb(i, j, k, NEB) = d1 * ms; dg(i, j, k, 0) = d1;
                const Set::Scalar rel = W0 - W1;
                if (dmg_energy) E(i, j, k) -= rel;
                if (d1 >= 1.0) ++nflip;                       // failure events (d reaches 1)
                rel_sum += rel * dvol; rel_max = std::max(rel_max, rel);
            });
        }
        amrex::ParallelDescriptor::ReduceRealSum(rel_sum);
        amrex::ParallelDescriptor::ReduceRealMax(rel_max);
        amrex::ParallelDescriptor::ReduceRealMax(eps_max);
        amrex::ParallelDescriptor::ReduceLongSum(nflip);
        dmg_released += rel_sum; dmg_cells += nflip;
        if (dmg_verbose && (nflip > 0 || (dmg_rate > 0.0 && rel_sum > 0.0)))
            Util::Message(INFO, "elastic.damage t = ", time + dt, ": ", nflip, " cells failed (total ", dmg_cells, "), released W ",
                          rel_sum, " (max ", rel_max, " J/m^3, cumulative ", dmg_released, "), eps_eq max ", eps_max,
                          (dmg_energy ? " [removed from rho E]" : " [-> internal energy]"));
    }

    // ---------------------------------------------------------------------------------------
    // Per-cell / per-face kernels, called inside Hydro2's loops.
    // ---------------------------------------------------------------------------------------
    // elastic energy per volume of one cell
    template <class A, class SP>
    AMREX_GPU_HOST_DEVICE Set::Scalar energy(const A &eb, int i, int j, int k, Set::Scalar m0, Set::Scalar m1, const SP &sp) const
    {
        Set::Scalar Em[3][3], S[3][3], W;
        load(eb, i, j, k, Em);
        stress(matAtD(sp, eb, i, j, k, m0, m1), Em, m0, m1, S, W);
        return W;
    }
    // ... plus the compaction energy (as = solid volume fraction, aref = cfun); equal to the above with compaction off
    template <class A, class SP>
    AMREX_GPU_HOST_DEVICE Set::Scalar energy(const A &eb, int i, int j, int k, Set::Scalar m0, Set::Scalar m1, const SP &sp,
                                             Set::Scalar as, Set::Scalar aref) const
    {
        const Set::Scalar W = energy(eb, i, j, k, m0, m1, sp);
        return comp_on ? W + compaction(matAt(sp, i, j, k), as, m0, aref).W : W;
    }
    template <class A>
    AMREX_GPU_HOST_DEVICE bool isSolid(const A &eta, int i, int j, int k, Set::Scalar cut) const
    {
        return solidfrac(std::min(std::max(eta(i, j, k), 0.0), 1.0)) > cut;
    }
    AMREX_GPU_HOST_DEVICE static void emFrom(const Set::Scalar Ef[NEB], Set::Scalar Em[3][3])
    {
#if AMREX_SPACEDIM == 2
        Em[0][0] = Ef[0]; Em[0][1] = Ef[1]; Em[0][2] = 0.0;
        Em[1][0] = Ef[2]; Em[1][1] = Ef[3]; Em[1][2] = 0.0;
        Em[2][0] = 0.0;   Em[2][1] = 0.0;   Em[2][2] = Ef[4];
#else
        for (int b2 = 0; b2 < 3; ++b2) for (int d2 = 0; d2 < 3; ++d2) Em[b2][d2] = Ef[3 * b2 + d2];
#endif
    }
    // Cobasis at the face of cell (ci,cj,ck) on side sd (+1 hi, -1 lo) along dir.  Linear, MC
    // limited, only where this cell and both neighbours along dir are (nearly pure) solid; else
    // the cell value -- the paper's zero slope (Favrie 2009, App. B), which alone makes shear and
    // rotation first-order dissipative.
    template <class A, class B>
    AMREX_GPU_HOST_DEVICE void faceCobasis(const A &eb, const B &eta, int ci, int cj, int ck, int dir, int sd, Set::Scalar Ef[NEB]) const
    {
        for (int n = 0; n < NEB; ++n) Ef[n] = eb(ci, cj, ck, n);
        if (!reconstruct) return;
        const int a = (dir == 0), b = (dir == 1), c = (dir == 2);
        if (!(isSolid(eta, ci, cj, ck, reconstruct_cut) && isSolid(eta, ci - a, cj - b, ck - c, reconstruct_cut)
              && isSolid(eta, ci + a, cj + b, ck + c, reconstruct_cut))) return;
        for (int n = 0; n < NEB; ++n)
            Ef[n] += 0.5 * sd * mc(eb(ci, cj, ck, n) - eb(ci - a, cj - b, ck - c, n),
                                   eb(ci + a, cj + b, ck + c, n) - eb(ci, cj, ck, n));
    }
    // [2026-12-16] damage at a face: MC-limited linear inside the solid (same gating as faceCobasis), else the cell value
    template <class A, class B, class C>
    AMREX_GPU_HOST_DEVICE Set::Scalar faceDamage(const A &eb, const B &eta, const C &m0, const C &m1, int ci, int cj, int ck, int dir, int sd) const
    {
        auto dc = [&](int x, int y, int z) { return dAt(eb, x, y, z, m0(x, y, z), m1(x, y, z)); };
        const Set::Scalar d0 = dc(ci, cj, ck);
        if (!reconstruct) return d0;
        const int a = (dir == 0), b = (dir == 1), c = (dir == 2);
        if (!(isSolid(eta, ci, cj, ck, reconstruct_cut) && isSolid(eta, ci - a, cj - b, ck - c, reconstruct_cut)
              && isSolid(eta, ci + a, cj + b, ck + c, reconstruct_cut))) return d0;
        return std::min(std::max(d0 + 0.5 * sd * mc(d0 - dc(ci - a, cj - b, ck - c), dc(ci + a, cj + b, ck + c) - d0), 0.0), 1.0);
    }
    // Solid part of the Riemann state on one side of a face: stress from the face cobasis,
    // elastic sound-speed term, solid flag.
    template <class A, class B, class C, class SP, class CF>
    AMREX_GPU_HOST_DEVICE void faceState(Solver::Local::FluidRiemann::State &st, const A &eb, const B &eta,
                                         const C &m0, const C &m1, int ci, int cj, int ck, int dir, int sd, const SP &sp, const CF &cf) const
    {
        Set::Scalar Em[3][3], S[3][3], W, Ef[NEB];
        faceCobasis(eb, eta, ci, cj, ck, dir, sd, Ef);
        emFrom(Ef, Em);
        const Mat M = matAtD(sp, eb, ci, cj, ck, m0(ci, cj, ck), m1(ci, cj, ck));
        stress(M, Em, m0(ci, cj, ck), m1(ci, cj, ck), S, W);
        const int t1 = (dir + 1) % AMREX_SPACEDIM;
        st.S_nn = S[dir][dir];
        st.S_nt = S[dir][t1];
#if AMREX_SPACEDIM == 3
        st.S_nt2 = S[dir][(dir + 2) % AMREX_SPACEDIM];
#endif
        const Set::Scalar a0 = std::min(std::max(eta(ci, cj, ck), 0.0), 1.0);
        if (comp_on) st.S_nn -= a0 * compaction(M, a0, m0(ci, cj, ck), cf(ci, cj, ck)).Pc;      // true -alpha_s p_s (see struct Comp)
        st.c2_el = c2(M, a0, m0(ci, cj, ck) + m1(ci, cj, ck));
        st.solid = (solidfrac(a0) > solid_cut) ? 1 : 0;
        // [2026-12-16] elastic.visc.on: a cell whose species carry no shear modulus (e.g. water in a tissue phase) is
        // fluid for the Riemann shear coupling too -- else it gets the upwind shear dissipation ~ rho c dx / 2
        if (visc_on && sp_on)
            st.solid = (((M.mu[0] > 0.0) ? a0 : 0.0) + ((M.mu[1] > 0.0) ? 1.0 - a0 : 0.0) > solid_cut) ? 1 : 0;
        if (dmg_on && dAt(eb, ci, cj, ck, m0(ci, cj, ck), m1(ci, cj, ck)) >= 1.0 - 1.0e-12) st.solid = 0;      // [2026-12-16] failed tissue is a fluid: no shear coupling
    }
    // OBJECTIVE SHEAR DISSIPATION input for hllc_elastic (State::dvt): dx_n d(u_n)/d(x_t) at the
    // face = mean over the two cells of the transverse difference of the normal velocity, taken
    // through solid neighbours only; un(i,j,k) returns the normal velocity of a cell.
    // LIMITED against the reconstructed tangential jump J = v_R - v_L: the correction c may only
    // cancel part of J (J + c stays between 0 and J), so the net shear dissipation is never
    // negative and never larger than the 1D solver's.  Rigid rotation at first order: c = -J, no
    // drag.  Smooth second-order regions: J ~ 0, so c ~ 0.  (Unlimited, it was anti-dissipative
    // for oblique shear waves and a spinning disc spun up.)
    template <class B, class F>
    AMREX_GPU_HOST_DEVICE Set::Scalar shearCorrection(const B &eta, F &&un, int lo_i, int lo_j, int lo_k,
                                                      int hi_i, int hi_j, int hi_k, int t, Set::Scalar dxn, Set::Scalar dxt, Set::Scalar J) const
    {
        auto dtrans = [&](int ci, int cj, int ck) -> Set::Scalar {
            const int a = (t == 0), b = (t == 1), c = (t == 2);
            const bool sp = isSolid(eta, ci + a, cj + b, ck + c, solid_cut), sm = isSolid(eta, ci - a, cj - b, ck - c, solid_cut);
            const Set::Scalar uc = un(ci, cj, ck);
            const Set::Scalar up = sp ? un(ci + a, cj + b, ck + c) : uc;
            const Set::Scalar um = sm ? un(ci - a, cj - b, ck - c) : uc;
            const int nn = (sp ? 1 : 0) + (sm ? 1 : 0);
            return (nn > 0) ? (up - um) / nn : 0.0;       // difference per ONE transverse spacing
        };
        const Set::Scalar c = 0.5 * (dtrans(lo_i, lo_j, lo_k) + dtrans(hi_i, hi_j, hi_k)) * dxn / dxt;
        return (J > 0.0) ? std::min(0.0, std::max(c, -J)) : std::max(0.0, std::min(c, -J));
    }
    // COBASIS ROW  (Favrie 2009 eq. 39a)   d_t E^b_i + v_k d_k E^b_i + E^b_k d_i v_k = 0
    // written as  -div(E_i u*) + E_i div(u*) - E_k d_i v*_k  and discretised like the alpha row
    // (Favrie eq. 60): E upwinded on the contact speed u* (with the face reconstruction above),
    // velocity differences from the Riemann star velocities on this cell's side of each face.  In
    // direction i the E_i row is then conservative, d_t E_i + d_i(E_i u) + E_t d_i v_t = 0.
    // Fl[d], Fh[d]: the Riemann fluxes at the lo / hi face of the cell in direction d.
    // Also fills the plot diagnostics (S = alpha_s dev(sigma_s), W) when diag is valid.
    template <class A, class B, class C, class R, class FluxT, class SP>
    AMREX_GPU_HOST_DEVICE void cobasisRHS(const R &rhs, const R &diag, const A &eb, const B &eta, const C &m0, const C &m1,
                                          const FluxT *const Fl[AMREX_SPACEDIM], const FluxT *const Fh[AMREX_SPACEDIM],
                                          const Set::Scalar *DX, int i, int j, int k, const SP &sp) const
    {
        Set::Scalar dv[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};   // dv[i][k] = d_i v_k
        Set::Scalar divu_el = 0.0;
        for (int d = 0; d < AMREX_SPACEDIM; ++d)
        {
            dv[d][d] = (Fh[d]->u_interface - Fl[d]->u_interface) / DX[d];
            dv[d][(d + 1) % AMREX_SPACEDIM] = (Fh[d]->vt_L - Fl[d]->vt_R) / DX[d];
#if AMREX_SPACEDIM == 3
            dv[d][(d + 2) % AMREX_SPACEDIM] = (Fh[d]->wt_L - Fl[d]->wt_R) / DX[d];
#endif
            divu_el += dv[d][d];
        }
        Set::Scalar adv[NEB];
        for (int n = 0; n < NEB; ++n) adv[n] = 0.0;
        for (int d = 0; d < AMREX_SPACEDIM; ++d)
        {
            const int di = (d == 0), dj = (d == 1), dk = (d == 2);
            Set::Scalar ehi[NEB], elo[NEB];
            if (Fh[d]->u_interface > 0.0) faceCobasis(eb, eta, i, j, k, d, +1, ehi); else faceCobasis(eb, eta, i + di, j + dj, k + dk, d, -1, ehi);
            if (Fl[d]->u_interface > 0.0) faceCobasis(eb, eta, i - di, j - dj, k - dk, d, +1, elo); else faceCobasis(eb, eta, i, j, k, d, -1, elo);
            for (int n = 0; n < NEB; ++n)
                adv[n] += (Fh[d]->u_interface * ehi[n] - Fl[d]->u_interface * elo[n]) / DX[d];
        }
        for (int n = 0; n < NEB; ++n)
            rhs(i, j, k, n) = -adv[n] + eb(i, j, k, n) * divu_el;
        for (int b = 0; b < AMREX_SPACEDIM; ++b)
            for (int c = 0; c < AMREX_SPACEDIM; ++c)
            {
                Set::Scalar src = 0.0;
                for (int kk = 0; kk < AMREX_SPACEDIM; ++kk)
                    src += eb(i, j, k, comp(b, kk)) * dv[c][kk];
                rhs(i, j, k, comp(b, c)) -= src;
            }
        if (dmg_on)     // [2026-12-16] damage row  d_t (m_s d) + div(F_ms d_face) = 0 with the Riemann solid-mass flux F_ms
        {               // (d upwinded on u*): a uniform d is kept exactly, d follows the solid mass
            Set::Scalar ad = 0.0;
            for (int d = 0; d < AMREX_SPACEDIM; ++d)
            {
                const int di = (d == 0), dj = (d == 1), dk = (d == 2);
                const Set::Scalar dhi = (Fh[d]->u_interface > 0.0) ? faceDamage(eb, eta, m0, m1, i, j, k, d, +1) : faceDamage(eb, eta, m0, m1, i + di, j + dj, k + dk, d, -1);
                const Set::Scalar dlo = (Fl[d]->u_interface > 0.0) ? faceDamage(eb, eta, m0, m1, i - di, j - dj, k - dk, d, +1) : faceDamage(eb, eta, m0, m1, i, j, k, d, -1);
                const Set::Scalar fh = ((mu[0] > 0.0) ? Fh[d]->mass0 : 0.0) + ((mu[1] > 0.0) ? Fh[d]->mass1 : 0.0);
                const Set::Scalar fl = ((mu[0] > 0.0) ? Fl[d]->mass0 : 0.0) + ((mu[1] > 0.0) ? Fl[d]->mass1 : 0.0);
                ad += (fh * dhi - fl * dlo) / DX[d];
            }
            rhs(i, j, k, NEB) = -ad;
        }
        Set::Scalar Em[3][3], S[3][3], W;
        load(eb, i, j, k, Em);
        stress(matAtD(sp, eb, i, j, k, m0(i, j, k), m1(i, j, k)), Em, m0(i, j, k), m1(i, j, k), S, W);
        diag(i, j, k, 0) = S[0][0]; diag(i, j, k, 1) = S[1][1]; diag(i, j, k, 2) = S[2][2];
        diag(i, j, k, 3) = S[0][1]; diag(i, j, k, 4) = S[0][2]; diag(i, j, k, 5) = S[1][2];
        diag(i, j, k, 6) = W;
    }
};
}
#endif
