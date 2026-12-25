#ifndef INTEGRATOR_HYDRO2_H
#define INTEGRATOR_HYDRO2_H

#include "Integrator/Integrator.H"
#include "Integrator/EmbeddedSolid.H"
#include "Integrator/CutSolid.H"
#include "Integrator/Hydro2_Solid.H"
#include "Integrator/Ablation.H"
#include "Integrator/Hydro2_PhaseChange.H"
#include "Integrator/Hydro2_Species.H"
#include "Integrator/Hydro2_Chem.H"
#include "Integrator/Hydro2_Energetic.H"
#include "Integrator/Hydro2_Sonoporation.H"
#include "IO/ParmParse.H"
#include <AMReX_Utility.H>

// Boundry Conditions
#include "BC/BC.H"
#include "BC/Constant.H"
#include "BC/Expression.H"
#include "BC/Nothing.H"
#include "BC/NSCBC.H"
#include "BC/NSCBC4.H"
#include "IC/IC.H"

#include "Set/Base.H"

// Solvers
#include "Solver/Local/FluidRiemann/Roe.H"
#include "Solver/Local/FluidRiemann/HLLC.H"
#include "Solver/Local/FluidRiemann/HLLC_All_Mach.H"
#include "Solver/Local/FluidRiemann/HLLC_All_Mach_Furfaro.H"
#include "Solver/Local/FluidRiemann/HLLE.H"
#include "Solver/Local/FluidRiemann/HLLCE.H"
// #include "Solver/Local/FluidRiemann/PartiallyParabolic.H"
#include "Solver/Local/FluidRiemann/Upwind.H"
#include "Solver/Local/FluidRiemann/Lax_Friedrich.H"

//EOS
#include "Solver/EOS/EOS.H"
#include "Solver/EOS/Tammann.H"
#include "Solver/EOS/CPG.H"

// Limiters
#include "Solver/Local/Limiter/Limiter.H"
#include "Solver/Local/Limiter/Godunov.H"
#include "Solver/Local/Limiter/Minmod.H"
#include "Solver/Local/Limiter/VanLeer.H"
#include "Solver/Local/Limiter/WENO3.H"
#include "Solver/Local/Limiter/WENO5.H"
#include "Solver/Local/Limiter/MUSCL.H"
#include "Solver/Local/Limiter/MUSCL2.H"
#include "Solver/Local/Limiter/THINC.H"



namespace Integrator
{
class Hydro2 : virtual public Integrator
{
public:
    static constexpr const char *name = "hydro2";

    Hydro2() {};
    Hydro2(IO::ParmParse& pp);
    static void Parse(Hydro2& value, IO::ParmParse& pp);
    virtual ~Hydro2()
    {
        /// Boundry Conditions.
        // In the NSCBC path density/energy/momentum_bc are aliased to the
        // bc_nothing MEMBER object (not heap-allocated); deleting those would
        // free a non-heap pointer (double-free at teardown).  Guard every BC
        // delete against the member BC objects.
        auto safe_delete_bc = [&](BC::BC<Set::Scalar>* p) {
            if (p && p != &bc_nothing && p != &neumann_bc_1 && p != &neumann_bc_D)
                delete p;
        };
        safe_delete_bc(density_bc);
        // density0/1_bc alias density_bc unless the input declared them; guard so the
        // shared object is not deleted twice.
        if (density0_bc != density_bc) safe_delete_bc(density0_bc);
        if (density1_bc != density_bc && density1_bc != density0_bc) safe_delete_bc(density1_bc);
        density0_bc = density1_bc = nullptr;
        safe_delete_bc(momentum_bc);
        safe_delete_bc(energy_bc);
        safe_delete_bc(pressure_bc);
        safe_delete_bc(eta_bc);
        safe_delete_bc(temperature_bc);

        /// Inital Conditions
        // ETA
        delete eta_ic;
        delete etadot_ic;
        // EMBEDDED SOLID: ICs/BCs owned by the EmbeddedSolid destructor.
        // FLUID 0
        delete density0_ic;
        delete velocity0_ic;
        delete pressure0_ic;
        //delete temperature0_ic; // Temperature
        //delete k0_thermal_ic;   // Thermal Conductivity
        //delete h0_thermal_ic;   // Thermal Convectivity
        // FLUID 1
        delete density1_ic;
        delete velocity1_ic;
        delete pressure1_ic;
        //delete temperature1_ic; // Temperature
       // delete k1_thermal_ic;   // Thermal Conductivity
        //delete h1_thermal_ic;   // Thermal Convectivity
        // SOURCES
        delete ic_m0;
        delete ic_u0;
        delete ic_q;
        delete limiter;
        delete riemannsolver;
        delete shockfix_solver;


        
    }

protected:
    void Initialize(int lev) override;
    void Mix(int lev);
    void TimeStepBegin(Set::Scalar a_time, int a_iter) override;
    void TimeStepComplete(Set::Scalar time, int lev) override;
    void Advance(int lev, Set::Scalar time, Set::Scalar dt) override;
    void TagCellsForRefinement(int lev, amrex::TagBoxArray& tags, amrex::Real /*time*/, int /*ngrow*/) override;
    void Regrid(int lev, Set::Scalar time) override;
    void PostSubcycleReflux(int lev, Set::Scalar time, Set::Scalar dt_coarse) override;
    void PostAverageDown(int coarse_lev) override;
    void Integrate(int amrlev, Set::Scalar time, int step,
                   const amrex::MFIter& mfi, const amrex::Box& box) override;
    // Allocate flux_reg[lev] (only for lev > 0) and cc_fluxes[lev].
    // Called from BOTH Initialize() and Regrid() so level 0 and refined
    // levels both get their reflux scratch (level 0 only goes through
    // Initialize via MakeNewLevelFromScratch -- Regrid never fires for it).
    void AllocateRefluxScratch(int lev);
    // RHS signature carries the 6-equation primaries:
    //   eta              = alpha_1
    //   rho_eta{0,1}     = (alpha_k rho_k)  (canonical phase mass, NOT rho*eta)
    //   M                = mixture momentum
    //   E                = redundant total energy rho E (for shock fix-up reinit)
    //   E{0,1}           = (alpha_k rho_k e_k)  per-phase internal energy primaries
    // Schmidmayer-Bryngelson-Colonius JCP 2020, eqs (13) + (16).
    void RHS(int lev,
        Set::Scalar time,
        amrex::MultiFab &rho_eta0_rhs_mf,
        amrex::MultiFab &rho_eta1_rhs_mf,
        amrex::MultiFab &M_rhs_mf,
        amrex::MultiFab &E_rhs_mf,
        amrex::MultiFab &eta_rhs_mf,
        amrex::MultiFab &E0_rhs_mf,
        amrex::MultiFab &E1_rhs_mf,
        amrex::MultiFab &shell_rhs_mf,
        amrex::MultiFab &cfun_rhs_mf,
        const amrex::MultiFab &rho_eta0_mf_in,
        const amrex::MultiFab &rho_eta1_mf_in,
        const amrex::MultiFab &M_mf,
        const amrex::MultiFab &E_mf,
        const amrex::MultiFab &eta_mf_in,
        const amrex::MultiFab &E0_mf_in,
        const amrex::MultiFab &E1_mf_in,
        const amrex::MultiFab &shell_mf_in,
        const amrex::MultiFab &cfun_mf_in,
        amrex::MultiFab *ebasis_rhs_mf = nullptr,          // elastic.on only
        const amrex::MultiFab *ebasis_mf_in = nullptr,
        amrex::MultiFab *vapor_rhs_mf = nullptr,           // phasechange.on only
        const amrex::MultiFab *vapor_mf_in = nullptr,
        amrex::MultiFab *species_rhs_mf = nullptr,         // species.on only
        const amrex::MultiFab *species_mf_in = nullptr);

    // Post-stage pressure relaxation + reinitialization (Saurel-Petitpas-Berry
    // 2009 §3.5 / Schmidmayer 2020 §3.3).  Runs in-place on the working
    // MultiFabs after each RK stage and before the ghost-cell fill.
    void ThermalExchange(int lev, Set::Scalar dt);
    void RelaxAndReinit(int lev);
    void ShellLevelSetSlip(int lev, Set::Scalar time, Set::Scalar dt);   // shell.slip=6: conservative level-set slip
    void ShellLevelSetSlip5(int lev, Set::Scalar time, Set::Scalar dt);  // shell.slip=5: implicit upwind level-set slip
    void ShellLevelSetSlip13(int lev, Set::Scalar time, Set::Scalar dt); // shell.slip=13: eta-space departure point
    void ShellRemap15(int lev, Set::Scalar time, Set::Scalar dt);        // shell.slip=15: m remapped on the eta level sets
    void ShellSlipMass(int lev, Set::Scalar time, Set::Scalar dt);       // shell.slip=11: conservative slip flux of m = Gamma|grad eta|
    void PsiRefDensities();                                               // psi reference densities (once, from the IC)
    void ShellPsiGrad(int lev, Set::Scalar time, amrex::MultiFab &Gp);    // shell.slip=7: |grad psi| in the psi band, -1 elsewhere
    std::vector<int> shell_psi_init;                                      // shell.slip=7: m = Gamma |grad psi| set on this level
    void ShellBandUniform(int lev);   // Gamma bulk extension (constant normal extension into the bulk)
    void TensorCurvature(int lev, amrex::MultiFab &K, Set::Scalar time);   // jump.curvature = 1: level-set curvature from the unit capillary tensor
    void FootExtend(int lev, amrex::MultiFab &L, amrex::MultiFab &Gf);   // shell.foot_rate: interpolate L to each band cell's foot point on eta = 1/2
    // Sub-cycled SHELL DILATATIONAL VISCOUS update (see Hydro2.cpp).  Advances
    // only div(Omega_visc) on the interface band, in N sub-steps of dt/N, so the
    // stiff kappa_s term no longer sets the global timestep.
    void SubcycleShellViscous(int lev, Set::Scalar time, Set::Scalar dt);
    void SubcycleBulkViscous(int lev, Set::Scalar time, Set::Scalar dt);
    void SubcycleConduction(int lev, Set::Scalar time, Set::Scalar dt);
    void RadialGhostFill(int lev, amrex::MultiFab &mf, bool is_vector);
    void RadialGhostFillLocal(int lev, amrex::MultiFab &mf, bool is_vector);
    void RadialCobasisGhostFill(int lev);
    // Fickian species diffusion inside one phase (species.diffusion = 1), operator-split once per step.
    void DiffuseSpecies(int lev, Set::Scalar time, Set::Scalar dt);

    // ------------------------------------------------------------------
    // CAPILLARY OPERATOR  L_cap   (Schmidmayer 2017 eq. 17, sec. 4.2.2)
    // ------------------------------------------------------------------
    // Second of the three split operators:  U^{n+1} = L_relax L_cap L_hyper(U^n).
    // Explicit finite-volume update touching ONLY momentum and rho E + eps_sigma:
    //
    //  (rho u)^cap = (rho u)^hyp - sigma dt { -d_x||w||    + d_x(w1^2/||w||)
    //                                                      + d_y(w1 w2/||w||) }
    //  (rho v)^cap = (rho v)^hyp - sigma dt { -d_y||w||    + d_x(w1 w2/||w||)
    //                                                      + d_y(w2^2/||w||) }
    //  (rhoE+e)^cap= (rhoE+e)^hyp- sigma dt { d_x[(w1^2 u + w1 w2 v)/||w||]
    //                                       + d_y[(w1 w2 u + w2^2 v)/||w||] }
    //
    // w = grad(c) by second-order finite differences; face values are the
    // arithmetic average of the two neighbouring cell values, which telescopes
    // and is therefore discretely conservative.
    //
    // The energy update carries NO bare ||w|| u term: L_hyper already advects
    // (rho E + eps_sigma) with the hydrodynamic flux, so eps_sigma u is
    // accounted for there and L_cap supplies only the w (x) w / ||w||
    // contraction.  Double-counting it would re-create the energy source this
    // whole exercise exists to remove.

    // Set while the SSPRK3 stages are running under the split scheme, so the
    // per-stage FillGhost4BC does NOT fire the relaxation.  Schmidmayer applies
    // L_relax once per step, after L_cap -- not between RK stages.
    bool defer_relax = false;

    // [2026-09-27] Stage-weighted reflux.  RHS() ACCUMULATES rw * (face flux)
    // into cc_fluxes on every RK stage, with rw = the Butcher weight b_i of the
    // stage being evaluated, so after advance() cc_fluxes hold the flux the RK
    // update actually applied, sum_i b_i F_i.  Previously each stage overwrote
    // cc_fluxes and only the LAST stage's flux reached the FluxRegister, which
    // is not conservative for SSPRK3/RK4 (exact only for ForwardEuler, b = {1},
    // which stays bit-identical: 0 + 1*F = F).
    Set::Scalar reflux_stage_weight = 1.0;
    std::vector<Set::Scalar> reflux_rk_weights;   // b_i, filled once from integration.*

    // Marmottant advected shell: preserve the AREAL density Gamma = c/|grad eta|
    // across NON-MATERIAL changes to eta (stiff pressure relaxation, clamping to
    // [0,1], per-phase ghost reconstruction).  None of those move lipid, so Gamma
    // -- not c -- is the invariant.  Snapshot before, restore after:
    //     Gamma_old = c/|grad eta|_old   ->   c_new = Gamma_old |grad eta|_new
    // A negative snapshot value marks "no band here" and leaves c untouched.


    void SetAdaptiveTimestepParams(Set::Scalar cfl_val, Set::Scalar min_dt, Set::Scalar max_dt, Set::Scalar growth_factor_val, bool enable_adaptive);
    void check4nans(int time, int lev, int i, int j, int k, const std::string &message, std::initializer_list<std::pair<std::string, double> > vars);
    //void InterfaceCompression(int lev, Set::Scalar dt_physical);
private:
    // BOUNDRY CONDITION FUNCTIONS
    // For MultiFabs that only need periodic/processor boundaries
    void FillBoundaries(int lev, std::initializer_list<amrex::MultiFab *> mfs);
    // For MultiFabs that need physical BCs + periodic/processor boundaries
    void FillBoundariesWithBC(int lev, Set::Scalar time, BC::BC<Set::Scalar> *bc, std::initializer_list<amrex::MultiFab *> mfs);
    // For MultiFabs that only need zero fill boundaries
    void FillBoundariesWithZero(int lev, std::initializer_list<amrex::MultiFab *> mfs);
    // Wrapper Function for BCs and Primative Fields
    void FillGhost4BC(int lev, Set::Scalar time);
    // Zero every derived/scratch MultiFabs
    void ZeroDerivedScratchFields(int lev);
    // Derive the per-phase embedded-solid target from the single solid
    // density/pressure, split by local eta (option 3a).
    void InitEmbeddedSolidTarget(int lev, Set::Scalar time);
    void UpdateMovingSolid(int lev, Set::Scalar time, Set::Scalar dt);   // [2026-10-05] solid.moving: move phi/target, fill fresh cells

protected:
    // FLUID 0
    Set::Field<Set::Scalar> density0_mf;
    Set::Field<Set::Scalar> density0_old_mf;

    Set::Field<Set::Scalar> energy0_mf;
    Set::Field<Set::Scalar> energy0_old_mf;

    Set::Field<Set::Scalar> momentum0_mf;
    Set::Field<Set::Scalar> momentum0_old_mf;

    //Set::Field<Set::Scalar> T0_mf;
    //Set::Field<Set::Scalar> k0_thermal_mf;
    //Set::Field<Set::Scalar> h0_thermal_mf;
    //Set::Field<Set::Scalar> gamma0_mf;

    Set::Field<Set::Scalar> velocity0_mf;
    Set::Field<Set::Scalar> pressure0_mf;
    Set::Field<Set::Scalar> vorticity0_mf;

    // FLUID 1
    Set::Field<Set::Scalar> density1_mf;
    Set::Field<Set::Scalar> density1_old_mf;

    Set::Field<Set::Scalar> energy1_mf;
    Set::Field<Set::Scalar> energy1_old_mf;

    Set::Field<Set::Scalar> momentum1_mf;
    Set::Field<Set::Scalar> momentum1_old_mf;

    //Set::Field<Set::Scalar> T1_mf;
    //Set::Field<Set::Scalar> k1_thermal_mf;
    //Set::Field<Set::Scalar> h1_thermal_mf;
    //Set::Field<Set::Scalar> gamma1_mf;
    Set::Field<Set::Scalar> velocity1_mf;
    Set::Field<Set::Scalar> pressure1_mf;
    Set::Field<Set::Scalar> vorticity1_mf;

    // Mixture
    Set::Field<Set::Scalar> density_mf;
    Set::Field<Set::Scalar> density_old_mf;
    Set::Field<Set::Scalar> vorticity_mf;
    Set::Field<Set::Scalar> momentum_mf;
    Set::Field<Set::Scalar> momentum_old_mf;
    Set::Field<Set::Scalar> energy_per_vol_mf;
    Set::Field<Set::Scalar> energy_per_mas_mf;
    Set::Field<Set::Scalar> energy_per_vol_old_mf;
    Set::Field<Set::Scalar> energy_per_mas_old_mf;
    Set::Field<Set::Scalar> velocity_mf;
    Set::Field<Set::Scalar> pressure_mf;

    Set::Field<Set::Scalar> T_mf;           // Temperature
    Set::Field<Set::Scalar> cp_mf;          // Constant Pressure Specific Heat
    Set::Field<Set::Scalar> cv_mf;          // Constant Volume Specific Heat
    Set::Field<Set::Scalar> k_thermal_mf;   // Thermal Conductivity
    Set::Field<Set::Scalar> h_thermal_mf;   // Thermal Convectivity
    Set::Field<Set::Scalar> gamma_mf;       // Specific Heat Ratio
    Set::Field<Set::Scalar> p0_mf;          // Tamman Pressure
    Set::Field<Set::Scalar> mu_chem_mf;     // Allen-Cahn Chemical Potential
    Set::Field<Set::Scalar> a_mf;           // Speed of sound
    Set::Field<Set::Scalar> Ma_mf;          // Mach
    Set::Field<Set::Scalar> UE_per_vol_mf;  // Internal Energy (per unit volume)
    Set::Field<Set::Scalar> UE_per_mas_mf;  // Internal Energy (per unit mass)
    Set::Field<Set::Scalar> KE_per_vol_mf;  // Kinetic Energy (per unit volume)
    Set::Field<Set::Scalar> KE_per_mas_mf;  // Kinetic Energy (per unit mass)

    Set::Field<Set::Scalar> Source_mf;      // Sumation of Source Terms
    Set::Field<Set::Scalar> flux_mf;        // Riemann Solver Fluxes
    Set::Field<Set::Scalar> Fsv_mf;         // Surface Tension
    Set::Field<Set::Scalar> Fw_mf;          // Weight Force
    Set::Field<Set::Scalar> Bm_mf;          // Spalding Number
    Set::Field<Set::Scalar> Y_mf;           // Mass Fraction
    Set::Field<Set::Scalar> Ldot_mf;        // Ldot
    Set::Field<Set::Scalar> grad_eta_mf;
    Set::Field<Set::Scalar> kappas_mf;
    Set::Field<Set::Scalar> grad_mag_grad_eta_mf;

    Set::Field<Set::Scalar> rho_flux_mf;
    Set::Field<Set::Scalar> M_flux_mf;
    Set::Field<Set::Scalar> E_flux_mf;

    // Debugging
    Set::Field<Set::Scalar> div_tau_mf;
    Set::Field<Set::Scalar> hess_u_mf;
    Set::Field<Set::Scalar> Vap_dot_mf;
    

    Set::Field<Set::Scalar> m0_mf;
    Set::Field<Set::Scalar> u0_mf;
    Set::Field<Set::Scalar> q_mf;

protected:
    Set::Field<Set::Scalar> eta_mf;

    Set::Field<Set::Scalar> rho_eta0_mf;
    Set::Field<Set::Scalar> rho_eta1_mf;
    Set::Field<Set::Scalar> rho_eta0_old_mf;
    Set::Field<Set::Scalar> rho_eta1_old_mf;

    //Set::Field<Set::Scalar> eta_mf_in;
    Set::Field<Set::Scalar> etadot_mf;
    Set::Field<Set::Scalar> relax_heat_mf;     // relax.heat_diag: cumulative irreversible relax energy {gas, liq}
    Set::Field<Set::Scalar> relax_split_mf;    // relax.heat_diag: {gas defect, liq defect, gas newton, gas guard, n guard, n eq26}
    Set::Field<Set::Scalar> relax_J_mf;        // relax.heat_diag: {J, J_prev, sum|dJ|, sum dJ^2} per relax call
    Set::Field<Set::Scalar> eta_old_mf;

    // Advected shell density  c = Gamma |grad eta|  (Marmottant, see below).
    // An 8th RK primary; conserved by  d(c)/dt + div(c u) = 0.
    Set::Field<Set::Scalar> shell_mf;

    // Integrated time series written to <plot_file>/thermo.dat.  Registered
    // ONLY when the input sets amr.thermo.plot_int or amr.thermo.plot_dt > 0,
    // so ordinary runs pay nothing (IntegrateVariables returns immediately
    // when no variable is registered).  Values cover the COMPUTATIONAL domain:
    // an octant run reports 1/8 of the physical bubble.
    Set::Scalar thermo_gas_volume     = 0.0;  ///< int (1-eta) dV
    Set::Scalar thermo_gas_pressure   = 0.0;  ///< int (1-eta) p dV   (/gas_volume = mean p_gas)
    Set::Scalar thermo_kinetic_energy = 0.0;  ///< int 0.5 rho |u|^2 dV
    Set::Scalar thermo_interface_area = 0.0;  ///< int |grad eta| dV
    Set::Field<Set::Scalar> shell_old_mf;
    Set::Field<Set::Scalar> Gamma_mf;      // diagnostic: c/|grad eta| (plottable)

    // ------------------------------------------------------------------
    // COLOUR FUNCTION  c  (Schmidmayer et al. 2017, eq. 3)
    // ------------------------------------------------------------------
    // A 9th RK primary obeying PURE ADVECTION,  dc/dt + u.grad(c) = 0, and
    // normalised by its jump so c runs 0 -> 1 across the interface.  The
    // capillary tensor and the capillary energy are built from grad(c), NOT
    // grad(eta):
    //     Omega  = sigma (|grad c| I - grad c (x) grad c / |grad c|)
    //     e_cap  = sigma |grad c|
    //
    // Why this is required rather than cosmetic: eta = alpha_1 is rewritten by
    // the stiff pressure relaxation and by the [0,1] clamp, neither of which
    // moves any material or touches the conserved rho E.  Building e_cap on
    // eta therefore makes the capillary energy jump for reasons the
    // conservative energy flux cannot account for, and the mismatch lands in
    // the recovered internal energy as a spurious interface pressure.  c moves
    // ONLY by advection, so its evolution is exactly what the flux accounts
    // for and the energy budget can close.  Measured before this was added:
    // the conservative energy closure made |u|max 22x WORSE at 0.75 ms.
    //
    // RETIRED.  That closure (capillary_closure=1, CapillaryOperator / L_cap,
    // e_cap carried in rho E) has been removed: surface tension is now always
    // the body-force path, Omega built on grad(eta) with the capillary work
    // entering as u.Fsv.  c is therefore unreachable -- see the TODO below.
    Set::Field<Set::Scalar> cfun_mf;
    Set::Field<Set::Scalar> cfun_old_mf;
    Set::Field<Set::Scalar> hess_eta_mf;
    Set::Field<Set::Scalar> n_hat_mf;

    // ------------------------------------------------------------------
    // EMBEDDED SOLID BOUNDARY (diffuse-interface immersed boundary)
    // ------------------------------------------------------------------
    // phi is the SOLID indicator: phi = 1 -> fluid, phi = 0 -> solid.
    // It is DISTINCT from eta, which in Hydro2 is the fluid-fluid volume
    // fraction alpha_1.  (In the single-phase Hydro solver the field named
    // eta plays the role that phi plays here.)  Static in this first
    // implementation: phi is set from its IC and never evolved.
    // All embedded-solid state + per-cell wall physics is consolidated here.
    EmbeddedSolid embedded;
    // [2026-12-16] NON-SOLVED solid (cutsolid.on, default 0): deep-solid boxes of the sharp wall skip all work.  See CutSolid.H.
    CutSolid cutsolid;
    amrex::DistributionMapping MakeDistributionMap(int lev, amrex::BoxArray const& ba) override;   // [2026-12-16] cutsolid.balance
    // DEFORMING (hyperelastic) SOLID PHASE, Favrie-Gavrilyuk-Saurel 2009.  Default
    // off (elastic.on = 0); all of it lives in Hydro2_Solid.H.
    ElasticSolid elastic;
    // LIQUID <-> VAPOUR PHASE CHANGE (default off; phasechange.on).  See Hydro2_PhaseChange.H.
    PhaseChange phasechange;
    // SPECIES inside the two phases (default off; species.on).  Stage 1: passive transport.  See Hydro2_Species.H.
    Species species;
    void CloseSpecies(int lev, bool diag);
    // CHEMISTRY on the species (default off; chem.on).  Native one-step Arrhenius backend.  See Hydro2_Chem.H.
    Chem chem;
    void ReactChemistry(int lev, Set::Scalar dt);
    void ApplySponge(int lev, Set::Scalar dt);
    void ApplySliverFix(int lev);                // [2026-12-22] cutsolid.sliver_fix (default off)
    void ApplySpeciesClip(int lev);              // [2026-12-22] species.clip (default off)
    int species_clip = 0;   // [2026-12-17] sponge.* absorbing layer (default off)
    // ENERGETIC MATERIAL (default off; energetic.on): reactant of phase 0 -> products of phase 1.  See Hydro2_Energetic.H.
    Energetic energetic;
    void ReactEnergetic(int lev, Set::Scalar dt);
    void RelaxPhaseChange(int lev);
    // SURFACE ABLATION (default off; ablation.on).  See Ablation.H.
    Ablation ablation;
    void RecedeAblatingSurface(int lev, Set::Scalar time, Set::Scalar dt);
    void AdvanceSolidTemperature(int lev, Set::Scalar time, Set::Scalar dt);   // [2026-10-06] ablation.conduction
    // [2026-10-06] ENTROPY DIAGNOSTIC (entropy.on = 1, default 0: no field, nothing changes).  Plot field "entropy" =
    // entropy per unit volume [J/(m^3 K)]: fluid cells  sum_k alpha_k rho_k cv_k ln((p_k + p_inf,k)/rho_k^gamma_k)
    // (stiffened gas, constant cv; additive constant dropped), cells of an embedded solid  rho_s cp_s ln(T_s) with
    // in-depth conduction, else 0.  A diagnostic only: its domain integral must not decrease in a closed adiabatic system.
    int entropy_on = 0;
    Set::Field<Set::Scalar> entropy_mf;
    void ComputeEntropy(int lev);
    // [2026-12-16] SONOPORATION DIAGNOSTICS (sonopor.on, default 0; plot / log only).  See Hydro2_Sonoporation.H.
    Sonoporation sonopor;
    Set::Scalar sonopor_time = 0.0;
    void ComputeSonoporation(int lev, Set::Scalar time);
    void SonoporationLog(int step);
protected:

    int n_step = 0;

    BC::BC<Set::Scalar>* density_bc = nullptr;
    // PER-PHASE density BCs for the conserved partial densities (alpha rho)_k.
    // rho_eta0/1 are filled DIRECTLY from their BC (no eta partition of the mixture
    // value -- see FillGhost4BC), so a DIRICHLET density.bc value would be applied to
    // BOTH phases and the mixture would come out as the SUM (2x the intended rho for a
    // 50/50 mixture; the full liquid density injected into the gas for a pure-phase far
    // field).  When the input declares density0.bc / density1.bc these are used instead,
    // so each phase gets its own (alpha rho)_k boundary value.  Unset => density_bc,
    // which is exactly the previous behaviour for neumann/reflect/periodic faces.
    BC::BC<Set::Scalar>* density0_bc = nullptr;
    BC::BC<Set::Scalar>* density1_bc = nullptr;
    BC::BC<Set::Scalar>* momentum_bc = nullptr;
    BC::BC<Set::Scalar>* energy_bc = nullptr;
    BC::BC<Set::Scalar>* pressure_bc = nullptr;   // primitive pressure BC (bc.primitive=1)
    BC::BC<Set::Scalar>* eta_bc = nullptr;
    BC::BC<Set::Scalar>* temperature_bc = nullptr;

    // 0 = conservative BC path (density, momentum, energy); 1 = primitive path
    // (density, momentum, pressure, eta) with EOS reconstruction of E_k.
    int bc_primitive = 0;

    IC::IC<Set::Scalar>* velocity0_ic = nullptr;
    IC::IC<Set::Scalar>* pressure0_ic = nullptr;
    IC::IC<Set::Scalar>* ablation_Ts_ic = nullptr;   // [2026-10-06] optional initial solid temperature field (ablation.Ts.ic), else ablation.T_solid0
    IC::IC<Set::Scalar>* density0_ic  = nullptr;
    //IC::IC<Set::Scalar>* temperature0_ic  = nullptr;
    //IC::IC<Set::Scalar>* k0_thermal_ic  = nullptr;
    //IC::IC<Set::Scalar>* h0_thermal_ic  = nullptr;
    //IC::IC<Set::Scalar>* gamma0_ic  = nullptr;

    IC::IC<Set::Scalar>* velocity1_ic = nullptr;
    IC::IC<Set::Scalar>* pressure1_ic = nullptr;
    IC::IC<Set::Scalar>* density1_ic = nullptr;
    //IC::IC<Set::Scalar>* temperature1_ic = nullptr;
    //IC::IC<Set::Scalar>* k1_thermal_ic  = nullptr;
    //IC::IC<Set::Scalar>* h1_thermal_ic  = nullptr;
    //IC::IC<Set::Scalar>* gamma1_ic  = nullptr;

    IC::IC<Set::Scalar>* ic_m0 = nullptr;
    IC::IC<Set::Scalar>* ic_u0 = nullptr;
    IC::IC<Set::Scalar>* ic_q = nullptr;

    IC::IC<Set::Scalar>* eta_ic = nullptr;
    IC::IC<Set::Scalar>* etadot_ic = nullptr;

    // EMBEDDED SOLID: indicator IC/BC + prescribed per-phase target state are
    // now held by the `embedded` member (Integrator::EmbeddedSolid).

    BC::Nothing bc_nothing;

    BC::Constant neumann_bc_1 = BC::Constant::ZeroNeumann(1);
    BC::Constant neumann_bc_D = BC::Constant::ZeroNeumann(AMREX_SPACEDIM);

    BC::NSCBC *nscbc_bc = nullptr;
    BC::NSCBC4 *nscbc4_bc = nullptr;
    // [2026-12-17] nscbc.<face>.patch.*: a fixed-mass-flux INJECTOR patch on an NSCBC face (default off).  Ghost
    // cells of that face whose boundary-cell centre lies inside the box [patch.lo, patch.hi] get the injector state
    // instead of the NSCBC fill: normal mass flux patch.mdot INTO the domain, zero tangential momentum, per-phase
    // densities / energies / eta / pressure copied from the boundary cell (zero gradient), total energy = boundary
    // internal + the new kinetic energy.  The rest of the face keeps its NSCBC fill (e.g. ambient air beside the
    // injector).  Index = 2*dim + side (xlo, xhi, ylo, yhi, zlo, zhi).
    int nscbc_patch_on[6] = {0, 0, 0, 0, 0, 0};
    int ghost_rho_consistent = 1;   // [2026-12-19] FillGhost4BC STEP 7: KE from the true density (see Parse)
    Set::Scalar nscbc_patch_lo[6][3] = {}, nscbc_patch_hi[6][3] = {}, nscbc_patch_mdot[6] = {};
    // [2026-12-22] nscbc.<face>.patch.radius (default -1 = off: the box alone) and patch.center (AMREX_SPACEDIM
    // values): a CIRCULAR injector -- the boundary-cell centre must also lie within radius of center, measured in the
    // face plane (the face-normal coordinate is ignored).  For a round chamber (3-D rocket, quarter domain).
    Set::Scalar nscbc_patch_R[6] = {-1.0, -1.0, -1.0, -1.0, -1.0, -1.0}, nscbc_patch_c[6][3] = {};
    // [2026-12-20] nscbc.<face>.patch.T (default -1 = off, zero-gradient as above): INJECTION TEMPERATURE.  The ghost's
    // phase densities are scaled by T_boundary/patch.T at the boundary cell's pressure (ideal gas, eos p0 = 0: the
    // internal energy per volume p/(gamma-1) is unchanged), so a chamber flame next to the injector cannot make the
    // injector re-inject its own hot products.  Species are set by species.bc (expression, e.g. Fuel over the patch).
    Set::Scalar nscbc_patch_T[6] = {-1.0, -1.0, -1.0, -1.0, -1.0, -1.0};
    // [2026-12-17] sponge.* ABSORBING LAYER (default off): within sponge.width of each face listed in sponge.faces the
    // state is relaxed, operator-split after the hyperbolic step, toward a quiescent reference (sponge.p, sponge.T,
    // sponge.u): U <- U_ref + (U - U_ref) exp(-sigma dt), sigma = sponge.strength ((W - d)/W)^sponge.power (d = distance
    // to the face).  Relaxed: per-phase partial densities m_k = alpha_k (p + pi_k)/(cv_k (gamma_k - 1) T), per-phase
    // internal energies E_k = alpha_k (p + gamma_k pi_k)/(gamma_k - 1), momentum; rho E = E_0 + E_1 + KE; eta is NOT
    // touched; species keep their mass fractions (rescaled with their phase) unless sponge.Y<k> gives a target
    // composition of phase k.  Damps vortices / entrainment before they reach an NSCBC face (jet practice).
    struct {
        int on = 0; Set::Scalar width = 0.0, strength = 0.0, power = 2.0, p = 0.0, T = 0.0, u[3] = {0, 0, 0};
        int face[6] = {0, 0, 0, 0, 0, 0};
        // [2026-12-21] sponge.<face>.relax_u (default 1 = relax momentum, bit-identical).  0: that face's layer relaxes
        // p, T (and composition) but keeps the VELOCITY, so it no longer brakes outflow (a jet's start-up vortex can
        // leave through a sponged outflow face instead of piling up against it).  [2026-12-22] 2: relax the momentum
        // only where the face-normal velocity points INTO the domain (entrainment inflow is damped, outflow is not;
        // relax_u = 0 let inflow at the right face run away: eng_SI crash at t = 5.74 ms).
        int relax_u[6] = {1, 1, 1, 1, 1, 1}; int any_norelax = 0;
        // [2026-12-22] sponge.<face>.relax_Y (default 1 = relax the composition toward sponge.Y0/Y1, bit-identical).
        // 0: that face's layer leaves the species alone (outflow face: the plume composition just leaves; relaxing it
        // to Air in the layer the plume crosses gave a speckled Y_Product ~ 0.5 band in eng_SI).
        int relax_Y[6] = {1, 1, 1, 1, 1, 1}; int any_noY = 0;
        std::vector<Set::Scalar> Y0, Y1;
        // [2026-12-18] optional transverse extent of each face's layer, sponge.<face>.lo / .hi (coordinates, the
        // face-normal entry is ignored; default: the whole face).  Outside [lo, hi] the layer tapers to zero over one
        // sponge.width as ((W - s)/W)^sponge.power, s = distance from the box in the transverse directions.  Lets the
        // right face of a jet run be sponged only above the jet so the core leaves through the bare NSCBC face.
        Set::Scalar blo[6][3] = {{-1e300, -1e300, -1e300}, {-1e300, -1e300, -1e300}, {-1e300, -1e300, -1e300},
                                 {-1e300, -1e300, -1e300}, {-1e300, -1e300, -1e300}, {-1e300, -1e300, -1e300}};
        Set::Scalar bhi[6][3] = {{1e300, 1e300, 1e300}, {1e300, 1e300, 1e300}, {1e300, 1e300, 1e300},
                                 {1e300, 1e300, 1e300}, {1e300, 1e300, 1e300}, {1e300, 1e300, 1e300}};
    } sponge;


    Set::Scalar c_max = 0.0;
    Set::Scalar vx_max = 0.0;
    Set::Scalar vy_max = 0.0;
    Set::Scalar vz_max = 0.0;
    Set::Scalar F_max = 0.0;
    Set::Scalar nu_max = 0.0;   // max local mu(eta)/rho, for dt_viscous
    int visc_subcycle = 0;             // 1 = bulk viscosity sub-cycled after the hyperbolic step (see Parse)
    Set::Scalar visc_subcycle_cfl = 0.9; // fraction of the forward-Euler stability limit per sub-step
    int visc_subcycle_max = 1000;      // cap on sub-steps per step
    int visc_flux_form = 0;            // visc.flux_form: bulk viscous stress in conservative face-flux form (see Parse)
    int visc_subcycle_verbose = 0;
    int dt_diag = 0;                   // print dt limits every N steps (0 = off)
    Set::Scalar rho_min = 1e10;

    Set::Scalar eta_refinement_criterion=NAN, omega_refinement_criterion=NAN, gradu_refinement_criterion=NAN, p_refinement_criterion=NAN, rho_refinement_criterion=NAN;
    int p_refinement_max_level = -1;   // [2026-11-12] grad(p) tags only build levels <= this (-1 = all levels, original behaviour)
    // optional geometric refinement box (force max_level inside): refine_box.lo/hi
    int refine_box_on=0;
    int refine_box_max_level=-1;   // [2026-10-02] refine_box.max_level: box forces levels <= this (-1 = all)
    Set::Scalar refine_box_lo[AMREX_SPACEDIM] = {AMREX_D_DECL(0,0,0)};
    Set::Scalar refine_box_hi[AMREX_SPACEDIM] = {AMREX_D_DECL(0,0,0)};
    // grad(phi) solid-boundary refinement is now embedded.refinement_criterion
    // FLUID 0
    Set::Scalar gamma0 = NAN, p0_0 = NAN, mu0 = NAN, mu0_b = NAN, MW0 = NAN;
    Set::Scalar b0 = NAN, q0EOS = NAN;
    Set::Scalar cp0 = NAN, cv0 = NAN;

    // FLUID 1
    Set::Scalar gamma1 = NAN, p0_1 = NAN, mu1 = NAN, mu1_b = NAN, MW1 = NAN;
    // [2026-09-24] Fourier heat conduction (thermal.conduction, thermal.Pr):
    // k = mu(eta) cp(eta) / Pr, energy source div(k grad T).  Off by default.
    int thermal_conduction = 0;        // thermal.conduction: 0 off, 1 mixture T (k(eta) or mu cp / Pr), 2 per phase (see Parse)
    Set::Scalar thermal_Pr = 0.72;
    Set::Scalar thermal_k0 = -1.0, thermal_k1 = -1.0;   // thermal.k0/k1: phase-0 / phase-1 conductivities (< 0: mode 1 uses mu cp / Pr)
    // [2026-09-24] embedded-solid force / probe time history (solid.force_int):
    // every force_int finest-level steps, append t, total force (momentum removed
    // by the implicit penalty / dt), wall-face pressure force and probe pressures
    // to <plot_file>_forces.dat.
    int solid_force_int = 0;
    std::vector<Set::Scalar> probe_x, probe_y, probe_z;   // probe_z read in 3D only
    Set::Scalar pen_force[3] = {0.0, 0.0, 0.0};
    std::vector<Set::Scalar> phi_thickness_cells;   // [2026-09-25] phi interface thickness per level (cells), measured at init
    bool wall_flux_decided = false;                  // [2026-09-25] solid.wall_flux auto selection done
    Set::Scalar rhs_force[3] = {0.0, 0.0, 0.0};   // [2026-09-25] sharp wall: sum of solid-cell momentum RHS * dV
    Set::Scalar b1 = NAN, q1EOS = NAN;
    Set::Scalar cp1 = NAN, cv1 = NAN;

    // Interaction Parameters
    Set::Scalar sigma = NAN;
    Set::Scalar epsilon = NAN;

    // --- Marmottant (2005) coated-bubble surface tension (toggle: marmottant=1) ---
    // ADVECTED-SHELL formulation.  The shell tension is a function of the lipid
    // monolayer's AREAL STRAIN -- a material property carried BY the interface --
    // not of the local curvature.  We therefore transport a conserved shell
    // density  c = Gamma |grad eta|  (shell material per unit VOLUME):
    //
    //     d(c)/dt + div(c u) = 0            (plain conservation law)
    //     Gamma  = c / |grad eta|           (shell material per unit AREA)
    //     sigma  = chi (Gamma_buck/Gamma - 1)      [elastic]
    //            = 0                                [buckled,  Gamma >= Gamma_buck]
    //            = sigma_water                      [ruptured, elastic >= sigma_break]
    //
    // Gamma_buck/Gamma is exactly Marmottant's area ratio A/A_buck, so this is
    // the same sigma(A) law -- but with A carried by the shell instead of
    // re-derived from curvature every step.  Consequences vs. the old sigma(R):
    //   * no curvature anywhere in the tension -> nothing to amplify or filter
    //   * shell material is conserved, so stretching genuinely dilutes Gamma and
    //     the elastic/rupture branches are reached for the right reason
    //   * Gamma is uniform ACROSS the band by construction (c and |grad eta| share
    //     the same profile), so the band cannot be split into "buckled" inner
    //     cells and "elastic" outer cells the way sigma(R(x)) did
    //   * nonspherical shells and multiple bubbles need no labelling
    // `sigma` (above) is reused as sigma_water (post-rupture / bare tension).
    // Ref: Marmottant et al., JASA 118 (2005) 3499, Eq.(4).
    int marmottant = 0;                       // 0 = constant sigma; 1 = Marmottant sigma(Gamma)
    Set::Scalar marmottant_R_buckling = NAN;  // R_buckling: shell buckles at this radius
    Set::Scalar marmottant_chi = NAN;         // chi: shell elastic modulus [N/m]
    Set::Scalar marmottant_sigma_break = NAN; // sigma_break-up: rupture tension (>= sigma_water)
    Set::Scalar marmottant_R0 = NAN;          // reference radius: shell is initialized UNSTRAINED here
    Set::Scalar marmottant_Gamma_buck = NAN;  // derived: (R0/R_buckling)^2, with Gamma_0 == 1
    Set::Scalar g = 9.81; // m/s^2
    // Set::Scalar R = 8.314; // [J]/[mol]-[K]
    Set::Scalar R = 8314.; // [J]/[kmol]-[K] - Probably more common to use
    Set::Scalar Dv = 0.0; // Vapor Diffusivity
    Set::Scalar Y_infinity = 0.0; // Far Feild Vapor Mass Fraction
    Set::Scalar Lv = 0.0; // Latent heat of vaporization [J/kg] (0 = no evaporative cooling)
    // FILM EVAPORATION MODEL (vaporization.model, default 0 = the original Spalding surrogate).
    //   1 = diffusion-limited film: B_M from Y_s(T_liquid, p) (Buck or Clausius-Clapeyron),
    //   2 = heat-transfer-limited film: B_T = cp_g (T_gas - T_liquid) / Lv,
    //   3 = combined (Abramzon & Sirignano 1989): rate from B_M, liquid heating from B_T' = (1+B_M)^phi - 1.
    // Rate per unit interface area: rho_g Dv/delta ln(1+B_M)  or  k_g/(cp_g delta_T) ln(1+B_T), times |grad eta|.
    int    vap_model = 0;
    int    vap_sp_gas = -1, vap_sp_liq = -1;   // evaporation into these species (vaporization.vapor_species / liquid_species)
    int    vap_Yinf_local = 0;                 // 1 = film-model far-field vapour fraction from the cell's vapour species
    int    vap_legacy_energy = 0;      // 1 = old bookkeeping (mass moves without its phase energy)
    Set::Scalar vap_delta = 0.0;       // mass-transfer film thickness [m] (= L / Sh)
    Set::Scalar vap_delta_T = 0.0;     // heat-transfer film thickness [m] (= L / Nu); default vap_delta
    Set::Scalar vap_k_gas = 0.0;       // gas thermal conductivity [W/m/K]
    Set::Scalar vap_cp_vapor = 2000.0; // vapour heat capacity [J/kg/K] (Abramzon-Sirignano phi)
    Set::Scalar vap_W_vapor = 18.015;  // molar masses [kg/kmol]
    Set::Scalar vap_W_gas = 28.965;
    int    vap_psat = 0;               // 0 = Buck (1996) water, 1 = Clausius-Clapeyron through (T_ref, p_ref), 2 = Antoine
    Set::Scalar vap_antoine_A = 0.0, vap_antoine_B = 0.0, vap_antoine_C = 0.0;   // NIST form: log10(p/bar) = A - B/(T/K + C)
    Set::Scalar vap_T_ref = 373.15, vap_p_ref = 101325.0;
    Set::Scalar vap_alpha_min = 0.05;
    int    vap_volume_source = 0;
    Set::Scalar vap_rho_gas_min = 0.01; // film model off where the gas phase density is below this [kg/m^3]     // 1 = explicit eta source m_dot (1/rho_g - 1/rho_l) (model >= 1)
    Set::Scalar vap_T_gas_max = 1.0e30; // cap on the gas temperature the film model sees [K]  // film model acts only where both volume fractions >= this
    Set::Scalar vap_q_liquid = 0.0, vap_q_gas = 0.0;   // stiffened-gas energy constants q of each phase [J/kg]
    Set::Field<Set::Scalar> Vap_film_mf;  // model >= 1 diagnostics: T_liquid, T_gas, B_M, B_T, Q_L


    // CFD Properties
    Set::Scalar cfl = NAN, cfl_v = NAN, pref = NAN;
    // Cahn-Hilliard mobility scale M0 in M = M0 * epsilon^2.
    Set::Scalar Mob_user = NAN;
    Set::Scalar small=NAN;
    Set::Scalar interface_gem_min = NAN;     // interface gate on |grad eta| [1/m] (interface.gem_min)
    Set::Scalar shell_tension_floor = -1.0e300; // shell.tension_floor [N/m], test clamp (off)
    Set::Scalar shell_kappa_s_alpha = 0.0;      // shell.kappa_s_alpha [s]: Cross-law shear thinning of kappa_s (0 = off)
    Set::Scalar cutoff=NAN;
    Set::Scalar lagrange=NAN;

    // Booleans
    int apply_surface_tension = 1;
    // CAPILLARY FIELD SELECT.  1 (default) = build Omega, eps_sigma and the
    // sigma_eff/Gamma diagnostics from eta = alpha_1 directly, so the capillary
    // closure is interface-centric and no second field has to stay in lockstep
    // with eta; 0 = build them from the advected colour function c.
    //
    // The colour function was introduced because the stiff pressure relaxation
    // and the [0,1] clamp rewrite eta WITHOUT moving material, so an eps_sigma
    // built on eta could jump for reasons the conservative energy flux cannot
    // account for (measured at the time: 22x worse |u|max at 0.75 ms).  With the
    // trace-phase slaving removed and the pure-cell guard in place, that coupling
    // is no longer measurable: on the static Laplace case (R0 = 1.025 mm, 0.3 ms)
    // the two fields agree to within 0.5% of the drift itself --
    //   liquid mass 9.06e-8 vs 9.11e-8, energy 1.022e-7 vs 1.027e-7,
    //   |u|max 9.47e-4 vs 9.45e-4 m/s, radius -3.34e-5 vs -3.36e-5 %.
    // eta is the only path (capillary_use_eta was removed 2026-10-27).
    //
    // TODO(DELETE THE COLOUR FUNCTION): c is no longer needed and should be
    // removed.  The decision is made; what is left is the mechanical work of
    // deleting cfun_mf, cfun_old_mf, their RHS row, their RK stage slots, their
    // ghost fills and registrations, and the capillary_use_eta flag itself.
    // Since the conservative energy closure was removed, c is now DEAD CODE
    // outright: nothing reads it, its RHS row is hard-zeroed, and Omega is
    // built on grad(eta) unconditionally.
    //
    // WHY IT IS SAFE.  c existed only because the stiff relaxation and the [0,1]
    // clamp rewrite eta without moving material, so a capillary energy built on
    // eta could drift against the conservative flux.  Measured, that drift is
    // not resolvable:
    //   - static Laplace (R0 = 1.025 mm, 0.3 ms): the two fields agree to within
    //     0.5% OF THE DRIFT ITSELF (numbers above);
    //   - driven bubble: agrees as well (unit test, reported clean by TT).  This
    //     is the case the original 22x |u|max discrepancy was measured on, i.e.
    //     the one that motivated c in the first place.
    //
    // REMAINING CONFIRMATION (not blockers -- do these before deleting, not
    // before deciding):
    //   1. the COLLAPSING case -- tests/FlowMarmottant/
    //      input_Sch20-Collapsing_Marmottant loads the relaxation harder than
    //      anything else in the suite;
    //   2. the ten-case Laplace sweep rerun with capillary_use_eta=1
    //      (bin/tests/FlowMarmottant/lref20_eta vs lref20_new).
    //
    // The two confirmations above are no longer gates on correctness -- with
    // the closure gone there is only one capillary path -- but they are still
    // worth having before the fields are deleted, as a regression baseline.

    // ------------------------------------------------------------------
    // BOUSSINESQ--SCRIVEN INTERFACIAL (SHELL) VISCOSITY
    // ------------------------------------------------------------------
    // The full surface stress of a Newtonian interface is
    //
    //   T_s = sigma(Gamma) P + (kappa_s - mu_s)(div_s u) P + 2 mu_s D_s,
    //   P = I - n(x)n,  div_s u = tr(P.grad u),  D_s = 0.5 P(grad_s u + grad_s u^T)P
    //
    // and the interfacial force is div(T_s delta_s) with the SAME delta_s
    // normalisation the capillary tensor already uses, so the two add.
    //
    // DILATATIONAL PART (implemented).  The first two terms share the projector
    // P, so they collapse into a single scalar prefactor
    //
    //   sigma_tot = sigma_eff(Gamma) + (kappa_s - mu_s) (div_s u)
    //
    // which is exactly the scalar the Omega build already multiplies (see the
    // sigma_tot term in Advance) -- no new tensor components, no change to the
    // stencil.  For a sphere with
    // u = Rdot (R/r)^2 rhat one has div_s u = 2 Rdot/R and D_s = (Rdot/R) P, so
    //
    //   T_s = [sigma + (kappa_s - mu_s)(2Rdot/R) + 2 mu_s (Rdot/R)] P
    //       = [sigma + 2 kappa_s Rdot/R] P,
    //
    // i.e. the shear viscosity cancels identically (sphere dilatation carries no
    // in-plane shear) and the normal balance gives
    //   dp = 2 sigma/R + 4 kappa_s Rdot/R^2,
    // the Marmottant (2005) shell-damping term.  kappa_s is therefore the whole
    // of the shell viscosity for spherical dynamics.
    //
    // SHEAR PART (deliberately NOT implemented).  2 mu_s D_s is genuine new
    // tensor structure: it needs D_s carried through the face averages, which
    // means three more Q components in 2D (six in 3D) and the same extension of
    // the energy flux.  It contributes nothing to spherically symmetric motion
    // (see the cancellation above) and only matters for shape modes, wall
    // interaction, and bubble--bubble coupling.  mu_s is parsed and validated so
    // an input cannot silently request a term the solver does not apply.
    Set::Scalar shell_kappa_s = 0.0;   // surface dilatational viscosity [kg/s]
    Set::Scalar shell_mu_s    = 0.0;   // surface shear viscosity [kg/s] -- NOT APPLIED
    int apply_weight = 0;
    int apply_vaporization = 0;

    // EMBEDDED SOLID BOUNDARY controls now live on the `embedded` member:
    //   embedded.apply = 0 -> no immersed solid (default; behavior unchanged)
    //   embedded.apply = 1 -> mask fluxes by phi + penalize toward solid state

    // YANG (2023) DIFFUSE-DOMAIN no-penetration via MOMENTUM-ONLY Brinkman
    // penalization.  0 = off.  >0 adds -coeff*(1-phi)*(M - M_solid) to the
    // momentum RHS only (mass/energy left to evolve), so the arrested normal
    // kinetic energy converts to internal energy (stagnation heating) and the
    // wall pressure builds self-consistently from the EOS -> the flow reflects
    // WITHOUT a ghost-fluid mirror.  This is the genuine diffuse-interface
    // no-penetration of Yang et al. 2023 (term phi0/kappa (u_S - u); orig.
    // Angot 1999 / Liu & Vasilyev 2007), the true-diffuse-interface alternative
    // to `solid.reflect`.  Distinct from the full-state `lagrange` penalty,
    // which also pins density+energy and therefore clamps the wall pressure.
    // (now embedded.brinkman)

    // Phi threshold below which the SOLID is skipped by pressure relaxation,
    // interface sharpening and the CFL reduction.  The stiff pressure-relaxation
    // Newton DIVERGES on the penalized full-flux solid state (especially
    // low-Mach), so relaxation must skip the solid -- this threshold
    // (0.5 = the geometric solid side) keeps that skip on.  Fixed at 0.5.
    // (now embedded.relax_skip)

    // ------------------------------------------------------------------
    // Artificial heat exchange (AHE) - Schmidmayer 2020 eq. 13 r-source
    //     E0_rhs += -mu p_I (p_0 - p_1)
    //     E1_rhs += +mu p_I (p_0 - p_1)
    // with mu from the Saurel-Petitpas-Berry 2009 sec. 5.3 Fig. 21 curve
    // fit mu(v) = exp(a v^2 + b v + c).  HYBRID: Sch20 does NOT specify
    // a finite mu (they take the stiff limit) and the Sau09 curve fit
    // was originally calibrated for the q*@u/@x form, not the Sch20
    // antisymmetric form.  See bin/AHE.md for the rationale.
    //
    // Pairwise conservative (sources sum to zero), but per-phase energy
    // is only conserved pairwise - total mixture energy is maintained
    // via the redundant rho-E reinit.  NOT the most conservative method
    // in this codebase; see the comment block in Hydro2::RHS.
    // ------------------------------------------------------------------
    // ahe.method (preferred top-level switch; overrides apply_ahe/ahe.form):
    //   0 = Sch20 stiff-limit only        (no explicit AHE source; RelaxAndReinit Newton)
    //   1 = Sch20 finite-mu r-source      (+/- mu p_I Dp; antisymmetric)
    //   2 = Sau09 sec.5.3 q*@u/@x form    (q* = mu(v), gated on div(u)<0)
    int         ahe_method           = 0;
    int         apply_ahe            = 0;
    int         ahe_use_const_mu     = 0;         // 1 = use ahe_mu_const, skip curve fit
    Set::Scalar ahe_mu_const         = 0.0;       // constant mu when ahe_use_const_mu=1
    Set::Scalar ahe_mu_scale         = 1.0;       // multiplicative scale on curve fit
    Set::Scalar ahe_mu_a             = -5.64e7;   // Sau09 Fig. 21 epoxy-spinel (dim'l)
    Set::Scalar ahe_mu_b             =  5.34e3;
    Set::Scalar ahe_mu_c             = -25.6;
    Set::Scalar ahe_v_min            =  2.65e-4;  // [m^3/kg] valid range lower
    Set::Scalar ahe_v_max            =  4.61e-4;  // [m^3/kg] valid range upper
    int         ahe_compression_only = 0;         // 1 = gate on div(u)<0 (Sch20 form only; Sau09 form is gated by design)
    int         ahe_apply_alpha_src  = 1;         // 1 = also apply +mu Dp to eta_rhs (Sch20 row 1)
    Set::Scalar ahe_max_frac         = 0.1;       // |dE_AHE| < max_frac * E_min * (|u|+c)/dx
    int         ahe_form             = 1;         // 0 = Sch20 r-source (+/- mu p_I Dp);
                                                  // 1 = Sau09 sec.5.3 q*@u/@x form (default).

    // Adaptive Timestep
    bool adaptive_timestep = false;
    Set::Scalar dt_min = NAN, dt_max = NAN, dt_growth = NAN;

    // Limiters / reconstruction (Sch20 §3.2 primitive-variable
    // reconstruction).  Selected by name in input via:
    //     Limiter.type = godunov | minmod | vanleer | weno3 | weno5
    Solver::Local::Limiter::Limiter *limiter = nullptr;

    // Solvers
    Solver::Local::FluidRiemann::FluidRiemann *riemannsolver = nullptr;
    // [2026-10-06] SHOCK FIX (shock_fix.on, default 0 = bit-identical).  Contact-resolving fluxes (HLLC) have no
    // dissipation on the faces that lie ALONG a grid-aligned strong shock and develop the odd-even / carbuncle
    // instability there (blunt-body bow shock, detonation strip).  With shock_fix.on = 1 a face uses the HLLE flux
    // when a pressure jump  |dp| / min(p + pi) > shock_fix.ratio  is found between either of its two cells and a
    // neighbour in a direction TRANSVERSE to the face normal (Quirk 1994); every other face keeps the selected
    // solver, so contacts and shear layers away from shocks are untouched.  Not available with elastic.on.
    Set::Scalar  relax_omega = -1.0;     // finite-rate pressure relaxation (RelaxAndReinit); < 0 = instantaneous
    int          relax_share_mass = 0;   // finite-rate step: energy defect shared by mass (1) or volume (0) fractions
    int          relax_trace_pT = 0;     // relax.trace_pT: 1 p-T, 2 ordinary closure, 3 T-only equilibrium of a trace phase (see Parse)
    Set::Scalar  relax_trace_alpha = 1.0e-4; // relax.trace_alpha: soft-phase volume fraction below which a cell is a trace cell
    int          relax_reinit_mass = 0;  // instantaneous relaxation: energy defect shared by mass before the re-initialisation (0 = standard)
    int          shock_fix = 0;
    Set::Scalar  shock_fix_ratio = 0.5;
    Solver::Local::FluidRiemann::FluidRiemann *shockfix_solver = nullptr;

    // IntegrationScheme
    enum IntegrationScheme
    {
        ForwardEuler,
        SSPRK3,
        RK4
    };
    IntegrationScheme scheme;

    // EOS Parameters
    Solver::EOS::Tammann eos0; // Fluid 0
    Solver::EOS::Tammann eos1; // Fluid 1 

    // Interface Compression Stuff
    std::vector<int> step_counter; // Track steps per level

    // IC pressure equalization (Mix() formula switch).
    //   0 = legacy linear alpha-weighted average:  p_mix = a0*p_0 + a1*p_1
    //   1 = energy-conserving gamma-weighted form (matches ReinitMixturePressure):
    //         p_mix = (a0*p_0/(g0-1) + a1*p_1/(g1-1)) / (a0/(g0-1) + a1/(g1-1))
    // The second form makes the IC state already equal to what the first
    // RelaxAndReinit step would compute, eliminating the per-step IC kick
    // that seeds a small acoustic transient at diffuse interfaces.
    int equalize_ic_pressure = 0;


    // NGHOST
    int nghost = 2;

    // ------------------------------------------------------------------
    // Flux registers for conservative reflux at coarse-fine boundaries.
    // flux_reg[lev] sits between level lev-1 (coarse) and lev (fine).
    // Element [0] is unused; valid indices are [1 .. max_level].
    // ------------------------------------------------------------------
    amrex::Vector<std::unique_ptr<amrex::FluxRegister>> flux_reg;

    // Cell-centered flux MultiFabs storing hi-face Riemann fluxes.
    // cc_fluxes[lev].mass[d]: cell (i,j) stores per-phase mass flux at face
    //   (i+1/2,j) for d=0, or (i,j+1/2) for d=1.  2 components: rho_eta0, rho_eta1.
    // cc_fluxes[lev].mom[d]:  AMREX_SPACEDIM components (x-mom, y-mom).
    // cc_fluxes[lev].energy[d]: 1 component for total rho*E.
    // cc_fluxes[lev].ene_k[d]: 2 components for per-phase E_0, E_1 (6-eq specific).
    // 1 ghost cell so FillBoundary can propagate fluxes across box boundaries
    // for the cell-to-face conversion in Advance().
    struct CellFluxes {
        amrex::Array<std::unique_ptr<amrex::MultiFab>, AMREX_SPACEDIM> mass;
        amrex::Array<std::unique_ptr<amrex::MultiFab>, AMREX_SPACEDIM> mom;
        amrex::Array<std::unique_ptr<amrex::MultiFab>, AMREX_SPACEDIM> energy;
        amrex::Array<std::unique_ptr<amrex::MultiFab>, AMREX_SPACEDIM> ene_k;
        amrex::Array<std::unique_ptr<amrex::MultiFab>, AMREX_SPACEDIM> spec;   // species partial-density fluxes (species.on)
    };
    amrex::Vector<CellFluxes> cc_fluxes;  // indexed by level

    // Newton diagnostic for RelaxAndReinit.
    //   relax_diag = 0  : off (default; no diagnostic overhead)
    //   relax_diag = 1  : every stage print {max_iters, max_residual}
    //                     plus AUTO-warn if any cell hits max_iter without converging.
    // Per-call chatter (FillGhost4BC mode banner etc.).  These fire on EVERY
    // ghost fill -- millions of lines in a long run, and log I/O is not free
    // under MPI.  Errors/warnings are NOT gated by this.
    // Per-cell NaN/Inf guard.  Each call builds an initializer_list of
    // {std::string, double} pairs -- heap allocations per cell per stage -- so
    // it must be gated at the CALL SITE, not inside the function.  Default off
    // for production; set nan_check=1 in the input when debugging a blow-up.
    int nan_check = 0;
    int verbose = 0;
    int shell_visc_subcycle = 0;      // = visc_subcycle: sub-cycle kappa_s with the bulk viscosity (see Parse)
    // eta_consistent_advect (merge 2026-11-23): 1 (default) = alpha row from the limiter face alpha (flames2,
    // always on there since 11-05); 0 = donor cell (the DropletDetonation default before the merge).
    int eta_consistent_advect = 1;
    int shell_visc_subcycle_max = 512; // hard cap on sub-steps (runaway guard)
    int thermal_diag = 0;              // thermal.diag: print cells where the heat exchange moves >10% of the gas energy
    int relax_sch20 = 0;               // relax.sch20: use the Sch20/Saurel 2009 closure (no shared specific heat q)
    int ghost_skip_stage_refill = 0;   // ghost.skip_stage_refill: RHS skips the FillGhost4BC the post-stage hook just did (see Parse)
    int fg_fresh_lev = -1;             //   level whose working state the post-stage hook has just filled ...
    Set::Scalar fg_fresh_time = 0.0;   //   ... and at which stage time
    int relax_closure_newton = 1;      // relax.closure_newton: safeguarded Newton for the sch20 = 0 closure (see Parse)
    int face_two_pressure = 0;         // face.two_pressure: faces carry both phase pressures (option 10)
    int relax_opt9 = 0;                // relax.opt9: freeze alpha only where a phase has no mass (see Parse)
    int relax_blake = 0;               // relax.blake: sub-grid gas nuclei below the Blake threshold keep their volume (see Parse)
    int relax_opt8 = 0;                // relax.opt8: no 0 K gas floor in fixed-alpha relaxation cells (see Parse)
    int shell_slip11_face = 0;         // shell.slip11_face: option 11 face slip velocity, 0 mean / 1 donor cell
    int shell_slip5_rupture = 0;       // shell.slip5_rupture: broken shell where a level set shrinks to a point (see Parse)
    int shell_slip = 0;                // shell.slip: 0 Gamma moves with the fluid only; 5 / 6 level-set slip (options 5 / 6)
    int shell_heat_split = 0;          // shell dissipation heat: 0 volume fraction, 2 effusivity
    int thermal_exchange = 0;          // 1 = lamellar gas-liquid heat exchange, 2 = constant h, 3 = instant T equilibrium
    Set::Scalar thermal_alpha_min = 1.0e-3, thermal_h = 0.0;
    int shell_visc_verbose = 0;        // print N and nu_s each sub-cycle
    Set::Scalar shell_nus_rho_floor = 1.0;  // density floor for the nu_s estimate
    int shell_foot_rate = 0;                // shell.foot_rate (see Parse)
    int foot_mirror[3][2] = {{0,0},{0,0},{0,0}};   // shell.foot_rate: eta BC per face is REFLECT_* (mirror ghosts)
    Set::Scalar contact_angle[3][2] = {{-1,-1},{-1,-1},{-1,-1}};   // eta.contact_angle.<face> [rad], through the liquid; < 0 = off
    int contact_angle_profile = 0;     // eta.contact_angle_profile: weight the wall angle by how interface-like the wall cell is (see Parse)
    Set::Scalar jump_y_rho0 = -1.0, jump_y_rho1 = -1.0;   // psi reference phase densities of the tensor curvature (set once from the IC)
    Set::Scalar relax_time = 0.0;      // time of the current RelaxAndReinit call (BC fills inside it)
    int relax_diag = 0;
    // TEMP diagnostic (2026-11-13): gas-mass ledger.  diag.gasmass = 1 plain volume sum, 2 = x^2-weighted
    // (RADIAL slab: spherical mass).  Each change between ledger points is booked to that code segment.
    int diag_gasmass = 0;
    // diag.step (2026-12-01): one STEPDIAG line per coarse step -- wall time split (Advance / sub-cycles / rest =
    // regrid + FillPatch + average_down + thermo), the largest sub-cycle count N of each operator and its level, and the
    // cell / box count per level.  Written to diagnose silent stalls (06Exp HighPa, t_sim ~9.09 us, twice).
    // diag.step_bigN: also print a line at once (inside the step) whenever a sub-cycle needs N >= this (0 = off).
    int diag_step = 0;
    int diag_step_bigN = 0;
    struct StepDiag
    {
        double t0 = 0.0, adv = 0.0, sub[3] = {0.0, 0.0, 0.0};   // [0] bulk viscosity, [1] shell viscosity, [2] conduction
        long long Nmax[3] = {0, 0, 0}, Nsum[3] = {0, 0, 0};
        int Nlev[3] = {-1, -1, -1}, nadv = 0, clamped[3] = {0, 0, 0};
        double coef[3] = {0.0, 0.0, 0.0};
    } stepdiag;
    struct StepDiagTimer   // adds the wall time of a scope to an accumulator (handles early returns)
    {
        double &acc; double t0;
        StepDiagTimer(double &a) : acc(a), t0(amrex::second()) {}
        ~StepDiagTimer() { acc += amrex::second() - t0; }
    };
    void StepDiagNote(int op, long long N, int lev, double coef, bool clamped);
    int lim_radial_base = 0;   // TEMP test flag (limiter.radial_base)
    Set::Scalar diag_gasmass_dt = 1.0e-8;
    Set::Scalar diag_trace_x = -1.0, diag_trace_t0 = 0.0, diag_trace_t1 = -1.0;   // TEMP cell trace (diag.trace_*)
    int jump_face_force = 0;   // TEMP jump.face_force (balanced-force jump forces)
    int visc_relax_cell_local = 0;   // 0 = path-integrated viscous relaxation jump (default), 1 = per-cell (old)
    int visc_relax_path_log = 0;     // diagnostic log interval of the path integral (0 = off)
    long long rp_calls = 0, rp_sweeps = 0;   // path-integral call / sweep counters (log only)
    int thermal_dt_limit = 1;        // thermal.dt_limit: conduction diffusivity always bounds dt
    int thermal_subcycle = 0;        // thermal.subcycle: per-phase conduction (mode 2) as its own sub-cycled operator
    Set::Scalar thermal_subcycle_cfl = 0.9;   // thermal.subcycle_cfl: dtau = cfl / max_cell (sum of face coefficients)
    int thermal_subcycle_max = 10000;         // thermal.subcycle_max: cap on sub-steps per level step
    int thermal_subcycle_verbose = 0;
    void GasLedger(int lev, const char *where, Set::Scalar time);
    int relax_heat_diag = 0;           // relax.heat_diag: 1 = plot relax_heat_{gas,liq}
    int clip_ghost_only = 0;
    bool sym_face_lo[3] = {false, false, false};
    bool sym_face_hi[3] = {false, false, false};
    // RADIAL slab faces (2026-10-23; see Parse and RadialGhostFill).
    bool radial_bc = false;
    bool radial_face_hi[3] = {false, false, false};
    // radial.ghost_fill (2026-11-24): 0 = axis-row profile (RadialGhostFill, default);
    // 1 = local same-radius mirror (RadialGhostFillLocal).  See RadialGhostFillLocal.
    int radial_ghost_fill = 0;
    // elastic.radial_cobasis (2026-12-16): 1 = cobasis ghosts of a RADIAL slab from the radial / hoop parts of the
    // axis-row cobasis (RadialCobasisGhostFill); 0 = the solid's zero-gradient BC (loses half the hoop stress).
    int radial_cobasis = 0;
    // Faces whose edge cells use central stencils: symmetry faces and radial
    // faces, whose ghosts are both exact.
    bool cen_face_lo[3] = {false, false, false};
    bool cen_face_hi[3] = {false, false, false};
    int cen_face_any = 0;
    // [DropletDetonation 2026-11-18/19]
    int T_phase_consistent = 0;     // temperature.phase_consistent (see Parse)
    int gradu_from_velocity = 0;    // RK-stage viscous path: grad u from the velocity field (see Parse)
    int visc_flux_form_rk = 0;      // key visc_flux_form: RK-stage viscous force from face stresses (see Parse)
    int visc_harmonic = 0;          // RK-stage flux form: harmonic face viscosity (see Parse)
    Set::Field<Set::Scalar> Tph_mf; // temperature.phase_consistent: T of phase 0 and phase 1

};
}

#endif
