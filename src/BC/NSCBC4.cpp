#include "BC/NSCBC4.H"
#include "Util/Util.H"
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <fstream>
#include <sstream>

// SEE THIS PAPER:
// https://hal.science/hal-01699049/file/2018_AIAA_CFD_Motheau.pdf
// Motheau, et. al (2018)
//
// Implementation of the Navier-Stokes Characteristic Boundary Condition (NSCBC)
//
// STABILITY MODIFICATIONS (matching professor's working implementation):
//   - Uses 1st-order FD instead of 2nd-order to eliminate amplification
//   - Uses simple linear extrapolation for 2nd ghost cell (2� vs 6� amplification)
//   - Writes gamma, pi, pressure to ghost cells for Riemann solver
//   - Extensive NaN guards and fallback to boundary state

namespace BC
{

// ============================================================================
// CONSTRUCTOR AND PARSING
// ============================================================================

NSCBC4::NSCBC4(IO::ParmParse &pp, std::string /*prefix*/)
{
    Parse(*this, pp);
}

void NSCBC4::Parse(NSCBC4 &value, IO::ParmParse &pp)
{
    // Parse global parameters
    pp.query_default("nscbc.small", value.small, 1.0e-10);
    pp.query_default("nscbc.ghost_mode", value.ghost_mode, 3);
    // [2026-12-17] supersonic outflow: no incoming-wave relaxation where the outward normal Mach >= supersonic_mach (NSCBC4.H)
    pp.query_default("nscbc.supersonic_outflow", value.supersonic_outflow, 0);
    pp.query_default("nscbc.supersonic_mach", value.supersonic_mach, 1.0);
    pp.query_default("nscbc.K_mach_max", value.K_mach_max, 0.0);   // [2026-12-17] cap |M| in K (NSCBC4.H)  // 3=1st-order LODI+linear ghosts (default; see NSCBC4.H); 0=legacy layered (|R|>1 at grid scale)

    // Parse boundary parameters for each face
    value.params_xlo = ParseFace(pp, "nscbc.xlo");
    value.params_xhi = ParseFace(pp, "nscbc.xhi");
    value.params_ylo = ParseFace(pp, "nscbc.ylo");
    value.params_yhi = ParseFace(pp, "nscbc.yhi");
#if AMREX_SPACEDIM == 3
    value.params_zlo = ParseFace(pp, "nscbc.zlo");
    value.params_zhi = ParseFace(pp, "nscbc.zhi");
#endif

    // nscbc.drive_envelope = <file>: optional pulse envelope for the pressure drive of
    // every face (e.g. a measured transducer pulse).  Whitespace-separated columns
    //     t [s]   up [-]   lo [-]
    // with t increasing; t is relative to nscbc.drive_t0 [s] (default 0).  At time t the
    // summed drive d is multiplied by up(t - t0) where d >= 0 and by lo(t - t0) where
    // d < 0 (linear interpolation), and is 0 outside the table -- the same rule as
    // p = pa sin(wt) .* interp1(t_env, up/lo, t, 'linear', 0) in Cattaneo et al. 2025.
    std::string env_file;
    pp.query_default("nscbc.spherical", value.spherical, 0);   // [2026-11-24] default kept 0: 1 (06 decks set it) puts a +-2 % uniform pressure mode on the planar UT_NSCBC_Reflect1D test   // spherical radiation condition (see NSCBC4.H)
    {   // centre of the long-wave drive field (bubble centre; default origin = octant/slab symmetry point)
        std::vector<Set::Scalar> xc;
        pp.queryarr("nscbc.drive_center", xc);
        for (std::size_t d = 0; d < xc.size() && d < 3; ++d) value.drive_center[d] = xc[d];
    }
    if (pp.query("nscbc.drive_envelope", env_file) && !env_file.empty())
    {
        pp.query_default("nscbc.drive_t0", value.env_t0, 0.0);
        std::ifstream in(env_file);
        if (!in.good()) Util::Abort(INFO, "nscbc.drive_envelope: cannot open ", env_file);
        Set::Scalar t, u, l;
        std::string line;
        while (std::getline(in, line))
        {
            const std::size_t c = line.find_first_not_of(" \t");
            if (c == std::string::npos || line[c] == '#') continue;      // blank / comment line
            std::istringstream ls(line);
            if (!(ls >> t >> u >> l))
                Util::Abort(INFO, "nscbc.drive_envelope: cannot read 't up lo' from line \"", line, "\" in ", env_file);
            if (!value.env_t.empty() && !(t > value.env_t.back()))
                Util::Abort(INFO, "nscbc.drive_envelope: time column must increase strictly (", env_file, ")");
            value.env_t.push_back(t); value.env_up.push_back(u); value.env_lo.push_back(l);
        }
        if (value.env_t.size() < 2) Util::Abort(INFO, "nscbc.drive_envelope: fewer than 2 rows in ", env_file);
        Util::Message(INFO, "NSCBC4 drive envelope: ", value.env_t.size(), " rows, t = ", value.env_t.front(),
                      " .. ", value.env_t.back(), " s, t0 = ", value.env_t0, " s (", env_file, ")");
    }
}

// Fraction of the domain extent used for L_ref when a face does not set it.
// See the measurement table in ParseFace below.
static constexpr Set::Scalar L_REF_DOMAIN_FRACTION = 20.0;

NSCBC4::BoundaryParams NSCBC4::ParseFace(IO::ParmParse &pp, std::string face_name)
{
    BoundaryParams params;

    // Parse boundary type - use queryarr for string
    std::string type_str = "none";
    std::vector<std::string> type_vec;
    if (pp.queryarr((face_name + ".type").c_str(), type_vec) && !type_vec.empty())
    {
        type_str = type_vec[0];
    }

    if (type_str == "inflow")
    {
        params.type = Type::Inflow;
    }
    else if (type_str == "outflow")
    {
        params.type = Type::Outflow;
    }
    else if (type_str == "slipwall")
    {
        params.type = Type::SlipWall;
    }
    else if (type_str == "noslipwall")
    {
        params.type = Type::NoSlipWall;
    }
    else
    {
        params.type = Type::None;
    }

    // Parse target values (with defaults) - use .c_str()
    pp.query((face_name + ".target_u").c_str(), params.target_u);
    pp.query((face_name + ".target_v").c_str(), params.target_v);
    pp.query((face_name + ".target_w").c_str(), params.target_w);
    pp.query((face_name + ".target_T").c_str(), params.target_T);
    pp.query((face_name + ".target_p").c_str(), params.target_p);

    // Parse relaxation coefficients
    pp.query((face_name + ".relax_u").c_str(), params.relax_u);
    pp.query((face_name + ".relax_v").c_str(), params.relax_v);
    pp.query((face_name + ".relax_w").c_str(), params.relax_w);
    pp.query((face_name + ".relax_T").c_str(), params.relax_T);

    // Parse transverse term weight
    pp.query((face_name + ".beta").c_str(), params.beta);

    // Parse outflow relaxation coefficient.  sigma is NON-DIMENSIONAL: the
    // relaxation rate is K = sigma*(1-M^2)*a/L_ref, so the sound speed and
    // domain size are already divided out and the well-damped value is a pure
    // number.  Rudy-Strikwerda (1980) / Poinsot-Lele give an optimum
    // sigma ~ 0.25-0.58; BELOW ~0.2 the outflow is under-damped and a lightly
    // forced box behaves as an acoustic resonator -- parasitic interface noise
    // (spurious currents from the discrete curvature balance) accumulates into
    // a growing standing mode and blows up (the Marmottant static sweep died
    // this way at sigma=0.15; sigma=0.6 holds perfect Laplace equilibrium).
    pp.query((face_name + ".sigma").c_str(), params.sigma);
    if (params.type == Type::Outflow && params.sigma < 0.2)
        Util::Warning(INFO, "NSCBC4 ", face_name, ".sigma=", params.sigma,
                      " is under-damped (recommend 0.25-0.6); free-acoustic "
                      "modes can grow in a lightly-forced domain");

    // Parse the time-dependent pressure drive (acoustic forcing through the
    // incoming characteristic; see BoundaryParams for semantics).
    // Accepts either a single value (one tone, the historical form) or an
    // array (a Fourier partial sum).  amp and omega must have the same length;
    // phase may be omitted entirely or given for every term.
    {
        std::vector<Set::Scalar> amp, om, ph;
        pp.queryarr((face_name + ".drive_amp").c_str(),   amp);
        pp.queryarr((face_name + ".drive_omega").c_str(), om);
        pp.queryarr((face_name + ".drive_phase").c_str(), ph);
        if (!amp.empty() || !om.empty())
        {
            if (amp.size() != om.size())
                Util::Abort(INFO, "NSCBC4 ", face_name, ": drive_amp has ", amp.size(),
                            " term(s) but drive_omega has ", om.size(),
                            " -- they must match (one entry per Fourier term).");
            if (!ph.empty() && ph.size() != amp.size())
                Util::Abort(INFO, "NSCBC4 ", face_name, ": drive_phase has ", ph.size(),
                            " term(s) but drive_amp has ", amp.size(),
                            " -- give a phase for every term or none at all.");
            if ((int)amp.size() > BoundaryParams::NDRIVE)
                Util::Abort(INFO, "NSCBC4 ", face_name, ": ", amp.size(),
                            " Fourier terms exceeds NDRIVE = ", BoundaryParams::NDRIVE,
                            " (raise NDRIVE in NSCBC4.H).");
            params.n_drive = (int)amp.size();
            for (int k = 0; k < params.n_drive; ++k)
            {
                params.drive_amp[k]   = amp[k];
                params.drive_omega[k] = om[k];
                params.drive_phase[k] = ph.empty() ? 0.0 : ph[k];
            }
        }
    }

    // Parse reference length.  L_ref carries the domain scale in K =
    // sigma*(1-M^2)*a/L_ref, so leaving it at the sentinel 1.0 on a non-unit
    // domain mis-scales the damping by the domain-size ratio (a mm-scale water
    // box left at L_ref=1.0 is ~250x under-damped regardless of sigma -- the
    // silent half of the sweep failure).  When the user does not set it, auto-
    // default from geometry so the damping is scale-correct by construction.
    //
    // The divisor L_REF_DOMAIN_FRACTION was set by measurement, not taste.
    // Marmottant static-Laplace sweep, R0 = 0.85 mm in a 5 mm box, sigma = 0.6,
    // everything else held fixed -- peak parasitic |u| on the interface band:
    //
    //     L_ref = domain      (5.0e-3)   |u|max = 2.547   ABORTS at t=8.98e-3
    //     L_ref = domain/2    (2.5e-3)   |u|max = 0.314   completes 10 ms
    //     L_ref = domain/5    (1.0e-3)   |u|max = 0.040   completes 10 ms
    //     L_ref = domain/20   (2.5e-4)   |u|max = 0.020   completes 10 ms
    //
    // 128x reduction in peak |u| and 84x in the time-mean, monotonic across the
    // ladder with no over-damping penalty (no reflectivity rise, no dt loss).
    // domain/20 is therefore the default; set <face>.L_ref explicitly to
    // override.
    if (!pp.contains((face_name + ".L_ref").c_str()))
    {
        amrex::ParmParse pp_geom("geometry");
        std::vector<Set::Scalar> plo, phi;
        pp_geom.queryarr("prob_lo", plo);
        pp_geom.queryarr("prob_hi", phi);
        Set::Scalar Lmax = 0.0;
        for (std::size_t d = 0; d < plo.size() && d < phi.size(); ++d)
            Lmax = (phi[d] - plo[d] > Lmax) ? (phi[d] - plo[d]) : Lmax;
        if (Lmax > 0.0)
        {
            params.L_ref = Lmax / L_REF_DOMAIN_FRACTION;
            Util::Message(INFO, "NSCBC4 ", face_name,
                          ".L_ref unset -> auto = domain/", L_REF_DOMAIN_FRACTION,
                          " = ", params.L_ref, " (domain ", Lmax, ")");
        }
    }
    else
    {
        pp.query((face_name + ".L_ref").c_str(), params.L_ref);
    }

    return params;
}

} // namespace BC
