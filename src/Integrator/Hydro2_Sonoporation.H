#ifndef INTEGRATOR_HYDRO2_SONOPORATION_H
#define INTEGRATOR_HYDRO2_SONOPORATION_H
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include "Set/Base.H"
#include "IO/ParmParse.H"
#include "Util/Util.H"
#include <eigen3/Eigen/Eigenvalues>
namespace Integrator {
// [2026-12-16] SONOPORATION DIAGNOSTICS (sonopor.on = 1, default 0).  Plot / log only, ONE-WAY: nothing here writes a
// solution field, so the flow is bit-identical with the diagnostics on or off.
//
// TARGET SURFACE (sonopor.target): phase0 (f = eta), phase1 (f = 1 - eta), species (f = alpha_k z_i, z_i the volume
// fraction of species i in its phase k, from rho_ref if given, else its mass fraction), solid (embedded solid.*,
// f = 1 - phi), wall (the domain face sonopor.wall, e.g. a no-slip Dirichlet momentum face).
// Diffuse band: cells with band_lo <= f <= band_hi, n = grad f/|grad f| (sonopor.normal = 1: 1-2-1 smoothed gradient).
// Sharp wall (solid.wall_flux = 1, or target = wall): every fluid cell with a wall face; du/dn at the face from the
// solver's own face gradient (u1 - uw)/h1 (sonopor.wall_stencil = 1, default; h1 = dx/2, or dx for solid.visc_mirror = 0),
// i.e. the momentum flux the solver applies, or the one-sided 2nd-order (9 d1 - d2)/(3 dx) (= 2).  S1-a (2026-12-16):
// = 1 is within 0.3 % of Stokes' second problem at 8 cells per delta, = 2 reads the solver's near-wall error (+4 %).
// Domain wall: u_w = (u_ghost + u_c)/2, the face value of a Dirichlet-at-face BC (a slip face gives no shear).
//
// PER CELL (plot field "sonopor_*"):
//   surf      surface measure in the cell, |grad f| dV (sharp wall: face area); [m^(d-1)]
//   shear     |t_t|, t = tau n, tau = mu (L + L^T) + (lambda - 2/3 mu) tr(L) I the fluid viscous stress (+ the elastic
//             deviator S with sonopor.include_elastic = 1); shear_max = its running max
//   tn        n . (-p I + tau) . n; tn_max, tn_min running
//   G         rate of strain max |eig(dev D)|, D = sym(L)  (Marmottant & Hilgenfeldt 2003: G_ij = (d_i u_j + d_j u_i)/2)
//   tension   tau_mem = mu G R_cell (ibid.: "t_max ~ eta G_max R"), sonopor.R_cell
//   dAA_hyd   tau_mem / K_A (ibid.: dA/A = tau/K_A, K_A ~ 0.24 N/m DOPC, rupture at dA/A ~ 0.03); dAA_hyd_max
//   dAA_kin   kinematic areal stretch of an ELASTIC target (elastic.on, f >= sonopor.kin_fmin):
//             Nanson n da = J F^-T N dA  ->  da/dA = J / |F^T n|.  The cobasis is E = F^-1 (x alpha^(1/3)), so
//             G = E^T E = B^-1 and Gt = G/|G|^(1/3) = J^(2/3) B^-1:  |F^T n|^2 = n.B.n = J^(2/3) n.Gt^-1.n  and
//             da/dA = J^(2/3) / sqrt(n.Gt^-1.n),  J = rho0/rho_s (sonopor.areal_volumetric = 0: J = 1).
//             dAA_kin = da/dA - 1; dAA_kin_max running
//   flag      cumulative bit mask: 1 shear >= shear_crit, 2 dAA_hyd >= areal_strain_crit, 4 dAA_kin >= areal_strain_crit
//             (8 = the cell has been on the surface, 16 = it had a kinematic value)
//   t_shear, t_hyd, t_kin   time of the first exceedance (-1: never)
// shear_crit: sonopor.shear_crit [Pa] if > 0, else Helfield et al. 2016 PNAS eq. 1, tau_th [kPa] = 37.4 N^-0.47
// f[MHz]^1.195 from sonopor.cycles (N) and sonopor.freq [Hz]; neither given: no shear flag.
// LOG  <plot_file>_sonopor.dat every sonopor.log_int steps: global maxima and the flagged surface measures.
// Running maxima start at sonopor.t_start.  AMR: the fields are evolving (interpolated on regrid); the log masks
// covered coarse cells.  Wall-clock cost: one extra pass over the band cells per step.
class Sonoporation {
public:
    static constexpr int NC = 16;
    enum { SURF = 0, SHEAR, SHEAR_MAX, TN, TN_MAX, TN_MIN, GRATE, TENSION, DAAH, DAAH_MAX, DAAK, DAAK_MAX, FLAG,
           T_SHEAR, T_HYD, T_KIN };
    int on = 0;
    int target = 0;                    // 0 phase0, 1 phase1, 2 species, 3 solid, 4 domain wall
    int wall_dir = 1, wall_side = -1;  // target = wall: direction and side (-1 lo, +1 hi) of the face
    std::string species_name;
    int sp_idx = -1;                   // index into the species field
    int sp_phase = 0;                  // phase of that species
    Set::Scalar band_lo = 0.1, band_hi = 0.9, kin_fmin = 0.5;
    Set::Scalar R_cell = 10.0e-6;      // vesicle / cell radius (Marmottant 2003 vesicles ~10 um)
    Set::Scalar K_A = 0.24;            // area expansion modulus [N/m] (DOPC, Marmottant 2003)
    Set::Scalar strain_crit = 0.03;    // lysis areal strain (Marmottant 2003; Lokhandwalla & Sturtevant 2001)
    Set::Scalar shear_crit = -1.0;     // [Pa]; <= 0: from Helfield
    Set::Scalar cycles = 0.0, freq = 0.0;
    Set::Scalar t_start = 0.0;
    int include_elastic = 0, volumetric = 1, log_int = 1, normal_iso = 1, wall_stencil = 1;
    Set::Field<Set::Scalar> mf;

    static std::vector<std::string> names()
    {
        return { "_surf", "_shear", "_shear_max", "_tn", "_tn_max", "_tn_min", "_G", "_tension", "_dAA_hyd",
                 "_dAA_hyd_max", "_dAA_kin", "_dAA_kin_max", "_flag", "_t_shear", "_t_hyd", "_t_kin" };
    }
    // Helfield 2016 eq. 1 (alpha 37.4 kPa, beta -0.47, gamma 1.195; f in MHz)
    Set::Scalar ShearCrit() const
    {
        if (shear_crit > 0.0) return shear_crit;
        if (cycles > 0.0 && freq > 0.0) return 37.4e3 * std::pow(cycles, -0.47) * std::pow(freq * 1.0e-6, 1.195);
        return 1.0e300;
    }
    static void Parse(Sonoporation &v, IO::ParmParse &pp, const std::vector<std::string> &spnames, int n0)
    {
        pp_query_default("sonopor.on", v.on, 0);     // 1 = sonoporation diagnostics (plot / log only)
        if (!v.on) return;
        std::string tg = "phase0";
        pp_query_default("sonopor.target", tg, std::string("phase0"));   // phase0 | phase1 | species | solid | wall
        if (tg == "phase0") v.target = 0;
        else if (tg == "phase1") v.target = 1;
        else if (tg == "species") v.target = 2;
        else if (tg == "solid") v.target = 3;
        else if (tg == "wall") v.target = 4;
        else Util::Abort(INFO, "sonopor.target must be phase0, phase1, species, solid or wall (got ", tg, ")");
        if (v.target == 2)
        {
            pp_query_required("sonopor.species", v.species_name);          // name of the target species
            for (int s = 0; s < (int)spnames.size(); ++s) if (spnames[s] == v.species_name) v.sp_idx = s;
            if (v.sp_idx < 0) Util::Abort(INFO, "sonopor.species = ", v.species_name, " is not a species (species.on = 1?)");
            v.sp_phase = (v.sp_idx < n0) ? 0 : 1;
        }
        if (v.target == 4)
        {
            std::string w = "ylo";
            pp_query_default("sonopor.wall", w, std::string("ylo"));       // domain face of the wall target
            const std::string fc[6] = {"xlo", "xhi", "ylo", "yhi", "zlo", "zhi"};
            int id = -1; for (int q = 0; q < 2 * AMREX_SPACEDIM; ++q) if (w == fc[q]) id = q;
            if (id < 0) Util::Abort(INFO, "sonopor.wall must be a domain face (xlo .. ", fc[2 * AMREX_SPACEDIM - 1], "), got ", w);
            v.wall_dir = id / 2; v.wall_side = (id % 2) ? 1 : -1;
        }
        pp_query_default("sonopor.band_lo", v.band_lo, 0.1);      // surface band: band_lo <= f <= band_hi
        pp_query_default("sonopor.band_hi", v.band_hi, 0.9);
        pp_query_default("sonopor.kin_fmin", v.kin_fmin, 0.5);    // kinematic stretch only where f >= kin_fmin
        pp_query_default("sonopor.R_cell", v.R_cell, 10.0e-6);    // cell radius in tau_mem = mu G R [m]
        pp_query_default("sonopor.K_A", v.K_A, 0.24);             // membrane area expansion modulus [N/m]
        pp_query_default("sonopor.areal_strain_crit", v.strain_crit, 0.03);
        pp_query_default("sonopor.shear_crit", v.shear_crit, -1.0);   // [Pa]; <= 0: Helfield 2016 from cycles, freq
        pp_query_default("sonopor.cycles", v.cycles, 0.0);        // pulse length N [cycles]
        pp_query_default("sonopor.freq", v.freq, 0.0);            // drive frequency [Hz]
        pp_query_default("sonopor.t_start", v.t_start, 0.0);      // running maxima / flags from this time on
        pp_query_default("sonopor.include_elastic", v.include_elastic, 0);   // 1 = add the elastic deviator to tau
        pp_query_default("sonopor.areal_volumetric", v.volumetric, 1);       // 1 = J = rho0/rho_s in da/dA, 0 = J = 1
        pp_query_default("sonopor.log_int", v.log_int, 1);        // log every this many coarse steps (<= 0: none)
        pp_query_default("sonopor.normal", v.normal_iso, 1);      // band normal: 1 = 1-2-1 smoothed gradient, 0 = central
        pp_query_default("sonopor.wall_stencil", v.wall_stencil, 1);   // sharp wall du/dn: 1 = solver-consistent, 2 = one-sided 2nd order
        Util::Message(INFO, "sonopor: target ", tg, (v.target == 2 ? " " + v.species_name : std::string("")),
                      ", shear_crit = ", v.ShearCrit(), " Pa, areal_strain_crit = ", v.strain_crit,
                      ", R_cell = ", v.R_cell, ", K_A = ", v.K_A);
    }

    // traction of the viscous (+ elastic) stress for velocity gradient L (L_ij = d u_i / d x_j) and unit normal n.
    // Writes shear |t_t|, t_n (viscous part only, pressure added by the caller) and the rate of strain G.
    static void Traction(const Set::Scalar L[3][3], const Set::Scalar n[3], Set::Scalar mu, Set::Scalar lam,
                         const Set::Scalar S[3][3], Set::Scalar &shear, Set::Scalar &tnv, Set::Scalar &G)
    {
        const Set::Scalar tr = L[0][0] + L[1][1] + L[2][2];
        Set::Scalar t[3] = {0, 0, 0};
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
            {
                const Set::Scalar tau = mu * (L[a][b] + L[b][a]) + ((a == b) ? (lam - 2.0 / 3.0 * mu) * tr : 0.0) + S[a][b];
                t[a] += tau * n[b];
            }
        tnv = t[0] * n[0] + t[1] * n[1] + t[2] * n[2];
        Set::Scalar s2 = 0.0;
        for (int a = 0; a < 3; ++a) { const Set::Scalar tt = t[a] - tnv * n[a]; s2 += tt * tt; }
        shear = std::sqrt(s2);
        Eigen::Matrix3d D;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) D(a, b) = 0.5 * (L[a][b] + L[b][a]) - ((a == b) ? tr / 3.0 : 0.0);
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(D, Eigen::EigenvaluesOnly);
        G = es.eigenvalues().cwiseAbs().maxCoeff();
    }
    // kinematic areal stretch da/dA = J^(2/3) / sqrt(n . Gt^-1 . n) from the cobasis Em[b][i] (see the header comment)
    static Set::Scalar ArealStretch(const Set::Scalar Em[3][3], const Set::Scalar n[3], Set::Scalar J)
    {
        Eigen::Matrix3d G = Eigen::Matrix3d::Zero();
        for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c)
                for (int b = 0; b < 3; ++b) G(a, c) += Em[b][a] * Em[b][c];
        const Set::Scalar dG = G.determinant();
        if (!(dG > 1.0e-300)) return 1.0;
        const Eigen::Matrix3d Gti = (G / std::cbrt(dG)).inverse();
        const Eigen::Vector3d nn(n[0], n[1], n[2]);
        const Set::Scalar q = nn.dot(Gti * nn);
        if (!(q > 0.0) || !(J > 0.0)) return 1.0;
        return std::pow(J, 2.0 / 3.0) / std::sqrt(q);
    }
    // [2026-12-16 flag fix] FLAG is an evolving field, so a regrid fills new fine cells by cell_cons_interp, which
    // mixes the bit masks (e.g. 8 and 24 -> 11 = "shear + hyd exceeded").  Rebuild the mask: the exceedance bits
    // from the running maxima (interpolation keeps those within their neighbours' bounds), bits 8/16 by rounding to
    // the nearest legal history value (0, 8, 24).
    template <class A>
    int Flags(const A &s, int i, int j, int k) const
    {
        const Set::Scalar raw = s(i, j, k, FLAG);
        int fl = (raw >= 16.0) ? 24 : ((raw >= 4.0) ? 8 : 0);
        if (!(fl & 8)) return 0;
        if (s(i, j, k, SHEAR_MAX) >= ShearCrit())             fl |= 1;
        if (s(i, j, k, DAAH_MAX) >= strain_crit)              fl |= 2;
        if ((fl & 16) && s(i, j, k, DAAK_MAX) >= strain_crit) fl |= 4;
        return fl;
    }
    // per-cell update of the running quantities, flags and first-exceedance times
    template <class A>
    void Update(const A &s, int i, int j, int k, Set::Scalar time, bool kin) const
    {
        if (time < t_start) return;
        int fl = Flags(s, i, j, k);
        const bool first = !(fl & 8);
        if (first) { s(i, j, k, TN_MAX) = s(i, j, k, TN); s(i, j, k, TN_MIN) = s(i, j, k, TN); }
        s(i, j, k, SHEAR_MAX) = std::max(s(i, j, k, SHEAR_MAX), s(i, j, k, SHEAR));
        s(i, j, k, TN_MAX) = std::max(s(i, j, k, TN_MAX), s(i, j, k, TN));
        s(i, j, k, TN_MIN) = std::min(s(i, j, k, TN_MIN), s(i, j, k, TN));
        s(i, j, k, DAAH_MAX) = std::max(s(i, j, k, DAAH_MAX), s(i, j, k, DAAH));
        if (kin) s(i, j, k, DAAK_MAX) = (first || !(fl & 16)) ? s(i, j, k, DAAK) : std::max(s(i, j, k, DAAK_MAX), s(i, j, k, DAAK));
        fl |= 8; if (kin) fl |= 16;
        if (!(fl & 1) && s(i, j, k, SHEAR) >= ShearCrit())   { fl |= 1; s(i, j, k, T_SHEAR) = time; }
        if (!(fl & 2) && s(i, j, k, DAAH) >= strain_crit)    { fl |= 2; s(i, j, k, T_HYD) = time; }
        if (kin && !(fl & 4) && s(i, j, k, DAAK) >= strain_crit) { fl |= 4; s(i, j, k, T_KIN) = time; }
        s(i, j, k, FLAG) = fl;
    }
};
} // namespace Integrator
#endif
