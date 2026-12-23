#ifndef INTEGRATOR_CUTSOLID_H
#define INTEGRATOR_CUTSOLID_H
#include <vector>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParallelReduce.H>
#include "Set/Base.H"
#include "Util/Util.H"
namespace Integrator {
// [2026-12-16] CUTSOLID: a NON-SOLVED solid region (cutsolid.on, default 0 = off, nothing changes).
// The wall physics is the EmbeddedSolid sharp wall (solid.wall_flux = 1: mirrored Riemann flux at
// fluid|solid faces, zero flux between solid cells, solid cells projected to the quiescent target
// every step), which cutsolid.on forces.  What CutSolid adds is the removal of the work in the deep
// solid: a BOX whose every cell is more than `margin` cells from the nearest fluid cell (phi >= 0.5)
// is skipped by the RHS, the ghost-fill primitive recovery, the pressure relaxation, the solid
// projection, the positivity clip and the derived/dt loops.  Its state stays frozen at the quiescent
// solid state (restored bit-exactly after each RK advance), so neighbours, FillPatch, average_down,
// sums and plotfiles see a sensible constant solid.  Granularity is the box: use a small
// amr.max_grid_size (16-32) so the solid splits into many skippable boxes.
class CutSolid {
public:
    int on = 0;            // cutsolid.on
    int margin = -1;       // cutsolid.margin: solid cells next to the fluid that stay active (< 0: nghost)
    int full_steps = 2;    // cutsolid.full_steps: unskipped level steps after each (re)build (derived-field ping-pong)
    int balance = 1;       // cutsolid.balance: 1 = distribute boxes by active-cell cost (MakeDistributionMap)
    int verbose = 1;       // cutsolid.verbose
    int sliver_fix = 0;    // cutsolid.sliver_fix: [2026-12-22] refill drained sliver cut cells (0 = off, bit-identical)
    Set::Scalar sliver_phi = 0.55, sliver_frac = 0.05;   // cutsolid.sliver_phi / sliver_frac
    int wall_fix = 0;      // cutsolid.wall_fix: [2026-12-20] species at the wall faces from the FLUID cell, solid species frozen (0 = off, bit-identical)
    struct Level {
        amrex::BoxArray ba;
        std::vector<char> skip;     // per box (global index): 1 = deep solid, skipped
        int pending = 0;            // full (unskipped) level steps still to run
        bool valid = false;
        long long ncell = 0, ncell_skip = 0;
        int nbox_skip = 0;
    };
    std::vector<Level> levels;

    int Margin(int nghost) const { return (margin >= 0) ? margin : nghost; }   // nghost: 0 and 4 were bit-identical on the nozzle
    bool Active(int lev) const
    {
        return on && lev < (int)levels.size() && levels[lev].valid && levels[lev].pending <= 0;
    }
    // true for a box of this level's BoxArray that lies in the deep solid
    bool Skip(int lev, const amrex::MFIter &mfi) const
    {
        if (!Active(lev)) return false;
        const Level &L = levels[lev];
        const int b = mfi.index();
        if (b < 0 || b >= (int)L.skip.size() || !L.skip[b]) return false;
        return L.ba[b] == mfi.validbox();   // only MultiFabs on this level's cell-centred BoxArray
    }
    void Invalidate(int lev) { if (lev < (int)levels.size()) levels[lev].valid = false; }
    bool NeedsBuild(int lev, const amrex::BoxArray &ba) const
    {
        return on && (lev >= (int)levels.size() || !levels[lev].valid || !(levels[lev].ba == ba));
    }
    void EndLevelStep(int lev) { if (on && lev < (int)levels.size() && levels[lev].pending > 0) levels[lev].pending--; }

    // per-box "has fluid within margin" flag (1) from phi, on any rank; result on every rank
    static std::vector<int> FluidNear(const amrex::MultiFab &phi, const amrex::Geometry &geom, int m)
    {
        const amrex::BoxArray &ba = phi.boxArray();
        amrex::iMultiFab fl(ba, phi.DistributionMap(), 1, m);
        fl.setVal(0);
        for (amrex::MFIter mfi(fl, false); mfi.isValid(); ++mfi)
        {
            auto f = fl.array(mfi);
            auto p = phi.const_array(mfi);
            amrex::LoopOnCpu(mfi.validbox(), [&](int i, int j, int k) { f(i, j, k) = (p(i, j, k) >= 0.5) ? 1 : 0; });
        }
        fl.FillBoundary(geom.periodicity());
        std::vector<int> flag(ba.size(), 0);
        for (amrex::MFIter mfi(fl, false); mfi.isValid(); ++mfi)
        {
            auto f = fl.const_array(mfi);
            int any = 0;
            amrex::LoopOnCpu(mfi.fabbox(), [&](int i, int j, int k) { any |= f(i, j, k); });
            flag[mfi.index()] = any;
        }
        amrex::ParallelAllReduce::Max(flag.data(), (int)flag.size(), amrex::ParallelDescriptor::Communicator());
        return flag;
    }

    void Build(int lev, const amrex::MultiFab &phi, const amrex::Geometry &geom, int nghost)
    {
        if ((int)levels.size() <= lev) levels.resize(lev + 1);
        Level &L = levels[lev];
        const amrex::BoxArray &ba = phi.boxArray();
        const std::vector<int> flag = FluidNear(phi, geom, Margin(nghost));
        L.ba = ba;
        L.skip.assign(ba.size(), 0);
        L.ncell = 0; L.ncell_skip = 0; L.nbox_skip = 0;
        for (int b = 0; b < (int)ba.size(); ++b)
        {
            const long long n = ba[b].numPts();
            L.ncell += n;
            if (!flag[b]) { L.skip[b] = 1; L.ncell_skip += n; L.nbox_skip++; }
        }
        L.pending = full_steps;
        L.valid = true;
        if (verbose)
            Util::Message(INFO, "cutsolid: level ", lev, ": ", L.nbox_skip, " of ", (int)ba.size(), " boxes skipped (",
                          L.ncell_skip, " of ", L.ncell, " cells = ", 100.0 * (double)L.ncell_skip / std::max(L.ncell, 1LL),
                          " %), margin ", Margin(nghost), " cells");
    }
};
}
#endif
