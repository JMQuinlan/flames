# AIAA2027_Chem: reacting shock / n-dodecane column study (2-D)

The reacting companion to `tests/AIAA2027/FuelDroplet` (10 um n-dodecane column, `C12_D10um_*`). It uses the same
shock speeds (Ms 1.47, 2, 3, 5, 7, 10) and the same resolutions (finest D/dx = 100 and 200). Vaporization is on, and
finite-rate chemistry (PelePhysics `dodecane_lu`, 53 species, 268 reactions) is added. The point is to compare these
runs directly with the existing non-vaporizing (`_N100`, `_N200`) and vaporizing (`_vap`) decks.

Every deck here is built from the matching `_vap` deck by `make_chem_decks.py`. The generator reads the `_vap` deck
and never modifies it. The edits are explicit regex substitutions that must each match exactly once, so the families
differ only in the listed switches.

```
../../bin/tests/venv_cantera/bin/python chem_states.py   # real-gas shock states, ignition times -> chem_states.json
python3 make_chem_decks.py                               # decks here + Slurm in TryonSlurmFiles/AIAA2027_Chem
python3 make_chem_decks.py --flame-tag                   # optional: + grad(rho) refinement (suffix _rtag)
python3 make_chem_decks.py --legacy-defaults             # optional: pin pre-2026-11-24 defaults (suffix _legacy)
```

## Matrix

| family | suffix | carrier gas | vaporization | species / thermo | chemistry | status |
|---|---|---|---|---|---|---|
| no-vap (existing) | `_N100`, `_N200` | gamma = 1.4 air | off | none | off | `tests/AIAA2027/FuelDroplet` |
| vap (existing) | `_vap` | gamma = 1.4 air | film model (model 3) | none | off | `tests/AIAA2027/FuelDroplet` |
| **vap + chem** | `_vap_chem` | mechanism air (O2/N2) | film model, vapour -> NC12H26 | 53 sp., NASA-7 (`species.eos = pele`) | **on** | **main family** |
| vap + mechanism thermo | `_vap_pele` | mechanism air | same | same | off | control (recommended) |
| vap + chem, premixed carrier | `_vap_chem_premix` | phi = 1 n-dodecane/air, 400 K | same, `Y_inf_local = 1` | same | on | OPTIONAL (flagged) |

Each family covers Ms {1.47, 2, 3, 5, 7, 10} x {N100 (max_level 2), N200 (max_level 3)}, 12 decks per family and 36
in all. Deck names follow `input_C12_D10um_Ms<M>_N<N><suffix>`.

Why the `_vap_pele` control is needed: reacting chemistry forces the gas to change from gamma = 1.4 air to the
mechanism's thermally perfect species. That change alone moves the post-shock state; at Ms 5, T2 drops from 1671 K to
1535 K (table below). Comparing `_vap_chem` with `_vap` would mix two effects. The chain no-vap -> vap -> vap_pele ->
vap_chem changes one thing per step:

- no-vap -> vap: vaporization.
- vap -> vap_pele: gas thermo / real-gas shock state (+ species transport).
- vap_pele -> vap_chem: chemistry. `_vap_pele` and `_vap_chem` differ only in `chem.on`.

## Every difference from the `_vap` deck (Ms 5 N100 shown in full in `deck_diff_Ms5_N100.txt`)

| change | value (Ms 5 N100) | why |
|---|---|---|
| `amr.max_grid_size` 128 -> 64 | | Load balance only. Chemistry is cell-local, so smaller boxes spread it over 256/512 ranks. No physics change. |
| `plot_file` | `/mmfs1/.../bin/tests/AIAA2027_Chem/output_<name>` | Separate output. |
| `rho_air` 1.225 -> 1.220568 | | Mechanism air (O2/N2 = 0.233/0.767 by mass, W = 28.85) at the same p1 = 101325 Pa and T1 = 288.06 K. |
| `rho_shock`, `u_shock`, `p_shock` | 6.776339, 1394.9976, 2998401 (was 6.125, 1361.18, 2938425) | With `species.eos = pele` the gamma = 1.4 RH state is NOT on the gas Hugoniot. The FROZEN real-gas RH state is used instead, at the SAME lab shock speed u_s = Ms x 340.29 m/s (`chem_states.py`). Verified in the smoke test: the code reads T = 1535.4 K, p = 2.9984e6 behind the shock (the gamma = 1.4 deck reads 1670.7 K). This is the Nov 2026 `phys1119` correction. |
| `Dv`, `film_thickness`, `film_thickness_T`, `k_gas` | 8.194e-7, 2.182e-7, 3.817e-7, 0.05229 | The film-model inputs are computed with the SAME correlations as `make_fuel_decks.film()` (Sutherland air, Fuller, Churchill-Bernstein, 1/3-rule film T), evaluated at the real-gas post-shock state. Nothing is fitted. |
| `vaporization.T_gas_max` 2592.5 -> 3395.6 | max(real-gas stagnation T, HP-equilibrium phi = 1 flame T from it) | The cap was the stagnation T (an outlier clip). A burning film can legitimately be hotter. Ms 10: the real-gas h0 is beyond the NASA-7 fits, so the `_vap` value is kept. |
| `p_refinement_criterion` | 5 % of the real-gas p2 - p1 | Same rule as the `_vap` decks. |
| new block: `species.on = 1`, `species.eos = pele`, 53 gas species + `C12L` liquid, IC Y_O2 = 0.233, Y_N2 = 0.767 | | Required for chemistry. |
| `vaporization.vapor_species = NC12H26`, `liquid_species = C12L` | | Without these, the evaporated mass goes to the majority gas species (N2) and the chemistry never sees it. |
| `vaporization.Y_inf_local = 0` | | Keeps the `_vap` film model (constant Y_infinity = 0). The code default would be 1 once `vapor_species` is set. The premix family uses 1 because its carrier is not vapour-free. |
| `species.trace_rho = 1e-4` | | Required robustness for the pele EOS. In trace gas the mechanism closure gave gamma ~ 1.01 and 3-10 K (Nov 2026, this exact deck). |
| `temperature.phase_consistent = 1` | | Output T is the phase T (T, T_phase0, T_phase1). Diagnostic only: there is no conduction here. The `_vap` decks write the legacy T, so compare temperatures through the phase T. |
| `chem.on = 1`, `chem.backend = pele` | | The chemistry. |
| `chem.T_min = 600` | | Cost cut-off, not a calibration: at these pressures, stoichiometric fuel/air does not ignite within 1 ms even at 1014 K (Ms 3 stagnation T), against run times of 0.08-1.8 us. |
| `chem.alpha_min = 0.5` | | No reaction where gas is < half the cell (mixed-cell gas energy is unreliable). This is the Nov 2026 value, numerical rather than fitted. Flagged as an open question. |

Unchanged (identical to `_vap`): geometry, base grid, max_level, epsilon, interface IC, liquid SG EOS, surface
tension, Lv, Antoine p_sat, cp_vapor, W_vapor, W_gas, HLLC / minmod / SSP-RK3, CFL, BCs, eta/omega/grad u refinement,
`cutoff`, `small`, **stop_time and plot_dt** (frames line up in physical time with the `_vap` runs; t* differs slightly
because rho2 and u2 changed). The runs are inviscid with no conduction and no species diffusion, as in the study.

Not used because they do not apply to `chem.backend = pele`: `chem.oxidizer`, `chem.s`, `chem.order_fuel`,
`chem.order_ox`. Those parameters belong to the native one-step global law; with pele, O2 is simply a mechanism species.

## Post-shock states (gamma = 1.4 `_vap` / real-gas `_vap_chem`) and ignition times

The tau columns are Cantera constant-volume ignition delays for stoichiometric fuel/air, searched up to 1 ms.

| Ms | u_s [m/s] | T2 [K] | p2 [bar] | u2 [m/s] | T0 stag. [K] | t_end | tau_ign(T2, phi 1) | tau_ign(T0, phi 1) |
|---|---|---|---|---|---|---|---|---|
| 1.47 | 500.2 | 375 / 374 | 2.39 / 2.38 | 224 / 224 | 400 / 398 | 1800 ns | > 1 ms | > 1 ms |
| 2 | 680.6 | 486 / 483 | 4.56 / 4.56 | 425 / 427 | 576 / 571 | 781 ns | > 1 ms | > 1 ms |
| 3 | 1020.9 | 772 / 755 | 10.47 / 10.52 | 756 / 763 | 1056 / 1014 | 365 ns | > 1 ms | > 1 ms |
| 5 | 1701.5 | 1671 / 1535 | 29.38 / 29.98 | 1361 / 1395 | 2592 / 2311 | 178 ns | 2.64 us | 0.111 us |
| 7 | 2382.1 | 3016 / 2619 | 57.76 / 59.56 | 1945 / 2014 | 4897 / 4162 | 120 ns | 39 ns | 8.7 ns |
| 10 | 3402.9 | 5873 / 4829 | 118.0 / 122.8 | 2807 / 2932 | 9794 / beyond fits | 81 ns | no runaway (dissociation) | n/a |

Premix carrier (`_vap_chem_premix`): stoichiometric n-dodecane/air (Y_F 0.0628) at 400 K and 1 atm, dew point 361 K,
a1 = 381.8 m/s. The same u_s gives the local Mach numbers and states below:

| Ms (label) | Ms in mixture | T2 [K] | p2 [bar] | u2 [m/s] | T0 [K] | tau(T2) | tau(T0) |
|---|---|---|---|---|---|---|---|
| 1.47 | 1.31 | 467 | 1.85 | 180 | 482 | > 1 ms | > 1 ms |
| 2 | 1.78 | 572 | 3.56 | 404 | 642 | > 1 ms | > 1 ms |
| 3 | 2.67 | 817 | 8.26 | 765 | 1043 | > 1 ms | > 1 ms |
| 5 | 4.46 | 1500 | 23.5 | 1427 | 2199 | 4.0 us | 0.17 us |
| 7 | 6.24 | 2439 | 46.7 | 2067 | 3829 | 62 ns | 15 ns |
| 10 | 8.91 | 4336 | 96.1 | 3014 | beyond fits | 4.8 ns | n/a |

All numbers are in `chem_states.json` and `chem_params.txt`.

## What to expect (from the Nov 2026 runs and the table above)

- **Plain air, Ms 1.47 / 2 / 3: no reaction.** At Ms 1.47 and 2 the gas never reaches `chem.T_min`; at Ms 3,
  ignition takes > 1 ms against a 365 ns run. `_vap_chem` should match `_vap_pele` to round-off. This is a result,
  not a bug.
- **Plain air, Ms 5: ignition is unlikely within t* = 2.2 (178 ns).** In Nov the plain-air droplet never ignited:
  vapour phi < 0.001 at 22 ns (`bin/opt_validation/det1119`, `phys1119`). Even phi = 1 gas at the stagnation T needs
  ~110 ns, and the wake gas is far leaner. A non-ignition at Ms 5 is the expected outcome.
- **Plain air, Ms 7: the first case where wake ignition is plausible.** tau_ign is 9-39 ns, shorter than the 120 ns run,
  wherever the vapour reaches a burnable mixture fraction. Whether it does in 120 ns is exactly what the run shows.
- **Plain air, Ms 10: the shocked air itself dissociates.** With chemistry on, the shocked air relaxes from 4829 K to
  ~4170 K (Cantera UV equilibrium, Y_O 0.045, p -10 %). It does this in every shocked cell, so `_vap_chem` differs from
  `_vap_pele` even without fuel. Air also dissociates slightly at Ms 7 (2619 -> 2607 K). This is real chemistry, but
  T2 is above the 3500 K upper limit of the O2/H2O/CO2 NASA-7 fits (Pele extrapolates the polynomial to 6000 K, then
  continues linearly). Treat the Ms 10 thermo as qualitative. The gamma = 1.4 `_vap` deck at 5873 K is no better.
- **Premix (optional):** Nov found that a droplet in pre-vaporised phi = 1 dodecane/air at 400 K **did** ignite at
  Ms 5, in the wake at ~280-295 ns, burning to ~3150 K (the Cantera HP equilibrium). It did not ignite at Ms 4.5 by
  600 ns. Those runs went to 800 ns in a 1.3 mm domain. Here the domain and t_end are the study's (12.8 D x 8 D,
  178 ns at Ms 5), so expect **no ignition at Ms 5 within t_end**; the Nov ignition came after 280 ns.
  - At Ms 7 and 10, the whole shocked premixed region ignites within ~5-60 ns of the incident shock. That is an
    overdriven planar detonation (u_s > D_CJ ~ 1800 m/s) launched by the initial condition, not by the droplet.
  - The premix family therefore shows the most only if run longer, or in a longer domain (both changes from the
    study; see open questions).
- 2-D planar means a cylinder, not a sphere (the study is a "column" already). Hydro2 has no axisymmetric coordinate
  (`RADIAL` is a 1-D radial slab), so sphere results need 3-D (below).

## Solver capabilities checked (reported, not coded)

1. **No temperature, heat-release or species refinement tag.** `Hydro2::TagCellsForRefinement` tags only eta,
   `refine_box`, the embedded phi, vorticity, grad u, grad p (with `p_refinement_max_level`), and grad rho. The heat
   release is stored (`chem_heat`) but nothing tags on it.
   - The only available proxy is grad rho. `--flame-tag` sets `rho_refinement_criterion` to 5 % of the shock density
     jump, which catches the flame (density drops roughly with T) and the dense vapour cloud.
   - It is off by default because it changes the AMR relative to `_vap`.
   - The Nov caveat (the flame mostly on coarse levels) came from a 1.3 mm domain where refinement ended at x ~ 490 um.
     Here the whole wake is within 8.8 D of the column, where eta and grad p already refine.
2. **The film model's gas T does not use the mechanism thermo.** In `Hydro2.cpp` (film-evaporation block,
   ~line 5121) the model computes `Tg = (e_g - q_gas - pi0/rho_g) / eos0.cv`, where e_g is the pele sensible energy.
   - The film model therefore sees e_s/717.86 rather than the mechanism T. That is about +5 % at 1535 K and more in
     burnt gas.
   - It is also why `T_gas_max` is set from the flame T.
   - This is a solver limitation to fix later, not a deck issue.
3. **Thermo range:** dodecane_lu NASA-7 fits end at 3500 K (most species), 3000 K (aC3H5, nC3H7) and 5000 K (N2,
   NC12H26). This affects Ms 7 stagnation gas and all of Ms 10.

## Comparability: one binary, one commit

The `_vap` decks do not set four numerics switches whose defaults changed on 2026-11-24 (the "06 Cattaneo
configuration"):

| switch | before 2026-11-24 | after |
|---|---|---|
| `equalize_ic_pressure` | 0 | 1 |
| `relax.trace_pT` | 0 | 3 |
| `relax.opt8` | 0 (did not exist) | 1 |
| `face.two_pressure` | 0 (did not exist) | 1 |

The local `bin/hydro2-2d-g++-dod` (commit 41ce4411f-dirty, built 2026-11-19) runs with the old values; its metadata
shows `equalize_ic_pressure = 0` and `relax.trace_pT = 0`. A dodecane binary built from the current tree runs with the
new values.

So the vap and chem families are only comparable if both ran on binaries with the same defaults. Two ways to get that:

- Build `hydro2-2d-g++` and `hydro2-2d-g++-dod` from the same commit and rerun the vap/no-vap decks with it. The `-dod`
  binary also runs the non-species decks, so it can serve as the single binary for all three families.
- Or generate the chem decks with `--legacy-defaults`, if the existing INCLINE vap results came from a pre-11-24 build.

## Binary / build

`species.eos = pele` needs a build with the mechanism compiled in. The Slurm files call
`/home/ttryon/flames/bin/hydro2-2d-g++-dod`. On INCLINE (only the Fuego-generated `mechanism.H` / `mechanism.cpp` of
the mechanism are used; no SUNDIALS, no PelePhysics library):

```
cd /home/ttryon/flames
git clone https://github.com/AMReX-Combustion/PelePhysics.git ext/AMReX-Combustion/PelePhysics   # ext/ is git-ignored
git -C ext/AMReX-Combustion/PelePhysics checkout 10a59e5      # the revision used on blackbeauty
module purge; module load gnu9 mpich
make -j 16 POSTFIX=2d-g++-dod AMREX_TARGET=ext/AMReX-Codes/amrex/2d-g++-26.02 \
     HYDRO2_MECH=ext/AMReX-Combustion/PelePhysics/Mechanisms/dodecane_lu bin/hydro2-2d-g++-dod
```

- Use the `AMREX_TARGET` your INCLINE configure produced. A fresh POSTFIX gets its own `obj/obj-2d-g++-dod`, so the
  stale-dependency problem with header edits does not arise on a clean build.
- A binary without the mechanism aborts with "species.eos = pele needs a binary built with HYDRO2_MECH=...".
- 3-D: the same command with `POSTFIX=3d-g++-dod`, the 3d AMReX target, and `bin/hydro2-3d-g++-dod`.

## Slurm (TryonSlurmFiles/AIAA2027_Chem)

`RunFDC_<name>.sh`, one per deck, in the style of `RunFD_*` (compute-long, `module load gnu9 mpich`,
`srun --mpi=pmi2`, 128 tasks/node, stdout under `/mmfs1/home/ttryon/FLAMES_out/`).

- **N100: 2 nodes (256 ranks); N200: 4 nodes (512 ranks).** No job exceeds 4 nodes.
- Kick off everything with `RunFDC_submit_all.sh [chem|pele|premix|all]`. The default is the main family, submitted
  longest first.
- With `SERIAL=1`, each job waits for the previous one (afterany), so at most one job (<= 4 nodes) runs at a time.

**Cost estimate.** Each estimate is `make_fuel_decks.cost_hours(vap)` scaled as follows:

- x CHEM_FACTOR, measured on the same binary at Ms 5 N100 with 2 ranks (steps 3-12):
  - `_vap`: 0.41 s/step.
  - `_vap_pele`: 2.83 s/step (6.9x).
  - `_vap_chem`: 3.98 s/step (9.7x).
  - The generator uses 8x for pele and 12x for chem. Nov `port1118/c12full`, the same deck with species diffusion and
    frequent plots, gave 17x.
- x 1.5 where ignition is plausible within 10 run times (5x for premix: Nov burning cells cost ~10x).
- Scaled to 256/512 ranks with an extra 0.7 strong-scaling efficiency.
- The Slurm walltime is 2x the estimate, at least 8 h and capped at 100 h.

| Ms | `_vap_chem` N100 est / wall (2 nodes) | `_vap_chem` N200 est / wall (4 nodes) | `_vap_pele` N100 / N200 est |
|---|---|---|---|
| 1.47 | 28 h / 56 h | 105 h / 100 h (needs restarts, ~2-3 jobs) | 18 h / 70 h |
| 2 | 12 / 24 | 46 / 91 | 8 / 30 |
| 3 | 6 / 12 | 22 / 44 | 4 / 15 |
| 5 | 7 / 15 | 27 / 54 | 3 / 12 |
| 7 | 7 / 14 | 25 / 50 | 3 / 11 |
| 10 | 6 / 13 | 24 / 49 | 3 / 11 |

- **Main family:** ~65 h x 2 nodes + ~248 h x 4 nodes, about 1100 node-hours. Run serially on 4 nodes, that is about
  12 days.
- **Control:** about 670 node-hours.
- **Premix:** about 1.9x the main family at Ms >= 5.

These are estimates: the chemistry cost grows wherever the mixture burns. Every plot file carries a Checkpoint; to
continue after a timeout, add `restart=<output dir>/<NNNNN>cell` to the srun line.

## Smoke test (blackbeauty, 2026-12-22, 2 MPI ranks, `bin/hydro2-2d-g++-dod`)

Run directory: `bin/opt_validation/chem1222` (`run_smoke.sh`, `summary.txt`). Every run exited with rc = 0 and no
warnings or NaNs.

| run | deck | result |
|---|---|---|
| `vap`, `pele`, `chem` | Ms 5 N100 (`_vap` / `_vap_pele` / `_vap_chem`) | 12 steps each |
| `premix5_s4` | Ms 5 N100 `_vap_chem_premix` | 4 steps |
| `chem10_s4` | Ms 10 N100 `_vap_chem` | 4 steps |
| `chem147_s4` | Ms 1.47 N100 `_vap_chem` | 4 steps |

The post-shock gas in the `_vap_chem` plot file reads T = 1535.4 K, p = 2.9984e6 Pa, rho = 6.777 (the designed
real-gas state). The pre-shock gas reads 288.06 K and 101325 Pa. This only shows that the decks parse and step; no
physics was run.

## Going 3-D (spray studies, later; no 3-D decks written)

- **Build:** `bin/hydro2-3d-g++-dod` (above). The species/chem code is dimension-independent.
- **Single droplet (sphere):** a quarter domain with symmetry planes y = 0 and z = 0. Add `*.bc.type.zlo =
  REFLECT_EVEN` (momentum `REFLECT_EVEN REFLECT_EVEN REFLECT_ODD`) and a `geometry.prob_lo/hi` z-extent. The eta IC
  becomes `sqrt(x**2 + y**2 + z**2)`.
- **Spray / detonation formation:** many droplets in a periodic y-z cross-section, or a slab, plus a much longer x
  domain. Nov estimated ~3 mm to see the reaction front couple to the shock (`det1119` caveat).
- **Cost:** a 3-D domain of 8 D in z multiplies the cell count by roughly 200 x (refined fraction) at base D/dx 25.
  N100 3-D is roughly 100x the 2-D cost, so with 4 nodes, 3-D sprays need about D/dx 25-50, or the 2-D-measured cost
  per cell from `chem_params.txt` times the 3-D cell count.
- **Keep from this study:** the real-gas states (`chem_states.py`), `chem.T_min`, and `trace_rho`.

## Methane / JL4 (2026-12-24, N100 only)

User request: cut the matrix to N100, switch to methane and the PelePhysics `JL4` mechanism, and bring the node count
down to the level of the non-reacting AIAA2027 decks. The column is **liquid methane** at its 1 atm boiling point
(user choice). Files:

- `../AIAA2027/FuelDroplet`: `FLUIDS["methane"]` in `fluids.py` (NIST WebBook, Setzmann & Wagner 1991 EOS:
  `data/NIST_methane_sat_111.67-185K.tsv`, `data/NIST_methane_isobar_1atm_200-800K.tsv`). The `CH4_D10um_Ms*_N100`
  and `_vap` base decks come from `cases.py`. Re-running `make_fuel_decks.py` leaves every existing deck unchanged.
- `chem_states.py --fuel CH4` writes `chem_states_CH4.json` (JL4 thermo; post-shock states identical to the dodecane
  study, same air). The default run (dodecane) is unchanged.
- `make_ch4_decks.py` writes `input_CH4_D10um_Ms<M>_N100_vap_chem` / `_vap_pele` (`edit_deck()` of
  `make_chem_decks.py` plus the methane lines in `ch4_edits()`), the Slurm files `RunFDC_CH4_*`, and
  `RunFDC_submit_all_CH4.sh`.
- Binary: `bin/hydro2-2d-g++-jl4`
  (`make -j16 POSTFIX=2d-g++-jl4 AMREX_TARGET=... HYDRO2_MECH=ext/AMReX-Combustion/PelePhysics/Mechanisms/JL4 bin/hydro2-2d-g++-jl4`).

Liquid methane at 111.67 K: rho 422.35 kg/m3, c 1338 m/s, cv 2056 J/kg/K (SG gamma 3.337, pinf 2.265e8 Pa, exact at
1 atm and 111.67 K), Lv 510.8 kJ/kg, sigma 0.01292 N/m. Antoine fit 111.67-179 K, max error 0.29% in log10 p. The
vapour cp is the NIST 1 atm gas value at 300 K (2235.9 J/kg/K). The column starts at its boiling point
(p_sat = 1 atm), so it evaporates freely until the shock arrives, 0.0015 us later. The film model caps
X_s at 0.999. Post-shock p exceeds the methane critical pressure (46 bar) at Ms 7 (60 bar) and Ms 10 (123 bar). The
film model / p_sat are then outside their range, as they already are for dodecane (pc 18 bar) from Ms 5 up.

**JL4 ignition delay is wrong for this problem.** Constant-volume ignition delay of phi = 1 CH4/air (Cantera, search to
10 ms, `bin/opt_validation/ch4_1224`):

| state | T [K] | p [bar] | JL4 [us] | GRI-Mech 3.0 [us] | drm19 [us] |
|---|---|---|---|---|---|
| Ms 3, stagnation | 1014 | 10.5 | 8.1 | no ignition | no ignition |
| Ms 5, post-shock | 1535 | 30 | 0.038 | 46.4 | 59.5 |
| Ms 5, stagnation | 2311 | 30 | 0.0031 | 0.43 | 0.53 |
| Ms 7, post-shock | 2619 | 60 | 0.0011 | 0.090 | 0.106 |

JL4 (a global flame mechanism) ignites 85-1200 times too early. With GRI-Mech 3.0, nothing ignites within the run
times (Ms 5 stops at 0.13 us), except near the stagnation point at Ms 7-10. The JL4 decks are cheap and exercise the
whole reacting pipeline, but they do not answer "does it ignite". drm19 (21 species, 84 reactions, reduced from GRI
3.0) is within 5-28% of GRI-Mech 3.0 at the points above. It is the accurate option; its cost has not been measured.
`chem.T_min = 600 K` holds for JL4: no ignition within 10 ms at 600 K at 2.4-123 bar.

**Cost and layout.** Every job is 1 node with 64 ranks, as the regular N100 FuelDroplet jobs. `RunFDC_submit_all_CH4.sh`
puts the jobs in 4 dependency chains (`CHAINS=4`), so at most 4 nodes are in use. Measured per-step cost, Ms 5 N100,
2 ranks:

| deck | binary | s/step |
|---|---|---|
| CH4 `_vap` | Nov builds (`-port`, `-fuel`, ab04e45bd) | 0.78 |
| CH4 `_vap` | current tree (`-jl4`, `hydro2-2d-g++` 12-23, 988dea339 and later) | 3.07-3.2 |
| CH4 `_vap`, `relax.sch20 = 1` | current tree | 0.90 |
| CH4 `_vap_pele` | current tree | 3.48 (1.13 x vap) |
| CH4 `_vap_chem` | current tree | 3.94 (1.28 x vap) |
| CH4 `_vap_chem` | current tree, `relax.closure_newton = 1` (default since 2026-12-24) | 0.99 (2.46 with 0, same session) |
| CH4 `_vap_chem` | + `ghost.skip_stage_refill = 1` (set in the CH4 decks) | 0.80 (0.97 with 0, same session) |

C12 and CH4 `_vap` cost the same per step. JL4 adds only 13-28%. The current tree is ~6 x the cost of the Nov builds,
for two reasons, both from commit 988dea339 (2026-11-25, the 06 Cattaneo merge):
1. the default isentropic + mass-specific-heat relaxation closure (`relax.sch20 = 0`) runs a regula falsi in every
   cell. It averages 57 iterations per cell (never capped, always converged; instrumented copy in
   `bin/bisect1224/wt_head_count`): about 3.5 x per step;
2. the CFL is now summed over directions (`dt = cfl / sum_d (c + |u_d|)/dx_d`): dt 2.67e-11 vs 4.00e-11 at
   `cfl = 0.3`, i.e. 1.5 x more steps.
**Update 2026-12-24:** item 1 is fixed by `relax.closure_newton = 1`, now the default. It solves the same closure
equation by Newton's method with the analytic derivative, from the acoustic guess
sum(alpha_k p_k / rho_k c_k^2) / sum(alpha_k / rho_k c_k^2). It averages 1.36 evaluations per solve, never bisects, and
is 2.4 x faster per step on the chem deck. It agrees with 0 to round-off: the same size as changing 2 to 4 ranks on
the CH4 decks, 1e-12 on the Garrick shock tube, 3e-10 on 2D Laplace. `relax.closure_newton = 0` is bit-identical to
the old binary. Files: `bin/opt_validation/closure_fast1224/`.
Timeline, same session, one run at a time (Ms 5 N100, 2 ranks; `closure_fast1224/timeline/timeline.txt`):

| build | `_vap` s/step | `_vap_chem` s/step | dt [s] | `_vap` h per simulated us |
|---|---|---|---|---|
| Nov (ab04e45bd) | 0.432 | (no JL4 build) | 3.95e-11 | 3.0 |
| 12-24 morning, before the fix | 2.142 | 2.423 | 2.65e-11 | 22.4 |
| Newton, mixture-pressure guess | | 1.016 | 2.63e-11 | |
| Newton, acoustic guess + fast path | 0.536 | 0.985 | 2.65e-11 | 5.6 |
| + `ghost.skip_stage_refill = 1` (set in the CH4 decks) | 0.436 | 0.80 | 2.65e-11 | 4.6 |

**`ghost.skip_stage_refill = 1` (set in the CH4 `_vap_chem`/`_vap_pele` decks; solver default 0):** with SSP-RK3, AMReX calls the post-stage hook
and then the RHS on the same stage state, and both ran FillGhost4BC (relaxation + EOS rebuild). The RHS now skips the
second, so there are 4 fills per step instead of 6, and steps are 18% (chem) and 17% (vap) faster. `= 0` is
bit-identical to before. 1 vs 0: round-off on the constant-property decks and 2D Laplace. On the pele/JL4 decks
(T-dependent gamma, c_v), a few upstream-interface cells differ by eta <= 4.6e-8 at Ms 10. Garrick vs exact is
unchanged (rho / u / p L1 0.098 / 0.479 / 0.180 %). It is NOT round-off on Marmottant shell decks (the second fill
recomputes the viscous path-integrated jump and the shell rescale): FlowMarmottant/input_osc2d_unit, 200 steps, 1 vs
0: pressure 16 %, eta 6.5e-4. So the solver default is 0 (user, 2026-12-24). Files: `closure_fast1224/skiprefill/` (`default/` for the runs
after the switch).

The Slurm estimates were rescaled from these timings (factors on `cost_hours`: chem 2.9, pele 2.7; before that
3.5 / 3.2 and 7.6 / 6.7). Per job: chem 2.2-14.8 h, 31 h for all 6 chem jobs, ~17 h of wall time with 4 chains (Ms
1.47 plus the Ms 7 job chained behind it); pele 2.0-13.8 h.

Gate (2026-12-24): Ms 1.47, 5, 10, chem and pele, 30 steps on 2 ranks, rc 0, no NaN.

## Open questions for the user

0. Methane (2026-12-24): keep JL4 (cheap, wrong ignition delay) or switch the methane decks to drm19? The closure
   cost is fixed (`relax.closure_newton = 1`, 2026-12-24). Should the summed CFL (1.5 x more steps than Nov) be
   revisited?
1. Which binary produced the existing INCLINE no-vap / `_vap` results (pre- or post-2026-11-24 defaults)? This decides
   between rerunning vap with the `-dod` binary and generating with `--legacy-defaults`.
2. Should the `--flame-tag` grad-rho proxy be used for the chem family? It is the only flame tag available, and it
   changes the AMR relative to `_vap`.
3. Should t_end be extended (or the domain lengthened) for Ms 5 to 7, given that Nov ignition came at 280 ns and the
   study stops at t* = 2.2 (178 ns at Ms 5)? It is kept identical here for direct comparison.
4. Should the premix family run at all six Mach numbers, or only at Ms 5 (and 7)? At Ms 1.47-3 it cannot react, and at
   Ms 7-10 it is an IC-launched overdriven detonation.
5. Should transport be added later? A viscous / conducting / species-diffusion variant would follow the Nov
   `phys1119/in_phys` block (`gradu_from_velocity`, `visc_flux_form`, `visc_harmonic`, `thermal.conduction`,
   `thermal.k0/k1`, `species.diffusion`). That would also change the vap comparison, since the study is inviscid.
6. Should `chem.alpha_min = 0.5` (the Nov value, numerical) be kept, or should a sensitivity run (e.g. 0.05, matching
   `vaporization.alpha_min`) be done at Ms 7?
