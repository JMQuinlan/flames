# FlowSonoporation: sonoporation diagnostics (S1, 2026-12-16)

`sonopor.on = 1` adds plot and log diagnostics at a target surface. The code is in
`src/Integrator/Hydro2_Sonoporation.H`, and `Hydro2::ComputeSonoporation` / `SonoporationLog` are at the end of `Hydro2.cpp`.

The diagnostics are one-way: they never write a solution field. With the feature off, the solution is bit-identical to the
unmodified build. With it on, every pre-existing plot field is bit-identical as well (verified with fcompare).

## Inputs (defaults)

| key | default | meaning |
|---|---|---|
| `sonopor.on` | 0 | 1 = diagnostics on |
| `sonopor.target` | phase0 | `phase0` (f = eta), `phase1` (1 - eta), `species` (+ `sonopor.species = name`), `solid` (embedded solid.*, 1 - phi), `wall` (domain face) |
| `sonopor.wall` | ylo | domain face for `target = wall` |
| `sonopor.band_lo / band_hi` | 0.1 / 0.9 | diffuse surface band, band_lo <= f <= band_hi |
| `sonopor.normal` | 1 | 1 = 1-2-1 smoothed gradient normal, 0 = central |
| `sonopor.wall_stencil` | 1 | sharp walls: 1 = the solver's own face gradient (u1 - uw)/h1, 2 = one-sided 2nd order |
| `sonopor.kin_fmin` | 0.5 | kinematic stretch only where f >= this |
| `sonopor.R_cell` | 10e-6 | cell radius R in tau_mem = mu G R (Marmottant & Hilgenfeldt 2003) |
| `sonopor.K_A` | 0.24 | membrane area expansion modulus [N/m] (ibid.) |
| `sonopor.areal_strain_crit` | 0.03 | lysis areal strain (ibid.; Lokhandwalla & Sturtevant 2001) |
| `sonopor.shear_crit` | -1 | [Pa]. If <= 0, Helfield 2016 eq. 1 is used: 37.4 kPa N^-0.47 f[MHz]^1.195, with N = `sonopor.cycles` and f = `sonopor.freq` [Hz] |
| `sonopor.t_start` | 0 | the running maxima and flags start at this time |
| `sonopor.include_elastic` | 0 | 1 = add the elastic deviator S to the traction |
| `sonopor.areal_volumetric` | 1 | 1 = J = rho0/rho_s in da/dA; 0 = isochoric part only |
| `sonopor.log_int` | 1 | write the log every this many coarse steps |

The plot field `sonopor_*` has these components:

- `surf`: surface measure in the cell.
- `shear`, `shear_max`: tangential traction |t_t| and its running maximum.
- `tn`, `tn_max`, `tn_min`: n.sigma.n, with sigma = -p I + tau.
- `G`: rate of strain.
- `tension`: mu G R.
- `dAA_hyd`, `dAA_hyd_max`: hydrodynamic areal strain, tension / K_A.
- `dAA_kin`, `dAA_kin_max`: kinematic areal strain, da/dA - 1, where da/dA = J^(2/3) / sqrt(n . Gt^-1 . n).
- `flag`: bits 1 = shear, 2 = dAA_hyd, 4 = dAA_kin, 8 = surface visited, 16 = kinematic value set.
- `t_shear`, `t_hyd`, `t_kin`: time of first exceedance (-1 = never).

The log is `<plot_file>_sonopor.dat`, one row per step. It holds the global maxima and the surface measure that is
exceeding a threshold now, and the measure that has ever exceeded it.

## Tests

- `input_S1a_StokesII_N{4,8,16}[_wall]` (from `reference/gen_S1a.py`): Stokes' second problem with an oscillating sharp
  solid wall, or with an oscillating domain face (`_wall`). Two identical waters meet at y = delta/2 (target phase1).
  Check with `reference/check_S1a.py <solid_run> <phase1_run> N`.
- `input_S1b_PreStretch`, `input_S1b_PreStretch_Species`: a uniformly pre-stretched elastic disc. Phase target and species
  target. Check with `reference/check_S1b.py <run> a b g c [--field Y_tissue]`.
- `input_S1c_A<amp>_r16[_nobubble]` (from `reference/gen_S1c.py`): a driven coated bubble at a no-slip wall, 2D planar,
  1.25 MHz. Analyse with `reference/check_S1c.py`.

Results, runs and plots are in `bin/opt_validation/tissue1216/S1/`.

## Results (2026-12-16; full numbers in `bin/opt_validation/tissue1216/S1/*/S1*_summary.txt`)

- **Bit identity.** `fcompare` on `osc2d_unit` (Marmottant, AMR, 2 levels), `1D_SlabVibration` (elastic) and `1D_Stokes`
  (embedded solid), comparing the base build with the new build, both off and on: every common field agrees. The
  `input_S1b_PreStretch` case C (elastic, with a surface) also agrees between on and off.
- **S1-a**, at 8 cells per delta:
  - Sharp-wall running max is +0.08 % from the reference (+0.15 % for the domain wall).
  - The wall time series is within 0.33 % for t f >= 0.5. The first steps are 3 % off, because the solver's impulsive
    start is under-resolved.
  - The diffuse interface band is within 0.06-0.07 % at N = 8, and 0.2-0.3 % at N = 4.
  - `wall_stencil = 2` reads +4 % (the solver's near-wall error), so it is not the default.
- **S1-b.** Given the band normal, dA/A matches Nanson to round-off. Against the geometric normal (64^2, eps = 1.5 dx),
  the per-cell error is 1-2.5 % of max|dA/A|, and max dA/A is within 0.1 %. The species target gives the same result.
- **S1-c** (2D cylinder bubble, NSCBC4 drive, 2 cycles):
  - Diagnosed max wall shear is 0.47 / 0.97 / 2.05 / 3.61 kPa at drives 0.05 / 0.10 / 0.21 / 0.38 MPa. Helfield's
    estimate, using the simulated eps, gives 0.72-1.06 of these values.
  - The Helfield N = 10 threshold (16.5 kPa) is never reached.
  - dA/A_hyd >= 0.03 is first reached at a drive of 0.21 MPa.
  - With the bubble present, the NSCBC4 face pressure does not follow the drive: the wall pressure range is only about
    0.1-0.25 of the drive.
  - A Dirichlet-pressure drive (`pdir`) imposes the pressure, but the interface breaks into speckle after about 0.3 us
    (runs `p_A*`, not used).
  - The liquid pressure is floored at p ~ 0, so the rarefaction half of drives above p_inf is lost.
