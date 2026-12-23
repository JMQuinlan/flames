#!/bin/bash
# usage: t4_run.sh BIN TAG NP G PB NX [extra...] -- large-amplitude bubble release in tissue (3D radial slab, 1D spherical)
# R0 10 um, released from rest at p_b = PB, tissue rho 1060 c 1580, no viscosity; x in [0, NX um] dx 1 um, rigid wall at xhi
BIN=$1; TAG=$2; NP=$3; G=$4; PB=$5; NX=$6; shift 6; LAW=1   # [2026-12-23] neo-Hookean only (law 0 is not a tissue law)
O=/home/ttryon/Desktop/flames/bin/opt_validation/tissue_nh1223/T4/$TAG; mkdir -p $O
D=/home/ttryon/Desktop/flames/tests/FlowTissue/input_T1c_BubbleTissue_Radial3D; cp $D $O/input; cd $O; t0=$(date +%s)
mpirun --bind-to none --oversubscribe -np $NP $BIN $D plot_file=$O/plt \
   nghost=2 amr.n_cell="$NX 2 2" amr.blocking_factor=2 amr.max_grid_size=250 geometry.prob_hi="${NX}.0e-6 2.0e-6 2.0e-6" \
   momentum.bc.type.xhi="REFLECT_ODD REFLECT_EVEN REFLECT_EVEN" density.bc.type.xhi=REFLECT_EVEN energy.bc.type.xhi=REFLECT_EVEN cfl=0.8 \
   eta.ic.expression.constant.epsilon=1.0e-6 stop_time=2.5e-6 Limiter.type=muscl2 \
   pressure0.ic.expression.constant.p_b=$PB pressure1.ic.expression.constant.p_b=$PB \
   elastic.law=$LAW elastic.mu0=$G mu0=0 "$@" > $O/log 2>&1 < /dev/null
echo "$TAG rc=$? wall=$(( $(date +%s) - t0 ))s args: law=$LAW G=$G PB=$PB NX=$NX $@" | tee -a $O/log
