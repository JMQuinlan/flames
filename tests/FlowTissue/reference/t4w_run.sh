#!/bin/bash
# usage: t4w_run.sh BIN TAG NP G RT0 [extra]  -- T4 with a WATER SHELL (species, same EOS/rho as tissue) to r = RT0
BIN=$1; TAG=$2; NP=$3; G=$4; RT=$5; shift 5; LAW=1   # [2026-12-23] neo-Hookean only (law 0 is not a tissue law)
O=/home/ttryon/Desktop/flames/bin/opt_validation/tissue_nh1223/T4/$TAG; mkdir -p $O
D=/home/ttryon/Desktop/flames/tests/FlowTissue/input_T4w_BubbleWaterShellTissue_Radial3D; cp $D $O/input; cd $O; t0=$(date +%s)
mpirun --bind-to none --oversubscribe -np $NP $BIN $D plot_file=$O/plt \
   nghost=2 amr.n_cell="2000 2 2" amr.blocking_factor=2 amr.max_grid_size=250 geometry.prob_hi="2000.0e-6 2.0e-6 2.0e-6" \
   momentum.bc.type.xhi="REFLECT_ODD REFLECT_EVEN REFLECT_EVEN" density.bc.type.xhi=REFLECT_EVEN energy.bc.type.xhi=REFLECT_EVEN cfl=0.8 \
   eta.ic.expression.constant.epsilon=1.0e-6 stop_time=2.5e-6 Limiter.type=muscl2 \
   pressure0.ic.expression.constant.p_b=1e6 pressure1.ic.expression.constant.p_b=1e6 \
   species.ic.expression.constant.Rt=$RT \
   elastic.species.mu="$G 0.0" mu0=0 elastic.law=$LAW elastic.mu0=$G "$@" > $O/log 2>&1 < /dev/null
echo "$TAG rc=$? wall=$(( $(date +%s) - t0 ))s args: law=$LAW G=$G PB=1e6 NX=2000 Rt0=$RT $@" | tee -a $O/log
