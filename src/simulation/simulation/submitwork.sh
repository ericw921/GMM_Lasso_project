#!/bin/bash
#SBATCH -N 1
#SBATCH -n 24
#SBATCH --job-name=Matlab_Sim
#SBATCH --output=matlab_sim_output_%j.txt
cd /share/user/202299000181/wang
/share/app/matlab/R2022b/bin/matlab - nodisplay -nosplash -r "run('par_simulation.m');exit;"