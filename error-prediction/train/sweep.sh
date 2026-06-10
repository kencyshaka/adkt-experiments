#!/bin/sh
#SBATCH -p crtai3
#SBATCH -N 1
#SBATCH --gpus-per-node=1

python sweep_run.py
