#!/bin/sh
#SBATCH -p crtai3
#SBATCH -N 1
#SBATCH --gpus-per-node=1

#source activate  /home/mshaka/anaconda3/envs/kt

#python preprocessing_error.py
python preprocessing.py 
python path_extractor.py 
