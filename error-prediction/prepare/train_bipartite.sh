#!/bin/sh
#SBATCH -p crtai3
#SBATCH -N 1
#SBATCH --gpus-per-node=1

#conda activate /home/mshaka/anaconda3/envs/kt


#python error_preprocessing.py
#python preprocessing.py
#python path_extractor.py

python pebg.py
