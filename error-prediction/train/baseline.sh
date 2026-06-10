#!/bin/sh
#SBATCH -p crtai3
#SBATCH -N 1

python two_step_prediction.py
#python error_classifier.py
#python combined_evaluation.py
#python baseline.py
