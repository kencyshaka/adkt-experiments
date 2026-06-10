"""Shared data loading utilities for A-DKT experiments.

This module provides lightweight dataset loaders and utilities that can be reused across experiment packages.
"""

import os
import pandas as pd


def load_csv_safe(path, description=""):
    """Load a CSV file safely; return None if not found and print a warning."""
    if not os.path.exists(path):
        print(f"Warning: {description} CSV not found at {path}")
        return None
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"Error loading {description} CSV from {path}: {e}")
        return None


def load_dataset_csvs(dataset_root, season, assignment_id, required_files=None):
    """Load all standard dataset CSVs for a given season and assignment.

    Args:
        dataset_root: path to dataset folder (e.g., 'LLMs-ErrorTracing/dataset')
        season: season name (e.g., 'Fall')
        assignment_id: assignment ID (e.g., 439)
        required_files: list of file keys to load; if None, loads defaults

    Returns:
        dict with keys like 'code', 'question', 'error', 'main', 'subject', 'solution'
    """
    if required_files is None:
        required_files = ['code', 'question', 'error', 'main', 'subject', 'solution']

    paths = {
        'code': os.path.join(dataset_root, f'{season}/CodeStates.csv'),
        'question': os.path.join(dataset_root, 'prompt_concept.csv'),
        'error': os.path.join(dataset_root, f'{season}/{assignment_id}/error_indices.csv'),
        'main': os.path.join(dataset_root, f'{season}/MainTable.csv'),
        'subject': os.path.join(dataset_root, f'{season}/Subject.csv'),
        'solution': os.path.join(dataset_root, 'model_solutions.csv'),
    }

    result = {}
    for key in required_files:
        if key in paths:
            result[key] = load_csv_safe(paths[key], f"{key.title()} dataset")
        else:
            print(f"Warning: Unknown dataset key '{key}'")

    return result


def ensure_output_dir(base_path, season, assignment_id, category='Error'):
    """Create and return path to output directory for a given category."""
    output_dir = os.path.join(base_path, season, assignment_id, category)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir
