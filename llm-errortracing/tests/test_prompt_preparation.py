import os
import pandas as pd
import subprocess

def test_prompt_preparation_creates_output(tmp_path):
    # Run the migrated prompt_preparation.py against the sample dataset
    # Get repo root (two levels up from this test file)
    test_dir = os.path.dirname(os.path.abspath(__file__))
    adkt_exp_dir = os.path.dirname(os.path.dirname(test_dir))
    repo_root = os.path.dirname(adkt_exp_dir)
    
    env = os.environ.copy()
    env['PYTHONPATH'] = adkt_exp_dir

    cmd = [
        'python3',
        os.path.join(adkt_exp_dir, 'llm-errortracing', 'prompt_preparation.py'),
        '--dataset', 'Fall/439',
        '--assignment', '439',
        '--split', 'train_502.csv'
    ]

    res = subprocess.run(cmd, env=env, cwd=repo_root, capture_output=True, text=True)
    assert res.returncode == 0, f"Script failed: {res.stdout}\n{res.stderr}"

    # Look for the prompts CSV in the original dataset folder structure used by the script
    out_dir = os.path.join(repo_root, 'LLMs-ErrorTracing/src/../dataset/Fall/439/Error')
    files = [f for f in os.listdir(out_dir) if f.endswith('.csv') and 'prompts' in f]
    assert files, f"No prompts CSV found in {out_dir}"

    # Make sure the CSV has at least one row
    df = pd.read_csv(os.path.join(out_dir, files[0]))
    assert len(df) > 0
