"""Smoke harness for llm-errortracing package.
This small script will load the original config and print key settings.
"""
from common.util import load_config, get_hf_token
import os

CONFIG_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'LLMs-ErrorTracing', 'src', 'config.yaml')


def main():
    cfg = load_config(CONFIG_PATH)
    if cfg is None:
        print('Config not found at', CONFIG_PATH)
        return
    print('Loaded config overview:')
    print(cfg.overview)
    print('HF token present in env:', bool(get_hf_token()))


if __name__ == '__main__':
    main()
