from common.util import load_yaml
import os

CONFIG_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'LLMs-ErrorTracing', 'src', 'config.yaml')


def main():
    cfg = load_yaml(CONFIG_PATH)
    if cfg is None:
        print('Config not found at', CONFIG_PATH)
        return
    print('Cold-start flag in model config:', cfg.get('model', {}).get('cold_start'))

if __name__ == '__main__':
    main()
