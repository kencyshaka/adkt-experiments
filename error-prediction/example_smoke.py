from common.util import load_yaml
import os

CONFIG_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'Future_Error_Prediction', 'params.yaml')


def main():
    cfg = load_yaml(CONFIG_PATH)
    if cfg is None:
        print('Config not found at', CONFIG_PATH)
        return
    print('Loaded params keys:', list(cfg.keys()))

if __name__ == '__main__':
    main()
