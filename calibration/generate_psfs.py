import argparse
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--tombo_config", type=str, required=True)
    parser.add_argument("--calibration_config", type=str, required=True)

    args = parser.parse_args()
    tombo_config_path = Path(args.config)
    calibration_config_path = Path(args.config)

