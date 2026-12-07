import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pretrain.pre_training import run_training


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--conf", required=True)
    parser.add_argument("-s", "--start_model", required=True)
    args = parser.parse_args()
    with open(args.conf, encoding="utf-8") as file:
        run_training(json.load(file), args.start_model)


if __name__ == "__main__":
    main()
