import argparse
import logging
import multiprocessing as mp
import random
from pathlib import Path

import numpy as np
import torch

from config import add_config_arguments, load_config, select_device
from trainer import train


def main():
    parser = argparse.ArgumentParser(
        description="Train HAC with a dataset-specific configuration"
    )
    add_config_arguments(parser)
    parser.add_argument(
        "--output-dir", type=Path, help="Directory for logs and model weights"
    )
    cli = parser.parse_args()
    args = load_config(cli)
    device = select_device(args["gpu"])
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.backends.cudnn.deterministic = bool(args["deterministic"])
    torch.backends.cudnn.benchmark = not args["deterministic"]
    if args["seed"] > 0:
        random.seed(args["seed"])
        np.random.seed(args["seed"])
        torch.manual_seed(args["seed"])
        if device.type == "cuda":
            torch.cuda.manual_seed(args["seed"])

    output = cli.output_dir or Path("runs") / args["experiment"]
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.FileHandler(output / "train.log", encoding="utf8"),
            logging.StreamHandler(),
        ],
    )
    logging.info("Configuration: %s", args)
    train(args, output, device)


if __name__ == "__main__":
    mp.freeze_support()
    main()
