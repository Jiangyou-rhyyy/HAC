from pathlib import Path

import yaml


SCRIPTS_DIR = Path(__file__).resolve().parent / "scripts"


def add_config_arguments(parser):
    parser.add_argument(
        "--cfg",
        required=True,
        help="Experiment name, training script, or custom YAML file",
    )
    parser.add_argument("--data-root", type=Path, help="Override the dataset root")
    parser.add_argument("--data-dir", type=Path, help="Override the H5 directory")
    parser.add_argument("--list-dir", type=Path, help="Override the H5 split directory")
    parser.add_argument("--gpu", type=int, help="CUDA device index. Use -1 for CPU.")


def read_settings(path):
    contents = path.read_text(encoding="utf-8-sig")
    if path.suffix == ".sh":
        _, start, contents = contents.partition(": <<'HAC_CONFIG'\n")
        contents, end, _ = contents.partition("\nHAC_CONFIG\n")
        if not start or not end:
            raise ValueError(f"Missing HAC_CONFIG block in {path}")
    settings = yaml.safe_load(contents)
    if not isinstance(settings, dict):
        raise ValueError(f"Expected a mapping of experiment settings in {path}")
    return settings


def load_config(cli):
    path = Path(cli.cfg)
    if not path.is_file() and path.parent == Path(".") and not path.suffix:
        path = SCRIPTS_DIR / f"train_{path.name}.sh"
    args = read_settings(SCRIPTS_DIR / "experiment_defaults.sh")
    args.update(read_settings(path))

    for key, value in {
        "root_path": cli.data_root,
        "data_dir": cli.data_dir,
        "list_dir": cli.list_dir,
        "gpu": cli.gpu,
    }.items():
        if value is not None:
            args[key] = value
    if not args.get("root_path"):
        raise ValueError(
            "Specify the dataset root using --data-root or root_path in the settings"
        )
    args["experiment"] = (
        path.stem.removeprefix("train_") if path.suffix == ".sh" else path.stem
    )
    return args


def select_device(gpu):
    import torch

    if gpu == -1:
        return torch.device("cpu")
    if not 0 <= gpu < torch.cuda.device_count():
        raise ValueError(f"CUDA device {gpu} is unavailable. Use --gpu -1 for CPU.")
    return torch.device(f"cuda:{gpu}")
