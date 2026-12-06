import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from config import add_config_arguments, load_config, select_device
from datasets.volumes import case_paths, read_volume
from inference import measure, predict
from methods.fusion import fuse_students
from networks.vnet import build_vnet


def load_model(path, args, device):
    model = build_vnet(args["in_channels"], args["num_classes"]).to(device)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description="Evaluate HAC on the held-out split")
    add_config_arguments(parser)
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument(
        "--ckpt", type=Path, help="Evaluate one student or the teacher"
    )
    weights.add_argument(
        "--students",
        type=Path,
        nargs=2,
        metavar=("DPS", "AIS"),
        help="Fuse student 1 (DPS) and student 2 (AIS)",
    )
    parser.add_argument(
        "--save-dir", type=Path, help="Save predictions and per-case metrics"
    )
    parser.add_argument("--max-cases", type=int, help="Evaluate only the first N cases")
    cli = parser.parse_args()
    if cli.max_cases is not None and cli.max_cases < 1:
        parser.error("--max-cases must be positive")
    args = load_config(cli)
    device = select_device(args["gpu"])
    models = [load_model(path, args, device) for path in (cli.students or [cli.ckpt])]
    if cli.save_dir:
        cli.save_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in case_paths(args, args["test_split"])[: cli.max_cases]:
        image, label, affine = read_volume(path, args["dataset"], args["normalize"])
        prediction, score = predict(models[0], image, args)
        if cli.students:
            _, other_score = predict(models[1], image, args)
            prediction = fuse_students(
                score,
                other_score,
                args["fusion_filter"],
                args["fusion_weight"],
                args["dataset"],
            )
        case = path.parent.name if args["dataset"] == "la" else path.stem
        rows.append({"case": case, **measure(prediction == 1, label == 1)})
        if cli.save_dir:
            nib.save(
                nib.Nifti1Image(prediction, affine), cli.save_dir / f"{case}.nii.gz"
            )

    summary = {"num_cases": len(rows)}
    for name in ("dice", "jaccard", "hd95", "asd"):
        values = [row[name] for row in rows if row[name] is not None]
        summary[name] = float(np.mean(values)) if values else None
    print(json.dumps(summary, indent=2))
    if cli.save_dir:
        (cli.save_dir / "metrics.json").write_text(
            json.dumps({"summary": summary, "cases": rows}, indent=2) + "\n",
            encoding="utf8",
        )


if __name__ == "__main__":
    main()
