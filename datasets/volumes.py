from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
from torch.utils.data import Dataset


def read_split(path):
    names = path.read_text(encoding="utf-8-sig").splitlines()
    cases = [name.strip() for name in names if name.strip()]
    if not cases:
        raise ValueError(f"Empty case list: {path}")
    if len(cases) != len(set(cases)):
        raise ValueError(f"Duplicate case in {path}")
    return cases


def case_paths(args, split):
    root = Path(args["root_path"])
    dataset = args["dataset"]
    is_train = split == "train"
    if dataset == "la":
        names = read_split(root / f"{split}.list")
        if is_train:
            names = names[: args["max_samples"]]
        paths = []
        for name in names:
            path = root / split / name / "image.nii.gz"
            if not path.is_file():
                path = root / name
            paths.append(path)
    else:
        list_dir = root / args["list_dir"]
        if dataset == "pancreas" and is_train:
            labeled = read_split(list_dir / "train_lab.txt")
            unlabeled = read_split(list_dir / "train_unlab.txt")
            if set(labeled) & set(unlabeled):
                raise ValueError("Pancreas labeled and unlabeled splits overlap")
            if len(labeled) != args["labeled_num"]:
                raise ValueError(
                    f"Expected {args['labeled_num']} labeled cases, found {len(labeled)} in "
                    f"{list_dir / 'train_lab.txt'}"
                )
            names = labeled + unlabeled
        else:
            names = read_split(list_dir / f"{split}.txt")
            if is_train:
                names = names[: args["max_samples"]]
        data_dir = root / args["data_dir"]
        paths = [
            data_dir / (name if name.endswith(".h5") else f"{name}.h5")
            for name in names
        ]

    if is_train and len(paths) != args["max_samples"]:
        raise ValueError(
            f"Expected {args['max_samples']} training cases, found {len(paths)}"
        )
    resolved_paths = set()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        resolved = path.resolve()
        if resolved in resolved_paths:
            raise ValueError(f"Duplicate case file in {split} split: {path}")
        resolved_paths.add(resolved)
    return paths


def read_volume(path, dataset, normalize, require_label=True):
    if dataset == "la":
        nii = nib.load(path)
        image = nii.get_fdata().astype(np.float32)
        label_path = path.with_name("label.nii.gz")
        if require_label or label_path.is_file():
            label = nib.load(label_path).get_fdata().astype(np.uint8)
        else:
            label = np.zeros(image.shape, dtype=np.uint8)
        affine = nii.affine
    else:
        with h5py.File(path) as case:
            image = case["image"][:].astype(np.float32)
            label = case["label"][:].astype(np.uint8)
        affine = np.eye(4)
    if normalize == "minmax":
        image = (image - image.min()) / (image.max() - image.min() + 1e-6)
    if dataset == "brats2019":
        label = (label > 0).astype(np.uint8)
    if image.ndim != 3 or image.shape != label.shape:
        raise ValueError(f"Expected same-shape 3D image and label in {path}")
    return image, label, affine


class TrainingVolumes(Dataset):
    def __init__(self, args, transform, shared_aug):
        self.paths = case_paths(args, "train")
        self.dataset = args["dataset"]
        self.normalize = args["normalize"]
        self.labeled_num = args["labeled_num"]
        self.transform = transform
        self.shared_aug = shared_aug

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image, label, _ = read_volume(
            self.paths[index],
            self.dataset,
            self.normalize,
            require_label=index < self.labeled_num,
        )
        with self.shared_aug.get_lock():
            magnitude, count, span = self.shared_aug[:]
        return self.transform(
            {"image": image, "label": label},
            a_mag=magnitude,
            a_num=count,
            a_span=span,
        )
