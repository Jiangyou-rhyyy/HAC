import argparse
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
from scipy import ndimage


def require_simpleitk():
    try:
        import SimpleITK as sitk
    except ImportError as exc:
        raise ImportError(
            "SimpleITK is required to read Pancreas DICOM series. "
            "Please install it first, e.g. pip install SimpleITK"
        ) from exc
    return sitk


def normalize(data):

    data = data.astype(np.float32)
    data_min = float(data.min())
    data_max = float(data.max())

    if data_max - data_min < 1e-8:
        return np.zeros_like(data, dtype=np.float32)

    data = (data - data_min) / (data_max - data_min)
    return data.astype(np.float32)


def save_to_h5(image, label, filename):

    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(filename, "w") as hf:
        hf.create_dataset("image", data=image.astype(np.float32), compression="gzip")
        hf.create_dataset("label", data=label.astype(np.uint8), compression="gzip")


def read_dicom_series(case_folder):

    sitk = require_simpleitk()
    case_folder = Path(case_folder)

    reader = sitk.ImageSeriesReader()

    best_files = []

    search_dirs = [case_folder] + [p for p in case_folder.rglob("*") if p.is_dir()]

    for folder in search_dirs:
        try:
            series_ids = reader.GetGDCMSeriesIDs(str(folder))
        except Exception:
            continue

        if not series_ids:
            continue

        for series_id in series_ids:
            try:
                files = list(reader.GetGDCMSeriesFileNames(str(folder), series_id))
            except Exception:
                continue

            if len(files) > len(best_files):
                best_files = files

    if not best_files:
        raise FileNotFoundError(f"No DICOM series found under {case_folder}")

    reader.SetFileNames(best_files)
    image_itk = reader.Execute()

    image = sitk.GetArrayFromImage(image_itk).astype(np.float32)

    image = np.transpose(image, (2, 1, 0))

    spacing = tuple(float(v) for v in image_itk.GetSpacing())

    return image, spacing


def read_label(label_path):

    label = nib.load(str(label_path)).get_fdata()
    label = (label > 0).astype(np.uint8)
    return label


def resize_mask_to_image(mask, image_shape):

    if tuple(mask.shape) == tuple(image_shape):
        return (mask > 0).astype(np.uint8)

    zoom = [image_shape[i] / mask.shape[i] for i in range(3)]
    mask = ndimage.zoom(mask, zoom=zoom, order=0)
    mask = (mask > 0).astype(np.uint8)
    return mask


def resample_volume(volume, spacing, target_spacing=(1.0, 1.0, 1.0), is_mask=False):

    zoom = [spacing[i] / target_spacing[i] for i in range(3)]
    order = 0 if is_mask else 1

    resampled = ndimage.zoom(volume, zoom=zoom, order=order)

    if is_mask:
        resampled = (resampled > 0).astype(np.uint8)
    else:
        resampled = resampled.astype(np.float32)

    return resampled


def get_bbox_3d(mask):

    pos = np.where(mask > 0)

    if len(pos[0]) == 0:
        raise ValueError("Mask is empty, cannot get pancreas bbox.")

    bbox = []
    for axis in range(3):
        bbox.append([int(pos[axis].min()), int(pos[axis].max()) + 1])

    return bbox


def expand_bbox(
    image_shape, bbox, expand_size=(25, 25, 25), min_crop_size=(96, 96, 96)
):

    out_bbox = []

    for axis in range(3):
        start, end = bbox[axis]

        start -= int(expand_size[axis])
        end += int(expand_size[axis])

        cur_size = end - start

        if cur_size < min_crop_size[axis]:
            extra = min_crop_size[axis] - cur_size
            start -= extra // 2
            end += extra - extra // 2

        if start < 0:
            end -= start
            start = 0

        if end > image_shape[axis]:
            start -= end - image_shape[axis]
            end = image_shape[axis]

        start = max(start, 0)
        end = min(end, image_shape[axis])

        out_bbox.append([int(start), int(end)])

    return out_bbox


def crop_volume(volume, bbox, min_crop_size=(96, 96, 96), pad_value=0):

    cropped = volume[
        bbox[0][0] : bbox[0][1],
        bbox[1][0] : bbox[1][1],
        bbox[2][0] : bbox[2][1],
    ]

    pad_width = []
    for axis in range(3):
        need = max(int(min_crop_size[axis]) - cropped.shape[axis], 0)
        left = need // 2
        right = need - left
        pad_width.append((left, right))

    if any(left > 0 or right > 0 for left, right in pad_width):
        cropped = np.pad(
            cropped,
            pad_width=pad_width,
            mode="constant",
            constant_values=pad_value,
        )

    return cropped


def collect_case_ids(list_dir):

    list_dir = Path(list_dir)
    case_ids = set()

    for name in ("train_lab.txt", "train_unlab.txt", "test.txt"):
        list_path = list_dir / name

        if not list_path.exists():
            print(f"[warning] list file not found: {list_path}")
            continue

        with open(list_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()

                if not line:
                    continue

                case_id = Path(line).stem
                case_ids.add(case_id)

    return sorted(case_ids)


def find_label_path(label_root, numeric_id):

    label_root = Path(label_root)

    candidates = [
        label_root / f"label{numeric_id:04d}.nii.gz",
        label_root / f"label{numeric_id:04d}.nii",
    ]

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        f"Missing label file for case {numeric_id:04d}. Tried: "
        + ", ".join(str(p) for p in candidates)
    )


def process_case(
    case_id,
    image_root,
    label_root,
    save_to,
    overwrite=False,
    allow_mask_resize=False,
    target_spacing=(1.0, 1.0, 1.0),
    ct_lower=-125.0,
    ct_upper=275.0,
    expand_size=(25, 25, 25),
    min_crop_size=(96, 96, 96),
):

    numeric_id = int(case_id)

    case_folder = Path(image_root) / f"PANCREAS_{numeric_id:04d}"
    label_path = find_label_path(label_root, numeric_id)
    out_path = Path(save_to) / f"{numeric_id:04d}.h5"

    if out_path.exists() and not overwrite:
        print(f"[skip] {out_path}")
        return

    if not case_folder.is_dir():
        raise FileNotFoundError(f"Missing DICOM folder: {case_folder}")

    image, spacing = read_dicom_series(case_folder)
    label = read_label(label_path)

    if tuple(image.shape) != tuple(label.shape):
        if not allow_mask_resize:
            raise ValueError(
                f"Image/label shape mismatch for case {numeric_id:04d}: "
                f"image={image.shape}, label={label.shape}. "
                "This may indicate orientation/alignment issues. "
                "If you have visually confirmed they are aligned, rerun with --allow_mask_resize."
            )

        print(
            f"  [warning] resizing label from {label.shape} to {image.shape}. "
            "Please make sure image and label are aligned."
        )
        label = resize_mask_to_image(label, image.shape)

    image_resampled = resample_volume(
        image,
        spacing=spacing,
        target_spacing=target_spacing,
        is_mask=False,
    )

    label_resampled = resample_volume(
        label,
        spacing=spacing,
        target_spacing=target_spacing,
        is_mask=True,
    )

    image_resampled = np.clip(image_resampled, ct_lower, ct_upper)
    image_resampled = normalize(image_resampled)

    if label_resampled.sum() == 0:
        raise ValueError(f"Empty label after resampling for case {numeric_id:04d}")

    bbox = get_bbox_3d(label_resampled)

    bbox = expand_bbox(
        image_shape=image_resampled.shape,
        bbox=bbox,
        expand_size=expand_size,
        min_crop_size=min_crop_size,
    )

    image_cropped = crop_volume(
        image_resampled,
        bbox=bbox,
        min_crop_size=min_crop_size,
        pad_value=0,
    )

    label_cropped = crop_volume(
        label_resampled,
        bbox=bbox,
        min_crop_size=min_crop_size,
        pad_value=0,
    )

    label_cropped = (label_cropped > 0).astype(np.uint8)
    image_cropped = image_cropped.astype(np.float32)

    assert image_cropped.shape == label_cropped.shape, (
        f"Shape mismatch after crop for case {numeric_id:04d}: "
        f"image={image_cropped.shape}, label={label_cropped.shape}"
    )

    assert image_cropped.ndim == 3
    assert label_cropped.ndim == 3

    for axis in range(3):
        assert image_cropped.shape[axis] >= min_crop_size[axis], (
            f"Crop size too small for case {numeric_id:04d}: "
            f"shape={image_cropped.shape}, min_crop_size={min_crop_size}"
        )

    if label_cropped.sum() == 0:
        raise ValueError(f"Empty label after crop for case {numeric_id:04d}")

    if image_cropped.min() < -1e-5 or image_cropped.max() > 1.0 + 1e-5:
        raise ValueError(
            f"Image not normalized to [0, 1] for case {numeric_id:04d}: "
            f"min={float(image_cropped.min())}, max={float(image_cropped.max())}"
        )

    save_to_h5(image_cropped, label_cropped, out_path)
    print(f"Saved {out_path}")


def generate_h5_data(
    root_path,
    save_path=None,
    split_path=None,
    overwrite=False,
    allow_mask_resize=False,
):

    root = Path(root_path)

    image_root = root / "Pancreas-CT" / "Pancreas-CT"
    label_root = root / "Pancreas-CT-Label" / "Pancreas-CT-Label"
    list_dir = Path(split_path) if split_path else root / "data_lists" / "pancreas"

    save_to = Path(save_path) if save_path is not None else root / "data"
    save_to.mkdir(parents=True, exist_ok=True)

    if not image_root.exists():
        raise FileNotFoundError(f"image_root not found: {image_root}")

    if not label_root.exists():
        raise FileNotFoundError(f"label_root not found: {label_root}")

    if not list_dir.exists():
        raise FileNotFoundError(f"list_dir not found: {list_dir}")

    case_ids = collect_case_ids(list_dir)

    if not case_ids:
        raise FileNotFoundError(f"No case ids found in {list_dir}")

    print(f"Preparing {len(case_ids)} cases in {save_to}")

    for case_id in case_ids:
        process_case(
            case_id=case_id,
            image_root=image_root,
            label_root=label_root,
            save_to=save_to,
            overwrite=overwrite,
            allow_mask_resize=allow_mask_resize,
        )

    print("\nAll cases have been processed.")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root_path",
        type=str,
        required=True,
        help="Path containing Pancreas-CT, Pancreas-CT-Label, and data_lists.",
    )

    parser.add_argument(
        "--save_path",
        type=str,
        default=None,
        help="Output h5 directory. Default: <root_path>/data",
    )

    parser.add_argument(
        "--list-dir",
        type=Path,
        help="Directory containing train_lab.txt, train_unlab.txt and test.txt.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing h5 files.",
    )

    parser.add_argument(
        "--allow_mask_resize",
        action="store_true",
        help=(
            "Allow resizing label to image shape when their shapes mismatch. "
            "Default is False because silent resizing may hide alignment problems."
        ),
    )

    args = parser.parse_args()

    generate_h5_data(
        root_path=args.root_path,
        save_path=args.save_path,
        split_path=args.list_dir,
        overwrite=args.overwrite,
        allow_mask_resize=args.allow_mask_resize,
    )


if __name__ == "__main__":
    main()
