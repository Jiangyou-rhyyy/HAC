import math

import numpy as np
import torch
import torch.nn.functional as F
from medpy.metric import binary

from datasets.volumes import case_paths, read_volume


def sliding_window(
    model,
    image,
    stride_xy,
    stride_z,
    patch_size,
    num_classes=2,
):

    device = next(model.parameters()).device
    w, h, d = image.shape

    add_pad = False

    if w < patch_size[0]:
        w_pad = patch_size[0] - w
        add_pad = True
    else:
        w_pad = 0

    if h < patch_size[1]:
        h_pad = patch_size[1] - h
        add_pad = True
    else:
        h_pad = 0

    if d < patch_size[2]:
        d_pad = patch_size[2] - d
        add_pad = True
    else:
        d_pad = 0

    wl_pad, wr_pad = w_pad // 2, w_pad - w_pad // 2
    hl_pad, hr_pad = h_pad // 2, h_pad - h_pad // 2
    dl_pad, dr_pad = d_pad // 2, d_pad - d_pad // 2

    if add_pad:
        image = np.pad(
            image,
            [(wl_pad, wr_pad), (hl_pad, hr_pad), (dl_pad, dr_pad)],
            mode="constant",
            constant_values=0,
        )

    ww, hh, dd = image.shape

    sx = math.ceil((ww - patch_size[0]) / stride_xy) + 1
    sy = math.ceil((hh - patch_size[1]) / stride_xy) + 1
    sz = math.ceil((dd - patch_size[2]) / stride_z) + 1

    score_map = np.zeros((num_classes,) + image.shape).astype(np.float32)
    cnt = np.zeros(image.shape).astype(np.float32)

    for x in range(sx):
        xs = min(stride_xy * x, ww - patch_size[0])

        for y in range(sy):
            ys = min(stride_xy * y, hh - patch_size[1])

            for z in range(sz):
                zs = min(stride_z * z, dd - patch_size[2])

                test_patch = image[
                    xs : xs + patch_size[0],
                    ys : ys + patch_size[1],
                    zs : zs + patch_size[2],
                ]

                test_patch = np.expand_dims(
                    np.expand_dims(test_patch, axis=0),
                    axis=0,
                ).astype(np.float32)

                test_patch = torch.from_numpy(test_patch).to(device)

                with torch.no_grad():
                    output = model(test_patch)

                    if isinstance(output, tuple):
                        output = output[0]

                    prob = F.softmax(output, dim=1)

                prob = prob.cpu().numpy()[0]

                score_map[
                    :,
                    xs : xs + patch_size[0],
                    ys : ys + patch_size[1],
                    zs : zs + patch_size[2],
                ] += prob

                cnt[
                    xs : xs + patch_size[0],
                    ys : ys + patch_size[1],
                    zs : zs + patch_size[2],
                ] += 1

    score_map = score_map / np.expand_dims(cnt, axis=0)

    label_map = np.argmax(score_map, axis=0).astype(np.uint8)

    if add_pad:
        label_map = label_map[
            wl_pad : wl_pad + w,
            hl_pad : hl_pad + h,
            dl_pad : dl_pad + d,
        ]

        score_map = score_map[
            :,
            wl_pad : wl_pad + w,
            hl_pad : hl_pad + h,
            dl_pad : dl_pad + d,
        ]

    return label_map, score_map


def dice_score(prediction, label):
    if not label.any() or not prediction.any():
        return 0.0
    return float(binary.dc(prediction, label))


def measure(prediction, label, connectivity=1):
    if not label.any() or not prediction.any():
        return {"dice": 0.0, "jaccard": 0.0, "hd95": None, "asd": None}
    return {
        "dice": dice_score(prediction, label),
        "jaccard": float(binary.jc(prediction, label)),
        "hd95": float(binary.hd95(prediction, label, connectivity=connectivity)),
        "asd": float(binary.assd(prediction, label, connectivity=connectivity)),
    }


def predict(model, image, args):
    stride_xy, _, stride_z = args["test_stride"]
    return sliding_window(
        model, image, stride_xy, stride_z, args["patch_size"], args["num_classes"]
    )


def validate(models, args):
    scores = [[] for _ in models]
    for path in case_paths(args, args["validation_split"]):
        image, label, _ = read_volume(path, args["dataset"], args["normalize"])
        for model, values in zip(models, scores):
            prediction, _ = predict(model, image, args)
            values.append(dice_score(prediction == 1, label == 1))
    return [float(np.mean(values)) for values in scores]
