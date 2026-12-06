import numpy as np
from scipy.ndimage import uniform_filter


def fuse_students(student1, student2, filter_size, detail_weight, dataset):
    """Combine AIS structure with the high-frequency residual from DPS."""
    if student1.shape != student2.shape or student1.ndim != 4 or student1.shape[0] != 2:
        raise ValueError(
            "Both students must have probability maps of shape (2, D, H, W)"
        )

    if dataset == "pancreas":
        margin1 = student1[1] - student1[0]
        margin2 = student2[1] - student2[0]
        detail = margin1 - uniform_filter(margin1, filter_size, mode="nearest")
        structure = uniform_filter(margin2, filter_size, mode="nearest")
        return (structure + detail_weight * detail > 0).astype(np.uint8)

    kernel = (1, filter_size, filter_size, filter_size)
    detail = student1 - uniform_filter(student1, kernel, mode="nearest")
    structure = uniform_filter(student2, kernel, mode="nearest")
    if dataset == "la":
        margin = structure[1] - structure[0] + detail_weight * (detail[1] - detail[0])
        return (margin > 0).astype(np.uint8)

    return (structure + detail_weight * detail).argmax(axis=0).astype(np.uint8)
