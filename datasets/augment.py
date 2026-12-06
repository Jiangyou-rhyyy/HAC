import numpy as np
import torch
from scipy import ndimage


class RandomRotFlip(object):
    def __init__(self, rot_prob=0.8, flip_prob=0.5, only_inplane=False, small_angle=30):
        self.rot_prob = float(rot_prob)
        self.flip_prob = float(flip_prob)
        self.only_inplane = bool(only_inplane)
        self.small_angle = float(small_angle)

    def __call__(self, sample):
        image, label = sample["image"], sample["label"]

        if np.random.rand() < self.rot_prob:
            if self.only_inplane:
                axes = (1, 2)
            else:
                plane = np.random.randint(0, 3)
                if plane == 0:
                    axes = (1, 2)
                elif plane == 1:
                    axes = (0, 2)
                else:
                    axes = (0, 1)

            k = np.random.randint(0, 4)
            image = np.rot90(image, k, axes=axes).copy()
            label = np.rot90(label, k, axes=axes).copy()

            if self.small_angle > 0:
                angle = np.random.uniform(-self.small_angle, self.small_angle)

                image = ndimage.rotate(
                    image,
                    angle=angle,
                    axes=axes,
                    reshape=False,
                    order=1,
                    mode="nearest",
                )

                label = ndimage.rotate(
                    label,
                    angle=angle,
                    axes=axes,
                    reshape=False,
                    order=0,
                    mode="nearest",
                )

                image = image.astype(np.float32).copy()
                label = label.astype(np.uint8).copy()

        if np.random.rand() < self.flip_prob:
            axis = np.random.randint(0, 3)
            image = np.flip(image, axis=axis).copy()
            label = np.flip(label, axis=axis).copy()

        return {"image": image, "label": label}


class RandomShift(object):
    def __init__(self, max_shift=(2, 4, 4), prob=0.3):
        self.max_shift = tuple(int(x) for x in max_shift)
        self.prob = float(prob)

    def __call__(self, sample):
        image, label = sample["image"], sample["label"]

        if np.random.rand() < self.prob:
            shift_d = np.random.randint(-self.max_shift[0], self.max_shift[0] + 1)
            shift_h = np.random.randint(-self.max_shift[1], self.max_shift[1] + 1)
            shift_w = np.random.randint(-self.max_shift[2], self.max_shift[2] + 1)
            shift = (shift_d, shift_h, shift_w)

            image = ndimage.shift(image, shift=shift, order=1, mode="nearest")

            label = ndimage.shift(label, shift=shift, order=0, mode="nearest")

        return {"image": image, "label": label}


class RandomScale3D(object):

    def __init__(self, scale_range=(0.9, 1.1), prob=0.5):
        self.scale_range = (float(min(scale_range)), float(max(scale_range)))
        self.prob = float(prob)

    def _scale_keep_shape(self, arr, scale, order):

        original_shape = arr.shape

        if len(original_shape) != 3:
            raise ValueError(
                f"RandomScale3D only supports 3D input, but got shape={original_shape}"
            )

        shape = np.array(original_shape, dtype=np.float32)
        center = (shape - 1.0) / 2.0

        matrix = np.eye(3, dtype=np.float32) / float(scale)

        offset = center - matrix @ center

        out = ndimage.affine_transform(
            arr,
            matrix=matrix,
            offset=offset,
            output_shape=original_shape,
            order=order,
            mode="nearest",
        )

        return out

    def __call__(self, sample):
        image, label = sample["image"], sample["label"]

        if np.random.rand() >= self.prob:
            return {"image": image, "label": label}

        scale = np.random.uniform(self.scale_range[0], self.scale_range[1])

        image = self._scale_keep_shape(image, scale=scale, order=1)

        label = self._scale_keep_shape(label, scale=scale, order=0)

        image = image.astype(np.float32).copy()
        label = label.astype(np.uint8).copy()

        return {"image": image, "label": label}


class RandomCropWeakStrong(object):

    def __init__(self, output_size):
        self.output_size = tuple(output_size)

    def __call__(self, image_weak, image_strong, label):

        if (
            label.shape[0] < self.output_size[0]
            or label.shape[1] < self.output_size[1]
            or label.shape[2] < self.output_size[2]
        ):
            pw = max((self.output_size[0] - label.shape[0]) // 2 + 3, 0)
            ph = max((self.output_size[1] - label.shape[1]) // 2 + 3, 0)
            pd = max((self.output_size[2] - label.shape[2]) // 2 + 3, 0)

            pad_width = [(pw, pw), (ph, ph), (pd, pd)]

            image_weak = np.pad(
                image_weak,
                pad_width,
                mode="constant",
                constant_values=0,
            )

            image_strong = np.pad(
                image_strong,
                pad_width,
                mode="constant",
                constant_values=0,
            )

            label = np.pad(
                label,
                pad_width,
                mode="constant",
                constant_values=0,
            )

        w, h, d = label.shape

        w1 = np.random.randint(0, w - self.output_size[0] + 1)
        h1 = np.random.randint(0, h - self.output_size[1] + 1)
        d1 = np.random.randint(0, d - self.output_size[2] + 1)

        image_weak = image_weak[
            w1 : w1 + self.output_size[0],
            h1 : h1 + self.output_size[1],
            d1 : d1 + self.output_size[2],
        ]

        image_strong = image_strong[
            w1 : w1 + self.output_size[0],
            h1 : h1 + self.output_size[1],
            d1 : d1 + self.output_size[2],
        ]

        label = label[
            w1 : w1 + self.output_size[0],
            h1 : h1 + self.output_size[1],
            d1 : d1 + self.output_size[2],
        ]

        return image_weak, image_strong, label


class RandomGaussianNoise(object):
    def __init__(self, sigma=(0.0, 0.05), apply_prob=0.2):
        self.s_min = float(min(sigma))
        self.s_max = float(max(sigma))
        self.prob = float(apply_prob)

    def __call__(self, image):
        image = image.astype(np.float32)

        if np.random.rand() < self.prob:
            sigma = np.random.uniform(self.s_min, self.s_max)
            if sigma > 0:
                noise = np.random.randn(*image.shape).astype(np.float32) * sigma
                noise = np.clip(noise, -2 * sigma, 2 * sigma)
                image = image + noise

        return np.clip(image, 0.0, 1.0)


class RandomBrightnessContrast(object):
    def __init__(self, brightness_limit=0.2, contrast_limit=0.2, prob=0.2):
        assert 0 <= brightness_limit <= 1
        assert 0 <= contrast_limit <= 1
        assert 0 <= prob <= 1
        self.brightness_limit = float(brightness_limit)
        self.contrast_limit = float(contrast_limit)
        self.prob = float(prob)

    def __call__(self, image):
        image = image.astype(np.float32)

        if np.random.rand() < self.prob:
            alpha = 1.0 + np.random.uniform(-self.contrast_limit, self.contrast_limit)
            beta = np.random.uniform(-self.brightness_limit, self.brightness_limit)
            image = image * alpha + beta

        return np.clip(image, 0.0, 1.0)


class RandomGaussianBlur(object):
    def __init__(self, sigma=(0.2, 1.0), apply_prob=0.2):
        self.s_min = float(min(sigma))
        self.s_max = float(max(sigma))
        self.prob = float(apply_prob)

    def __call__(self, image):
        image = image.astype(np.float32)

        if np.random.rand() < self.prob:
            sigma = np.random.uniform(self.s_min, self.s_max)
            image = ndimage.gaussian_filter(image, sigma=sigma)

        return np.clip(image, 0.0, 1.0)


class RandomGamma(object):
    def __init__(self, gamma_range=(1.0, 1.0), apply_prob=0.2):
        self.g_min = float(min(gamma_range))
        self.g_max = float(max(gamma_range))
        self.prob = float(apply_prob)

    def __call__(self, image):
        image = image.astype(np.float32)

        if np.random.rand() < self.prob:
            gamma = np.random.uniform(self.g_min, self.g_max)

            image = np.clip(image, 1e-6, 1.0)
            image = np.power(image, gamma)

        return np.clip(image, 0.0, 1.0)


class WeakStrongAugment(object):
    def __init__(
        self,
        a_mag=0.5,
        a_num=0.5,
        a_span=0.0,
        patch_size=(112, 112, 80),
        random_scale=False,
    ):
        self.randrotflip = RandomRotFlip(
            rot_prob=0.8, flip_prob=0.5, only_inplane=False
        )
        self.randscale = (
            RandomScale3D(scale_range=(0.9, 1.1), prob=0.5) if random_scale else None
        )
        self.randshift = RandomShift(max_shift=(2, 4, 4), prob=0.3)

        self.randcrop = RandomCropWeakStrong(patch_size)

        self.a_mag = float(np.clip(a_mag, 0.0, 1.0))
        self.a_num = float(np.clip(a_num, 0.0, 1.0))
        self.a_span = float(np.clip(a_span, 0.0, 1.0))

    def _sample_op_strength(self, a_mag, a_span):

        delta = np.random.uniform(-a_span, a_span)
        op_strength = np.clip(a_mag + delta, 0.0, 1.0)
        return float(op_strength)

    def _build_color_aug(self, op_strength):
        brightness_limit = op_strength * 0.25
        contrast_limit = op_strength * 0.25
        return RandomBrightnessContrast(
            brightness_limit=brightness_limit, contrast_limit=contrast_limit, prob=1.0
        )

    def _build_noise_aug(self, op_strength):
        noise_sigma_max = op_strength * 0.10
        return RandomGaussianNoise(sigma=(0.0, noise_sigma_max), apply_prob=1.0)

    def _build_blur_aug(self, op_strength):
        blur_sigma_max = 0.1 + 0.9 * op_strength
        return RandomGaussianBlur(sigma=(0.1, blur_sigma_max), apply_prob=1.0)

    def _build_gamma_aug(self, op_strength):
        gamma_min = 1 - 0.5 * op_strength
        gamma_max = 1 + 0.5 * op_strength
        return RandomGamma(gamma_range=(gamma_min, gamma_max), apply_prob=1.0)

    def __call__(self, sample, *, a_mag=None, a_num=None, a_span=None):
        a_mag = self.a_mag if a_mag is None else float(np.clip(a_mag, 0.0, 1.0))
        a_num = self.a_num if a_num is None else float(np.clip(a_num, 0.0, 1.0))
        a_span = self.a_span if a_span is None else float(np.clip(a_span, 0.0, 1.0))

        sample = self.randrotflip(sample)
        if self.randscale is not None:
            sample = self.randscale(sample)
        sample = self.randshift(sample)
        image_weak, label = sample["image"], sample["label"]

        image_strong = image_weak.copy()

        aug_names = ["color", "noise", "blur", "gamma"]
        max_ops = len(aug_names)

        expected_ops = 1 + a_num * (max_ops - 1)
        num_ops = np.random.poisson(expected_ops)
        num_ops = int(np.clip(num_ops, 1, max_ops))

        selected_names = np.random.permutation(aug_names)[:num_ops]

        for aug_name in selected_names:
            op_strength = self._sample_op_strength(a_mag=a_mag, a_span=a_span)

            if aug_name == "color":
                op = self._build_color_aug(op_strength)
            elif aug_name == "noise":
                op = self._build_noise_aug(op_strength)
            elif aug_name == "blur":
                op = self._build_blur_aug(op_strength)
            elif aug_name == "gamma":
                op = self._build_gamma_aug(op_strength)
            else:
                continue

            image_strong = op(image_strong)

        image_weak, image_strong, label = self.randcrop(
            image_weak,
            image_strong,
            label,
        )

        image_weak = torch.from_numpy(image_weak.astype(np.float32)).unsqueeze(0)
        image_strong = torch.from_numpy(image_strong.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.uint8)).long()

        return {
            "image_weak": image_weak,
            "image_strong": image_strong,
            "label_aug": label,
        }
