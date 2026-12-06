import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ThreeVectorGramianLoss(nn.Module):
    """G2PC geometry from the pooled teacher and dual-student features."""

    def __init__(
        self,
        in_channels,
        proj_dim=128,
        eps=1e-6,
        detach_teacher=True,
        lambda_area=1.0,
        entropy_tau=1.0,
        detach_entropy_weight=True,
    ):
        super().__init__()
        self.eps = eps
        self.detach_teacher = detach_teacher
        self.lambda_area = lambda_area
        self.entropy_tau = entropy_tau
        self.detach_entropy_weight = detach_entropy_weight

        self.proj = nn.Linear(in_channels, proj_dim)

    def _masked_avg_pool_3d(self, x, mask):

        if mask.dim() == 4:
            mask = mask.unsqueeze(1)

        mask = mask.float()

        feat_sum = (x * mask).sum(dim=(2, 3, 4))
        mask_sum = mask.sum(dim=(2, 3, 4)).clamp_min(self.eps)

        return feat_sum / mask_sum

    def _pool_feature(self, x, mask=None):

        if x.dim() == 5:
            if mask is None:
                x = x.mean(dim=(2, 3, 4))
            else:
                x = self._masked_avg_pool_3d(x, mask)
        elif x.dim() == 4:
            x = x.mean(dim=(2, 3))
        elif x.dim() == 2:
            pass
        else:
            raise ValueError(f"Unsupported feature shape: {x.shape}")

        return x

    def _project_raw(self, x, mask=None):

        x = self._pool_feature(x, mask)
        z_raw = self.proj(x)
        return z_raw

    def _project_norm(self, x, mask=None):

        z_raw = self._project_raw(x, mask)
        z = F.normalize(z_raw, p=2, dim=1)
        return z, z_raw

    def decorrelation_loss(self, z_raw):
        z = z_raw - z_raw.mean(dim=0, keepdim=True)
        z = z / (z.std(dim=0, keepdim=True, unbiased=False) + self.eps)

        n = z.shape[0]
        c = torch.matmul(z.T, z) / max(n, 1)

        d = c.shape[0]
        eye = torch.eye(d, device=c.device, dtype=c.dtype)

        off_diag = c - eye
        loss = (off_diag**2).sum() / d

        return loss

    def _compute_volume_and_area(self, z_t, z_s1, z_s2):

        V = torch.stack([z_t, z_s1, z_s2], dim=1)
        G3 = torch.matmul(V, V.transpose(1, 2))

        I3 = torch.eye(3, device=G3.device, dtype=G3.dtype).unsqueeze(0)
        G3_stable = G3 + self.eps * I3

        det3 = torch.det(G3_stable).clamp_min(0.0)
        volume = torch.sqrt(det3 + self.eps)

        cos_t_s1 = (z_t * z_s1).sum(dim=1).clamp(-1.0 + self.eps, 1.0 - self.eps)
        cos_t_s2 = (z_t * z_s2).sum(dim=1).clamp(-1.0 + self.eps, 1.0 - self.eps)
        cos_s1_s2 = (z_s1 * z_s2).sum(dim=1).clamp(-1.0 + self.eps, 1.0 - self.eps)

        area_t_s1 = torch.sqrt((1.0 - cos_t_s1**2).clamp_min(0.0) + self.eps)
        area_t_s2 = torch.sqrt((1.0 - cos_t_s2**2).clamp_min(0.0) + self.eps)
        area_s1_s2 = torch.sqrt((1.0 - cos_s1_s2**2).clamp_min(0.0) + self.eps)

        area = torch.stack([area_t_s1, area_t_s2, area_s1_s2], dim=1)

        return volume, area

    def warmup_forward(self, feat_t, feat_s1, feat_s2, fg_mask=None):

        if fg_mask is not None:
            if fg_mask.float().sum() < 1:
                fg_mask = None

        z_t_raw = self._project_raw(feat_t, fg_mask)
        z_s1_raw = self._project_raw(feat_s1, fg_mask)
        z_s2_raw = self._project_raw(feat_s2, fg_mask)

        z_all_raw = torch.cat([z_t_raw, z_s1_raw, z_s2_raw], dim=0)
        loss_decor = self.decorrelation_loss(z_all_raw)

        z_t = F.normalize(z_t_raw, p=2, dim=1)
        z_s1 = F.normalize(z_s1_raw, p=2, dim=1)
        z_s2 = F.normalize(z_s2_raw, p=2, dim=1)

        volume, area = self._compute_volume_and_area(z_t, z_s1, z_s2)

        return loss_decor, volume.mean().detach(), area.mean(dim=0).detach()

    def forward(
        self,
        feat_t,
        feat_s1,
        feat_s2,
        target_volume,
        target_area,
        target_area_std=None,
        fg_mask=None,
    ):

        if self.detach_teacher:
            feat_t = feat_t.detach()

        if fg_mask is not None:
            if fg_mask.float().sum() < 1:
                fg_mask = None

        z_t, _ = self._project_norm(feat_t, fg_mask)
        z_s1, _ = self._project_norm(feat_s1, fg_mask)
        z_s2, _ = self._project_norm(feat_s2, fg_mask)

        volume, area = self._compute_volume_and_area(z_t, z_s1, z_s2)

        if not torch.is_tensor(target_volume):
            target_volume = torch.tensor(
                target_volume,
                device=volume.device,
                dtype=volume.dtype,
            )
        target_volume = target_volume.reshape(1).expand_as(volume)

        if not torch.is_tensor(target_area):
            target_area = torch.tensor(
                target_area,
                device=area.device,
                dtype=area.dtype,
            )
        target_area = target_area.to(device=area.device, dtype=area.dtype)
        target_area = target_area.reshape(1, 3).expand_as(area)

        if target_area_std is not None:
            if not torch.is_tensor(target_area_std):
                target_area_std = torch.tensor(
                    target_area_std,
                    device=area.device,
                    dtype=area.dtype,
                )
            target_area_std = target_area_std.to(device=area.device, dtype=area.dtype)
            target_area_std = target_area_std.reshape(1, 3).expand_as(area)

        L_vol_per_sample = torch.abs(volume - target_volume)

        gate_small = (volume < target_volume).float().unsqueeze(1)
        gate_large = (volume > target_volume).float().unsqueeze(1)

        D = gate_small * F.relu(target_area - area) + gate_large * F.relu(
            area - target_area
        )

        L_area_per_sample = D.mean(dim=1)

        d = area - target_area

        if target_area_std is not None:
            d_for_entropy = d / (target_area_std + self.eps)
        else:
            d_for_entropy = d

        q = torch.sigmoid(d_for_entropy / self.entropy_tau)
        p = q / (q.sum(dim=1, keepdim=True) + self.eps)

        H = -(p * torch.log(p + self.eps)).sum(dim=1) / math.log(3.0)

        w_volume = H
        w_area = 1.0 - H

        if self.detach_entropy_weight:
            w_volume = w_volume.detach()
            w_area = w_area.detach()

        loss = (
            w_volume * L_vol_per_sample + self.lambda_area * w_area * L_area_per_sample
        ).mean()

        metrics = {
            "volume": volume.mean().detach(),
            "area": area.mean(dim=0).detach(),
            "L_vol": L_vol_per_sample.mean().detach(),
            "L_area": L_area_per_sample.mean().detach(),
            "w_volume": w_volume.mean().detach(),
            "w_area": w_area.mean().detach(),
        }

        return loss, metrics
