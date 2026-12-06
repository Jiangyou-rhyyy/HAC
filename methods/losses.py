import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob)
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target, ignore):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score[ignore != 1] * target[ignore != 1])
        y_sum = torch.sum(target[ignore != 1] * target[ignore != 1])
        z_sum = torch.sum(score[ignore != 1] * score[ignore != 1])
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, weight=None, softmax=False, ignore=None):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), "predict & target shape do not match"
        class_wise_dice = []
        loss = 0.0
        for i in range(0, self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i], ignore)
            class_wise_dice.append(1.0 - dice.item())
            loss += dice * weight[i]
        return loss / self.n_classes


def symmetric_kl_loss_3d(logits1, logits2):
    """Sum the two KL directions, averaged over channels and voxels."""

    assert (
        logits1.size() == logits2.size()
    ), "logits1 and logits2 must have the same shape"

    log_p1 = F.log_softmax(logits1, dim=1)
    log_p2 = F.log_softmax(logits2, dim=1)

    p1 = torch.exp(log_p1)
    p2 = torch.exp(log_p2)

    kl_12 = (p1 * (log_p1 - log_p2)).mean()
    kl_21 = (p2 * (log_p2 - log_p1)).mean()

    return kl_12 + kl_21


def ce_loss_per_img(logits, target):

    per_voxel = F.cross_entropy(logits, target.long(), reduction="none")
    return per_voxel.flatten(1).mean(dim=1)


def masked_ce_loss_per_img(logits, target, valid_mask, eps=1e-6):

    per_voxel = F.cross_entropy(logits, target.long(), reduction="none")
    valid_mask = valid_mask.float()

    loss_sum = (per_voxel * valid_mask).flatten(1).sum(dim=1)
    valid_cnt = valid_mask.flatten(1).sum(dim=1)

    return loss_sum / (valid_cnt + eps)


def dice_loss_per_img_from_probs(probs, target, num_classes, eps=1e-5):

    target_onehot = F.one_hot(target.long(), num_classes=num_classes)
    target_onehot = target_onehot.permute(0, 4, 1, 2, 3).float()

    dims = (2, 3, 4)
    intersect = (probs * target_onehot).sum(dim=dims)
    pred_sum = (probs * probs).sum(dim=dims)
    target_sum = (target_onehot * target_onehot).sum(dim=dims)

    dice = (2 * intersect + eps) / (pred_sum + target_sum + eps)
    dice_loss = 1.0 - dice

    return dice_loss.mean(dim=1)


def masked_dice_loss_per_img_from_probs(
    probs, target, valid_mask, num_classes, eps=1e-5
):

    target_onehot = F.one_hot(target.long(), num_classes=num_classes)
    target_onehot = target_onehot.permute(0, 4, 1, 2, 3).float()

    valid_mask = valid_mask.float().unsqueeze(1)

    probs_m = probs * valid_mask
    target_m = target_onehot * valid_mask

    dims = (2, 3, 4)
    intersect = (probs_m * target_m).sum(dim=dims)
    pred_sum = (probs_m * probs_m).sum(dim=dims)
    target_sum = (target_m * target_m).sum(dim=dims)

    dice = (2 * intersect + eps) / (pred_sum + target_sum + eps)
    dice_loss = 1.0 - dice

    return dice_loss.mean(dim=1)


def pseudo_label_loss(logits, target, valid, args):
    valid_images = valid.flatten(1).any(dim=1)
    if not valid_images.any().item():
        return logits.sum() * 0.0

    ignore = args["pseudo_ignore_index"]
    ce = F.cross_entropy(
        logits, target.long().masked_fill(~valid, ignore), ignore_index=ignore
    )
    dice = masked_dice_loss_per_img_from_probs(
        torch.softmax(logits, dim=1), target, valid, num_classes=args["num_classes"]
    )
    if args["dice_valid_images_only"]:
        dice = dice[valid_images]
    return args["ce_loss_weight"] * ce + args["dice_loss_weight"] * dice.mean()
