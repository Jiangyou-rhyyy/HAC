import logging
import multiprocessing as mp
import random
from functools import partial

import numpy as np
import torch
import torch.optim as optim
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.augment import WeakStrongAugment
from datasets.sampler import TwoStreamBatchSampler
from datasets.volumes import TrainingVolumes
from methods import losses
from methods.g2pc import ThreeVectorGramianLoss
from methods.losses import (
    ce_loss_per_img,
    dice_loss_per_img_from_probs,
    masked_ce_loss_per_img,
    masked_dice_loss_per_img_from_probs,
    pseudo_label_loss,
)
from methods.rdc import (
    RLActor,
    WindowRLScheduler,
    compute_aug_map,
    compute_aug_mean_per_img,
    compute_entropy_from_logits,
    compute_entropy_from_logits_voxel,
    compute_entropy_per_img_from_logits,
    compute_hard_easy_gap_per_img_from_maps,
    compute_three_way_disagree_per_img,
)
from networks.vnet import build_vnet
from inference import validate


def seed_worker(worker_id, base_seed):
    random.seed(base_seed + worker_id)


@torch.no_grad()
def update_ema_variables(model, ema_model, alpha, global_step):
    alpha = min(1 - 1 / (global_step + 1), alpha)

    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(param.data, alpha=1 - alpha)

    for buffer_train, buffer_eval in zip(model.buffers(), ema_model.buffers()):
        buffer_eval.data = buffer_eval.data * alpha + buffer_train.data * (1 - alpha)


def build_union_foreground_mask_from_argmax(pred_t, pred_s1, pred_s2, bg_class):

    seg_t = torch.argmax(pred_t, dim=1)
    seg_s1 = torch.argmax(pred_s1, dim=1)
    seg_s2 = torch.argmax(pred_s2, dim=1)

    mask_t = seg_t != bg_class
    mask_s1 = seg_s1 != bg_class
    mask_s2 = seg_s2 != bg_class

    mask_union = mask_t | mask_s1 | mask_s2
    return mask_union


def train(args, snapshot_path, device):
    base_lr = args["base_lr"]
    batch_size = args["batch_size"]
    max_iterations = args["max_iterations"]
    num_classes = args["num_classes"]
    momentum = float(args["momentum"])
    weight_decay = float(args["weight_decay"])

    patch_size = tuple(args["patch_size"])

    warmup_iters = args["warmup_iters"]

    a_mag_warmup = args["a_mag_warmup"]
    a_num_warmup = args["a_num_warmup"]
    a_span_warmup = args["a_span_warmup"]

    consistency_weight = args["consistency_weight"]
    consistency_warmup_weight = args["consistency_warmup_weight"]
    cons_rampup_iters = args["cons_rampup_iters"]

    rl_window_size = args["rl_window_size"]
    rl_hidden_dim = args["rl_hidden_dim"]
    rl_lr = args["rl_lr"]

    rl_reward_w1 = args["rl_reward_w1"]
    rl_reward_w2 = args["rl_reward_w2"]
    rl_reward_w3 = args["rl_reward_w3"]
    rl_reward_w4 = args["rl_reward_w4"]
    pseudo_threshold = args["pseudo_threshold"]
    entropy_threshold = args["entropy_threshold"]
    use_entropy_filter = args["use_entropy_filter"]

    lambda_u = args["lambda_u"]
    use_reliability_weight = args["use_reliability_weight"]
    lambda_u_min = args["lambda_u_min"]
    reliability_power = args["reliability_power"]
    gram_proj_dim = args["gram_proj_dim"]
    gram_in_channels = args["gram_in_channels"]
    gram_eps = args["gram_eps"]

    lambda_proj_warm = args["lambda_proj_warm"]
    lambda_gram = args["lambda_gram"]
    gram_rampup_iters = args["gram_rampup_iters"]

    lambda_area = args["lambda_area"]
    gram_entropy_tau = args["gram_entropy_tau"]
    entropy_eps = args["entropy_eps"]
    hard_voxel_ratio = args["hard_voxel_ratio"]
    target_area_var_min = args["target_area_var_min"]
    ce_loss_weight = args["ce_loss_weight"]
    dice_loss_weight = args["dice_loss_weight"]

    student1 = build_vnet(args["in_channels"], num_classes).to(device)
    student2 = build_vnet(args["in_channels"], num_classes).to(device)
    teacher = build_vnet(args["in_channels"], num_classes).to(device)
    teacher.requires_grad_(False)
    teacher.load_state_dict(student1.state_dict())
    models = (student1, student2, teacher)

    shared_aug_a = mp.Array("d", [a_mag_warmup, a_num_warmup, a_span_warmup], lock=True)
    train_transform = WeakStrongAugment(
        a_mag=a_mag_warmup,
        a_num=a_num_warmup,
        a_span=a_span_warmup,
        patch_size=patch_size,
        random_scale=args["random_scale"],
    )
    db_train = TrainingVolumes(args, train_transform, shared_aug_a)
    labeled_idxs = list(range(db_train.labeled_num))
    unlabeled_idxs = list(range(db_train.labeled_num, len(db_train)))
    num_lb = args["labeled_bs"]
    num_ulb = batch_size - num_lb
    if args["flag_sampling_based_on_lb"]:
        batch_sampler = TwoStreamBatchSampler(
            labeled_idxs, unlabeled_idxs, batch_size, num_ulb
        )
    else:
        batch_sampler = TwoStreamBatchSampler(
            unlabeled_idxs, labeled_idxs, batch_size, num_lb
        )
    trainloader = DataLoader(
        db_train,
        batch_sampler=batch_sampler,
        num_workers=args["workers"],
        pin_memory=args["pin_memory"] and device.type == "cuda",
        worker_init_fn=partial(seed_worker, base_seed=args["seed"]),
    )
    logging.info(
        "Training: %d labeled, %d unlabeled, %d steps per epoch",
        len(labeled_idxs),
        len(unlabeled_idxs),
        len(trainloader),
    )

    ce_loss = CrossEntropyLoss()
    dice_loss = losses.DiceLoss(num_classes)
    gram_loss_fn = ThreeVectorGramianLoss(
        in_channels=gram_in_channels,
        proj_dim=gram_proj_dim,
        eps=gram_eps,
        detach_teacher=args["gram_detach_teacher"],
        lambda_area=lambda_area,
        entropy_tau=gram_entropy_tau,
        detach_entropy_weight=args["gram_detach_entropy_weight"],
    ).to(device)
    optimizer1 = optim.SGD(
        student1.parameters(), lr=base_lr, momentum=momentum, weight_decay=weight_decay
    )
    optimizer2 = optim.SGD(
        student2.parameters(), lr=base_lr, momentum=momentum, weight_decay=weight_decay
    )
    optimizer_gram = optim.SGD(
        gram_loss_fn.parameters(),
        lr=base_lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )

    rl_actor = RLActor(
        state_dim=args["rl_state_dim"],
        hidden_dim=rl_hidden_dim,
        action_dim=args["rl_action_dim"],
    ).to(device)
    optimizer_rl = optim.Adam(
        rl_actor.parameters(),
        lr=rl_lr,
        betas=(args["rl_beta1"], args["rl_beta2"]),
        eps=args["rl_optimizer_eps"],
        weight_decay=args["rl_weight_decay"],
    )

    rl_scheduler = WindowRLScheduler(
        actor=rl_actor,
        actor_optimizer=optimizer_rl,
        reward_w1=rl_reward_w1,
        reward_w2=rl_reward_w2,
        reward_w3=rl_reward_w3,
        reward_w4=rl_reward_w4,
        eps=args["rl_eps"],
        log_prob_eps=args["rl_log_prob_eps"],
        reward_alpha=args["rl_reward_alpha"],
        device=device,
        delta_scale_mag=args["delta_scale_mag"],
        delta_scale_num=args["delta_scale_num"],
        delta_scale_span=args["delta_scale_span"],
        action_std=args["rl_action_std"],
    )

    iter_num = 0
    warmup_volume_sum = 0.0
    warmup_area_sum = torch.zeros(3)
    warmup_area_sq_sum = torch.zeros(3)
    warmup_volume_count = 0

    target_volume = None
    target_area = None
    target_area_std = None

    cur_a_mag = a_mag_warmup
    cur_a_num = a_num_warmup
    cur_a_span = a_span_warmup

    window_s1_loss_per_img_values = []
    window_teacher_entropy_per_img_values = []
    window_s2_loss_per_img_values = []
    window_gram_loss_values = []

    window_aug_mean_values = []
    window_disagree_values = []
    window_gap_values = []

    warmup_aug_mean_values = []
    warmup_disagree_values = []
    warmup_gap_values = []

    last_state_for_rl = None

    max_epoch = max_iterations // len(trainloader) + 1

    best_dice = [-1.0] * len(models)
    roles = ("student1", "student2", "teacher")
    iterator = tqdm(range(max_epoch), desc="Epochs")
    for epoch_num in iterator:

        for sampled_batch in trainloader:
            iter_num += 1

            # The warm-up window establishes the target Gramian geometry.
            is_warmup = iter_num <= warmup_iters
            elapsed = max(iter_num - warmup_iters, 0)
            cons_ramp = min(1.0, elapsed / cons_rampup_iters)
            gram_ramp = min(1.0, elapsed / gram_rampup_iters)
            cur_cons_weight = (
                consistency_warmup_weight
                + (consistency_weight - consistency_warmup_weight) * cons_ramp
            )
            lambda_gram_cur = lambda_gram * gram_ramp

            if not is_warmup:

                if (iter_num - warmup_iters - 1) % rl_window_size == 0:

                    if (
                        len(window_s1_loss_per_img_values) > 0
                        and len(window_aug_mean_values) > 1
                    ):
                        window_aug_mean_np = np.array(
                            window_aug_mean_values, dtype=np.float32
                        )
                        window_disagree_np = np.array(
                            window_disagree_values, dtype=np.float32
                        )
                        window_gap_np = np.array(window_gap_values, dtype=np.float32)

                        window_s1_loss_np = np.array(
                            window_s1_loss_per_img_values, dtype=np.float32
                        )
                        window_teacher_entropy_np = np.array(
                            window_teacher_entropy_per_img_values, dtype=np.float32
                        )
                        window_s2_loss_np = np.array(
                            window_s2_loss_per_img_values, dtype=np.float32
                        )
                        window_gram_loss_np = np.array(
                            window_gram_loss_values, dtype=np.float32
                        )

                        window_s1_loss_t = torch.tensor(
                            window_s1_loss_np, dtype=torch.float32, device=device
                        )
                        window_teacher_entropy_t = torch.tensor(
                            window_teacher_entropy_np,
                            dtype=torch.float32,
                            device=device,
                        )
                        window_s2_loss_t = torch.tensor(
                            window_s2_loss_np, dtype=torch.float32, device=device
                        )
                        window_gram_loss_t = torch.tensor(
                            window_gram_loss_np, dtype=torch.float32, device=device
                        )

                        window_aug_mean = float(window_aug_mean_np.mean())
                        window_aug_std = float(window_aug_mean_np.std())
                        window_disagree_mean = float(window_disagree_np.mean())
                        window_hard_easy_gap = float(window_gap_np.mean())

                        reward_student1 = -window_s1_loss_t.mean().item()
                        reward_teacher = -window_teacher_entropy_t.mean().item()
                        reward_student2 = -window_s2_loss_t.mean().item()
                        reward_gram = -window_gram_loss_t.mean().item()

                        reward, base_reward, penalty_vec, bonus_vec = (
                            rl_scheduler.compute_reward(
                                reward_student1=reward_student1,
                                reward_student2=reward_student2,
                                reward_teacher=reward_teacher,
                                reward_gram=reward_gram,
                            )
                        )

                        rl_loss_value = rl_scheduler.update(
                            base_reward=base_reward,
                            penalty_vec=penalty_vec,
                            bonus_vec=bonus_vec,
                        )

                        last_state_for_rl = (
                            window_aug_mean,
                            window_aug_std,
                            window_disagree_mean,
                            window_hard_easy_gap,
                        )
                        logging.info(
                            "RDC iteration %d: reward=%.5f policy_loss=%.5f",
                            iter_num,
                            reward,
                            rl_loss_value,
                        )

                        window_aug_mean_values.clear()
                        window_disagree_values.clear()
                        window_gap_values.clear()

                        window_s1_loss_per_img_values.clear()
                        window_teacher_entropy_per_img_values.clear()
                        window_s2_loss_per_img_values.clear()
                        window_gram_loss_values.clear()

                    if last_state_for_rl is None:
                        if len(warmup_aug_mean_values) > 1:
                            warmup_aug_mean_np = np.array(
                                warmup_aug_mean_values, dtype=np.float32
                            )
                            warmup_disagree_np = np.array(
                                warmup_disagree_values, dtype=np.float32
                            )
                            warmup_gap_np = np.array(
                                warmup_gap_values, dtype=np.float32
                            )

                            aug_mean_state = float(warmup_aug_mean_np.mean())
                            aug_std_state = float(warmup_aug_mean_np.std())
                            disagree_state = float(warmup_disagree_np.mean())
                            hard_easy_gap_state = float(warmup_gap_np.mean())

                            logging.info(
                                "[RL] init state from warmup tail | "
                                "aug_mean=%.6f aug_std=%.6f disagree=%.6f gap=%.6f",
                                aug_mean_state,
                                aug_std_state,
                                disagree_state,
                                hard_easy_gap_state,
                            )
                        else:
                            aug_mean_state = 0.0
                            aug_std_state = 0.0
                            disagree_state = 0.0
                            hard_easy_gap_state = 0.0
                            logging.info("[RL] init state fallback to zeros.")
                    else:
                        (
                            aug_mean_state,
                            aug_std_state,
                            disagree_state,
                            hard_easy_gap_state,
                        ) = last_state_for_rl

                    progress_state = float(iter_num) / float(max_iterations)

                    state = rl_scheduler.build_state(
                        aug_mean=aug_mean_state,
                        aug_std=aug_std_state,
                        disagree_mean=disagree_state,
                        hard_easy_gap=hard_easy_gap_state,
                        progress=progress_state,
                        cur_a_mag=cur_a_mag,
                        cur_a_num=cur_a_num,
                        cur_a_span=cur_a_span,
                    )

                    delta_action = rl_scheduler.sample_action(state)
                    cur_a_mag, cur_a_num, cur_a_span = rl_scheduler.apply_delta(
                        cur_a_mag=cur_a_mag,
                        cur_a_num=cur_a_num,
                        cur_a_span=cur_a_span,
                        delta_action=delta_action,
                    )

                    logging.info(
                        "RDC augmentation: magnitude=%.3f count=%.3f span=%.3f",
                        cur_a_mag,
                        cur_a_num,
                        cur_a_span,
                    )
            with shared_aug_a.get_lock():
                shared_aug_a[:] = [cur_a_mag, cur_a_num, cur_a_span]

            weak_batch = sampled_batch["image_weak"].to(device)
            strong_batch = sampled_batch["image_strong"].to(device)
            label_batch = sampled_batch["label_aug"].to(device)

            if args["flag_sampling_based_on_lb"]:
                img_lb_w, target_lb_w = weak_batch[:num_lb], label_batch[:num_lb]
                img_lb_s, target_lb_s = strong_batch[:num_lb], label_batch[:num_lb]
                img_ulb_w, img_ulb_s = weak_batch[num_lb:], strong_batch[num_lb:]
            else:
                img_lb_w, target_lb_w = weak_batch[num_ulb:], label_batch[num_ulb:]
                img_lb_s, target_lb_s = strong_batch[num_ulb:], label_batch[num_ulb:]
                img_ulb_w, img_ulb_s = weak_batch[:num_ulb], strong_batch[:num_ulb]

            with torch.no_grad():
                teacher.eval()

                pred_teacher_lb = teacher(img_lb_w)
                pred_teacher_ulb, feat_teacher_ulb = teacher(
                    img_ulb_w, return_feature=True
                )

                prob_teacher = torch.softmax(pred_teacher_ulb, dim=1).detach()
                pseudo_conf, pseudo_targets = torch.max(prob_teacher, dim=1)

                entropy_map = compute_entropy_from_logits_voxel(
                    pred_teacher_ulb.detach(), entropy_eps
                )

                teacher_entropy_lb_per_img = compute_entropy_per_img_from_logits(
                    pred_teacher_lb.detach(), entropy_eps
                )
                teacher_entropy_ulb_per_img = compute_entropy_per_img_from_logits(
                    pred_teacher_ulb.detach(), entropy_eps
                )
                teacher_entropy_per_img_all = torch.cat(
                    [teacher_entropy_lb_per_img, teacher_entropy_ulb_per_img], dim=0
                )

                del prob_teacher

            img1 = torch.cat((img_lb_w, img_ulb_w), dim=0)
            pred1, feat1 = student1(img1, return_feature=True)
            pred_lb_w = pred1[:num_lb]
            pred_ulb_w = pred1[num_lb:]
            feat1_ulb = feat1[num_lb:]

            img2 = torch.cat((img_lb_s, img_ulb_s), dim=0)
            pred2, feat2 = student2(img2, return_feature=True)
            pred_lb_s = pred2[:num_lb]
            pred_ulb_s = pred2[num_lb:]
            feat2_ulb = feat2[num_lb:]

            with torch.no_grad():
                aug_mean_per_img = compute_aug_mean_per_img(
                    img_ulb_w.detach(), img_ulb_s.detach()
                )

                aug_map = compute_aug_map(img_ulb_w.detach(), img_ulb_s.detach())

                s2_entropy_map = compute_entropy_from_logits_voxel(
                    pred_ulb_s.detach(), entropy_eps
                )

                disagree_per_img = compute_three_way_disagree_per_img(
                    pred_s1=pred_ulb_w.detach(),
                    pred_s2=pred_ulb_s.detach(),
                    pred_t=pred_teacher_ulb.detach(),
                )

                gap_per_img, _, _ = compute_hard_easy_gap_per_img_from_maps(
                    aug_map=aug_map,
                    ent_map=s2_entropy_map,
                    hard_voxel_ratio=hard_voxel_ratio,
                )

            with torch.no_grad():
                gram_fg_mask = build_union_foreground_mask_from_argmax(
                    pred_t=pred_teacher_ulb.detach(),
                    pred_s1=pred_ulb_w.detach(),
                    pred_s2=pred_ulb_s.detach(),
                    bg_class=args["background_class"],
                )

            loss_lb_1 = ce_loss_weight * ce_loss(
                pred_lb_w, target_lb_w.long()
            ) + dice_loss_weight * dice_loss(
                torch.softmax(pred_lb_w, dim=1),
                target_lb_w.unsqueeze(1).float(),
                ignore=torch.zeros_like(target_lb_w).float(),
            )

            loss_lb_2 = ce_loss_weight * ce_loss(
                pred_lb_s, target_lb_s.long()
            ) + dice_loss_weight * dice_loss(
                torch.softmax(pred_lb_s, dim=1),
                target_lb_s.unsqueeze(1).float(),
                ignore=torch.zeros_like(target_lb_s).float(),
            )

            L_sup = loss_lb_1 + loss_lb_2

            valid_mask_w = pseudo_conf >= pseudo_threshold
            if use_entropy_filter:
                valid_mask_w = valid_mask_w & (entropy_map <= entropy_threshold)
            valid_mask_s = valid_mask_w
            high_ratio = valid_mask_w.float().mean()
            L_u = pseudo_label_loss(
                pred_ulb_w, pseudo_targets, valid_mask_w, args
            ) + pseudo_label_loss(pred_ulb_s, pseudo_targets, valid_mask_s, args)

            if use_reliability_weight:
                u_t_batch = compute_entropy_from_logits(
                    pred_teacher_ulb.detach(), entropy_eps
                )
                reliability = high_ratio.detach() * torch.exp(-u_t_batch.detach())
                reliability = torch.clamp(reliability, min=0.0, max=1.0)
                reliability = reliability**reliability_power

                lambda_u_cur = (
                    lambda_u_min + (lambda_u - lambda_u_min) * reliability.item()
                )
            else:
                lambda_u_cur = lambda_u
            if args["pseudo_linear_ramp"]:
                lambda_u_cur *= (iter_num - 1) / max(max_iterations - 1, 1)

            s1_lb_ce_per_img = ce_loss_per_img(pred_lb_w, target_lb_w)
            s1_lb_dice_per_img = dice_loss_per_img_from_probs(
                torch.softmax(pred_lb_w, dim=1), target_lb_w, num_classes=num_classes
            )

            s1_ulb_ce_per_img = masked_ce_loss_per_img(
                pred_ulb_w, pseudo_targets, valid_mask_w
            )

            s1_ulb_dice_per_img = masked_dice_loss_per_img_from_probs(
                torch.softmax(pred_ulb_w, dim=1),
                pseudo_targets,
                valid_mask_w,
                num_classes=num_classes,
            )

            s1_loss_per_img = torch.cat(
                [
                    ce_loss_weight * s1_lb_ce_per_img
                    + dice_loss_weight * s1_lb_dice_per_img,
                    ce_loss_weight * s1_ulb_ce_per_img
                    + dice_loss_weight * s1_ulb_dice_per_img,
                ],
                dim=0,
            )

            s2_lb_ce_per_img = ce_loss_per_img(pred_lb_s, target_lb_s)
            s2_lb_dice_per_img = dice_loss_per_img_from_probs(
                torch.softmax(pred_lb_s, dim=1), target_lb_s, num_classes=num_classes
            )

            s2_ulb_ce_per_img = masked_ce_loss_per_img(
                pred_ulb_s, pseudo_targets, valid_mask_s
            )

            s2_ulb_dice_per_img = masked_dice_loss_per_img_from_probs(
                torch.softmax(pred_ulb_s, dim=1),
                pseudo_targets,
                valid_mask_s,
                num_classes=num_classes,
            )

            s2_loss_per_img = torch.cat(
                [
                    ce_loss_weight * s2_lb_ce_per_img
                    + dice_loss_weight * s2_lb_dice_per_img,
                    ce_loss_weight * s2_ulb_ce_per_img
                    + dice_loss_weight * s2_ulb_dice_per_img,
                ],
                dim=0,
            )

            L_cons = losses.symmetric_kl_loss_3d(pred_ulb_w, pred_ulb_s)

            L_gram = torch.tensor(0.0, device=weak_batch.device)
            L_proj_warm = torch.tensor(0.0, device=weak_batch.device)

            if is_warmup:

                L_proj_warm, volume_now, area_now = gram_loss_fn.warmup_forward(
                    feat_t=feat_teacher_ulb.detach(),
                    feat_s1=feat1_ulb.detach(),
                    feat_s2=feat2_ulb.detach(),
                    fg_mask=gram_fg_mask,
                )

                area_cpu = area_now.detach().cpu()

                warmup_volume_sum += volume_now.item()
                warmup_area_sum += area_cpu
                warmup_area_sq_sum += area_cpu**2
                warmup_volume_count += 1

                if iter_num == warmup_iters and warmup_volume_count > 0:
                    target_volume = warmup_volume_sum / warmup_volume_count
                    target_area = warmup_area_sum / warmup_volume_count

                    target_area_var = (
                        warmup_area_sq_sum / warmup_volume_count - target_area**2
                    )
                    target_area_std = torch.sqrt(
                        target_area_var.clamp_min(target_area_var_min)
                    )

                    logging.info("Warmup finished. target_volume = %.6f", target_volume)
                    logging.info(
                        "Warmup finished. target_area = [%.6f, %.6f, %.6f]",
                        target_area[0].item(),
                        target_area[1].item(),
                        target_area[2].item(),
                    )
                    logging.info(
                        "Warmup finished. target_area_std = [%.6f, %.6f, %.6f]",
                        target_area_std[0].item(),
                        target_area_std[1].item(),
                        target_area_std[2].item(),
                    )

            else:

                if target_volume is None:
                    target_volume = warmup_volume_sum / max(warmup_volume_count, 1)
                    logging.info("Fallback target_volume = %.6f", target_volume)

                if target_area is None:
                    target_area = warmup_area_sum / max(warmup_volume_count, 1)
                    logging.info(
                        "Fallback target_area = [%.6f, %.6f, %.6f]",
                        target_area[0].item(),
                        target_area[1].item(),
                        target_area[2].item(),
                    )
                if target_area_std is None:
                    count = max(warmup_volume_count, 1)
                    target_area_mean_for_std = warmup_area_sum / count
                    target_area_var = (
                        warmup_area_sq_sum / count - target_area_mean_for_std**2
                    )
                    target_area_std = torch.sqrt(
                        target_area_var.clamp_min(target_area_var_min)
                    )

                    logging.info(
                        "Fallback target_area_std = [%.6f, %.6f, %.6f]",
                        target_area_std[0].item(),
                        target_area_std[1].item(),
                        target_area_std[2].item(),
                    )

                target_area_gpu = target_area.to(
                    device=weak_batch.device, dtype=feat1_ulb.dtype
                )
                target_area_std_gpu = target_area_std.to(
                    device=weak_batch.device, dtype=feat1_ulb.dtype
                )

                L_gram, _ = gram_loss_fn(
                    feat_t=feat_teacher_ulb,
                    feat_s1=feat1_ulb,
                    feat_s2=feat2_ulb,
                    target_volume=target_volume,
                    target_area=target_area_gpu,
                    target_area_std=target_area_std_gpu,
                    fg_mask=gram_fg_mask,
                )

            if is_warmup:
                loss_total = (
                    L_sup
                    + lambda_u_cur * L_u
                    + cur_cons_weight * L_cons
                    + lambda_proj_warm * L_proj_warm
                )
            else:
                loss_total = (
                    L_sup
                    + lambda_u_cur * L_u
                    + cur_cons_weight * L_cons
                    + lambda_gram_cur * L_gram
                )

            if is_warmup:
                warmup_aug_mean_values.extend(aug_mean_per_img.detach().cpu().tolist())
                warmup_disagree_values.extend(disagree_per_img.detach().cpu().tolist())
                warmup_gap_values.extend(gap_per_img.detach().cpu().tolist())

                max_keep = rl_window_size * num_ulb
                if len(warmup_aug_mean_values) > max_keep:
                    warmup_aug_mean_values = warmup_aug_mean_values[-max_keep:]
                    warmup_disagree_values = warmup_disagree_values[-max_keep:]
                    warmup_gap_values = warmup_gap_values[-max_keep:]
            else:
                window_aug_mean_values.extend(aug_mean_per_img.detach().cpu().tolist())
                window_disagree_values.extend(disagree_per_img.detach().cpu().tolist())
                window_gap_values.extend(gap_per_img.detach().cpu().tolist())

                window_s1_loss_per_img_values.extend(
                    s1_loss_per_img.detach().cpu().tolist()
                )
                window_teacher_entropy_per_img_values.extend(
                    teacher_entropy_per_img_all.detach().cpu().tolist()
                )
                window_s2_loss_per_img_values.extend(
                    s2_loss_per_img.detach().cpu().tolist()
                )
                window_gram_loss_values.append(float(L_gram.detach().item()))

            optimizer1.zero_grad()
            optimizer2.zero_grad()
            optimizer_gram.zero_grad()

            loss_total.backward()

            optimizer1.step()
            optimizer2.step()
            optimizer_gram.step()

            update_ema_variables(student1, teacher, args["ema_decay"], iter_num)

            if args["poly"]:
                lr_ = base_lr * (1.0 - iter_num / max_iterations) ** args["poly_power"]

                for param_group in optimizer1.param_groups:
                    param_group["lr"] = lr_
                for param_group in optimizer2.param_groups:
                    param_group["lr"] = lr_

                for param_group in optimizer_gram.param_groups:
                    param_group["lr"] = lr_
            else:
                lr_ = base_lr

            if iter_num == 1 or iter_num % 100 == 0 or iter_num == max_iterations:
                logging.info(
                    "Iteration %d: loss=%.5f supervised=%.5f pseudo=%.5f KL=%.5f G2PC=%.5f lr=%.6g",
                    iter_num,
                    loss_total.item(),
                    L_sup.item(),
                    L_u.item(),
                    L_cons.item(),
                    L_gram.item(),
                    lr_,
                )

            if iter_num >= max_iterations:
                break

        if epoch_num % args["test_interval_ep"] == 0 or iter_num >= max_iterations:
            for model in models:
                model.eval()
            scores = validate(models, args)
            for index, (model, role, score) in enumerate(zip(models, roles, scores)):
                if score > best_dice[index]:
                    best_dice[index] = round(score, 4)
                    path = snapshot_path / f"best_{role}.pth"
                    temporary = path.with_suffix(".tmp")
                    torch.save(model.state_dict(), temporary)
                    temporary.replace(path)
                model.train()
            logging.info(
                "Epoch %d validation Dice: student1=%.4f student2=%.4f teacher=%.4f",
                epoch_num,
                *scores,
            )
        if iter_num >= max_iterations:
            iterator.close()
            break
