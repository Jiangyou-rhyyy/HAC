import torch
import torch.nn as nn
import torch.nn.functional as F


class RLActor(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, state):

        if state.dim() == 1:
            state = state.unsqueeze(0)
        logits = self.net(state)

        delta_center = torch.tanh(logits)
        return delta_center


class WindowRLScheduler:
    def __init__(
        self,
        actor,
        actor_optimizer,
        reward_w1,
        reward_w2,
        reward_w3,
        reward_w4,
        eps,
        log_prob_eps,
        reward_alpha,
        delta_scale_mag,
        delta_scale_num,
        delta_scale_span,
        action_std,
        device,
    ):
        self.actor = actor
        self.actor_optimizer = actor_optimizer
        self.reward_w1 = reward_w1
        self.reward_w2 = reward_w2
        self.reward_w3 = reward_w3
        self.reward_w4 = reward_w4
        self.eps = eps
        self.log_prob_eps = log_prob_eps
        self.device = device

        self.saved_log_prob_vec = None

        self.saved_noise = None
        self.saved_cur_a = None

        self.reward_ema = None

        self.reward_alpha = reward_alpha

        self.delta_scale = torch.tensor(
            [delta_scale_mag, delta_scale_num, delta_scale_span],
            dtype=torch.float32,
            device=device,
        )

        self.action_std = action_std

    @torch.no_grad()
    def build_state(
        self,
        aug_mean,
        aug_std,
        disagree_mean,
        hard_easy_gap,
        progress,
        cur_a_mag,
        cur_a_num,
        cur_a_span,
    ):
        state = torch.tensor(
            [
                aug_mean,
                aug_std,
                disagree_mean,
                hard_easy_gap,
                progress,
                cur_a_mag,
                cur_a_num,
                cur_a_span,
            ],
            dtype=torch.float32,
            device=self.device,
        )
        return state

    def sample_action(self, state):

        delta_center_unit = self.actor(state).squeeze(0)
        delta_mean = delta_center_unit * self.delta_scale

        std_vec = self.action_std * self.delta_scale

        cur_a = state[-3:].detach()

        noise_bias = std_vec * (1.0 - cur_a) ** 2

        random_noise = torch.randn_like(delta_mean) * std_vec

        noise = random_noise + noise_bias
        delta_action = delta_mean + noise

        self.saved_noise = noise.detach()
        self.saved_cur_a = cur_a.detach()

        delta_action_for_logprob = delta_action.detach()

        var = std_vec**2
        log_prob_vec = -0.5 * (
            ((delta_action_for_logprob - delta_mean) ** 2) / (var + self.log_prob_eps)
            + torch.log(2 * torch.pi * var + self.log_prob_eps)
        )

        self.saved_log_prob_vec = log_prob_vec

        return delta_action

    def apply_delta(self, cur_a_mag, cur_a_num, cur_a_span, delta_action):

        cur_a = torch.tensor(
            [cur_a_mag, cur_a_num, cur_a_span], dtype=torch.float32, device=self.device
        )

        raw_new_a = cur_a + delta_action.detach()

        new_a = torch.clamp(raw_new_a, 0.0, 1.0)

        return (
            float(new_a[0].item()),
            float(new_a[1].item()),
            float(new_a[2].item()),
        )

    def compute_reward(
        self, reward_student1, reward_student2, reward_teacher, reward_gram
    ):

        base_reward = (
            self.reward_w1 * reward_student1
            + self.reward_w2 * reward_student2
            + self.reward_w3 * reward_teacher
            + self.reward_w4 * reward_gram
        )

        if self.saved_noise is not None and self.saved_cur_a is not None:
            cur_a_for_shape = torch.clamp(self.saved_cur_a.detach(), min=0.0, max=1.0)

            noise_shape = self.saved_noise.detach() / (cur_a_for_shape + self.eps)

            bonus_vec = torch.clamp(noise_shape, min=0.0, max=1.0)
            penalty_vec = torch.clamp(-noise_shape, min=0.0, max=1.0)

        else:
            penalty_vec = torch.zeros(3, dtype=torch.float32, device=self.device)
            bonus_vec = torch.zeros(3, dtype=torch.float32, device=self.device)

        base_reward_t = torch.tensor(
            base_reward, dtype=torch.float32, device=self.device
        )

        reward_vec = base_reward_t + bonus_vec - penalty_vec

        reward = reward_vec.mean().item()

        return reward, base_reward, penalty_vec, bonus_vec

    def update(self, base_reward, penalty_vec, bonus_vec):
        if self.saved_log_prob_vec is None:
            return 0.0

        if not torch.is_tensor(base_reward):
            base_reward_t = torch.tensor(
                base_reward, dtype=torch.float32, device=self.device
            )
        else:
            base_reward_t = base_reward.to(self.device).float()

        base_reward_t = base_reward_t.detach()

        penalty_vec = penalty_vec.detach()
        bonus_vec = bonus_vec.detach()

        if self.reward_ema is None:

            self.reward_ema = base_reward_t.clone()

            base_advantage = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        else:
            base_advantage = base_reward_t - self.reward_ema

            self.reward_ema = (
                self.reward_alpha * self.reward_ema
                + (1.0 - self.reward_alpha) * base_reward_t
            )

        advantage_vec = base_advantage + bonus_vec - penalty_vec

        loss = -(self.saved_log_prob_vec * advantage_vec).sum()

        self.actor_optimizer.zero_grad()
        loss.backward()

        self.actor_optimizer.step()

        self.saved_log_prob_vec = None

        return float(loss.item())


def compute_entropy_from_logits(logits, eps):

    prob = torch.softmax(logits, dim=1)
    entropy = -(prob * torch.log(prob + eps)).sum(dim=1)
    return entropy.mean()


def compute_entropy_from_logits_voxel(logits, eps):

    prob = torch.softmax(logits, dim=1)
    entropy_map = -(prob * torch.log(prob + eps)).sum(dim=1)
    return entropy_map


def compute_aug_mean_per_img(img_weak, img_strong):

    diff = torch.abs(img_weak - img_strong)
    aug_mean_per_img = diff.flatten(1).mean(dim=1)
    return aug_mean_per_img


def compute_aug_map(img_weak, img_strong):

    diff = torch.abs(img_weak - img_strong)

    if diff.dim() == 5 and diff.shape[1] > 1:
        aug_map = diff.mean(dim=1)
    elif diff.dim() == 5 and diff.shape[1] == 1:
        aug_map = diff[:, 0]
    else:
        aug_map = diff

    return aug_map


def compute_entropy_per_img_from_logits(logits, eps):

    prob = torch.softmax(logits, dim=1)
    entropy_map = -(prob * torch.log(prob + eps)).sum(dim=1)
    entropy_per_img = entropy_map.flatten(1).mean(dim=1)
    return entropy_per_img


def symmetric_kl_per_img_from_logits(logits_p, logits_q):

    log_p = F.log_softmax(logits_p, dim=1)
    log_q = F.log_softmax(logits_q, dim=1)
    p = torch.softmax(logits_p, dim=1)
    q = torch.softmax(logits_q, dim=1)

    kl_pq = F.kl_div(log_p, q, reduction="none").sum(dim=1)
    kl_qp = F.kl_div(log_q, p, reduction="none").sum(dim=1)

    symkl = 0.5 * (kl_pq + kl_qp)
    per_img_symkl = symkl.flatten(1).mean(dim=1)
    return per_img_symkl


def compute_three_way_disagree_per_img(pred_s1, pred_s2, pred_t):

    d_s1_s2 = symmetric_kl_per_img_from_logits(pred_s1, pred_s2)
    d_s1_t = symmetric_kl_per_img_from_logits(pred_s1, pred_t)
    d_s2_t = symmetric_kl_per_img_from_logits(pred_s2, pred_t)

    disagree_per_img = (d_s1_s2 + d_s1_t + d_s2_t) / 3.0
    return disagree_per_img


def compute_hard_easy_gap_per_img_from_maps(aug_map, ent_map, hard_voxel_ratio):

    if aug_map.dim() == 5:
        aug_map = aug_map.squeeze(1)

    B = aug_map.shape[0]
    aug_flat = aug_map.reshape(B, -1)
    ent_flat = ent_map.reshape(B, -1)

    N = aug_flat.shape[1]
    hard_count = int(N * hard_voxel_ratio)

    if hard_count <= 0 or hard_count >= N:
        zero = torch.zeros(B, device=aug_map.device, dtype=aug_map.dtype)
        return zero, zero, zero

    sorted_idx = torch.argsort(aug_flat, dim=1, descending=True)
    hard_idx = sorted_idx[:, :hard_count]
    easy_idx = sorted_idx[:, hard_count:]

    hard_ent = torch.gather(ent_flat, dim=1, index=hard_idx)
    easy_ent = torch.gather(ent_flat, dim=1, index=easy_idx)

    hard_mean_per_img = hard_ent.mean(dim=1)
    easy_mean_per_img = easy_ent.mean(dim=1)
    gap_per_img = hard_mean_per_img - easy_mean_per_img

    return gap_per_img, hard_mean_per_img, easy_mean_per_img
