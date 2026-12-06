import math
import unittest

import torch

from methods.losses import pseudo_label_loss, symmetric_kl_loss_3d


class TestLosses(unittest.TestCase):
    def test_student_kl_is_symmetric_and_matches_two_direction_mean(self):
        shape = (1, 2, 1, 1, 1)
        p = torch.tensor([math.log(4), 0.0]).reshape(shape).requires_grad_()
        q = torch.zeros(shape, requires_grad=True)
        result = symmetric_kl_loss_3d(p, q)
        torch.testing.assert_close(result, symmetric_kl_loss_3d(q, p))
        torch.testing.assert_close(result, torch.tensor(0.15 * math.log(4)))
        gradients = torch.autograd.grad(result, (p, q))
        for grad in gradients:
            self.assertTrue(torch.isfinite(grad).all().item())
            self.assertGreater(grad.abs().sum().item(), 0.0)

    def test_student_kl_has_finite_gradients_with_saturated_logits(self):
        shape = (1, 2, 1, 1, 1)
        p = torch.tensor([1000.0, -1000.0]).reshape(shape).requires_grad_()
        q = (-p.detach()).requires_grad_()
        result = symmetric_kl_loss_3d(p, q)
        self.assertTrue(torch.isfinite(result).item())
        for grad in torch.autograd.grad(result, (p, q)):
            self.assertTrue(torch.isfinite(grad).all().item())

    def test_all_rejected_pseudo_labels_return_differentiable_zero(self):
        logits = torch.randn((2, 2, 2, 2, 2), requires_grad=True)
        target = torch.zeros((2, 2, 2, 2), dtype=torch.long)
        valid = torch.zeros_like(target, dtype=torch.bool)
        args = {
            "num_classes": 2,
            "pseudo_ignore_index": -100,
            "dice_valid_images_only": False,
            "ce_loss_weight": 0.5,
            "dice_loss_weight": 0.5,
        }
        result = pseudo_label_loss(logits, target, valid, args)
        self.assertEqual(result.item(), 0.0)
        (grad,) = torch.autograd.grad(result, logits)
        torch.testing.assert_close(grad, torch.zeros_like(grad))


if __name__ == "__main__":
    unittest.main()
