import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from numerical_safety import check_checkpoint, check_numerical_policy, require_finite, safe_optimizer_step
from train_imagenet1k import atomic_torch_save, load_checkpoint, parse_args


class NumericalSafetyTests(unittest.TestCase):
    def test_corrupt_checkpoint_is_rejected_before_restore(self):
        checkpoint = {"model_state_dict": {"weight": torch.tensor([float('nan')])},
                      "ema_state_dict": {}, "optimizer_state_dict": {}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.pth'
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(FloatingPointError, 'model_state_dict.weight'):
                load_checkpoint(path, 'cpu')

    def test_corrupt_save_does_not_replace_last_good_checkpoint(self):
        good = {"model_state_dict": {"weight": torch.tensor([1.])},
                "ema_state_dict": {}, "optimizer_state_dict": {}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'last.pth'
            atomic_torch_save(good, path)
            bad = dict(good, optimizer_state_dict={"state": {0: {"exp_avg": torch.tensor(float('inf'))}}})
            with self.assertRaises(FloatingPointError):
                atomic_torch_save(bad, path)
            self.assertEqual(load_checkpoint(path, 'cpu')['model_state_dict']['weight'].item(), 1.)

    def test_bad_gradient_does_not_change_parameter_or_adam_state(self):
        model = nn.Linear(1, 1, bias=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        before = model.weight.detach().clone()
        model.weight.grad = torch.full_like(model.weight, float('nan'))
        with self.assertRaises(FloatingPointError):
            safe_optimizer_step(model, optimizer, 1.)
        self.assertTrue(torch.equal(before, model.weight))
        self.assertEqual(len(optimizer.state), 0)

    def test_finite_exploding_gradient_is_clipped(self):
        model = nn.Linear(1, 1, bias=False)
        optimizer = torch.optim.SGD(model.parameters(), lr=1.)
        before = model.weight.detach().clone()
        model.weight.grad = torch.full_like(model.weight, 1e8)
        self.assertGreater(safe_optimizer_step(model, optimizer, 1.), 1e7)
        self.assertLessEqual((model.weight - before).abs().max().item(), 1.00001)

    def test_invalid_validation_metrics_and_bn_variance_are_rejected(self):
        with self.assertRaises(FloatingPointError):
            require_finite({'raw': {'loss': float('nan')}}, 'metrics')
        with self.assertRaises(FloatingPointError):
            check_checkpoint({'model_state_dict': {'bn.running_var': torch.tensor([-1.])},
                              'ema_state_dict': {}, 'optimizer_state_dict': {}})

    def test_invalid_clipping_and_probe_limits_are_rejected(self):
        for arguments in (('--max-grad-norm', 'nan'), ('--max-grad-norm', '0'),
                          ('--max-updates-this-run', '0')):
            with self.assertRaises(SystemExit):
                parse_args(arguments)

    def test_recovery_resume_rejects_precision_or_clipping_changes(self):
        saved = dict(numerics_version=1, amp=False, max_grad_norm=1.)
        check_numerical_policy(saved, False, 1.)
        for amp, norm in ((True, 1.), (False, 2.)):
            with self.assertRaises(ValueError):
                check_numerical_policy(saved, amp, norm)

    def test_legacy_policy_can_seed_recovery(self):
        check_numerical_policy(dict(amp=True), False, 1.)


if __name__ == '__main__':
    unittest.main()
