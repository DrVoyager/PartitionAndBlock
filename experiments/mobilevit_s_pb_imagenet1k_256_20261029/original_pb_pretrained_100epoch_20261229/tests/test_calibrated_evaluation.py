import copy
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from calibrated_evaluation import (
    calibration_factory, evaluation_policy, export_and_evaluate, file_sha256,
    load_best, load_inference, publish_best, tensor_digest,
)
from types import SimpleNamespace
from training_support import atomic_torch_save, load_checkpoint, seed_worker


class SmallModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm2d(3)
        self.dropout = nn.Dropout(.5)
        self.head = nn.Linear(3, 4)

    def forward(self, images):
        return self.head(self.dropout(self.bn(images).mean((2, 3))))


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = SmallModel().train()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=.01)
        self.images = torch.randn(24, 3, 8, 8) + 5
        self.labels = torch.arange(24) % 4
        self.dataset = TensorDataset(self.images, self.labels)
        nn.functional.cross_entropy(self.model(self.images[:4]), self.labels[:4]).backward()
        self.optimizer.step(); self.optimizer.zero_grad(set_to_none=True)
        self.policy = evaluation_policy(SimpleNamespace(
            calibration_images=16, calibration_batch_size=4,
            calibration_workers=0, evaluation_batch_size=4))
        self.factory, self.index_sha = calibration_factory(self.dataset, self.policy, seed_worker)
        self.validation = DataLoader(self.dataset, batch_size=4)  # Exercises global torch RNG isolation.
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.identity = dict(epoch=65, optimizer_update=81315, weights='raw',
                             calibration_indices_sha256=self.index_sha)

    def evaluate(self, candidate, batches):
        candidate.eval()
        self.assertFalse(candidate.dropout.training)
        correct, total = 0, 0
        with torch.inference_mode():
            for images, labels in batches:
                correct += candidate(images).argmax(1).eq(labels).sum().item()
                total += len(labels)
        return dict(top1=100 * correct / total, top5=100., loss=1.)

    def export(self):
        return export_and_evaluate(self.model, self.factory, self.validation, self.evaluate,
                                   self.directory.name, self.identity, self.policy, torch.device('cpu'))

    def test_export_reload_reproduces_metrics_preserves_source_and_rng(self):
        before = tensor_digest(self.model.state_dict().items())
        py_rng, np_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
        result = self.export()
        self.assertEqual(before, tensor_digest(self.model.state_dict().items()))
        self.assertTrue(self.model.training)
        self.assertEqual(py_rng, random.getstate())
        self.assertTrue(np.array_equal(np_rng[1], np.random.get_state()[1]))
        self.assertEqual(np_rng[2:], np.random.get_state()[2:])
        self.assertTrue(torch.equal(torch_rng, torch.get_rng_state()))
        loaded = load_inference(result['artifact'], result['artifact_sha256'])
        self.assertNotEqual(before, loaded['model_state_sha256'])
        candidate = SmallModel()
        candidate.load_state_dict(loaded['model_state_dict'])
        self.assertEqual(self.evaluate(candidate, self.validation), result['metrics'])
        self.assertEqual(file_sha256(result['artifact']), result['artifact_sha256'])
        with self.assertRaisesRegex(ValueError, 'Inference-only'):
            load_checkpoint(result['artifact'], 'cpu')

    def test_calibration_preserves_exact_next_adam_update_across_resume(self):
        path = Path(self.directory.name) / 'resume.pth'
        state = dict(model_state_dict=self.model.state_dict(),
                     ema_state_dict=self.model.state_dict(),
                     optimizer_state_dict=self.optimizer.state_dict())
        atomic_torch_save(state, path)
        reference = SmallModel().train()
        saved = load_checkpoint(path, 'cpu')
        reference.load_state_dict(saved['model_state_dict'])
        ref_optimizer = torch.optim.AdamW(reference.parameters(), lr=.01)
        ref_optimizer.load_state_dict(saved['optimizer_state_dict'])
        source_sha = file_sha256(path)
        self.export()
        self.assertEqual(source_sha, file_sha256(path))
        for model, optimizer in [(self.model, self.optimizer), (reference, ref_optimizer)]:
            torch.manual_seed(91)
            nn.functional.cross_entropy(model(self.images[4:8]), self.labels[4:8]).backward()
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
        self.assertEqual(tensor_digest(self.model.state_dict().items()),
                         tensor_digest(reference.state_dict().items()))
        for a, b in zip(self.optimizer.state.values(), ref_optimizer.state.values()):
            for key in a:
                self.assertTrue(torch.equal(a[key], b[key]))

    def test_dropout_is_disabled_during_calibration(self):
        flags = []
        handle = self.model.dropout.register_forward_hook(lambda module, inputs, output: flags.append(module.training))
        try:
            self.export()
        finally:
            handle.remove()
        self.assertTrue(flags)
        self.assertFalse(any(flags))

    def test_failed_calibration_restores_rng_and_publishes_no_artifact(self):
        bad = DataLoader(TensorDataset(torch.full((4, 3, 8, 8), float('nan')), self.labels[:4]), batch_size=4)
        rng = torch.get_rng_state().clone()
        digest = tensor_digest(self.model.state_dict().items())
        with self.assertRaises(FloatingPointError):
            export_and_evaluate(self.model, lambda: bad, self.validation, self.evaluate,
                                self.directory.name, self.identity, self.policy, torch.device('cpu'))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(digest, tensor_digest(self.model.state_dict().items()))
        self.assertFalse(list(Path(self.directory.name).glob('*.pth')))

    def test_best_manifest_checks_policy_provenance_and_file_integrity(self):
        result = self.export()
        publish_best(self.directory.name, result)
        self.assertEqual(load_best(self.directory.name, 'raw', self.policy), result)
        changed = dict(self.policy, calibration_batch_size=8)
        with self.assertRaisesRegex(ValueError, 'policy'):
            load_best(self.directory.name, 'raw', changed)
        invalid = copy.deepcopy(result)
        invalid['identity']['epoch'] = 66
        with self.assertRaisesRegex(ValueError, 'provenance'):
            publish_best(self.directory.name, invalid)
        with Path(result['artifact']).open('ab') as handle:
            handle.write(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            load_best(self.directory.name, 'raw', self.policy)

    def test_calibration_loader_is_reproducible_and_does_not_advance_training_generator(self):
        train_generator = torch.Generator().manual_seed(12)
        before = train_generator.get_state().clone()
        first = list(self.factory())
        second = list(self.factory())
        self.assertTrue(all(torch.equal(a[0], b[0]) for a, b in zip(first, second)))
        self.assertTrue(torch.equal(before, train_generator.get_state()))

