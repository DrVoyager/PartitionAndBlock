from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from calibrated_evaluation import file_sha256, load_inference, tensor_digest
from mobilevit_pb import APPLE_CVNETS_COMMIT, PBFusion
from pretrained_weights import initialize, read_teacher
import train_pretrained as trainer
import training_support as shared


ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device('cpu')


class OriginalPBTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_historical_source_and_forward_parity(self):
        reference = ROOT.parent / 'mobilevit_pb.py'
        if not reference.is_file():
            self.skipTest('External historical source is only needed for the repository parity check')
        self.assertEqual(file_sha256(reference), file_sha256(ROOT / 'source/mobilevit_pb.py'))
        spec = importlib.util.spec_from_file_location('historical_epoch93_model', reference)
        historical = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(historical)
        torch.manual_seed(42)
        original = historical.PartitionBlockMobileViTSmall().eval()
        candidate = trainer.make_model(42).eval()
        self.assertEqual(tensor_digest(original.state_dict().items()),
                         tensor_digest(candidate.state_dict().items()))
        candidate.load_state_dict(original.state_dict(), strict=True)
        sample = torch.randn(2, 3, 256, 256)
        with torch.inference_mode():
            torch.testing.assert_close(candidate(sample), original(sample), atol=0, rtol=0)

    def test_model_configuration_routing_and_gradients(self):
        model = trainer.make_model(42).eval()
        self.assertEqual(APPLE_CVNETS_COMMIT, '9b4d544e46011407dc12cde3735422b5eb8dc265')
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 6128984)
        stem_conv, stem_norm, stem_act = model.client
        self.assertEqual((stem_conv.in_channels, stem_conv.out_channels,
                          stem_conv.kernel_size, stem_conv.stride), (3, 16, (3, 3), (2, 2)))
        self.assertIsInstance(stem_norm, nn.BatchNorm2d)
        self.assertIsInstance(stem_act, nn.SiLU)
        self.assertEqual([len(x[1].global_rep)-1 for x in model.server_backbone[2:5]], [2, 4, 3])
        for stage, width in zip(model.server_backbone[2:5], [144, 192, 240]):
            block = stage[1]
            self.assertEqual(block.local[1].out_channels, width)
            self.assertEqual(block.global_rep[0].attn.num_heads, 4)
        layers = list(model.protected.feature_extractor)
        for i, (cin, cout, stride) in enumerate([(16,32,1),(32,64,2),(64,128,2),(128,128,1)]):
            conv, norm, activation = layers[3*i:3*i+3]
            self.assertEqual((conv.in_channels, conv.out_channels, conv.kernel_size,
                              conv.padding, conv.stride), (cin, cout, (3,3), (1,1), (stride,stride)))
            self.assertIsInstance(norm, nn.GroupNorm)
            self.assertEqual(norm.num_groups, 8)
            self.assertIsInstance(activation, nn.GELU)
        self.assertEqual(model.protected.pool.output_size, (2, 2))
        self.assertEqual(tuple(model.protected.projection[1].weight.shape), (256, 512))
        self.assertEqual(tuple(model.ordinary[2].weight.shape), (256, 640))
        self.assertIs(type(model.fusion), PBFusion)
        self.assertEqual([type(m) for m in model.fusion.merge],
                         [nn.Linear, nn.ReLU, nn.Dropout, nn.Linear, nn.ReLU, nn.Linear])
        self.assertEqual(model.fusion.merge[2].p, .3)
        self.assertEqual([tuple(m.weight.shape) for m in model.fusion.merge if isinstance(m,nn.Linear)],
                         [(512,512),(256,512),(1000,256)])
        x = torch.randn(2, 3, 256, 256)
        stem = model.client(x)
        self.assertEqual(tuple(stem.shape), (2, 16, 128, 128))
        self.assertEqual(model.central_partition_bounds(stem), (43, 85, 43, 85))
        torch.testing.assert_close(model.protected_crop(stem), stem[:,:,43:85,43:85])
        self.assertIsInstance(model.mask_fill, nn.Parameter)
        self.assertEqual(torch.count_nonzero(model.mask_fill).item(), 0)
        with torch.no_grad():
            model.mask_fill.fill_(.25)
        expected = stem.detach().clone()
        expected[:,:,43:85,43:85] = .25
        changed = stem.detach().clone()
        changed[:,:,43:85,43:85] += 3
        torch.testing.assert_close(model.masked_feature(changed), expected, atol=0, rtol=0)
        protected, ordinary = model.forward_parts(x)
        self.assertEqual(protected.shape, (2, 256))
        self.assertEqual(ordinary.shape, (2, 256))
        logits = model(x)
        torch.testing.assert_close(logits, model.fusion.merge(torch.cat((protected, ordinary), dim=1)))
        self.assertEqual(logits.shape, (2, 1000))
        self.assertTrue(torch.isfinite(logits).all())
        logits.square().mean().backward()
        for prefix in ('client.', 'server_backbone.', 'protected.', 'ordinary.', 'fusion.', 'mask_fill'):
            grads = [p.grad for k,p in model.named_parameters() if k.startswith(prefix)]
            self.assertTrue(grads and all(g is not None and torch.isfinite(g).all() for g in grads), prefix)
            self.assertTrue(any(torch.count_nonzero(g) for g in grads), prefix)

    def test_exact_transfer_from_real_baseline(self):
        path = os.getenv('ORIGINAL_PB_TEST_TEACHER')
        if not path:
            self.skipTest('Set ORIGINAL_PB_TEST_TEACHER to a verified local baseline copy')
        teacher = read_teacher(Path(path))
        model = trainer.make_model(42)
        before = {k: v.clone() for k,v in model.state_dict().items()}
        transfer = initialize(model, teacher)
        self.assertEqual((transfer['state_tensors'], transfer['parameter_tensors'],
                          transfer['buffers'], transfer['trainable_parameters']), (309, 213, 96, 4937632))
        self.assertEqual(transfer['excluded'], ['classifier.3.bias','classifier.3.weight'])
        for k,v in transfer['mapping'].items():
            torch.testing.assert_close(model.state_dict()[v], teacher[k], atol=0, rtol=0)
        for k in transfer['newly_initialized']:
            self.assertTrue(torch.equal(model.state_dict()[k],before[k]), k)
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            partial = dict(teacher)
            partial.pop('stem.0.weight')
            initialize(model, partial)
        with self.assertRaisesRegex(ValueError,'Incompatible tensor'):
            initialize(model, dict(teacher, **{'stem.0.weight':torch.ones(1)}))
        with self.assertRaisesRegex(ValueError,'digest|checksum'):
            with tempfile.TemporaryDirectory() as temp:
                bad = Path(temp)/'bad.pth'
                bad.write_text('wrong file')
                read_teacher(bad)
        report_path = os.getenv('ORIGINAL_PB_MAPPING_REPORT')
        if report_path:
            Path(report_path).write_text(json.dumps(transfer,indent=2,sort_keys=True)+'\n',encoding='utf-8')

    def test_optimizer_schedule_and_locked_recipe(self):
        model = trainer.make_model(42)
        optimizer = trainer.make_optimizer(model)
        self.assertFalse(optimizer.state)
        names = {id(p): k for k,p in model.named_parameters()}
        groups = optimizer.param_groups
        flattened = [id(p) for group in groups for p in group['params']]
        self.assertCountEqual(flattened, names.keys())
        for group in groups:
            self.assertEqual(group['weight_decay'], .01)
            for p in group['params']:
                self.assertEqual(group['name']=='backbone', names[id(p)].startswith(('client.','server_backbone.')))
        self.assertEqual((trainer.EPOCHS, trainer.BATCH*trainer.ACCUM, trainer.UPDATES), (100,1024,1251))
        self.assertEqual(shared.TRAIN_SIZE-1024*1251, 143)
        for peak in trainer.PEAKS.values():
            for update,factor in [(1,.1),(1251,1.),(125100,.05)]:
                self.assertAlmostEqual(trainer.schedule(update,peak), factor*peak)
            with self.assertRaises(ValueError):
                trainer.schedule(125101,peak)
        config = json.loads((ROOT/'experiment_config.json').read_text())
        args = fixture_args(SimpleNamespace(resolve=lambda: config['dataset']))
        self.assertEqual(trainer.recipe(args), config)


def fixture_args(dataset, resume=False, cap=100):
    return SimpleNamespace(dataset=dataset, seed=42, workers=2, cap=cap,
                           initial_validation=False, resume=resume,
                           calibration_images=16384, calibration_batch_size=32,
                           calibration_workers=2, evaluation_batch_size=32)


class TinyFusion(nn.Linear):
    def forward(self, protected, ordinary):
        return super().forward(nn.functional.dropout(torch.cat((protected, ordinary), dim=1), .3, self.training))


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.client = nn.Sequential(nn.Conv2d(3,4,1), nn.BatchNorm2d(4))
        self.server_backbone = nn.Linear(4,4)
        self.protected = nn.Linear(4,4)
        self.ordinary = nn.Linear(4,4)
        self.fusion = TinyFusion(8,5)

    def forward_parts(self, x):
        y = self.client(x).mean((2,3))
        return self.protected(y), self.ordinary(self.server_backbone(y))

    def forward(self, x):
        return self.fusion(*self.forward_parts(x))


class TrainingTests(unittest.TestCase):
    def test_accumulation_and_ema_against_manual_reference(self):
        torch.manual_seed(42)
        model = TinyModel()
        manual = deepcopy(model)
        ema = deepcopy(model).eval().requires_grad_(False)
        old = deepcopy(ema.state_dict())
        batches = [(torch.rand(2,3,8,8),torch.tensor([0,1])) for _ in range(5)]
        loss = nn.CrossEntropyLoss(label_smoothing=.1)
        optimizer = trainer.make_optimizer(model)
        manual_opt = trainer.make_optimizer(manual)
        rng_before = torch.get_rng_state()
        for update in (1, 2):
            for x,y in batches[2*(update-1):2*update]:
                (loss(manual(x),y)/2).backward()
            with patch.object(trainer,'UPDATES',2):
                for group in manual_opt.param_groups:
                    group['lr'] = trainer.schedule(update,trainer.PEAKS[group['name']])
            torch.nn.utils.clip_grad_norm_(manual.parameters(),1.)
            manual_opt.step()
            manual_opt.zero_grad(set_to_none=True)
            for k,v in manual.state_dict().items():
                if v.is_floating_point():
                    old[k].mul_(trainer.EMA).add_(v,alpha=1-trainer.EMA)
                else:
                    old[k].copy_(v)
        torch.set_rng_state(rng_before)
        with patch.multiple(trainer,ACCUM=2,UPDATES=2), patch.object(trainer,'emit'):
            trainer.training_epoch(model,ema,optimizer,batches,loss,CPU,0,1)
        self.assertEqual(tensor_digest(model.state_dict().items()),tensor_digest(manual.state_dict().items()))
        self.assertTrue(all(state['step'].item()==2 for state in optimizer.state.values()))
        for k,v in ema.state_dict().items():
            torch.testing.assert_close(v,old[k],atol=0,rtol=0)
        self.assertEqual(model.client[1].num_batches_tracked.item(),4)

    def test_fresh_resume_validation_and_horizon_through_run(self):
        torch.manual_seed(7)
        data = TensorDataset(torch.rand(100,3,8,8),torch.arange(100)%5)
        validation = torch.utils.data.Subset(data,range(12))
        def fixture_loaders(*_):
            return DataLoader(data,batch_size=2,drop_last=True),DataLoader(validation),torch.Generator()
        def fixture_epoch_loader(*_):
            return DataLoader(data,batch_size=2,drop_last=True)
        def make_fixture(seed):
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                return TinyModel()
        with tempfile.TemporaryDirectory() as temp, \
             patch.multiple(trainer,EPOCHS=2,BATCH=2,ACCUM=2,UPDATES=25), \
             patch.multiple(shared,VALIDATION_SIZE=12,make_loaders=fixture_loaders), \
             patch.object(trainer,'epoch_loader',fixture_epoch_loader), \
             patch.object(trainer,'make_model',make_fixture), \
             patch.object(trainer,'read_teacher',return_value={}) as teacher, \
             patch.object(trainer,'initialize',return_value={'method':'direct'}), \
             patch.object(trainer,'training_device',return_value=CPU), \
             patch.object(trainer,'emit'), \
             patch.object(trainer,'signal',SimpleNamespace(signal=lambda *_:None,SIGUSR1=1,SIGTERM=2)), \
             patch.object(torch.cuda,'reset_peak_memory_stats'), \
             patch.object(torch.cuda,'max_memory_allocated',return_value=0), \
             patch.object(shared,'slurm_allocation_end_time',return_value=None):
            root = Path(temp)/'split'
            root.mkdir()
            args = fixture_args(root,cap=1)
            args.calibration_images, args.calibration_batch_size = 8, 2
            args.calibration_workers, args.evaluation_batch_size = 0, 2
            trainer.run(args,root)
            first_path = trainer.resolve_latest(root)
            first = shared.load_checkpoint(first_path,CPU)
            self.assertEqual((first['epoch'],first['optimizer_update']), (1,25))
            first_sha = file_sha256(first_path)
            args.resume, args.cap = True, 2
            with patch.object(shared, 'slurm_allocation_end_time', return_value=1):
                trainer.run(args,root)
            self.assertEqual(trainer.resolve_latest(root), first_path)
            trainer.run(args,root)
            self.assertEqual(teacher.call_count,1)
            self.assertEqual(file_sha256(first_path),first_sha)
            last = shared.load_checkpoint(trainer.resolve_latest(root),CPU)
            self.assertEqual((last['epoch'],last['optimizer_update']), (2,50))
            self.assertEqual(last['sampler']['next_epoch'],3)
            self.assertTrue(all(s['step'].item()==50 for s in last['optimizer_state_dict']['state'].values()))
            for key, record in last['history'][-1]['inference'].items():
                candidate = make_fixture(43).eval()
                artifact = load_inference(record['artifact'],record['artifact_sha256'])
                candidate.load_state_dict(artifact['model_state_dict'])
                observed = trainer.evaluate_classifier(candidate,
                    DataLoader(validation,batch_size=2),nn.CrossEntropyLoss(label_smoothing=.1),CPU)
                self.assertEqual(observed,record['metrics'])
                self.assertEqual(set(observed),{'top1','top5','loss'})
                self.assertEqual(artifact['model_state_dict']['client.1.num_batches_tracked'].item(),4)
                self.assertEqual(record['identity']['weights'],key)
            count = len(list((root/'checkpoints').glob('*.pth')))
            trainer.run(args,root)
            self.assertEqual(len(list((root/'checkpoints').glob('*.pth'))),count)
            self.assertEqual(teacher.call_count,1)
            whole = Path(temp)/'whole'
            whole.mkdir()
            args.resume=False
            trainer.run(args,whole)
            direct = shared.load_checkpoint(trainer.resolve_latest(whole),CPU)
            for key in ('model_state_dict','ema_state_dict'):
                self.assertEqual(tensor_digest(direct[key].items()),tensor_digest(last[key].items()))
            with self.assertRaisesRegex(ValueError,'same-run'):
                trainer.validate_resume_config(last,dict(last['config'],seed=43))
            self.assertNotEqual(last['config']['architecture'],'B')
