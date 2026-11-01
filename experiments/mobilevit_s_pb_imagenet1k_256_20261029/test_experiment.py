import unittest
import ast
from pathlib import Path
import torch
from torch import nn
from train_imagenet1k import (END_LR, PEAK_LR, START_LR, SCHEDULER_NAME,
                               TOTAL_EPOCHS, TRAIN_SIZE, WARMUP_UPDATES,
                               checkpoint_compatibility, lr_for_update, parse_args)
from mobilevit_pb import PartitionBlockMobileViTSmall, ProtectedEncoder, parameter_count

class PBTests(unittest.TestCase):
    def setUp(self): self.model=PartitionBlockMobileViTSmall().eval()
    def test_shapes_and_parameter_independence(self):
        self.assertEqual(self.model.client(torch.randn(1,3,256,256)).shape,(1,16,128,128))
        self.assertEqual(self.model.protected_crop(torch.randn(2,16,128,128)).shape,(2,16,42,42))
        self.assertEqual(parameter_count(PartitionBlockMobileViTSmall(mask_side=42)), parameter_count(PartitionBlockMobileViTSmall(mask_side=10)))
        self.assertEqual(self.model(torch.randn(1,3,256,256)).shape,(1,1000))
        self.assertEqual(sum(1 for n in ast.walk(ast.parse(Path('mobilevit_pb.py').read_text()))
                            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                            and n.func.id == 'MobileViTBackbone'), 1)
        self.assertEqual(parameter_count(self.model), 6_128_984)
        self.assertFalse(hasattr(self.model, 'classifier'))
        self.assertEqual(len(self.model.server_backbone), 6)
        self.assertTrue(all(torch.isfinite(p).all() for p in self.model.parameters()))

    def test_parameter_breakdown_matches_current_definitions(self):
        model = PartitionBlockMobileViTSmall(mask_side=42).eval()
        breakdown = {
            "client_stem": parameter_count(model.client),
            "ordinary_server_stages": sum(parameter_count(stage) for stage in model.server_backbone),
            "ordinary_projection": parameter_count(model.ordinary),
            "protected_encoder": parameter_count(model.protected),
            "merging_classifier": parameter_count(model.fusion),
            "learned_mask_fill": model.mask_fill.numel(),
        }
        self.assertEqual(breakdown, {
            "client_stem": 464,
            "ordinary_server_stages": 4_937_168,
            "ordinary_projection": 164_096,
            "protected_encoder": 376_256,
            "merging_classifier": 650_984,
            "learned_mask_fill": 16,
        })
        self.assertEqual(sum(breakdown.values()), 6_128_984)

    def test_validation_and_padding(self):
        for kwargs in ({'mask_side': 0}, {'mask_side': 129}, {'protected_pool_size': 0},
                       {'protected_width': 0}, {'num_classes': 0}):
            with self.assertRaises(ValueError): PartitionBlockMobileViTSmall(**kwargs)
        padded=PartitionBlockMobileViTSmall(mask_side=42).protected_crop(torch.randn(1,16,16,16))
        self.assertEqual(tuple(padded.shape),(1,16,42,42))
        small=PartitionBlockMobileViTSmall(mask_side=10)
        self.assertEqual(tuple(small.protected_crop(torch.randn(1,16,16,16)).shape),(1,16,10,10))
    def test_security_boundary_and_gradients(self):
        x=torch.randn(2,3,64,64,requires_grad=True); m=PartitionBlockMobileViTSmall().train()
        s=m.client(x); visible=m.masked_feature(s); changed=s.detach().clone(); hs,he,ws,we=m.central_partition_bounds(s); changed[:,:,hs:he,ws:we]+=100
        self.assertTrue(torch.equal(visible,m.masked_feature(changed)))
        p,o=m.forward_parts(x); loss=(p.square().mean()+o.square().mean()+m(x).square().mean()); loss.backward()
        self.assertIsNotNone(x.grad); self.assertIsNotNone(m.mask_fill.grad); self.assertTrue(any(p.grad is not None for p in m.protected.parameters()))
    def test_finite_backward(self):
        m=PartitionBlockMobileViTSmall(); y=m(torch.randn(1,3,64,64)); self.assertTrue(torch.isfinite(y).all()); nn.CrossEntropyLoss()(y,torch.tensor([3])).backward()

    def test_default_training_horizon_and_final_learning_rate(self):
        args = parse_args(())
        self.assertEqual(TOTAL_EPOCHS, 100)
        self.assertEqual(args.epochs, 100)
        total_updates = (TRAIN_SIZE // args.effective_batch_size) * args.epochs
        self.assertEqual(lr_for_update(total_updates, total_updates), END_LR)
        self.assertGreater(total_updates, WARMUP_UPDATES)

    def test_checkpoint_restoration_preserves_100_epoch_schedule(self):
        args = parse_args(("--epochs", "100"))
        total_updates = (TRAIN_SIZE // args.effective_batch_size) * args.epochs
        config = {
            "model_type": "mobilevit_s_pb", "pb_source_commit": "0c0dc8cc46b1241ad0f1ecd1d2a756042ec58677",
            "split_name": "stem", "split_feature_shape": [16, 128, 128], "mask_side": 42,
            "mask_fill": "learned", "protected_width": 1.0, "protected_pool_size": 2,
            "protected_embedding_dim": 256, "ordinary_embedding_dim": 256, "variant": "mobilevit_s_pb",
            "dataset_id": "benjamin-paine/imagenet-1k-256x256",
            "dataset_revision": "1bd0400450249a7fe90c0aece37d0d03e7ea956a", "image_size": 256,
            "num_classes": 1000, "epochs": 100, "total_epochs": 100, "total_updates": total_updates,
            "batch_size": args.batch_size, "accumulation_steps": args.accumulation_steps,
            "effective_batch_size": args.effective_batch_size, "ema_decay": args.ema_decay,
            "optimizer": "adamw", "scheduler": SCHEDULER_NAME, "warmup_updates": WARMUP_UPDATES,
            "start_lr": START_LR, "peak_lr": PEAK_LR, "end_lr": END_LR,
        }
        checkpoint = {"config": config, "scheduler_state_dict": {
            "name": SCHEDULER_NAME, "total_epochs": 100, "total_updates": total_updates,
        }, "total_epochs": 100, "image_size": 256, "num_classes": 1000,
                      "model_type": "mobilevit_s_pb"}
        checkpoint_compatibility(args, checkpoint)
        checkpoint["scheduler_state_dict"]["total_updates"] = total_updates + 1
        with self.assertRaisesRegex(ValueError, "total_updates"):
            checkpoint_compatibility(args, checkpoint)

if __name__ == '__main__': unittest.main()
