from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import torch

from architecture_b import PARAMETERS
from calibrated_evaluation import tensor_digest
from pretrained_weights import initialize, read_teacher
import train_imagenet1k as shared
from train_pretrained import (ACCUM, BATCH, EMA, EPOCHS, PEAKS, UPDATES,
                              make_model, make_optimizer, schedule, validate_resume_config)


class ArchitectureBTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.teacher = read_teacher()

    def test_fresh_baseline_mapping_and_fusion_initialization(self):
        old, new = make_model('original',42), make_model('layernorm',42)
        for model in (old,new):
            report = initialize(model,self.teacher,'direct')
            self.assertEqual((report['state_tensors'],report['trainable_parameters']), (309,4937632))
            for key, value in report['mapping'].items():
                torch.testing.assert_close(model.state_dict()[value], self.teacher[key], rtol=0, atol=0)
        for key, value in old.state_dict().items():
            torch.testing.assert_close(new.state_dict()[key],value,rtol=0,atol=0)
        self.assertEqual(len(make_optimizer(new).state),0)
        self.assertEqual(sum(x.numel() for x in old.parameters()), PARAMETERS['original'])
        self.assertEqual(sum(x.numel() for x in new.parameters()), PARAMETERS['layernorm'])

    def test_dimensions_protected_routing_and_gradients(self):
        for fusion in ('original','layernorm'):
            with self.subTest(fusion=fusion):
                model=make_model(fusion,42).eval()
                stem=model.client(torch.randn(2,3,256,256))
                crop=model.protected_crop(stem)
                self.assertEqual(crop.shape,(2,16,42,42))
                self.assertEqual(len([m for m in model.protected.modules() if isinstance(m,torch.nn.Conv2d)]),4)
                self.assertEqual(model.protected.pool.output_size,(3,3))
                self.assertEqual(model.protected.projection[1].weight.shape,(256,1152))
                hs,he,ws,we=model.central_partition_bounds(stem)
                changed=stem.detach().clone()
                changed[:,:,hs:he,ws:we]+=3
                torch.testing.assert_close(model.masked_feature(stem),model.masked_feature(changed),rtol=0,atol=0)
                torch.testing.assert_close(crop,stem[:,:,hs:he,ws:we])
                self.assertFalse(torch.equal(crop,model.protected_crop(changed)))
                protected,ordinary=model.forward_parts(torch.randn(2,3,256,256))
                self.assertEqual(protected.shape,ordinary.shape)
                self.assertEqual(protected.shape,(2,256))
                logits=model.fusion(protected,ordinary)
                self.assertEqual(logits.shape,(2,1000))
                logits.square().mean().backward()
                for prefix in ('protected.','ordinary.','server_backbone.','client.','fusion.'):
                    grads=[p.grad for k,p in model.named_parameters() if k.startswith(prefix)]
                    self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
                    self.assertTrue(any(g.abs().max()>0 for g in grads))
                if fusion=='layernorm':
                    torch.testing.assert_close(model.fusion.protected_norm(protected).mean(-1),torch.zeros(2),atol=1e-6,rtol=0)

    def test_schedule_and_optimizer_group_membership(self):
        model=make_model('layernorm',42)
        optimizer=make_optimizer(model)
        names={id(p):k for k,p in model.named_parameters()}
        self.assertEqual([g['name'] for g in optimizer.param_groups],['backbone','new'])
        self.assertEqual(sum(len(g['params']) for g in optimizer.param_groups),len(names))
        for group in optimizer.param_groups:
            self.assertTrue(all(names[id(p)].startswith(('client.','server_backbone.')) ==
                                (group['name']=='backbone') for p in group['params']))
        self.assertEqual((EPOCHS,BATCH*ACCUM,UPDATES,EPOCHS*UPDATES),(100,1024,1251,125100))
        for peak in PEAKS.values():
            self.assertAlmostEqual(schedule(1,peak),.1*peak)
            self.assertAlmostEqual(schedule(1251,peak),peak)
            self.assertAlmostEqual(schedule(125100,peak),.05*peak)
            self.assertGreater(schedule(6255,peak),schedule(62550,peak))
            with self.assertRaises(ValueError):
                schedule(125101,peak)

    def test_resume_roundtrip_and_incompatible_fusion_rejection(self):
        model=make_model('layernorm',42)
        optimizer=make_optimizer(model)
        ema=deepcopy(model).eval().requires_grad_(False)
        model(torch.randn(1,3,256,256)).square().mean().backward()
        optimizer.step()
        shared.update_ema(ema,model,EMA)
        recipe={'fusion':'layernorm','horizon':100}
        state=dict(checkpoint_kind='training_resume',epoch=1,optimizer_update=1251,config=recipe,
                   scheduler_state_dict=dict(total_updates=125100,update=1251,peaks=PEAKS),
                   model_state_dict=model.state_dict(),ema_state_dict=ema.state_dict(),
                   optimizer_state_dict=optimizer.state_dict(),rng_state=shared.rng_state(torch.Generator()))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'roundtrip.pth'
            shared.atomic_torch_save(state,path)
            loaded=shared.load_checkpoint(path,'cpu')
        validate_resume_config(loaded,recipe)
        with self.assertRaises(ValueError):
            validate_resume_config(loaded,dict(recipe,fusion='original'))
        reloaded=make_model('layernorm',43)
        reloaded.load_state_dict(loaded['model_state_dict'])
        ema_reload=make_model('layernorm',43)
        ema_reload.load_state_dict(loaded['ema_state_dict'])
        adam_reload=make_optimizer(reloaded)
        adam_reload.load_state_dict(loaded['optimizer_state_dict'])
        self.assertEqual(tensor_digest(model.state_dict().items()),tensor_digest(reloaded.state_dict().items()))
        self.assertEqual(tensor_digest(ema.state_dict().items()),tensor_digest(ema_reload.state_dict().items()))
        for key, values in optimizer.state_dict()['state'].items():
            for field, value in values.items():
                torch.testing.assert_close(adam_reload.state_dict()['state'][key][field],value,rtol=0,atol=0)


if __name__=='__main__':
    unittest.main()
