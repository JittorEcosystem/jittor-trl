from types import SimpleNamespace as NS
import unittest
from jittor_trl_cuda.prefix import training_features


class Trainer:
    args = NS(dataloader_num_workers=0, gradient_accumulation_steps=1,gradient_checkpointing=False)
    accelerator = NS(num_processes=1)

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        batch = next(epoch_iterator, None)
        return ([batch], 4) if batch is not None else ([], None)


class TrainingTests(unittest.TestCase):
    def test_unsafe(self):
        trainer = Trainer()
        trainer.accelerator = NS(num_processes=2)
        with self.assertRaises(ValueError):
            with training_features(trainer, None, None, size=3, state_token=lambda _: 1,
                                   deterministic_order=True, independent=True):
                pass

    def test_pair_layout(self):
        from jittor_trl_cuda.prefix import _training_inputs
        def join(batch, *, padding_value, device, is_encoder_decoder):
            self.assertEqual(device, "cpu")
            self.assertFalse(is_encoder_decoder)
            return dict(concatenated_input_ids=batch["chosen"] + batch["rejected"],
                        concatenated_attention_mask=padding_value)
        owner = NS(pad_token_id=4, padding_value=7, accelerator=NS(device="cpu"),
                   concatenated_inputs=join)
        for layout, pad in (("cpo",4), ("orpo",7)):
            self.assertEqual(_training_inputs(owner, dict(chosen=[2,3], rejected=[1,0]), layout),
                             ([2,3,1,0], pad))

    def test_bounded_intervals(self):
        from jittor_trl_cuda.prefix import _group_extent
        for start, stop, cap, boundaries, expected in [
                (0,15,4,(5,),[3,2,4,3,3]), (0,15,5,(5,),[5,5,5]),
                (2,11,3,(4,8),[2,2,2,3]),(0,7,3,(),[3,3,1])]:
            seen=[]
            while start<stop:
                n=_group_extent(start,stop,cap,boundaries)
                self.assertTrue(0<n<=cap)
                self.assertFalse(any(start<x<start+n for x in boundaries))
                seen.append(n)
                start+=n
            self.assertEqual(seen,expected)
            self.assertEqual(_group_extent(stop,stop,cap,boundaries),0)

    def test_group_teacher_is_verified_before_first_use(self):
        try:
            import torch
            from jittor_transformers_cuda import projection_microbatches
        except ImportError:
            self.skipTest("Requires native Torch and Transformers extension")
        import copy
        class Result(dict):
            __getattr__ = dict.__getitem__
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = torch.nn.LayerNorm(3,bias=False)
                self.register_buffer("scale",torch.tensor(1.))
            def forward(self,input_ids,attention_mask,use_cache=False):
                x=input_ids.float() * self.scale
                if not self.training and case == "offset":
                    x=x+torch.tensor([0.,1.,0.])
                if not self.training and case == "error":
                    raise RuntimeError("independent teacher failure")
                return Result(last_hidden_state=self.norm(x))
        for case in ("offset","error","version","token","identical"):
            owner=Trainer()
            owner.state=NS(global_step=0,max_steps=2)
            owner.args=NS(**vars(owner.args),lmbda=0.,seq_kd=False)
            net=Net()
            teacher=copy.deepcopy(net,{id(net.scale):net.scale}).eval().requires_grad_(False)
            data=iter(dict(input_ids=torch.tensor([[1,3,8],[5,2,0]])+i,
                          attention_mask=torch.ones(2,3),use_cache=False) for i in range(2))
            epoch=[0]
            with training_features(owner, net, net.norm, size=2, teacher=teacher,
                                   teacher_norm=teacher.norm, state_token=lambda _:epoch[0],
                                   deterministic_order=True, independent=True) as stats:
                (batch,),_=owner.get_batch_samples(data,1,None)
                if case=="error":
                    with self.assertRaisesRegex(RuntimeError,"independent teacher failure"):
                        net(**batch)
                else:
                    y=net(**batch)
                    self.assertTrue(y.last_hidden_state.requires_grad)
                    self.assertEqual(stats["prefix"]["hits"],0)
                    self.assertEqual(stats["prefix"]["group_probes"],1)
                    if case=="version":
                        net.scale.mul_(-1)
                    if case=="token":
                        epoch[0]+=1
                    with torch.no_grad():
                        output=teacher(**batch).last_hidden_state
                        expected=Net.forward(teacher,**batch).last_hidden_state
                    self.assertTrue(torch.equal(output,expected))
                    self.assertEqual(stats["prefix"]["hits"],int(case=="identical"))
                    self.assertEqual(stats["prefix"]["pair_rejected"],int(case=="offset"))
            self.assertFalse(teacher.norm._forward_hooks)
            for m in (net,teacher):
                self.assertNotIn("forward",vars(m))

    def test_single_update_requires_offline_teacher(self):
        from jittor_trl_cuda.prefix import ReferenceGroups
        for size, option in ((1, False), (2, True), (True, True), (1, 1)):
            with self.assertRaises(ValueError):
                ReferenceGroups(size, independent=True, single_update=option)

    def test_padded_offline_window_preserves_singleton_calls(self):
        for size in (1, 5):
            with self.subTest(size=size):
                self._check_padded_window(size)

    def _check_padded_window(self, size):
        try:
            import torch
            from jittor_transformers_cuda import projection_microbatches
        except ImportError:
            self.skipTest("Requires native Torch and Transformers extension")
        import copy
        class Result(dict):
            __getattr__ = dict.__getitem__
        calls=[]
        class Body(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm=torch.nn.LayerNorm(3,bias=False)
            def forward(self,input_ids,attention_mask,use_cache=False):
                calls.append((self.training,len(input_ids)))
                # Batch-sensitive masking must never affect a singleton.
                x=input_ids.float()
                if len(x)>1:
                    x=x*attention_mask
                return Result(last_hidden_state=self.norm(x))
        owner=Trainer()
        owner.state=NS(global_step=0,max_steps=5)
        owner.args=NS(**vars(owner.args),lmbda=0.,seq_kd=False)
        student=Body()
        teacher=copy.deepcopy(student).eval().requires_grad_(False)
        stream=iter(dict(input_ids=torch.tensor([[7,3,i+1]]),
                         attention_mask=torch.tensor([[1 if i==0 else 0,1,1]]),
                         use_cache=False) for i in range(5))
        with training_features(owner, student, student.norm, size=size, teacher=teacher,
                               teacher_norm=teacher.norm, state_token=lambda _:1,
                               deterministic_order=True, independent=True) as stats:
            for i in range(5):
                owner.state.global_step=i
                (batch,),_=owner.get_batch_samples(stream,1,None)
                expected=student.norm(batch["input_ids"].float())
                live=student(**batch).last_hidden_state
                self.assertTrue(torch.equal(live,expected))
                live.sum().backward()
                with torch.no_grad():
                    self.assertTrue(torch.equal(teacher(**batch).last_hidden_state,expected))
            self.assertEqual(stats["prefix"]["hits"],5)
            self.assertEqual(stats["prefix"]["group_probes"],1)
            self.assertEqual(stats["batching"]["split"],0)
            self.assertEqual(stats["batching"]["served"],5)
            self.assertEqual(stats["batching"]["checked"],1)
            if size == 1:
                self.assertEqual(stats["batching"]["single_updates"],5)
                self.assertEqual(stats["batching"]["groups"],5)
                self.assertEqual(calls,[(True,1)]*2+[(False,1)]+[(True,1)]*4)
            else:
                self.assertEqual(stats["batching"]["singleton_forwards"],5)
                self.assertEqual(calls,[(True,1)]*6+[(False,1)])

    def test_trajectory(self):
        try:
            import torch
            from jittor_transformers_cuda import projection_microbatches
        except ImportError:
            self.skipTest("Requires native Torch and Transformers extension")
        class Result(dict):
            __getattr__ = dict.__getitem__
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(3,3,bias=False).requires_grad_(False)
                self.norm = torch.nn.LayerNorm(3,bias=False)
            def forward(self, input_ids, attention_mask, use_cache=False, num_items_in_batch=None):
                x = self.fc(input_ids.float().unsqueeze(-1).expand(-1,-1,3))
                if getattr(self, "perturb_group", False) and x.shape[0] > 2:
                    x = x + torch.tensor([1.,0.,0.])
                return Result(last_hidden_state=self.norm(x))
        import copy
        torch.manual_seed(17)
        for size in (2,3,5,4,6,7,8):
            owner=Trainer()
            owner.state=NS(global_step=0,max_steps=7)
            net=Net()
            frozen = size in (4,7)
            if frozen:
                net.requires_grad_(False)
                net.accepts_loss_kwargs = size == 7
            kwargs={}
            if size in (6,8):
                net.perturb_group = size == 8
                teacher=copy.deepcopy(net,{id(net.fc.weight):net.fc.weight}).eval().requires_grad_(False)
                owner.args=NS(**vars(owner.args),lmbda=0.,seq_kd=False)
                kwargs=dict(teacher=teacher,teacher_norm=teacher.norm)
                for probability, seq, training in ((0.5, False, False), (0., True, False), (0., False, True)):
                    owner.args.lmbda, owner.args.seq_kd = probability, seq
                    teacher.train(training)
                    with self.assertRaisesRegex(ValueError, "offline teacher"):
                        with training_features(owner, net, net.norm, size=size, state_token=lambda m:1,
                                               independent=True, deterministic_order=True, **kwargs):
                            self.fail("Online or training-mode teacher must not use grouped features")
                teacher.eval()
                self.assertNotIn("get_batch_samples", vars(owner))
                self.assertNotIn("forward", vars(net))
            ref=copy.deepcopy(net)
            opts=[torch.optim.SGD(m.parameters(),lr=.01,momentum=.9) for m in (net,ref)]
            heads=[torch.nn.Linear(3,1,bias=False) for _ in range(2)]
            heads[1].load_state_dict(heads[0].state_dict())
            if frozen:
                opts=[torch.optim.SGD(h.parameters(),lr=.01,momentum=.9) for h in heads]
            data=[dict(input_ids=torch.arange(6).view(2,3)+i,attention_mask=torch.ones(2,3),use_cache=False) for i in range(8)]
            stream=iter(data)
            with training_features(owner, net, net.norm, size=size, state_token=lambda m:1,
                                   independent=True, deterministic_order=True, frozen_body=frozen, **kwargs) as stats:
                for i in range(7):
                    owner.state.global_step=i
                    (b,),n=owner.get_batch_samples(stream,1,None)
                    self.assertTrue(b is data[i] and n==4)
                    for o,m,h in zip(opts,(net,ref),heads):
                        o.zero_grad()
                        if frozen:
                            y=m(b["input_ids"], attention_mask=b["attention_mask"], use_cache=False,
                                num_items_in_batch=torch.tensor(i+1))
                            self.assertFalse(y.last_hidden_state.requires_grad)
                            h(y.last_hidden_state).sum().backward()
                        else:
                            m(**b).last_hidden_state.sum().backward()
                        o.step()
                    if kwargs:
                        with torch.no_grad():
                            expected=teacher.norm(teacher.fc(b["input_ids"].float().unsqueeze(-1).expand(-1,-1,3)))
                            self.assertTrue(torch.equal(teacher(**b).last_hidden_state,expected))
                    self.assertTrue(torch.equal(net.norm.weight,ref.norm.weight))
                    if frozen:
                        self.assertTrue(torch.equal(heads[0].weight,heads[1].weight))
                        self.assertTrue(torch.equal(heads[0].weight.grad,heads[1].weight.grad))
                    else:
                        self.assertTrue(torch.equal(net.norm.weight.grad,ref.norm.weight.grad))
                self.assertEqual(stats['batching']['served'],0 if size in (7,8) else (6 if size in (2,3,6) else 7))
                if kwargs:
                    self.assertEqual(stats["prefix"]["pair_checks"],1)
                    self.assertEqual(stats["prefix"].get("group_probes",0),int(size == 6))
                    self.assertEqual(stats["prefix"]["hits"],7 if size == 6 else 6)
                    self.assertEqual(stats["batching"]["rejected"],int(size == 8))
                    self.assertEqual(stats["prefix"]["pair_rejected"],0)
            self.assertIs(next(stream),data[7])
            self.assertNotIn("get_batch_samples",vars(owner))
            self.assertNotIn("forward",vars(net))


if __name__=="__main__":
    unittest.main()
