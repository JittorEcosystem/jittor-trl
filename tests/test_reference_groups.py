import unittest
from jittor_trl_cuda.prefix import ReferenceGroups, reference_features


class GroupTests(unittest.TestCase):
    def test_grouped_loader_order_and_cleanup(self):
        from contextlib import ExitStack
        from jittor_trl_cuda.paired import _ReferenceLoader
        items = [dict(completion_input_ids=i, completion_attention_mask=1,
                      KL_completion_input_ids=-i, KL_completion_attention_mask=2)
                 for i in range(1,6)]
        for kl in (False,True):
            groups = ReferenceGroups(5, independent=True)
            with ExitStack() as stack:
                loader = _ReferenceLoader(items, groups, kl, stack)
                self.assertEqual(len(loader), 5)
                it = iter(loader)
                self.assertIs(next(it), items[0])
                expected = ((1,1),(-1,2),(2,1),(-2,2)) if kl else tuple((i,1) for i in range(1,6))
                self.assertEqual(groups._active[0], expected)
                self.assertEqual(list(it), items[1:])
                self.assertIsNone(groups._active)
                it = iter(loader)
                next(it)
                self.assertIsNotNone(groups._active)
            self.assertIsNone(groups._active)
            self.assertEqual(list(it), [])

    def test_requirements(self):
        for size in (-1, 1, True, 0, 2.5):
            with self.assertRaises(ValueError):
                ReferenceGroups(size, independent=True)
        with self.assertRaises(ValueError):
            ReferenceGroups(2)
        g = ReferenceGroups(2, independent=True)
        with self.assertRaises(ValueError):
            with g.window([1,2,3]):
                pass
        with g.window([1,2]):
            with self.assertRaises(ValueError):
                with g.window([3]):
                    pass
        self.assertIsNone(g._active)

    def test_replay_scope_rollback(self):
        from contextlib import contextmanager
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        changes = []
        @contextmanager
        def scope(auto_graph_replay):
            changes.append(auto_graph_replay)
            try:
                yield
            finally:
                changes.append("restore")
        jt = SimpleNamespace(flag_scope=scope)
        published = SimpleNamespace(namespace_owner=lambda t: jt)
        groups = ReferenceGroups(2, independent=True)
        with patch.dict(sys.modules, {"torch": object(), "jittor": jt,
                                     "jittor.compat.torch.publication": published}):
            with self.assertRaises(RuntimeError):
                with groups.window([1,2]):
                    self.assertEqual(changes, [0])
                    raise RuntimeError("reference failed")
            self.assertIsNone(groups._active)
            self.assertEqual(changes, [0, "restore"])
            published.namespace_owner = lambda t: None
            with groups.window([1,2]):
                pass
            self.assertEqual(changes, [0, "restore"])

    def test_native_reference(self):
        try:
            import torch
            from jittor_transformers_cuda import projection_microbatches
        except ImportError:
            self.skipTest("Optional native torch and transformer extension")
        class Result(dict):
            __getattr__ = dict.__getitem__
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(3, 3, bias=False).requires_grad_(False)
                self.norm = torch.nn.LayerNorm(3, bias=False)
            def forward(self, input_ids, attention_mask, use_cache=False, return_dict=None):
                if trial == "structured":
                    assert return_dict is True
                x = self.fc((input_ids * attention_mask).float().unsqueeze(2).expand(-1,-1,3))
                if trial == "coupled" and x.shape[0] > 2:
                    x = x + 1
                return Result(last_hidden_state=self.norm(x))
        for trial in ("plain", "changed", "order", "coupled", "singleton", "structured", "integer"):
            torch.manual_seed(17)
            core = Net()
            g = ReferenceGroups(3, independent=True)
            pairs = [(torch.arange(6).reshape(2,3)+i, torch.ones((2,3),dtype=torch.long)) for i in range(3)]
            if trial == "singleton":
                pairs = [(ids[:1], mask[:1]) for ids,mask in pairs]
                pairs[-1][1][0,0] = 0
            def run(pair):
                opts = {"structured": {"return_dict": True}, "integer": {"return_dict": 1}}.get(trial, {})
                return core(input_ids=pair[0], attention_mask=pair[1], use_cache=False, **opts).last_hidden_state
            recording = True
            with reference_features(core,core.norm,recording=lambda:recording,state_token=lambda m:1,
                                    capacity=3,deterministic=True,groups=g) as stats:
                with torch.no_grad(), g.window(pairs):
                    for i in range(3):
                        if i==1 and trial=="changed":
                            core.fc.weight.add_(1)
                        pair = pairs[2] if i==1 and trial=="order" else pairs[i]
                        y = run(pair)
                        assert torch.equal(y,core.norm(core.fc((pair[0]*pair[1]).float().unsqueeze(2).expand(-1,-1,3))))
                recording = False
                if trial=="plain":
                    for pair in pairs:
                        run(pair).sum().backward()
                    assert stats["hits"] == 2 and core.norm.weight.grad is not None
                assert g.stats["served"] == {"plain":3,"changed":1,"order":2,"coupled":0,"singleton":0,"structured":3,"integer":0}[trial],g.stats
                assert g.stats["rejected"] == int(trial=="coupled")
                assert g.stats.get("singleton_padding",0) == int(trial=="singleton")
        assert "forward" not in vars(core.fc)


if __name__ == "__main__":
    unittest.main()
