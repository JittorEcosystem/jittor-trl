"""Opt-in, model-independent dispatch for pinned TRL trainer imports."""
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from . import _count as _count_compat
from jittor_trl._gfpo import _GRPO_SHA

TARGETS = {
    "trl.trainer.rloo_trainer": "33e15019891e65d59fae8d61e405af0c9e062a3332208f6651c3888707219cc1",
    "trl.experimental.online_dpo.online_dpo_trainer": "f47b6e32d6ccf644922d7f54333221c8fc179aac746993ef1310d716817444d3",
    "trl.experimental.xpo.xpo_trainer": "51932054e7c4f3777f54db038bd499903b3e621c7d5f153c62d054d2ac5df29a",
    "trl.experimental.nash_md.nash_md_trainer": "278a098d51adb25e624d2c5f353ec77d0558103a1aedddcc1c7839eaec291b9d",
    "trl.experimental.kto.kto_trainer": "7eebd76898812a86a02a2ce5d78f6b47d4e4d9c6500ce597d4b49a60e3f390bf",
    "trl.experimental.bco.bco_trainer": "a3a07adf53ae52cadb34b60dd0b17d65ced4d8b0388c3baaa396819d86447d59",
    "trl.trainer.grpo_trainer": _GRPO_SHA,
    "trl.trainer.sft_trainer": "0c3a1a67e479a2b7037010844882b3170af3e8df856fe37ec1b9942e4e3c6544",
    "trl.trainer.dpo_trainer": "cf824042450a3799a78292f20003f9258fa0e5c8c0f33ee81f2e51e9b5d5d6ee",
    "trl.experimental.cpo.cpo_trainer": "3abfd130c3ef7445599455cd5f5bc343cc5fe27e7b733d2af663ca61edc21fab",
    "trl.experimental.orpo.orpo_trainer": "6c7af9a6eda802b597c5dacbc7ef24b5d54d6561a8c46b3431c1109360537f0b",
}
_UTILS = "e1a6acd42c169f731056bb02b14f0096008c6def977822f325c1a7bf1f645d1f"


# TRL 0.29.1 + only the two image_position_ids forwards in 0ceb18ea.
# Do not widen the source contract for other trainer transformations.
_DPO_POSITIONS = "98b4a4568c81ef98d22a82bf35b9d0feae616bb22715f08ee3f4811a4ed32e6d"


def _score_source(name, digest):
    return (name in TARGETS and digest == TARGETS[name]) or (
        name == "trl.trainer.dpo_trainer" and digest == _DPO_POSITIONS
    )


def _eligible(x, ids, torch):
    return (x.ndim == 3 and min(x.shape) > 0 and x.device.type == "cuda"
            and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and x.numel() <= 2**31 - 512 and ids.device == x.device
            and ids.dtype == torch.int64 and tuple(ids.shape) == tuple(x.shape[:-1]))


def _wrap(original, torch, jt):
    from ._cuda_ops import operation
    apply = operation(torch, jt, ordered=True)

    @wraps(original)
    def selected(logits, index):
        if not _eligible(logits, index, torch):
            return original(logits, index)
        return apply(logits, index)
    return selected


def _causal_scores(fn, apply, torch, *, kto):
    """Keep the exact upstream calling convention, including KTO's three arguments."""
    def calculate(logits, labels, average):
        total = apply(logits, labels)
        return total / (labels[:, 1:] != -100).sum(-1) if average else total

    if kto:
        @wraps(fn)
        def scores(logits, labels, average_log_prob=False):
            if not _eligible(logits, labels, torch) or logits.shape[1] < 2:
                return fn(logits, labels, average_log_prob)
            return calculate(logits, labels, average_log_prob)
    else:
        @wraps(fn)
        def scores(logits, labels, average_log_prob=False, is_encoder_decoder=False):
            if is_encoder_decoder or not _eligible(logits, labels, torch) or logits.shape[1] < 2:
                return fn(logits, labels, average_log_prob, is_encoder_decoder)
            return calculate(logits, labels, average_log_prob)
    return scores


# Keep large reference reductions bounded without replacing the ordinary torch
# primitives used in the independent compatibility baseline.
_REFERENCE_ELEMENTS = (64 * 1024 * 1024) // 4


def _indexed_score(logits, index, torch):
    """Avoid retaining one dense gather input per differentiable microbatch."""
    width = logits.shape[-1]
    ids = index.reshape(-1)
    # Flat offsets must not turn invalid tokens into valid adjacent-row reads.
    if ((ids < 0) | (ids >= width)).any().item():
        raise IndexError("Target token outside vocabulary")
    row = torch.arange(ids.numel(), device=index.device, dtype=torch.int64)
    picked = torch.index_select(logits.reshape(-1), 0, row * width + ids)
    return picked.reshape(index.shape) - torch.logsumexp(logits, -1)


def _reference_score(logits, index, torch):
    logits.sync()
    b, n, width = logits.shape
    rows = logits.reshape(-1, width)
    ids = index.reshape(-1, 1)
    chunk = max(1, _REFERENCE_ELEMENTS // width)
    scores = []
    for start in range(0, b*n, chunk):
        x = rows[start:start+chunk]
        pick = torch.gather(x, -1, ids[start:start+chunk]).squeeze(-1)
        value = pick - torch.logsumexp(x, -1)
        value.sync()
        scores.append(value)
    return torch.cat(scores, dim=0).reshape(b,n)


def _low_precision_score(logits, index, torch):
    # Tensor iteration uses unbind, whose backward can misroute row gradients.
    targets = index.unsqueeze(-1)
    values = []
    for i in range(logits.shape[0]):
        lp = torch.nn.functional.log_softmax(logits[i], dim=-1)
        values.append(lp.gather(dim=-1, index=targets[i]))
    return torch.stack(values).squeeze(-1)


def _fp32_logp(logits, index, torch):
    """Gather selected scores and normalize without stacking batch slices."""
    if logits.numel() > _REFERENCE_ELEMENTS and logits.is_contiguous():
        if logits.requires_grad:
            return _indexed_score(logits, index, torch)
        return _reference_score(logits, index, torch)
    picked = torch.gather(logits, -1, index.unsqueeze(-1)).squeeze(-1)
    return picked - torch.logsumexp(logits, -1)


def _vector_score(original, torch, *, index_views=False):
    @wraps(original)
    def selected(logits, index):
        if not _eligible(logits, index, torch):
            return original(logits, index)
        if logits.dtype != torch.float32:
            _count_compat("indexed_low_logp")
            return _low_precision_score(logits, index, torch)
        _count_compat("vector_logp")
        # A short completion may be a view of a full prompt-sized logits tensor.
        if index_views and logits.requires_grad and logits.is_contiguous():
            _count_compat("indexed_completion")
            return _indexed_score(logits, index, torch)
        return _fp32_logp(logits, index, torch)
    selected._jittor_trl_vector = True
    return selected


def _bounded_entropy(original, torch):
    """Keep upstream row entropy, materializing one reduced tile at a time."""
    @wraps(original)
    def compute(logits, chunk_size=128):
        if (type(chunk_size) is not int or chunk_size <= 0 or logits.ndim < 2
                or logits.dtype != torch.float32 or logits.device.type != "cuda"
                or logits.requires_grad or not logits.is_contiguous()
                or logits.numel() <= _REFERENCE_ELEMENTS):
            return original(logits, chunk_size=chunk_size)
        width = logits.shape[-1]
        rows = logits.reshape(-1,width)
        tile = min(chunk_size,max(1, _REFERENCE_ELEMENTS // (4 * width)))
        parts = []
        for start in range(0, rows.shape[0], tile):
            value = original(rows[start:start+tile], chunk_size=tile)
            value.sync()
            parts.append(value)
        return torch.cat(parts,dim=0).reshape(logits.shape[:-1])
    return compute


def _orpo_odds(original, torch):
    """Keep TRL's explicit FP32 log1mexp branch through the backward pass."""
    @wraps(original)
    def loss(self, policy_chosen_logps, policy_rejected_logps):
        if (policy_chosen_logps.device.type == "cuda"
                and policy_rejected_logps.device == policy_chosen_logps.device
                and torch.is_autocast_enabled()):
            _count_compat("orpo_fp32_odds")
            with torch.autocast(device_type="cuda", enabled=False):
                return original(self, policy_chosen_logps, policy_rejected_logps)
        return original(self, policy_chosen_logps, policy_rejected_logps)
    loss._jittor_trl_cuda = True
    return loss


_PPO_MODULE = "trl.experimental.ppo.ppo_trainer"
_PPO_DIGEST = "6564892eb4422586ece3a000d83177f5ae39309e950d6258a70386174f269738"
# Keep PPO out of TARGETS. The optional response-row projection owns its
# scoring function and must see the original module in the optimized process.
COMPAT_TARGETS = {
    **{task: f"trl.trainer.{task}_trainer" for task in ("grpo", "dpo", "rloo", "sft")},
    **{task: f"trl.experimental.{task}.{task}_trainer"
       for task in ("nash_md", "xpo", "orpo", "cpo", "kto", "bco")},
    "ppo": _PPO_MODULE,
}


def compatibility_patch(module, *, _replace=None):
    if module.__name__ not in COMPAT_TARGETS.values():
        raise RuntimeError("Unexpected compatibility target")
    return patch(module, _replace=_replace, _compat=True)


compatibility_patch._jittor_required_patch = True


def patch(module, *, _replace=None, _compat=False):
    import torch
    import jittor as jt
    from jittor.compat.torch.publication import namespace_owner
    from trl.trainer import utils
    from ._cuda_ops import entropy

    if namespace_owner(torch) is not jt:
        return False
    source = sha256(Path(module.__file__).read_bytes()).hexdigest()
    compatible_ppo = _compat and module.__name__ == _PPO_MODULE and source == _PPO_DIGEST
    if (version("trl") != "0.29.1" or version("transformers") not in ("4.56.2", "5.9.0")
            or not (compatible_ppo or _score_source(module.__name__, source))
            or sha256(Path(utils.__file__).read_bytes()).hexdigest() != _UTILS):
        raise RuntimeError("Unexpected TRL CUDA sources")
    if _replace is None:
        from jittor.compat.module_patcher import patch_method as _replace
    if _compat:
        fn = module.selective_log_softmax
        if getattr(fn, "_jittor_trl_vector", False):
            return False
        if (fn is not utils.selective_log_softmax or fn.__module__ != utils.__name__
                or Path(fn.__code__.co_filename).resolve() != Path(utils.__file__).resolve()):
            raise RuntimeError("Unexpected scoring owner")
    if module.__name__ == "trl.experimental.orpo.orpo_trainer":
        cls = module.ORPOTrainer
        odds = cls.odds_ratio_loss
        changed = not getattr(odds, "_jittor_trl_cuda", False)
        if changed:
            if (odds.__module__ != module.__name__
                    or Path(odds.__code__.co_filename).resolve() != Path(module.__file__).resolve()):
                raise RuntimeError("Unexpected ORPO odds loss owner")
            _replace(cls, "odds_ratio_loss", _orpo_odds(odds, torch), expected=odds)
    if _compat:
        if module.__name__ == "trl.trainer.dpo_trainer":
            base_entropy = module.entropy_from_logits
            if base_entropy is not utils.entropy_from_logits:
                raise RuntimeError("Unexpected entropy owner")
            _replace(module, "entropy_from_logits", _bounded_entropy(base_entropy, torch), expected=base_entropy)
        _replace(module, "selective_log_softmax", _vector_score(
            fn, torch, index_views=module.__name__ in (
                "trl.experimental.xpo.xpo_trainer", "trl.experimental.nash_md.nash_md_trainer")
        ), expected=fn)
        return True
    if module.__name__ == "trl.experimental.online_dpo.online_dpo_trainer":
        from ._cuda_ops import operation
        cls = module.OnlineDPOTrainer
        fn = cls._forward
        if getattr(fn, "_jittor_trl_cuda", False):
            return False
        if (fn.__module__ != module.__name__
                or Path(fn.__code__.co_filename).resolve() != Path(module.__file__).resolve()):
            raise RuntimeError("Unexpected Online DPO forward owner")
        replacement = _online_forward(fn, operation(torch, jt, log_softmax=True), torch)
        _replace(cls, "_forward", replacement, expected=fn)
        return True
    if module.__name__ in ("trl.experimental.kto.kto_trainer","trl.experimental.bco.bco_trainer",
                            "trl.experimental.cpo.cpo_trainer","trl.experimental.orpo.orpo_trainer"):
        from ._cuda_ops import operation
        cls = getattr(module, module.__name__.split(".")[2].upper() + "Trainer")
        fn = cls.get_batch_logps
        if getattr(fn, "_jittor_trl_cuda", False):
            return False
        if (not isinstance(vars(cls).get("get_batch_logps"), staticmethod)
                or fn.__module__ != module.__name__
                or Path(fn.__code__.co_filename).resolve() != Path(module.__file__).resolve()
                or module.selective_log_softmax is not utils.selective_log_softmax):
            raise RuntimeError("Unexpected preference trainer owner")
        apply = operation(torch, jt, causal=True, ordered=module.__name__ == "trl.experimental.kto.kto_trainer")

        scores = _causal_scores(fn, apply, torch, kto=module.__name__ == "trl.experimental.kto.kto_trainer")
        scores._jittor_trl_cuda = True
        if module.__name__ == "trl.experimental.cpo.cpo_trainer":
            original = cls.concatenated_forward
            if (original.__module__ != module.__name__
                    or Path(original.__code__.co_filename).resolve() != Path(module.__file__).resolve()):
                raise RuntimeError("Unexpected CPO forward owner")
            replacement = _cpo_forward(cls, original, scores, torch, jt)
            _replace(cls, "concatenated_forward", replacement, expected=original)
        if module.__name__ == "trl.experimental.orpo.orpo_trainer":
            original = cls.concatenated_forward
            if (original.__module__ != module.__name__
                    or Path(original.__code__.co_filename).resolve() != Path(module.__file__).resolve()):
                raise RuntimeError("Unexpected ORPO forward owner")
            replacement = _orpo_forward(cls, original, scores, torch, jt)
            _replace(cls, "concatenated_forward", replacement, expected=original)
        _replace(cls, "get_batch_logps", staticmethod(scores), expected=fn)
        return True
    plan = []
    for name in ("selective_log_softmax", "entropy_from_logits"):
        if name not in vars(module):
            continue
        fn = getattr(module, name)
        if getattr(fn, "_jittor_trl_cuda", False):
            continue
        if (fn is not getattr(utils, name) or fn.__module__ != utils.__name__
                or Path(fn.__code__.co_filename).resolve() != Path(utils.__file__).resolve()):
            raise RuntimeError("Another owner changed " + name)
        replacement = (_wrap(fn, torch, jt) if name == "selective_log_softmax"
                       else entropy(torch, jt, fn))
        replacement._jittor_trl_cuda = True
        plan.append((name, fn, replacement))
    if module.__name__ == "trl.trainer.sft_trainer":
        from ._sft import wrap
        cls = module.SFTTrainer
        original = cls.compute_loss
        if not getattr(original, "_jittor_trl_cuda", False):
            if (original.__module__ != module.__name__
                    or Path(original.__code__.co_filename).resolve() != Path(module.__file__).resolve()):
                raise RuntimeError("Unexpected SFT loss owner")
            replacement = wrap(cls, original, torch, jt, module)
            replacement._jittor_trl_cuda = True
            _replace(cls, "compute_loss", replacement, expected=original)
            updated = True
        else:
            updated = False
    else:
        updated = False
    if module.__name__ == "trl.trainer.grpo_trainer":
        from ._grpo import plan as checkpoint_plan
        for owner, attr, fn, replacement in checkpoint_plan(module):
            _replace(owner, attr, replacement, expected=fn)
            updated = True
    for name, fn, replacement in plan:
        _replace(module, name, replacement, expected=fn)
    return updated or bool(plan)


patch._jittor_required_patch = True


def _chosen_nll(torch, shifted, target):
    from ._cuda_ops import _amp_score
    if _amp_score(torch, shifted):
        _count_compat("amp_chosen_nll")
        # PyTorch 2.8 CUDA cross entropy rounds log probabilities in the
        # input dtype, then reduces NLL in FP32. Select only the target
        # positions so neither pass materializes a dense FP32 vocabulary.
        if (target.dtype == torch.int64 and shifted.ndim == 2 and target.ndim == 1
                and shifted.shape[0] == target.shape[0] and shifted.is_contiguous()
                and 0 < shifted.numel() <= 2**31 - 512):
            import jittor as jt
            from ._cuda_ops import operation
            valid = target != -100
            ids = torch.where(valid, target, 0).view(1, -1)
            select = operation(torch, jt, log_softmax=True)
            with torch.autocast(device_type="cuda", enabled=False):
                picked = select(shifted.view(1, -1, shifted.shape[-1]), ids)
                values = torch.where(valid, picked.view(-1).float(), 0.)
                _count_compat("amp_selected_nll")
                return -values.sum() / valid.sum()
        each = torch.nn.CrossEntropyLoss(reduction="none")(shifted, target)
        return each.float().sum() / (target != -100).sum()
    return torch.nn.CrossEntropyLoss()(shifted, target)


def _causal_nll(torch, x, labels, select):
    """Avoid copying all shifted vocabulary rows for multi-example batches."""
    from ._cuda_ops import _amp_score
    if (select is not None and _eligible(x, labels, torch) and x.shape[1] > 1
            and _amp_score(torch, x) and x.is_contiguous()):
        with torch.autocast(device_type="cuda", enabled=False):
            tokens = select(x, labels)
            _count_compat("amp_chosen_nll")
            _count_compat("amp_selected_nll")
            _count_compat("amp_causal_nll")
            return -tokens.float().sum() / (labels[:, 1:] != -100).sum()
    shifted = x[:, :-1, :].contiguous().view(-1, x.shape[-1])
    target = labels[:, 1:].contiguous().view(-1).to(x.device)
    return _chosen_nll(torch, shifted, target)


def _paired_loss(x, labels, chosen, score, dual, torch, select=None):
    if (x.dtype == torch.float32 and _eligible(x, labels, torch) and x.shape[1] > 1
            and chosen.device == x.device and chosen.dtype == torch.int64
            and chosen.ndim == 2 and chosen.shape[1] == x.shape[1] and 0 < chosen.shape[0] <= x.shape[0]
            and labels.numel() < 2**30):
        values = dual(x, labels, chosen)
        logps = values[..., 0].sum(-1) / (labels[:, 1:] != -100).sum(-1)
        nll = -values[..., 1].sum() / (chosen[:, 1:] != -100).sum()
        return logps, nll
    # The model has already run. Preserve the ordinary loss without a second forward.
    nll = _causal_nll(torch, x[:chosen.shape[0]], chosen, select)
    return score(x, labels, average_log_prob=True, is_encoder_decoder=False), nll


def _cpo_forward(cls, original, score, torch, jt=None):
    """Share shifted chosen-token log probabilities with CPO's NLL."""
    from ._cuda_ops import operation
    select = operation(torch, jt, causal=True, log_softmax=True, tokenwise=True) if jt is not None else None
    @wraps(original)
    def forward(self, model, batch):
        if (type(self) is not cls or self.is_encoder_decoder or self.aux_loss_enabled
                or self.get_batch_logps is not score or self.accelerator.num_processes != 1
                or self.cpo_alpha == 0):
            return original(self, model, batch)
        joined = self.concatenated_inputs(batch, is_encoder_decoder=False,
                                         padding_value=self.pad_token_id, device=self.accelerator.device)
        n = batch["chosen_labels"].shape[0]
        labels = joined["concatenated_labels"]
        x = model(joined["concatenated_input_ids"],
                  attention_mask=joined["concatenated_attention_mask"], use_cache=False).logits
        average = self.loss_type in ("ipo", "simpo")
        if x.dtype == torch.float32 and _eligible(x, labels, torch) and x.shape[1] > 1:
            # The preference term optionally averages each row. NLL always
            # averages over valid chosen tokens across the entire batch.
            totals = score(x, labels, average_log_prob=False, is_encoder_decoder=False)
            counts = (labels[:, 1:] != -100).sum(-1)
            nll = -totals[:n].sum() / counts[:n].sum()
            logps = totals / counts if average else totals
            _count_compat("cpo_shared_nll")
        else:
            # Already ran the model. Never replay a potentially stochastic forward.
            nll = _causal_nll(torch, x[:n], labels[:n], select)
            logps = score(x, labels, average_log_prob=average, is_encoder_decoder=False)
        return logps[:n], logps[n:], x[:n], x[n:], nll

    forward._jittor_trl_cuda = True
    return forward


def _orpo_forward(cls, original, score, torch, jt):
    from ._cuda_ops import dual_scores, operation
    dual = dual_scores(torch, jt)
    select = operation(torch, jt, causal=True, log_softmax=True, tokenwise=True) if jt is not None else None

    @wraps(original)
    def forward(self, model, batch):
        if (type(self) is not cls or self.is_encoder_decoder or self.aux_loss_enabled
                or self.get_batch_logps is not score or self.accelerator.num_processes != 1):
            return original(self, model, batch)
        joined = self.concatenated_inputs(batch, is_encoder_decoder=False,
                                         padding_value=self.padding_value, device=self.accelerator.device)
        n = batch["chosen_labels"].shape[0]
        ids = joined["concatenated_input_ids"]
        mask = joined["concatenated_attention_mask"]
        x = model(ids, attention_mask=mask, use_cache=False).logits
        chosen = torch.where(mask[:n] == 1, ids[:n], -100)
        logps, nll = _paired_loss(x, joined["concatenated_labels"], chosen, score, dual, torch, select)
        return logps[:n], logps[n:], x[:n, :-1, :], x[n:, :-1, :], nll

    forward._jittor_trl_cuda = True
    return forward


def _online_forward(original, apply, torch):
    """Match TRL 0.29.1 Online DPO truncation, vision kwargs and causal alignment."""
    @wraps(original)
    def forward(self, model, prompt_ids, prompt_mask, completion_ids, completion_mask, vision_inputs=None):
        if completion_ids.device.type != "cuda" or completion_ids.dtype != torch.int64:
            return original(self, model, prompt_ids, prompt_mask, completion_ids, completion_mask, vision_inputs)
        cut = max(prompt_ids.size(1) + completion_ids.size(1) - self.max_length, 0)
        prompt = prompt_ids[:, cut:]
        tokens = torch.cat((prompt, completion_ids), dim=1)
        mask = torch.cat((prompt_mask[:, cut:], completion_mask), dim=1)
        kwargs = {"attention_mask": mask}
        if vision_inputs is not None:
            for name in ("pixel_values", "pixel_attention_mask", "image_sizes", "image_grid_thw"):
                if name in vision_inputs:
                    kwargs[name] = vision_inputs[name]
        length = prompt.size(1)
        from .online_memory import _tail_request
        tail = _tail_request(self, model, length, completion_ids.size(1), vision_inputs)
        if tail is None:
            logits = model(tokens, **kwargs).logits
            if length:
                logits = logits[:, length-1:-1]
        else:
            keep, counts = tail
            logits = model(tokens, logits_to_keep=keep, **kwargs).logits
            if logits.ndim != 3 or tuple(logits.shape[:2]) != (tokens.shape[0], keep):
                raise RuntimeError("Online DPO model did not honor logits_to_keep")
            logits = logits[:, :-1]
            counts["calls"] += 1
            counts["skipped_rows"] += tokens.shape[0] * (length - 1)
            _count_compat("online_suffix")
        if not _eligible(logits, completion_ids, torch):
            return torch.take_along_dim(logits.log_softmax(dim=-1), completion_ids.unsqueeze(-1), dim=2).squeeze(-1)
        return apply(logits, completion_ids)
    forward._jittor_trl_cuda = True
    return forward
