"""Single-step reward or process reward parity on a real pretrained backbone."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import argparse
import os
from importlib import util
import sys

import numpy as np


# SHA-256 of the canonical path-to-file-hash inventory for the audited 5.9.0 wheel.
TRANSFORMERS_PAYLOAD = "ae41b335472a8f7285d2c76653e2961083a7ff6eb5709ccd1b64f55ed3769470"


def verify_transformers():
    root = Path(importlib.metadata.distribution("transformers").locate_file("transformers"))
    spec = util.find_spec("transformers")
    if root.is_symlink() or spec is None or Path(spec.origin).resolve() != (root / "__init__.py").resolve():
        raise RuntimeError("Transformers import differs from the audited wheel")
    payload = {}
    for folder, directories, files in os.walk(root):
        base = Path(folder)
        if any((base / name).is_symlink() for name in directories):
            raise RuntimeError("Symlink in Transformers payload")
        directories[:] = [name for name in directories if name != "__pycache__"]
        for name in files:
            path = base / name
            if path.is_symlink() or not path.is_file() or path.suffix == ".pyc":
                raise RuntimeError("Unexpected file in Transformers payload")
            with path.open("rb") as handle:
                checksum = hashlib.file_digest(handle, "sha256").hexdigest()
            payload[path.relative_to(root).as_posix()] = checksum
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != TRANSFORMERS_PAYLOAD:
        raise RuntimeError("Installed Transformers 5.9.0 payload differs from the audited wheel")


def model_fingerprints(model):
    """Read immutable initial values in bounded chunks, with tied-name inventory."""
    result, pointers = {}, {}
    for kind, entries in (('parameter', model.named_parameters(remove_duplicate=False)),
                          ('buffer', model.named_buffers(remove_duplicate=False))):
        for name, tensor in sorted(entries, key=lambda entry: entry[0]):
            identity = (str(tensor.device), int(tensor.data_ptr()))
            shape, dtype = list(tensor.shape), str(tensor.dtype)
            key = kind + '.' + name
            if not tensor.numel():
                result[key] = {'dtype': dtype, 'shape': shape, 'device': identity[0],
                               'sha256': hashlib.sha256(b'').hexdigest(), 'alias': key}
                continue
            assert identity[1] and (tensor.is_contiguous() or tensor.numel() <= 4 * 1024 * 1024), name
            if identity not in pointers:
                hasher = hashlib.sha256()
                flat = tensor.detach().reshape(-1)
                for start in range(0, flat.numel(), 4 * 1024 * 1024):
                    block = flat[start:start + 4 * 1024 * 1024].cpu().numpy()
                    assert block.flags.c_contiguous
                    hasher.update(memoryview(block).cast('B'))
                pointers[identity] = (kind, name, hasher.hexdigest(), int(tensor.numel()), dtype)
            owner_kind, owner_name, digest, size, owner_dtype = pointers[identity]
            assert size == tensor.numel() and owner_dtype == dtype, name
            assert int(tensor.data_ptr()) == identity[1] and str(tensor.device) == identity[0], name
            result[key] = {'dtype': dtype, 'shape': shape, 'device': identity[0],
                           'sha256': digest, 'alias': owner_kind + '.' + owner_name}
    return result


def run(backend, task, checkpoint, repo, out):
    import torch

    assert torch.cuda.device_count() == 1
    assert importlib.metadata.version('trl') == '0.29.1'
    assert importlib.metadata.version('transformers') == '5.9.0'
    if backend == 'native':
        assert 'jittor' not in sys.modules
        torch.cuda.set_per_process_memory_fraction(.94)
        capture(torch, task, checkpoint, repo, out)
        return

    import jittor as jt
    import jittor_transformers
    import jittor_trl
    from jittor.compat.module_patcher import install_module_patches

    assert issubclass(torch.Tensor, jt.Var)
    jittor_trl.arm()
    assert install_module_patches(expected_entry_points=('jittor_trl', 'jittor_transformers')).ok
    with jt.runtime.scope(use_cuda=1, backend_fallback='error'):
        fallback = jt.core.backend_fallback_count()
        capture(torch, task, checkpoint, repo, out)
        assert jt.core.backend_fallback_count() == fallback


def capture(torch, task, checkpoint, repo, out):
    from datasets import Dataset
    from transformers import AutoConfig
    from transformers import AutoTokenizer, TrainerCallback
    import trl

    sys.path.insert(0, str(repo / 'tools'))
    from _runtime import payload_hashes

    lock = json.loads((repo / 'upstream/lock.json').read_text())
    assert payload_hashes(Path(trl.__file__).parent) == {p: h for p, h in lock['files'].items() if p.startswith('trl/')}
    verify_transformers()
    torch.manual_seed(17)
    torch.cuda.manual_seed_all(17)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
    assert tokenizer.pad_token_id is not None
    config = AutoConfig.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
    config.num_labels = 1 if task == 'reward' else 2
    config.pad_token_id = tokenizer.pad_token_id
    config.get_text_config().pad_token_id = tokenizer.pad_token_id
    config.classifier_dropout = 0.
    config.use_cache = False
    if task == 'reward':
        from trl import RewardConfig as Config, RewardTrainer as Trainer
        dataset = Dataset.from_list([{'chosen': 'Two plus three equals five.', 'rejected': 'Two plus three equals seven.'}])
    else:
        from trl.experimental.prm import PRMConfig as Config, PRMTrainer as Trainer
        ids = tokenizer('Two plus three equals five. The next answer is seven.', add_special_tokens=False)['input_ids']
        assert 4 <= len(ids) <= 64
        labels = [-100] * len(ids)
        labels[len(ids)//2], labels[-1] = 1, 0
        dataset = Dataset.from_list([{'input_ids': ids, 'labels': labels}])
    if config.model_type != "smolvlm":
        raise ValueError("This fixture expects a SmolVLM2 checkpoint")
    from transformers.modeling_layers import GenericForSequenceClassification, GenericForTokenClassification
    from transformers.models.smolvlm.modeling_smolvlm import SmolVLMPreTrainedModel

    if task == "reward":
        mixin, name = GenericForSequenceClassification, "SmolVLMForSequenceClassification"
    else:
        mixin, name = GenericForTokenClassification, "SmolVLMForTokenClassification"
    factory = type(name, (mixin, SmolVLMPreTrainedModel), {"__module__": __name__})
    model, loading = factory.from_pretrained(str(checkpoint), config=config, dtype=torch.float32, local_files_only=True,
                                             trust_remote_code=False, attn_implementation='eager', output_loading_info=True)
    assert not any(loading.get(k) for k in ('mismatched_keys', 'error_msgs')), loading
    assert set(loading['unexpected_keys']) <= {'lm_head.weight'}, loading
    assert set(loading['missing_keys']) == {f'score.{k}' for k, _ in model.score.named_parameters()}, loading
    model = model.to('cuda')
    model.requires_grad_(False)
    head = dict(model.score.named_parameters())
    rng = np.random.default_rng(17)
    with torch.no_grad():
        for name, param in sorted(head.items()):
            initial = rng.normal(0., .015, tuple(param.shape)).astype(np.float32)
            param.copy_(torch.tensor(initial, device='cuda'))
    for param in head.values():
        param.requires_grad_(True)
    state = model_fingerprints(model)
    values, inputs = {}, {}

    def collect_input(module, args, kwargs):
        assert not inputs
        for name, value in kwargs.items():
            if isinstance(value, torch.Tensor):
                assert value.device.type == 'cuda' and value.dtype == torch.int64, (name, value.dtype)
                array = value.detach().cpu().numpy()
                inputs[name] = {'shape': list(array.shape), 'sha256': hashlib.sha256(array.tobytes()).hexdigest()}

    def collect_output(module, args, output):
        assert 'logits' not in values and output.logits.device.type == 'cuda'
        assert output.logits.dtype == torch.float32 and output.logits.shape[-1] == config.num_labels
        assert output.logits.shape[0] == (2 if task == 'reward' else 1)
        values['logits'] = output.logits.detach().cpu().numpy().copy()

    class Check(TrainerCallback):
        def on_pre_optimizer_step(self, args, trainer_state, control, **kwargs):
            for name, param in model.named_parameters():
                if not name.startswith('score.'):
                    assert param.grad is None and not param.requires_grad, name
                else:
                    grad = param.grad
                    assert grad is not None and grad.device.type == 'cuda' and grad.dtype == torch.float32, name
                    array = grad.detach().cpu().numpy().copy()
                    assert np.isfinite(array).all() and np.any(array != 0), name
                    values['grad_' + name] = array

    handles = (model.register_forward_pre_hook(collect_input, with_kwargs=True), model.register_forward_hook(collect_output))
    args = Config(output_dir=str(out.parent/'trainer'), max_steps=1, max_length=64, per_device_train_batch_size=1,
                  gradient_accumulation_steps=1, bf16=False, fp16=False, gradient_checkpointing=False,
                  max_grad_norm=0., learning_rate=.01, save_strategy='no', report_to='none', seed=17,
                  disable_tqdm=True, disable_dropout=True, dataloader_num_workers=0)
    trainer = Trainer(model=model, args=args, train_dataset=dataset, processing_class=tokenizer,
                      callbacks=[Check()], optimizers=(torch.optim.SGD(list(head.values()), lr=.01), None))
    print('CLASSIFICATION_READY', task, type(model).__name__, len(state), flush=True)
    try:
        trained = trainer.train()
    finally:
        for handle in handles:
            handle.remove()
    assert trainer.state.global_step == 1
    assert {'input_ids', 'attention_mask'} <= inputs.keys()
    assert ('labels' in inputs) == (task == 'prm')
    assert len([k for k in values if k.startswith('grad_')]) == len(head)
    values['loss'] = np.float32(trained.training_loss)
    np.savez(out, **values, state=json.dumps(state, sort_keys=True), inputs=json.dumps(inputs, sort_keys=True))


def compare(task, native, candidate):
    with np.load(native, allow_pickle=False) as a, np.load(candidate, allow_pickle=False) as b:
        assert set(a.files) == set(b.files)
        left, right = (json.loads(arrays['state'].item()) for arrays in (a, b))
        mismatches = [key for key in sorted(left.keys() | right.keys()) if left.get(key) != right.get(key)]
        same_inputs = a['inputs'].item() == b['inputs'].item()
        metrics = {}
        for key in sorted(set(a.files) - {'state', 'inputs'}):
            x, y = a[key], b[key]
            assert x.shape == y.shape and x.dtype == y.dtype == np.float32
            assert np.isfinite(x).all() and np.isfinite(y).all()
            delta = np.abs(x - y)
            metrics[key] = {'n': int(delta.size), 'max_abs': float(delta.max()),
                            'outside': int(np.count_nonzero(delta > 1e-5 + 1e-4*np.abs(x)))}
        passed = same_inputs and not mismatches and not any(v['outside'] for v in metrics.values())
        print(json.dumps({'task': task, 'scope': 'one real checkpoint, fixed text example, only classification head trainable',
                          'state_tensors': len(left), 'state_mismatches': mismatches, 'same_inputs': same_inputs,
                          'atol': 1e-5, 'rtol': 1e-4, 'metrics': metrics,
                          'passed': passed}))
        return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("native", "jittor", "compare"):
        cmd = commands.add_parser(mode)
        cmd.add_argument("task", choices=("reward", "prm"))
        if mode == "compare":
            cmd.add_argument("native", type=Path)
            cmd.add_argument("candidate", type=Path)
        else:
            cmd.add_argument("checkpoint", type=Path)
            cmd.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "compare":
        raise SystemExit(0 if compare(args.task, args.native, args.candidate) else 1)
    if args.output.exists():
        raise FileExistsError(args.output)
    run(args.mode, args.task, args.checkpoint, Path(__file__).resolve().parents[1], args.output)


if __name__ == "__main__":
    main()
