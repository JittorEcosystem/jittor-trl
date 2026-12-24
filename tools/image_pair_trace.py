"""Compare effective causal predictions and optimizer state outside timed screens."""
from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
import json
import numpy as np

FIELDS = ("logits", "loss", "gradient", "before", "updated", "update", "momentum", "lr")


def effective_logits(values, mask):
    if (values.ndim != 3 or mask.ndim != 2 or mask.shape[0] != values.shape[0]
            or not 1 <= values.shape[1] <= mask.shape[1]):
        raise ValueError("incompatible causal logits")
    start = mask.shape[1] - values.shape[1]
    valid = mask[:, 1:] != 0
    if valid[:, :start].any() or not valid.any(axis=1).all():
        raise ValueError("supervised prediction missing")
    return np.ascontiguousarray(values[:, :-1, :][valid[:, start:]])


class Trace:
    def __init__(self, scratch, out, mask, jt):
        self.scratch, self.out, self.mask, self.jt = scratch, out, mask, jt
        self.step = 0
        self.records = {}
        self.last = None

    def host(self, x):
        if x.device.type != "cuda":
            raise ValueError("expected CUDA")
        if self.jt is not None:
            native = getattr(x, "_var", x)
            native.sync()
            if native.location() != "device":
                raise ValueError("expected physical CUDA")
        return x.detach().cpu().numpy().copy()

    def save(self, field, a):
        key = f"{self.step:02d}_{field}"
        if (field not in FIELDS or key in self.records or not 0 <= self.step < 15
                or a.dtype != np.float32 or not a.size or not np.isfinite(a).all()):
            raise ValueError(key)
        path = self.scratch / (key + ".npy")
        data = dict(shape=list(a.shape), sha256=sha256(a.tobytes()).hexdigest())
        if self.out.name == "native":
            with path.open("xb") as f:
                np.save(f, a, allow_pickle=False)
        else:
            ref = np.load(path, allow_pickle=False, mmap_mode="r")
            if ref.shape != a.shape or ref.dtype != a.dtype or not np.isfinite(ref).all():
                raise ValueError(key)
            diff = np.abs(a.astype("d") - ref)
            data.update(reference=sha256(ref.tobytes()).hexdigest(),
                        max_abs=float(diff.max()), outside=int((diff > 1e-5 + 1e-4*np.abs(ref.astype("d"))).sum()))
        self.records[key] = data

    def pre(self, step, param, optimizer):
        if step != self.step:
            raise ValueError("unexpected step")
        before = self.host(param)
        if self.last is not None and not np.array_equal(self.last, before):
            raise ValueError("parameter discontinuity")
        self.before = before
        grad = self.host(param.grad)
        if not grad.any() or len(optimizer.param_groups) != 1:
            raise ValueError("expected one live gradient")
        self.save("before", before)
        self.save("gradient", grad)
        rate = optimizer.param_groups[0]["lr"]
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("invalid learning rate")
        self.save("lr", np.asarray([rate], dtype="f"))

    def post(self, step, param, optimizer):
        if step != self.step:
            raise ValueError("unexpected update")
        self.last = self.host(param)
        if np.array_equal(self.before, self.last):
            raise ValueError("missing update")
        self.save("updated", self.last)
        self.save("update", self.last - self.before)
        opt = getattr(optimizer, "optimizer", optimizer)
        self.save("momentum", self.host(opt.state[param]["momentum_buffer"]))
        self.step += 1

    @contextmanager
    def observe(self, trainer):
        model = trainer.model
        original = trainer.compute_loss
        if "compute_loss" in vars(trainer):
            raise ValueError("unexpected loss override")

        def after(owner, args, output):
            if owner is model:
                self.save("logits", effective_logits(self.host(output.logits), self.mask))

        @wraps(original)
        def compute(*args, **kwargs):
            result = original(*args, **kwargs)
            self.save("loss", self.host(result).reshape(1))
            return result

        handle = model.register_forward_hook(after)
        trainer.compute_loss = compute
        try:
            yield
        finally:
            handle.remove()
            del trainer.compute_loss
        if self.step != 15 or len(self.records) != 15*len(FIELDS):
            raise ValueError("incomplete image trajectory")
        with (self.out / "trajectory.json").open("x") as f:
            json.dump(self.records, f, sort_keys=True)


def compare_trace(root):
    names = ("native", "base", "jittor")
    rows = [json.loads((root / arm / "trajectory.json").read_text()) for arm in names]
    expected = {f"{step:02d}_{field}" for step in range(15) for field in FIELDS}
    if any(set(row) != expected for row in rows):
        raise ValueError("incomplete trajectory")
    report = {}
    for arm, row in zip(names[1:], rows[1:]):
        report[arm] = {}
        for key in sorted(expected):
            item, ref = row[key], rows[0][key]
            if (item["reference"] != ref["sha256"] or item["shape"] != ref["shape"]
                    or not np.isfinite(item["max_abs"]) or item["max_abs"] < 0
                    or type(item["outside"]) is not int or not 0 <= item["outside"] <= np.prod(item["shape"])):
                raise ValueError(key)
            if item["outside"]:
                report[arm][key] = item["outside"]
    return report
