"""Expand preference rows in the same order as TRL's batched dataset.map."""
from inspect import signature


def _fallback(source):
    from trl.data_utils import unpair_preference_dataset
    return unpair_preference_dataset(source).to_list()


def unpair_batch(source):
    """Retain chosen-first ordering within each upstream batch, including the tail."""
    if (not hasattr(source, "column_names") or not len(source)
            or set(source.column_names) != {"prompt", "chosen", "rejected"}):
        return _fallback(source)
    size = len(source)
    if hasattr(source, "map"):
        try:
            size = signature(source.map).parameters["batch_size"].default
        except (ValueError, TypeError, KeyError):
            return _fallback(source)
        if type(size) is not int or size <= 0:
            return _fallback(source)
    result = []
    for start in range(0, len(source), size):
        batch = source[:] if size >= len(source) else source[start:start+size]
        for key in ("chosen", "rejected"):
            result.extend({"prompt": prompt, "completion": answer, "label": key == "chosen"}
                          for prompt, answer in zip(batch["prompt"], batch[key], strict=True))
    return result
