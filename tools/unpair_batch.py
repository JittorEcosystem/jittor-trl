"""Expand one in-memory preference batch in TRL's chosen-first order."""

def unpair_batch(source):
    """Return rows for tokenization. Keep TRL's dataset path for other schemas."""
    if (not hasattr(source, "column_names") or len(source) == 0 or len(source) > 1000
            or set(source.column_names) != {"prompt", "chosen", "rejected"}):
        from trl.data_utils import unpair_preference_dataset
        return unpair_preference_dataset(source).to_list()
    batch = source[:]
    return [
        {"prompt": prompt, "completion": answer, "label": key == "chosen"}
        for key in ("chosen", "rejected")
        for prompt, answer in zip(batch["prompt"], batch[key], strict=True)
    ]
