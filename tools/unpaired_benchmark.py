"""BCO and KTO data and verification for fixed-length preference benchmarks."""


def labeled(rows):
    return [dict(prompt=row["prompt"],
                 completion=row["chosen" if i % 2 == 0 else "rejected"],
                 label=i % 2 == 0) for i, row in enumerate(rows)]


def pad_completions(batch, length, pad, torch):
    result = dict(batch)
    for k, v in batch.items():
        if not k.endswith(("completion_labels", "completion_input_ids", "completion_attention_mask")):
            continue
        if v.ndim != 2 or not 0 < v.shape[1] <= length:
            raise ValueError("Unexpected completion shape")
        if k.endswith("labels") and not (v[:, 1:] != -100).any(dim=1).all().item():
            raise ValueError("Empty completion label")
        fill = -100 if k.endswith("labels") else 0 if k.endswith("mask") else pad
        if v.shape[1] < length:
            extra = torch.full((v.shape[0], length-v.shape[1]), fill, dtype=v.dtype, device=v.device)
            result[k] = torch.cat([v, extra], dim=1)
    return result
