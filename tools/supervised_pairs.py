"""Supervised answers from the chosen half of a preference dataset."""


def supervised(rows, tokenizer, length):
    samples = []
    for item in rows:
        prefix = tokenizer.encode(item["prompt"], add_special_tokens=False)
        answer = tokenizer.encode(item["chosen"], add_special_tokens=False) + [tokenizer.eos_token_id]
        n = len(prefix) + len(answer)
        if not prefix or len(answer) < 2 or n > length:
            raise ValueError("Invalid or oversized supervised example")
        samples.append(dict(input_ids=prefix+answer+[tokenizer.pad_token_id]*(length-n),
                            attention_mask=[1]*n+[0]*(length-n),
                            labels=[-100]*len(prefix)+answer+[-100]*(length-n)))
    return samples
