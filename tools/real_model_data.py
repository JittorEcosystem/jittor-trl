"""Compare official TRL data transformation plus each real model's text encoding."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _messages(structured, row):
    if type(structured) is not bool:
        raise TypeError("Pass the result of structured_content(tokenizer)")
    messages = row["prompt"] + row["completion"]
    if not structured:
        return messages
    return [dict(m, content=[{"type": "text", "text": m["content"]}]) for m in messages]


def _check_text(tokenizer, ids, row):
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    for message in row["prompt"] + row["completion"]:
        if not message["content"] or message["content"] not in decoded:
            raise ValueError("Chat template dropped a message body")


def structured_content(tokenizer):
    """Determine the chat content format once, outside the tokenization loop."""
    probe = {"prompt": [{"role": "user", "content": "TestUser483"}],
             "completion": [{"role": "assistant", "content": "TestAnswer957"}]}
    from jinja2.exceptions import TemplateError
    for structured in (False, True):
        try:
            text = tokenizer.apply_chat_template(_messages(structured, probe),
                                                 tokenize=False, add_generation_prompt=False)
        except (TemplateError, ValueError, TypeError, AttributeError):
            continue
        if "TestUser483" in text and "TestAnswer957" in text:
            return structured
    raise ValueError("The chat template did not preserve the text probe")


def capture(repo, models, out):
    from transformers import AutoTokenizer

    sys.path.insert(0, str(repo / 'tools'))
    from validate_dataset import transform

    official = transform()
    assert official['rows'] == 20 and set(official['payload']) == {'train', 'test'}
    entries = {}
    for name, folder in models.items():
        tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False)
        assert tokenizer.chat_template
        structured = structured_content(tokenizer)
        encoded = {}
        for split, rows in official['payload'].items():
            conversations = [_messages(structured, row) for row in rows]
            batch = tokenizer.apply_chat_template(
                conversations, tokenize=True, add_generation_prompt=False, return_dict=False,
            )
            sequences = []
            for row, ids in zip(rows, batch, strict=True):
                assert isinstance(ids, list) and ids and all(isinstance(x, int) for x in ids)
                _check_text(tokenizer, ids, row)
                sequences.append({'ids': ids, 'label': row['label']})
            encoded[split] = {'rows': len(rows), 'tokens': sum(len(s['ids']) for s in sequences),
                              'sha256': digest(sequences)}
        entries[name] = {'encoded': encoded, 'chat_template_sha256': digest(tokenizer.chat_template)}
    result = {'scope': 'offline official UltraFeedback fixture and real chat-tokenizer outputs, CPU workflow',
              'source': official['source'], 'source_sha256': official['source_sha256'],
              'upstream_commit': official['upstream_commit'], 'official_payload_sha256': digest(official['payload']),
              'models': entries}
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')


def run(backend, models, out):
    repo = Path(__file__).resolve().parents[1]
    import torch

    assert importlib.metadata.version('transformers') == '5.9.0'
    assert importlib.metadata.version('trl') == '0.29.1'
    if backend == 'native':
        assert 'jittor' not in sys.modules
        capture(repo, models, out)
        return

    import jittor as jt
    import jittor_trl

    assert issubclass(torch.Tensor, jt.Var)
    jittor_trl.arm()
    with jt.runtime.scope(use_cuda=0, backend_fallback='error'):
        before = jt.core.backend_fallback_count()
        capture(repo, models, out)
        assert jt.core.backend_fallback_count() == before


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("native", "jittor"):
        cmd = commands.add_parser(mode)
        for argument in ("qwen", "gemma", "smol", "output"):
            cmd.add_argument(argument, type=Path)
    cmd = commands.add_parser("compare")
    cmd.add_argument("native", type=Path)
    cmd.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.mode == "compare":
        a, b = (json.loads(path.read_text()) for path in (args.native, args.candidate))
        if a != b:
            raise SystemExit("Tokenizer or data transformation results differ")
        print(json.dumps({"status": "passed", **a}))
    else:
        if args.output.exists():
            raise FileExistsError(args.output)
        models = dict(zip(("Qwen3.5-2B", "Gemma 4 E2B Instruct", "SmolVLM2-2.2B Instruct"),
                          (args.qwen, args.gemma, args.smol), strict=True))
        run(args.mode, models, args.output)


if __name__ == "__main__":
    main()
