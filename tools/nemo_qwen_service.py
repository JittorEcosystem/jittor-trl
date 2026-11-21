"""Loopback Chat Completions service for the frozen Qwen3 NeMo Gym fixture."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import re
import time
from pathlib import Path
from uuid import uuid4

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = 'Qwen/Qwen3-0.6B'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'npu'), default='npu')
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--ready', type=Path, required=True)
    args = parser.parse_args()
    if args.device == 'npu':
        import torch_npu
        torch.npu.set_device(0)
        dtype = torch.bfloat16
    else:
        torch.set_num_threads(8)
        dtype = torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=dtype, attn_implementation='eager'
    ).to(args.device).eval()

    def complete(body):
        if body['model'] != MODEL or body.get('stream') or body.get('n', 1) != 1:
            raise ValueError('expected a single non-streaming request to ' + MODEL)
        choice = body.get('tool_choice', 'auto')
        tools = [] if choice == 'none' else body.get('tools', [])
        messages = [dict(message) for message in body['messages']]
        for message in messages:
            if message['role'] == 'developer':
                message['role'] = 'system'
        if isinstance(choice, dict):
            name = choice['function']['name']
            tools = [tool for tool in tools if tool['function']['name'] == name]
            if not tools:
                raise ValueError('forced tool is absent from schema')
            messages[-1]['content'] += f'\nCall the {name} function using its schema.'
        prompt = tokenizer.apply_chat_template(
            messages, tools=tools or None, add_generation_prompt=True,
            enable_thinking=False, tokenize=True, return_tensors='pt'
        ).to(args.device)
        with torch.inference_mode():
            output = model.generate(
                prompt, attention_mask=torch.ones_like(prompt), do_sample=False,
                temperature=1., top_p=1., top_k=0,
                max_new_tokens=min(128, body.get('max_completion_tokens') or body.get('max_tokens') or 64),
                return_dict_in_generate=True, output_scores=True
            )
        ids = output.sequences[0, prompt.shape[1]:].tolist()
        logprobs = [
            float(score[0].float().log_softmax(-1)[token].item())
            for token, score in zip(ids, output.scores, strict=True)
        ]
        text = tokenizer.decode(ids, skip_special_tokens=True).strip()
        calls = []
        for raw in re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>', text, flags=re.S):
            call = json.loads(raw)
            calls.append(dict(id='call_' + uuid4().hex, type='function', function={
                'name': call['name'], 'arguments': json.dumps(call['arguments'])
            }))
        if isinstance(choice, dict) and not any(call['function']['name'] == name for call in calls):
            raise ValueError(f'model did not emit required tool {name}: {text!r}')
        if choice == 'none' and calls:
            raise ValueError(f'model emitted a forbidden tool call: {text!r}')
        msg = dict(role='assistant', content=None if calls else text,
                   prompt_token_ids=prompt[0].tolist(), generation_token_ids=ids,
                   generation_log_probs=logprobs)
        if calls:
            msg['tool_calls'] = calls
        print(json.dumps({'tool_choice': choice, 'generated': text, 'tokens': len(ids)}), flush=True)
        return dict(id='chatcmpl-' + uuid4().hex, object='chat.completion', created=int(time.time()),
                    model=MODEL, choices=[dict(index=0, message=msg, finish_reason='tool_calls' if calls else 'stop')],
                    usage=dict(prompt_tokens=prompt.shape[1], completion_tokens=len(ids),
                               total_tokens=prompt.shape[1] + len(ids)))

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, body):
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == '/health':
                self.respond(200, {'model': MODEL, 'device': str(model.device)})
            elif self.path == '/v1/models':
                self.respond(200, {'object': 'list', 'data': [{'id': MODEL, 'object': 'model'}]})
            else:
                self.respond(404, {'error': 'unknown route'})

        def do_POST(self):
            if self.path != '/v1/chat/completions':
                self.respond(404, {'error': 'unknown route'})
                return
            try:
                self.respond(200, complete(json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
            except (ValueError, KeyError, RuntimeError) as exc:
                print(repr(exc), flush=True)
                self.respond(422, {'error': {'message': str(exc), 'type': 'inference_error'}})

    with HTTPServer(('127.0.0.1', args.port), Handler) as server:
        args.ready.write_text(f'http://127.0.0.1:{server.server_port}\n')
        server.serve_forever()


if __name__ == '__main__':
    main()
