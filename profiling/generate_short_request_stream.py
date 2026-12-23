#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from vllm.benchmarks.datasets import RandomDataset
from vllm.tokenizers import get_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--num-prompts", required=True, type=int)
    parser.add_argument("--input-len", required=True, type=int)
    parser.add_argument("--output-len", required=True, type=int)
    parser.add_argument("--request-id-prefix", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    tokenizer = get_tokenizer(args.model)
    requests = RandomDataset(random_seed=args.seed).sample(
        tokenizer=tokenizer,
        num_requests=args.num_prompts,
        input_len=args.input_len,
        output_len=args.output_len,
        request_id_prefix=args.request_id_prefix,
    )
    lines = ["index\trequest_id\tprompt_len\toutput_len\tprompt_sha256"]
    for index, request in enumerate(requests):
        prompt_bytes = json.dumps(
            request.prompt,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
        lines.append(
            "\t".join(
                (
                    str(index),
                    request.request_id,
                    str(request.prompt_len),
                    str(request.expected_output_len),
                    hashlib.sha256(prompt_bytes).hexdigest(),
                )
            )
        )
    args.output.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
