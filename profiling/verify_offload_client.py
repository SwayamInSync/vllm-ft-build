"""Correctness client: reconstruct completions + logprobs from the streaming
OpenAI completions endpoint, emit a canonical JSON so two server configs can be
diffed byte-for-byte. Greedy (temperature=0) => deterministic across runs, so the
only thing that may differ is a bug in the offload/threadlocal path.

Usage: python verify_offload_client.py <base_url> <out.json>
"""
import json
import sys
import urllib.request

PROMPTS = [
    "The capital of France is",
    "In a shocking turn of events, the scientists discovered that",
    "def fibonacci(n):\n    \"\"\"Return the nth Fibonacci number.\"\"\"\n",
    "Once upon a time, in a distant galaxy,",
    "The three laws of thermodynamics state that",
    "To make a good espresso, you need to",
    "Q: What is the tallest mountain on Earth?\nA:",
    "Translate to French: 'The weather is nice today.'",
]


def stream_one(base_url: str, prompt: str) -> dict:
    body = {
        "model": sys.argv[3] if len(sys.argv) > 3 else "HuggingFaceTB/SmolLM2-360M-Instruct",
        "prompt": prompt,
        "max_tokens": 48,
        "temperature": 0.0,
        "logprobs": 5,
        "stream": True,
        "stream_options": {"include_usage": False},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    text_parts: list[str] = []
    tokens: list[str] = []
    token_logprobs: list[float | None] = []
    top_logprobs: list[dict] = []
    finish = None
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            for ch in obj.get("choices", []):
                if ch.get("text"):
                    text_parts.append(ch["text"])
                lp = ch.get("logprobs")
                if lp:
                    tokens.extend(lp.get("tokens", []) or [])
                    token_logprobs.extend(lp.get("token_logprobs", []) or [])
                    top_logprobs.extend(lp.get("top_logprobs", []) or [])
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    return {
        "prompt": prompt,
        "text": "".join(text_parts),
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "finish_reason": finish,
    }


def main() -> None:
    base_url, out = sys.argv[1], sys.argv[2]
    results = [stream_one(base_url, p) for p in PROMPTS]
    with open(out, "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)
    print(f"wrote {out}: {len(results)} completions")


if __name__ == "__main__":
    main()
