"""Does this Ollama build actually honour sampling options sent to /api/chat?

Your ollama-launcher.log showed the llama-server sampler running with
temp = 0.800 / top_k = 40 / top_p = 0.9 (Ollama's defaults) even though SAM
sends temperature 0.1. This script settles whether that is real:

    python scripts/check_ollama_options.py [model]        (default: $SAM_LLM_MODEL or qwen2.5:7b)

Test: ask for a random word 4 times with temperature=0 and NO seed.
  * options honoured  -> all 4 answers identical (greedy decoding)
  * options ignored   -> answers differ (sampling at Ollama's default 0.8)

If they are ignored, the script offers to create a derived model
(<model>-sam) with the parameters baked into its Modelfile, which Ollama does
apply. Point SAM at it with:   set SAM_LLM_MODEL=<model>-sam
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request

HOST = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")
MODEL = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("SAM_LLM_MODEL", "qwen2.5:7b")


def post(path: str, body: dict, timeout: float = 300.0) -> dict:
    req = urllib.request.Request(HOST + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode()
    # /api/create streams NDJSON; /api/chat with stream=False returns one object
    last = {}
    for line in raw.splitlines():
        if line.strip():
            last = json.loads(line)
    return last


def sample() -> str:
    out = post("/api/chat", {
        "model": MODEL, "stream": False, "keep_alive": "5m",
        "messages": [{"role": "user", "content": "Reply with one random English word and nothing else."}],
        "options": {"temperature": 0, "num_predict": 8},
    })
    return (out.get("message") or {}).get("content", "").strip()


def main() -> int:
    print(f"Testing {MODEL} at {HOST} (first call may load the model)...")
    answers = [sample() for _ in range(4)]
    print("answers:", answers)
    if len(set(answers)) == 1:
        print("\nOK: temperature=0 gave identical answers -> Ollama IS honouring options.")
        print("The temp=0.800 in the log is then just the server's logged default; nothing to fix.")
        return 0

    print("\nIGNORED: temperature=0 still gave different answers -> this Ollama build is not applying"
          " request options.\nSAM's JSON mode (format=json) still keeps tool calls parseable, but for real"
          " low-temperature decoding bake the parameters into a model:")
    name = f"{MODEL.split(':')[0]}-sam:{MODEL.split(':')[-1] if ':' in MODEL else 'latest'}"
    if input(f"\nCreate '{name}' now with temperature 0.1, top_k 20, top_p 0.9, num_ctx 8192? [y/N] ").strip().lower() != "y":
        return 1
    res = post("/api/create", {
        "model": name, "from": MODEL, "stream": False,
        "parameters": {"temperature": 0.1, "top_k": 20, "top_p": 0.9, "num_ctx": 8192, "seed": 7},
    })
    print("create:", res.get("status", res))
    print(f"\nDone. Run SAM with:  set SAM_LLM_MODEL={name}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        print("Could not complete the check:", exc)
        sys.exit(2)
