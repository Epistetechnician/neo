"""Sample every arm on the test problems start, start+step, ... Resumable.

Usage: sample.py k start step count. The full run used `1 0 1 1319`. Every arm runs on each
block of 48 problems in turn, so a cut-off run still gives a paired comparison.
"""

import json
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

sys.path.insert(0, "/content/e618")
from rlvr_utils import load_gsm8k_eval
from transformers import AutoTokenizer

W = Path("/content/e618")
k, start, step, count = map(int, sys.argv[1:5])
SLOTS = 48
tok = AutoTokenizer.from_pretrained(W / "base")
if not (W / "tuned.gguf").exists():
    for a in ("tuned", "saved"):
        subprocess.run(
            [
                sys.executable,
                "/content/src/convert_lora_to_gguf.py",
                str(W / a),
                "--base",
                str(W / "base"),
                "--outtype",
                "f32",
                "--outfile",
                str(W / f"{a}.gguf"),
            ],
            check=True,
        )
U = "http://127.0.0.1:18431"


def call(path, body=None, method=None):
    q = urllib.request.Request(
        U + path,
        json.dumps(body).encode() if body is not None else None,
        {"Content-Type": "application/json"},
        method=method,
    )
    return json.load(urllib.request.urlopen(q, timeout=1800))


srv = subprocess.Popen(
    [
        "/content/mm/envs/l/bin/llama-server",
        "-m",
        str(W / "base.q8.gguf"),
        "-ngl",
        "99",
        "-c",
        "32768",
        "-np",
        str(SLOTS),
        "--kv-unified",
        "-fa",
        "on",
        "--lora",
        f"{W}/tuned.gguf,{W}/saved.gguf",
        "--lora-init-without-apply",
        "--port",
        "18431",
    ],
    stdout=open("/content/server.log", "w"),
    stderr=subprocess.STDOUT,
)
while True:
    try:
        call("/health")
        break
    except Exception:
        assert srv.poll() is None, "server died"
        time.sleep(2)
items = load_gsm8k_eval(0, 1319)
order = list(range(1319))[start::step][:count]
out = W / "answers.jsonl"
done = (
    {(r["arm"], r["i"], r["s"]) for r in map(json.loads, out.read_text().splitlines())}
    if out.exists()
    else set()
)
lock, fh, t0, seen = Lock(), out.open("a"), time.time(), [0, 0]
ARMS = {"base": [0, 0], "tuned": [1, 0], "saved": [0, 1]}


def one(job):
    arm, i, s = job
    r = call(
        "/completion",
        {
            "prompt": items[i]["prompt"],
            "n_predict": 512,
            "temperature": 0.8,
            "top_k": 50,
            "top_p": 0.95,
            "min_p": 0.0,
            "samplers": ["temperature", "top_k", "top_p"],
            "repeat_penalty": 1.0,
            "seed": 2026 + 10000 * s + i,
            "return_tokens": True,
            "lora": [{"id": n, "scale": x} for n, x in enumerate(ARMS[arm])],
        },
    )
    row = {
        "arm": arm,
        "i": i,
        "s": s,
        "gold": items[i]["gold"],
        "text": r["content"],
        "short": tok.decode(r["tokens"][:192], skip_special_tokens=True),
        "tokens": len(r["tokens"]),
        "finish": "length" if r["stop_type"] == "limit" else "stop",
    }
    with lock:
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        seen[0] += 1
        seen[1] += row["tokens"]
        if seen[0] % 50 == 0:
            print(
                f"{arm} {seen[0]} answers, {seen[1] / (time.time() - t0):.0f} tok/s, "
                f"{time.time() - t0:.0f}s",
                flush=True,
            )


for s in range(k):
    for b in range(0, len(order), 48):
        for arm in ARMS:
            jobs = [(arm, i, s) for i in order[b : b + 48] if (arm, i, s) not in done]
            with ThreadPoolExecutor(SLOTS) as p:
                list(p.map(one, jobs))
print("SAMPLES_DONE", seen, flush=True)
srv.terminate()
