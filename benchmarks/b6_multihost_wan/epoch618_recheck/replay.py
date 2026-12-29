"""Replay the epoch 618 scorer (batch 32, 192 tokens) with right and left padding."""

import json
import time

import torch
from rlvr_utils import extract_verifiable_answer as ex
from rlvr_utils import load_gsm8k_eval
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

W = "/content/e618"
N, K = 160, 2
model = AutoModelForCausalLM.from_pretrained(
    f"{W}/base",
    dtype=torch.float16,
    device_map={"": 0},
    quantization_config=BitsAndBytesConfig(load_in_8bit=True),
).eval()
s, on = load_file(f"{W}/tuned/adapter_model.safetensors"), [False]
for li, m in enumerate(model.model.layers):
    k = f"base_model.model.model.layers.{li}.mlp.down_proj.lora_"
    a, b = s[k + "A.weight"].cuda(), s[k + "B.weight"].cuda()
    m.mlp.down_proj.register_forward_hook(
        lambda _m, i, o, a=a, b=b: o + ((i[0].float() @ a.T) @ b.T).to(o.dtype) if on[0] else o
    )
items = load_gsm8k_eval(0, N)
out = open("/content/replay.jsonl", "w")
for side in ("right", "left"):
    tok = AutoTokenizer.from_pretrained(f"{W}/base", padding_side=side)
    tok.pad_token = tok.pad_token or tok.eos_token
    for arm in ("base", "tuned"):
        on[0] = arm == "tuned"
        torch.manual_seed(2026)
        good = none = n = 0
        t = time.time()
        for at in range(0, N, 32):
            part = items[at : at + 32]
            enc = tok(
                [x["prompt"] for x in part],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to("cuda")
            with torch.no_grad():
                g = model.generate(
                    **enc,
                    max_new_tokens=192,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    num_return_sequences=K,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            for j, x in enumerate(
                tok.batch_decode(g[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
            ):
                p = ex(x)
                good += p == part[j // K]["gold"]
                none += p is None
                n += 1
                out.write(
                    json.dumps(
                        {
                            "side": side,
                            "arm": arm,
                            "i": at + j // K,
                            "gold": part[j // K]["gold"],
                            "text": x,
                        }
                    )
                    + "\n"
                )
            out.flush()
        print(
            f"REPLAY {side} {arm}: {good / n:.4f} correct, {none / n:.4f} with no marked answer, "
            f"n={n}, {time.time() - t:.0f}s",
            flush=True,
        )
print("REPLAY_DONE", flush=True)
