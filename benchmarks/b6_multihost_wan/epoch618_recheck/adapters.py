"""T4: rebuild worker 3, then write the scored and the saved epoch 618 updates as adapters."""

import json
import os

import numpy as np
import torch
from rlvr_utils import load_gsm8k_problems
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

W = "/content/e618"
f = np.load("/content/factors.npz")
V, Cw = f["v"], f["c"]
qb = np.load(f"{W}/q_base.npy")
tok = AutoTokenizer.from_pretrained(f"{W}/base")
tok.pad_token = tok.pad_token or tok.eos_token
print("padding side", tok.padding_side, flush=True)
calib = load_gsm8k_problems()[640:672]
B3 = torch.load(f"{W}/lora_b_w3.pt", map_location="cpu", weights_only=True)


def directions(dtype):
    model = AutoModelForCausalLM.from_pretrained(
        f"{W}/base",
        dtype=dtype,
        device_map="auto",
        max_memory={0: "11GiB", "cpu": "5GiB"},
        offload_folder="/content/off",
    ).eval()
    seen = [[] for _ in range(36)]
    for li, m in enumerate(model.model.layers):
        m.mlp.down_proj.register_forward_pre_hook(
            lambda _m, i, li=li: seen[li].append(
                i[0].detach().float()[:, -16:, :].reshape(-1, 12288).cpu()
            )
        )
    with torch.no_grad():
        for s in range(0, 32, 8):
            model(
                **tok(
                    [x["prompt"] for x in calib[s : s + 8]],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=256,
                ).to("cuda")
            )
    del model, m
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    print("freed, still held:", torch.cuda.memory_allocated() >> 20, "MiB", flush=True)
    out = []
    for li in range(36):
        x, q = torch.cat(seen[li])[:512].cuda(), torch.tensor(qb[li]).cuda()
        xn = x - (x @ q) @ q.T
        u = torch.linalg.eigh((xn @ xn.T).cpu().double())[1][:, -32:].flip(dims=[1]).cuda().float()
        raw = xn.T @ u
        a = torch.linalg.qr(raw - q @ (q.T @ raw))[0][:, :32]
        sg = torch.sign(a[a.abs().argmax(0), torch.arange(32, device="cuda")])
        a = 0.25 * (a * torch.where(sg == 0, 1, sg)).T
        b = B3[li].float().cuda()
        out.append(((b * min(1.0, 0.35 / float((b @ a).norm()))).cpu(), a.cpu()))
    return out


one, two = directions(torch.bfloat16), directions(torch.float16)
over, diff = [], []
for li, ((b, a), (b2, a2)) in enumerate(zip(one, two)):
    over.append(float(torch.linalg.svdvals(4 * a @ torch.tensor(V[li]).T).min()))
    diff.append(float((b @ a - b2 @ a2).norm() / (b @ a).norm()))
print("lowest overlap with workers 0-2:", min(over), "median", np.median(over))
print("worker 3 change between two number formats: median", np.median(diff), "max", max(diff))
gap = []


def write(name, parts):
    os.makedirs(f"{W}/{name}", exist_ok=True)
    t = {}
    for li, (b, a) in enumerate(parts):
        k = f"base_model.model.model.layers.{li}.mlp.down_proj"
        t[f"{k}.lora_A.weight"], t[f"{k}.lora_B.weight"] = (
            a.contiguous().float(),
            b.contiguous().float(),
        )
    save_file(t, f"{W}/{name}/adapter_model.safetensors")
    r = parts[0][1].shape[0]
    json.dump(
        {
            "peft_type": "LORA",
            "r": r,
            "lora_alpha": r,
            "target_modules": ["down_proj"],
            "base_model_name_or_path": f"{W}/base",
            "bias": "none",
        },
        open(f"{W}/{name}/adapter_config.json", "w"),
    )


T, SV = [], []
for li in range(36):
    v, c = torch.tensor(V[li]), torch.tensor(Cw[li])
    b, a = one[li]
    T.append((torch.cat([c[:3].sum(0) / 4, b / 4], 1), torch.cat([v, a])))
    SV.append((c.sum(0) / 4, v))
    gap.append(float((T[-1][0] @ T[-1][1] - SV[-1][0] @ v).norm() / (T[-1][0] @ T[-1][1]).norm()))
write("tuned", T)
write("saved", SV)
print(
    "saved average vs scored update, relative difference: median", np.median(gap), "max", max(gap)
)
print("update size, layer 0", float((T[0][0] @ T[0][1]).norm()), "ADAPTERS_DONE")
