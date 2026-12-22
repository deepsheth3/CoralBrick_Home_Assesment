"""Simulated KV-cache quantization for vLLM (accuracy emulation only; storage stays BF16 on FLASH_ATTN).

OMNI_KV_MODE (unset/empty = stock code path; flash_attn.py does not even import this module):
  identity      no change. Calibration capture is active only while the file $OMNI_KV_DIR/capture_on exists
                (eager prefill only: prefill attention runs outside CUDA graphs; the flag is absent during graph capture).
  int4_uniform  mirror of vLLM 0.35 int4_per_token_head (v1/attention/ops/int4_per_token_head.py): RHT = H_unnorm(D*x),
                D = Bernoulli(0.5) signs seeded 0x9E3779B9 (CPU generator), rotated values cast to input dtype, asymmetric
                per-(token, head) INT4: scale = max((max-min)/15, 1e-6), zp = clamp(round_half_away(-min/scale), 0, 15),
                q = clamp(round_half_away(x/scale + zp), 0, 15), scale low-4 mantissa bits <- zp, deq = (q - zp) * scale,
                inverse RHT = D * H_unnorm(y) / d.
  omni          OmniStack-RS codec (repo: kernels/hadamard.py, kernels/quantize.py, quantization/codebook.py, qjl.py),
                switches from the JSON file $OMNI_KV_CONFIG:
                  codebooks: path to {"cb": [L, 2(K,V), H, C] float32 sorted, "thr": [L, 2] outlier norm thresholds}
                  qjl: "none" | "keys" | "values" | "both"   (1-bit Rademacher residual, QJL_DIM=64, repo estimator)
                  outlier: bool  (vectors with ||x|| > thr[layer, role] stay BF16)
                  protect: [layer indices kept BF16]
                Codec: y = WHT(x) normalized; nearest centroid in a sorted C-entry codebook (no per-token scale);
                QJL: e = y - dq, b = sign(G e) (>=0 -> +1), e_hat = (b @ G) * ||e|| * sqrt(2/pi) / head_dim,
                G = Rademacher(QJL_DIM, D) from torch.Generator seed (user_id % 1024) ^ head_idx, user_id = 0 (CPU-made once);
                x_hat = WHT(dq [+ e_hat]) (WHT symmetric orthonormal = its own inverse).
"""
import json
import math
import os
import re

import torch

MODE = os.environ.get("OMNI_KV_MODE") or None
DIR = os.environ.get("OMNI_KV_DIR", "/workspace/omni")
D = 64          # gpt-oss head_dim (repo hardcodes 128; algorithm is dimension-generic)
QJL_DIM = 64    # repo kernels/quantize.py QJL_DIM
_LAYER_RE = re.compile(r"layers\.(\d+)\.")
_C = {}


def sylvester(d):
    h = torch.ones(1, 1)
    while h.shape[0] < d:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h


def rademacher_G(head_idx, user_id=0):
    rng = torch.Generator(device="cpu")
    rng.manual_seed((user_id % 1024) ^ head_idx)
    return torch.randint(0, 2, (QJL_DIM, D), generator=rng, dtype=torch.float32) * 2.0 - 1.0


def vllm_rht_signs(d):
    gen = torch.Generator(device="cpu")
    gen.manual_seed(0x9E3779B9 + 0 * 0x517CC1B7)
    return 2.0 * torch.bernoulli(torch.full((d,), 0.5, dtype=torch.float32), generator=gen) - 1.0


def consts(device, n_kv_heads):
    key = (str(device), n_kv_heads)
    if key not in _C:
        hu = sylvester(D)
        c = {"H": (hu / math.sqrt(D)).to(device), "Hu": hu.to(device), "d1": vllm_rht_signs(D).to(device),
             "G": torch.stack([rademacher_G(h) for h in range(n_kv_heads)]).to(device)}
        if MODE == "omni":
            cfg = json.load(open(os.environ["OMNI_KV_CONFIG"]))
            blob = torch.load(cfg["codebooks"], map_location="cpu")
            cb = blob["cb"].float()
            c["cb"] = cb.to(device)
            c["bounds"] = ((cb[..., :-1] + cb[..., 1:]) / 2).contiguous().to(device)
            c["thr"] = blob["thr"].float().to(device)
            c["qjl"] = {"none": (False, False), "keys": (True, False), "values": (False, True), "both": (True, True)}[cfg["qjl"]]
            c["outlier"] = bool(cfg.get("outlier", False))
            c["protect"] = set(cfg.get("protect", []))
            c["scale"] = bool(cfg.get("scale", False))
        _C[key] = c
    return _C[key]


def round_half_away(v):
    return torch.where(v >= 0, torch.floor(v + 0.5), torch.ceil(v - 0.5))


def int4_uniform(x, c):
    y = ((x.float() * c["d1"]) @ c["Hu"]).to(x.dtype).float()
    mn, mx = y.amin(-1, keepdim=True), y.amax(-1, keepdim=True)
    scale = torch.clamp((mx - mn) / 15.0, min=1e-6)
    zp = torch.clamp(round_half_away(-mn / scale), 0.0, 15.0)
    q = torch.clamp(round_half_away(y / scale + zp), 0.0, 15.0)
    scale_eff = (scale.contiguous().view(torch.int32) & -16).view(torch.float32)
    return (((q - zp) * scale_eff) @ c["Hu"] * c["d1"] / D).to(x.dtype)


def omni_codec(x, H, cb, bounds, G, with_qjl, scale=False):
    """Pure codec on x (T, Hk, D) float32 with per-head codebooks cb (Hk, C) -> reconstruction (T, Hk, D) float32.
    scale=True (fix switch, not in the repo): each rotated vector is divided by its RMS (stored as fp16, +16 bits per vector)
    before the codebook lookup and multiplied back after; codebooks are then fitted on the normalized values."""
    T, Hk, _ = x.shape
    y = x @ H
    if scale:
        rms = y.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-6).half().float()   # fp16-stored per-vector scale
        y = y / rms
    yh = y.transpose(0, 1).reshape(Hk, T * D)
    idx = torch.searchsorted(bounds, yh)
    dq = torch.gather(cb, 1, idx).reshape(Hk, T, D)
    if scale:
        dq = dq * rms.transpose(0, 1)
        yh = (y * rms).transpose(0, 1).reshape(Hk, T * D)   # residual (QJL) in the unnormalized rotated space
    if with_qjl:
        e = yh.reshape(Hk, T, D) - dq
        norm = e.norm(dim=-1, keepdim=True)
        b = torch.where(torch.bmm(e, G.transpose(1, 2)) >= 0, 1.0, -1.0)
        dq = dq + torch.bmm(b, G) * (norm * math.sqrt(2.0 / math.pi) / D)
    return dq.transpose(0, 1) @ H


def omni(x, c, layer, role):
    if layer in c["protect"]:
        return x
    xf = x.float()
    xh = omni_codec(xf, c["H"], c["cb"][layer, role], c["bounds"][layer, role], c["G"], c["qjl"][role], c["scale"])
    if c["outlier"]:
        keep = xf.norm(dim=-1, keepdim=True) > c["thr"][layer, role]
        xh = torch.where(keep, xf, xh)
    return xh.to(x.dtype)


# ---------------- calibration capture (identity mode, eager prefill only) ----------------
_CAP = {}
CAP_KV, CAP_Q, TAKE_KV, TAKE_Q = 4096, 512, 256, 32


def _capturing():
    return MODE == "identity" and os.path.exists(f"{DIR}/capture_on")


def _maybe_dump():
    if os.path.exists(f"{DIR}/capture_dump"):
        try:   # never let calibration bookkeeping take down the engine
            out = {l: {k: torch.cat(v) for k, v in d.items() if v} for l, d in _CAP.items()}
            torch.save(out, f"{DIR}/capture.pt")
        except Exception as e:  # noqa: BLE001
            open(f"{DIR}/capture_error.txt", "w").write(repr(e))
        os.remove(f"{DIR}/capture_dump")


def observe_query(layer_mod, query, n_actual):
    if not _capturing():
        return
    layer = int(_LAYER_RE.search(layer_mod.layer_name + ".").group(1))
    d = _CAP.setdefault(layer, {"q": [], "k": [], "v": []})
    if sum(t.shape[0] for t in d["q"]) < CAP_Q and n_actual > 0:
        sel = torch.randperm(n_actual, device=query.device)[:TAKE_Q]
        d["q"].append(query[sel].float().cpu())


def apply(layer_mod, key, value, n_actual):
    if MODE == "identity":
        if _capturing() and n_actual > 0:
            layer = int(_LAYER_RE.search(layer_mod.layer_name + ".").group(1))
            d = _CAP.setdefault(layer, {"q": [], "k": [], "v": []})
            if sum(t.shape[0] for t in d["k"]) < CAP_KV:
                sel = torch.randperm(n_actual, device=key.device)[:TAKE_KV]
                d["k"].append(key[sel].float().cpu()); d["v"].append(value[sel].float().cpu())
            if layer == 35:
                _maybe_dump()
        return key, value
    layer = int(_LAYER_RE.search(layer_mod.layer_name + ".").group(1))
    c = consts(key.device, key.shape[1])
    if MODE == "int4_uniform":
        return int4_uniform(key, c), int4_uniform(value, c)
    if MODE == "omni":
        return omni(key, c, layer, 0), omni(value, c, layer, 1)
    raise ValueError(f"unknown OMNI_KV_MODE={MODE}")
