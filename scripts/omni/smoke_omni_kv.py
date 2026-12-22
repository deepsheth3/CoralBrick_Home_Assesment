"""CPU smoke test of omni_kv.apply in every mode with a dummy layer (shapes, config loading, capture/dump)."""
import importlib, json, os, sys, tempfile
import torch

d = tempfile.mkdtemp()
cb = torch.sort(torch.randn(36, 2, 8, 16), dim=-1).values
torch.save({"cb": cb, "thr": torch.full((36, 2), 1e9)}, f"{d}/cb.pt")
json.dump({"codebooks": f"{d}/cb.pt", "qjl": "keys", "outlier": True, "protect": [3]}, open(f"{d}/cfg.json", "w"))


class Layer:
    layer_name = "model.layers.3.self_attn.attn"


k, v = torch.randn(10, 8, 64).bfloat16(), torch.randn(10, 8, 64).bfloat16()
for mode in ("identity", "int4_uniform", "omni"):
    os.environ.update(OMNI_KV_MODE=mode, OMNI_KV_CONFIG=f"{d}/cfg.json", OMNI_KV_DIR=d)
    sys.path.insert(0, "/workspace/omni")
    import omni_kv; importlib.reload(omni_kv)
    for name in ("model.layers.3.self_attn.attn", "model.layers.4.self_attn.attn"):
        Layer.layer_name = name
        kk, vv = omni_kv.apply(Layer, k, v, 10)
        assert kk.shape == k.shape and kk.dtype == k.dtype
        rel = ((kk.float() - k.float()) ** 2).sum() / (k.float() ** 2).sum()
        print(f"{mode:13s} {name.split('.')[2]:>2s} key rel MSE {rel:.4f}")
# capture
os.environ["OMNI_KV_MODE"] = "identity"; importlib.reload(omni_kv)
open(f"{d}/capture_on", "w").close()
for l in range(36):
    Layer.layer_name = f"model.layers.{l}.self_attn.attn"
    omni_kv.observe_query(Layer, torch.randn(10, 64, 64).bfloat16(), 10)
    if l == 35:
        open(f"{d}/capture_dump", "w").close()
    omni_kv.apply(Layer, k, v, 10)
c = torch.load(f"{d}/capture.pt")
print("capture layers", len(c), "k", tuple(c[0]["k"].shape), "q", tuple(c[0]["q"].shape), "dump flag removed", not os.path.exists(f"{d}/capture_dump"))
