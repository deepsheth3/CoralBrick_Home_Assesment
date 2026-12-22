"""Patch vLLM 0.35 FLASH_ATTN backend with the OMNI_KV_MODE hook (inert when the env var is unset).
Usage: patch_flash_attn.py <flash_attn.py> <patches_dir>
Saves <patches_dir>/flash_attn.py.orig + .orig.sha256 and flash_attn.py.diff."""
import difflib, hashlib, os, shutil, sys

path, pdir = sys.argv[1], sys.argv[2]
os.makedirs(pdir, exist_ok=True)
orig = f"{pdir}/flash_attn.py.orig"
if not os.path.exists(orig):
    shutil.copy2(path, orig)
    open(orig + ".sha256", "w").write(hashlib.sha256(open(orig, "rb").read()).hexdigest() + "  flash_attn.py\n")
src = open(orig).read()


def once(s, old, new):
    assert s.count(old) == 1, f"anchor not unique/found: {old[:60]!r} ({s.count(old)})"
    return s.replace(old, new)


s = once(src, "import copy\n", "import copy\nimport os as _omni_os\n")
s = once(s, "from typing import Any, ClassVar\n",
         "from typing import Any, ClassVar\n\n"
         "# OMNI_KV_MODE hook (simulated KV quantization study); unset = stock code path\n"
         "_OMNI_KV_MODE = _omni_os.environ.get(\"OMNI_KV_MODE\") or None\n"
         "if _OMNI_KV_MODE:\n    import omni_kv as _omni_kv\n")
s = once(s, "        if attn_metadata is None:\n            # Profiling run.\n            return output.fill_(0)\n",
         "        if attn_metadata is None:\n            # Profiling run.\n            return output.fill_(0)\n\n"
         "        if _OMNI_KV_MODE:\n            _omni_kv.observe_query(layer, query, attn_metadata.num_actual_tokens)\n")
s = once(s, "        reshape_and_cache_flash(\n            key,\n            value,\n            key_cache,\n            value_cache,\n            slot_mapping,\n",
         "        if _OMNI_KV_MODE:\n            key, value = _omni_kv.apply(layer, key, value, slot_mapping.shape[0])\n"
         "        reshape_and_cache_flash(\n            key,\n            value,\n            key_cache,\n            value_cache,\n            slot_mapping,\n")
open(path, "w").write(s)
diff = difflib.unified_diff(src.splitlines(True), s.splitlines(True), "flash_attn.py.orig", "flash_attn.py")
open(f"{pdir}/flash_attn.py.diff", "w").writelines(diff)
print("patched; diff lines:", sum(1 for _ in open(f"{pdir}/flash_attn.py.diff")))
