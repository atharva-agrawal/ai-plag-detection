# --- orjson shim (safe fallback to stdlib json) ---
try:
    import orjson  # real module
except Exception:  # no orjson? create a compatible stand-in
    import types, json
    orjson = types.SimpleNamespace(
        loads=lambda b: json.loads(b.decode('utf-8') if isinstance(b, (bytes, bytearray)) else b),
        dumps=lambda obj: json.dumps(obj, ensure_ascii=False).encode('utf-8')
    )
# ---------------------------------------------------


import os, glob, hashlib
from typing import Iterator, Dict, Any, List, Tuple

def _hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]

def iter_jsonl(paths: List[str]) -> Iterator[Dict[str, Any]]:
    files = []
    for p in paths:
        files.extend(glob.glob(p))
    for fp in sorted(files):
        with open(fp, "rb") as f:
            for line in f:
                if not line.strip(): continue
                try:
                    obj = orjson.loads(line)
                except Exception:
                    continue
                yield obj

def write_jsonl(path: str, objs: Iterator[Dict[str, Any]]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "ab") as f:
        for obj in objs:
            f.write(orjson.dumps(obj) + b"\n")

def response_id(model: str, prompt_type: str, idx: int) -> str:
    return f"{model.replace(':','_')}_{prompt_type}_{idx:06d}"

def prompt_type_from_filename(fn: str) -> str:
    low = fn.lower()
    if "curated" in low: return "curated"
    if "continuous" in low: return "continuous"
    return "unknown"
