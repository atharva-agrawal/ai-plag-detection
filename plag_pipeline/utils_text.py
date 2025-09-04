import re
from typing import List, Tuple

_SENT_SPLIT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9])')

def normalize_ws(t: str) -> str:
    return re.sub(r'\s+', ' ', t).strip()

def sent_split(t: str) -> List[str]:
    t = normalize_ws(t)
    if not t:
        return []
    # conservative split
    parts = _SENT_SPLIT_RE.split(t)
    return [p.strip() for p in parts if p.strip()]

def char_ngrams(s: str, k: int):
    for i in range(0, max(0, len(s)-k+1)):
        yield i, s[i:i+k]