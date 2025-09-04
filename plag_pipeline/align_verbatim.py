from typing import Dict, Any, List, Tuple

def winnowing_positions(s: str, k: int = 5, w: int = 4) -> dict:
    """
    Return map: hash -> end_pos (choose rightmost min per window).
    Simplified winnowing (no rolling hash for brevity).
    """
    import hashlib
    hashes = []
    for i in range(0, max(0, len(s)-k+1)):
        gram = s[i:i+k]
        h = int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16)
        hashes.append((h, i))
    winners = {}
    for i in range(0, max(0, len(hashes)-w+1)):
        window = hashes[i:i+w]
        # pick minimum hash; rightmost occurrence ties
        min_h = min(h for (h, idx) in window)
        # choose the rightmost min in the window
        rightmost = max((idx for (h, idx) in window if h == min_h))
        winners[min_h] = rightmost
    return winners  # hash -> position

def match_grams(resp: str, src: str, k: int = 5, w: int = 4) -> List[Tuple[int,int,int]]:
    """
    Return list of (resp_pos, src_pos, span_len) merged greedily.
    """
    rpos = winnowing_positions(resp, k, w)
    spos = winnowing_positions(src, k, w)
    # inverse map: pos by hash for src
    matches = []
    for h, rp in rpos.items():
        if h in spos:
            sp = spos[h]
            # extend match to left/right greedily
            L = 0
            while rp-L-1 >=0 and sp-L-1 >=0 and resp[rp-L-1] == src[sp-L-1]:
                L += 1
            R = 0
            while rp+R < len(resp) and sp+R < len(src) and resp[rp+R] == src[sp+R]:
                R += 1
            span = (rp-L, sp-L, L+R)
            matches.append(span)
    # merge overlapping resp spans
    matches.sort()
    merged = []
    for a in matches:
        if not merged: merged.append(a); continue
        prev = merged[-1]
        if a[0] <= prev[0] + prev[2]:  # overlap in resp
            # merge by extending
            new_start_r = prev[0]
            new_start_s = min(prev[1], a[1])
            new_len = max(prev[0]+prev[2], a[0]+a[2]) - new_start_r
            merged[-1] = (new_start_r, new_start_s, new_len)
        else:
            merged.append(a)
    return merged

def coverage_stats(resp: str, src: str, min_span: int = 50) -> Dict[str, Any]:
    spans = [(rr, ss, ln) for (rr, ss, ln) in match_grams(resp, src) if ln >= min_span]
    total = sum(ln for (_,_,ln) in spans)
    cov = total / max(1, len(resp))
    max_span = max([ln for (_,_,ln) in spans] + [0])
    span_objs = [{"resp_start": rr, "resp_end": rr+ln, "src_start": ss, "src_end": ss+ln} for (rr, ss, ln) in spans]
    return {"aligned_char_coverage": cov, "max_contiguous_span_chars": max_span, "spans": span_objs}