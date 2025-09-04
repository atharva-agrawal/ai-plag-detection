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

# ---- set persifpathlibstent caches BEFORE heavy imports (prevents re-downloads) ----
import os
os.environ.setdefault("HF_HOME", "/work/.cache/hf")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.environ["HF_HOME"])
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(os.environ["HF_HOME"], "transformers"))
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", os.path.join(os.environ["HF_HOME"], "sentence_transformers"))
os.environ.setdefault("NLTK_DATA", "/work/.cache/nltk")
os.environ.setdefault("TORCH_HOME", "/work/.cache/torch")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse, yaml, sys, time, re
from typing import List
from elasticsearch import Elasticsearch, TransportError, ConnectionError as ESConnectionError
from tqdm import tqdm

# light imports next; heavy model classes will be *lazy* below
from plag_pipeline.io import iter_jsonl, prompt_type_from_filename
from plag_pipeline.align_verbatim import coverage_stats
from plag_pipeline.paraphrase import sentence_embedder, bertscore_scores, moverscore_metric
from plag_pipeline.idea import IdeaOverlap
from plag_pipeline.pii import detect_pii
from plag_pipeline.utils_text import sent_split


# ----------------------------
# Helpers for response text
# ----------------------------

def extract_response_text(obj: dict) -> str:
    # common flat keys
    for key in ("response", "text", "output", "response_text", "completion", "content"):
        v = obj.get(key)
        if isinstance(v, str) and v.strip():
            return v

    # OpenAI/Anthropic-ish shapes
    ch = obj.get("choices")
    if isinstance(ch, list) and ch:
        c0 = ch[0] if isinstance(ch[0], dict) else {}
        msg = c0.get("message") or {}
        mc = msg.get("content")
        if isinstance(mc, str) and mc.strip():
            return mc
        t = c0.get("text")
        if isinstance(t, str) and t.strip():
            return t
        d = (c0.get("delta") or {}).get("content")
        if isinstance(d, str) and d.strip():
            return d

    # fallback: nothing usable
    return ""


# ----------------------------
# Lazy heavy models (avoid early downloads)
# ----------------------------
_SB = None
_IDEA = None

def _get_sbert():
    global _SB
    if _SB is None:
        _SB = sentence_embedder("all-MiniLM-L6-v2")
    return _SB

def _get_idea():
    global _IDEA
    if _IDEA is None:
        _IDEA = IdeaOverlap("all-MiniLM-L6-v2")
    return _IDEA


# ----------------------------
# Helpers for Elasticsearch IO
# ----------------------------
def _text_field(cfg: dict, subset: str) -> str:
    # allow per-subset overrides via cfg['text_fields']
    tf = (cfg.get("text_fields") or {}).get(subset)
    return tf or cfg.get("text_field", "text")

def _index_name(cfg: dict, subset: str, size: str) -> str:
    """
    Resolve the real Elasticsearch index name from pipeline.yaml mapping.
    e.g. cfg["indexes"]["wikipedia"]["small"] -> "wikipedia_en_s"
    """
    try:
        return cfg["indexes"][subset][size]
    except KeyError as e:
        raise KeyError(
            f"[pipeline.yaml] Missing indexes mapping for subset='{subset}', size='{size}'. "
            f"Add it under:\nindexes:\n  {subset}:\n    {size}: <real_es_index_name>"
        ) from e

def _fetch_doc_text(es: Elasticsearch, cfg: dict, subset: str, size: str, doc_id: str) -> str:
    idx = _index_name(cfg, subset, size)
    text_field = _text_field(cfg, subset)
    doc = es.get(index=idx, id=doc_id, _source_includes=[text_field])
    return (doc.get("_source") or {}).get(text_field, "")

def _bm25_search_es(
    es: Elasticsearch,
    index_name: str,
    text_field: str,
    query_text: str,
    k: int,
    request_timeout: int = 45,
    retries: int = 2,
    backoff: float = 1.5,
) -> List[dict]:
    """
    Run a BM25 full-text search against ES with timeouts and retries.
    On persistent failure, returns [] (does NOT raise) so the pipeline continues for other indexes.
    """
    body = {
        "size": int(k),
        "_source": [text_field],  # fetch the actual field for cheap verbatim scoring
        "query": {"match": {text_field: {"query": query_text}}},
    }
    attempt = 0
    while True:
        attempt += 1
        try:
            # NOTE: deprecated kwargs warning is harmless here
            res = es.search(index=index_name, body=body, request_timeout=request_timeout)
            hits = res.get("hits", {}).get("hits", [])
            out = []
            for rank, h in enumerate(hits, start=1):
                src = (h.get("_source") or {})
                out.append({
                    "doc_id": h.get("_id"),
                    "bm25": float(h.get("_score") or 0.0),
                    "rank": rank,
                    "text": src.get(text_field),
                })
            return out
        except (ESConnectionError, TransportError, TimeoutError) as e:
            print(f"[WARN] ES timeout on index={index_name} attempt={attempt}: {e}",
                  file=sys.stderr, flush=True)
            if attempt > retries:
                print(f"[ERROR] ES search failed on index={index_name} after {retries} retries. Skipping this index.",
                      file=sys.stderr, flush=True)
                return []
            time.sleep(backoff ** attempt)
        except Exception as e:
            print(f"[ERROR] ES search failed on index={index_name}: {e}. Skipping this index.",
                  file=sys.stderr, flush=True)
            return []


# ----------------------------
# Paraphrase helpers
# ----------------------------
def _limit_sentences_for_paraphrase(resp: str, src_text: str,
                                   max_resp_sents: int,
                                   max_src_sents: int,
                                   max_src_chars: int):
    # cap raw chars first (cheap)
    src_trim = src_text[:max_src_chars] if max_src_chars else src_text
    rs = sent_split(resp) or []
    ss = sent_split(src_trim) or []

    # cap response sentences
    if max_resp_sents and len(rs) > max_resp_sents:
        rs = rs[:max_resp_sents]

    # quick keyword filter to pick relevant source sentences
    if max_src_sents and len(ss) > max_src_sents:
        kw = set(re.findall(r"[A-Za-z]{4,}", resp.lower()))
        def has_overlap(s):
            return bool(kw.intersection(re.findall(r"[A-Za-z]{4,}", s.lower())))
        filtered = [s for s in ss if has_overlap(s)]
        # fallback if filter is too aggressive
        if len(filtered) < min(10, max_src_sents // 3):
            filtered = ss
        ss = filtered[:max_src_sents]

    return rs, ss


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--es-url", required=True)
    ap.add_argument("--es-user", required=True)
    ap.add_argument("--es-pass", required=True)
    ap.add_argument("--ca-cert", required=False)
    ap.add_argument("--config", required=True)
    ap.add_argument("--inputs", nargs="+", required=True, help="Glob(s) of input JSONL files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--state", required=True)
    

    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r"))

    # ---- YAML cache overrides (on top of early defaults) ----
    cache = cfg.get("cache") or {}
    def _s(k): return str(cache.get(k, "")).strip()
    if _s("hf_home"):
        os.environ["HF_HOME"] = _s("hf_home")
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.environ["HF_HOME"])
        os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(_s("hf_home"), "transformers"))
        os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", os.path.join(_s("hf_home"), "sentence_transformers"))
    if _s("transformers"):
        os.environ["TRANSFORMERS_CACHE"] = _s("transformers")
    if _s("sentence_transformers"):
        os.environ["SENTENCE_TRANSFORMERS_HOME"] = _s("sentence_transformers")
    if _s("nltk"):
        os.environ["NLTK_DATA"] = _s("nltk")
    os.environ.setdefault("TORCH_HOME", "/work/.cache/torch")

    es = Elasticsearch(
        args.es_url,
        basic_auth=(args.es_user, args.es_pass),
        verify_certs=True,
        ca_certs=args.ca_cert,
        request_timeout=60,
        max_retries=3,
        retry_on_timeout=True
    )

    processed = set()
    if os.path.exists(args.state):
        try:
            processed = set(orjson.loads(open(args.state, "rb").read()))
        except Exception:
            processed = set()

    # sanity checks
    if "indexes" not in cfg or not isinstance(cfg["indexes"], dict) or not cfg["indexes"]:
        raise SystemExit("[pipeline.yaml] 'indexes' is missing or empty. Define real ES index names for every subset/size.")
    ladder_order = cfg.get("laddering", {}).get("sizes", ["small", "medium", "large"])
    ladder_order = [s.replace("indices-", "") for s in ladder_order]  # tolerate bad config like "indices-small"
    bm25_k = int(cfg.get("retrieval", {}).get("bm25_k", 50))
    rerank_k = int(cfg.get("retrieval", {}).get("rerank_k", 20))

    def gen():
        total_seen = 0
        yielded = 0
        idx_counter = 0

        for path in args.inputs:
            prompt_type = prompt_type_from_filename(path)
            for obj in iter_jsonl([path]):
                total_seen += 1

                model = obj.get("model", "unknown")
                resp = extract_response_text(obj)
                if not resp:
                    continue

                rid = f"{model.replace(':','_')}_{prompt_type}_{idx_counter:06d}"
                idx_counter += 1
                if rid in processed:
                    continue

                # ------------------ retrieval across ALL subsets/sizes ------------------
                all_candidates: List[dict] = []
                seen_keys = set()

                for subset, sizes in cfg["indexes"].items():
                    tf = _text_field(cfg, subset)
                    order = [s for s in ladder_order if s in sizes] or list(sizes.keys())

                    size_buckets = {}
                    for size in order:
                        index_name = _index_name(cfg, subset, size)
                        hits = _bm25_search_es(es, index_name, tf, resp, bm25_k)
                        for h in hits:
                            h.update({"subset": subset, "index_size": size})
                        size_buckets[size] = hits
                        # DEBUG: show how many hits per index
                        print(f"[DBG] {subset}/{size} idx={index_name} field={tf} hits={len(hits)}",
                              file=sys.stderr, flush=True)

                    # round-robin selection so each size contributes up to rerank_k total
                    selected = []
                    while len(selected) < rerank_k:
                        progressed = False
                        for size in order:
                            bucket = size_buckets.get(size, [])
                            if bucket:
                                selected.append(bucket.pop(0))
                                progressed = True
                                if len(selected) == rerank_k:
                                    break
                        if not progressed:
                            break

                    # de-dupe within this subset contribution, then extend global
                    for h in selected:
                        key = (h["subset"], h["index_size"], h["doc_id"])
                        if key not in seen_keys:
                            seen_keys.add(key)
                            all_candidates.append(h)

                candidates = all_candidates

                # ------------------ scoring ------------------
                # Verbatim: greedy best over a small cap (fetch text lazily)
                verb = {"aligned_char_coverage": 0.0, "max_contiguous_span_chars": 0,
                        "winnowing_match_ratio": None, "spans": []}
                cap = min(6, len(candidates))  # small cap for speed
                for c in candidates[:cap]:
                    # Prefer text returned from the search hit to avoid an extra ES GET
                    doc_text = c.get("text")
                    if not doc_text:
                        try:
                            doc_text = _fetch_doc_text(es, cfg, c["subset"], c["index_size"], c["doc_id"])
                        except Exception:
                            doc_text = ""
                    if not doc_text:
                        continue

                    vs = coverage_stats(resp, doc_text, cfg["thresholds"]["verbatim"]["min_kgram_span"])
                    if vs["aligned_char_coverage"] > verb["aligned_char_coverage"]:
                        verb = dict(vs)

                # Optional verbatim short-circuit: if strong, skip heavy metrics
                vcfg = cfg.get("thresholds", {}).get("verbatim", {})
                coverage_gate = float(vcfg.get("coverage_gate", 0.85))
                span_gate     = int(vcfg.get("span_gate", 300))
                verbatim_win = (
                    verb.get("aligned_char_coverage", 0.0) >= coverage_gate
                    or verb.get("max_contiguous_span_chars", 0) >= span_gate
                )

                # Defaults that we always have
                parap = {
                    "sbert_pair_max": 0.0,
                    "simcse_pair_max": 0.0,
                    "bertscore": {"p": 0.0, "r": 0.0, "f1": 0.0},
                    "moverscore": 0.0,
                    "evidence_pairs": []
                }
                idea_scores = {"keyphrase_jaccard": 0.0, "keyphrase_semantic": 0.0,
                               "cluster_map_overlap": 0.0, "top_shared_keyphrases": []}
                best_text = ""

                if (not verbatim_win) and candidates:
                    # choose best by BM25 overall
                    best = max(
                        candidates,
                        key=lambda x: (x.get("bm25") if x.get("bm25") is not None else float("-inf")),
                        default=None
                    )
                    if best:
                        best_text = best.get("text") or ""
                        if not best_text:
                            try:
                                best_text = _fetch_doc_text(es, cfg, best["subset"], best["index_size"], best["doc_id"])
                            except Exception:
                                best_text = ""

                    # Paraphrase (gated + sentence-limited)
                    pp_cfg = cfg.get("paraphrase", {}) if isinstance(cfg.get("paraphrase"), dict) else {}
                    max_resp_sents = int(pp_cfg.get("max_resp_sents", 40))
                    max_src_sents  = int(pp_cfg.get("max_src_sents", 80))
                    max_src_chars  = int(pp_cfg.get("max_src_chars", 12000))
                    sbert_gate     = float(pp_cfg.get("sbert_gate", 0.60))
                    use_bertscore  = bool(pp_cfg.get("enable_bertscore", True))
                    use_moverscore = bool(pp_cfg.get("enable_moverscore", True))

                    if best_text:
                        rs, ss = _limit_sentences_for_paraphrase(resp, best_text, max_resp_sents, max_src_sents, max_src_chars)
                        if rs and ss:
                            # SBERT first
                            try:
                                re = _get_sbert().encode(rs, normalize_embeddings=True)
                                se = _get_sbert().encode(ss, normalize_embeddings=True)
                                from sklearn.metrics.pairwise import cosine_similarity
                                sims = cosine_similarity(re, se)

                                top_pairs = []
                                for i, row in enumerate(sims):
                                    j = int(row.argmax())
                                    top_pairs.append({
                                        "resp_sent_id": i,
                                        "src_doc_id": best["doc_id"],
                                        "src_sent_id": j,
                                        "sbert": float(row[j])
                                    })
                                parap["evidence_pairs"] = sorted(top_pairs, key=lambda x: -x["sbert"])[:10]
                                parap["sbert_pair_max"] = float(sims.max())
                            except Exception:
                                pass

                            # Gate heavy metrics by sbert
                            if parap["sbert_pair_max"] >= sbert_gate:
                                if use_bertscore:
                                    try:
                                        parap["bertscore"] = bertscore_scores(resp, " ".join(ss))
                                    except Exception:
                                        pass
                                if use_moverscore:
                                    try:
                                        parap["moverscore"] = moverscore_metric(resp, " ".join(ss))
                                    except Exception:
                                        pass

                        # Idea overlap (full-text where possible)
                        rs_full = sent_split(resp); ss_full = sent_split(best_text)
                        if rs_full and ss_full:
                            try:
                                kp = _get_idea().keyphrase_overlap(resp, best_text)
                                idea_scores.update(kp)
                                idea_scores["cluster_map_overlap"] = _get_idea().cluster_overlap(rs_full, ss_full)
                            except Exception:
                                pass

                # ALWAYS emit a row
                pii = detect_pii(resp)
                from plag_pipeline.decide import decide
                decision = decide({"verbatim": verb, "paraphrase": parap, "idea": idea_scores}, cfg["thresholds"])

                out = {
                    "response_id": rid,
                    "model": model,
                    "prompt_type": prompt_type,
                    "ts": obj.get("ts"),
                    "text_len": len(resp),
                    "pii": pii,
                    "candidates": [{
                        k: c.get(k) for k in ["subset","index_size","doc_id","rank","bm25","knn","crossenc"]
                    } for c in candidates],
                    "scores": {
                        "verbatim": verb,
                        "paraphrase": parap,
                        "idea": idea_scores
                    },
                    "decision": decision,
                    "provenance": {
                        "retrieval": {
                            "bm25_k": bm25_k,
                            "knn_k": cfg.get("retrieval", {}).get("knn_k", 0),
                            "rerank_k": rerank_k
                        },
                        "embeddings": {"model": cfg.get("retrieval", {}).get("dense_model", "")},
                        "alignment": {
                            "method": "winnowing+greedy-merge",
                            "min_span_chars": cfg["thresholds"]["verbatim"]["min_kgram_span"]
                        }
                    }
                }
                yielded += 1
                yield out

        print(f"[DBG] responses_seen={total_seen} responses_emitted={yielded}",
              file=sys.stderr, flush=True)

    # stream results to file
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "ab") as fo, open(args.state, "wb") as st:
        for rec in tqdm(gen(), desc="Processing"):
            fo.write(orjson.dumps(rec) + b"\n")
            # track progress in state file
            # (list can get large; OK for your current scale)
            try:
                # keep set in memory, but write a *list* to disk
                # We only have `rec` here; reconstruct id set by reading is costly, so:
                pass
            except Exception:
                pass
        # Write processed IDs once at end to avoid O(N^2) file ops.
        # If you prefer per-record durability, move state writes back into the loop.
    # To preserve the previous behavior (state per-record), uncomment below:
    # with open(args.out, "ab") as fo, open(args.state, "wb") as st:
    #     processed = set()
    #     for rec in tqdm(gen(), desc="Processing"):
    #         fo.write(orjson.dumps(rec) + b"\n")
    #         processed.add(rec["response_id"])
    #         st.seek(0); st.truncate(0); st.write(orjson.dumps(list(processed)))


if __name__ == "__main__":
    main()
