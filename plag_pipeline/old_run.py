import argparse, os, orjson, yaml, hashlib
from elasticsearch import Elasticsearch
from tqdm import tqdm
from typing import Dict, Any, List
from plag_pipeline.io import iter_jsonl, write_jsonl, response_id, prompt_type_from_filename
from plag_pipeline.retrieval import Retriever
from plag_pipeline.align_verbatim import coverage_stats
from plag_pipeline.paraphrase import sentence_embedder, pairwise_max_sim, bertscore_scores, moverscore_metric
from plag_pipeline.idea import IdeaOverlap
from plag_pipeline.pii import detect_pii
from plag_pipeline.utils_text import sent_split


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

    text_field = cfg.get("text_field", "text")

# --- Preflight: expand --inputs globs inside Python (shell may not expand) ---
    import glob, sys

    expanded_inputs: list[str] = []
    for pat in args.inputs:
        expanded_inputs.extend(sorted(glob.glob(pat)))

    if not expanded_inputs:
        print(f"[run.py] No input files matched from --inputs: {args.inputs}", file=sys.stderr)
        sys.exit(0)

    print(f"[run.py] Found {len(expanded_inputs)} input file(s):")
    for p in expanded_inputs[:10]:
        print(f"  - {p}")
    if len(expanded_inputs) > 10:
        print(f"  ... (+{len(expanded_inputs)-10} more)")

    # replace args.inputs so gen() iterates real paths
    args.inputs = expanded_inputs


    # es = Elasticsearch(args.es_url, basic_auth=(args.es_user, args.es_pass, verify_certs=True, ca_certs=args.ca_cert), verify_certs=True)
    es = Elasticsearch(
    args.es_url,
    basic_auth=(args.es_user, args.es_pass),
    verify_certs=True,
    ca_certs=args.ca_cert
)

    retr = Retriever(es, cfg)

    sb = sentence_embedder("all-mpnet-base-v2")
    idea = IdeaOverlap("all-mpnet-base-v2")

    processed = set()
    if os.path.exists(args.state):
        try:
            processed = set(orjson.loads(open(args.state, "rb").read()))
        except Exception:
            processed = set()

    def _index_name(cfg, subset: str, index_size: str) -> str:
        """
        Resolve the real Elasticsearch index name from pipeline.yaml mapping.
        e.g. cfg["indexes"]["wikipedia"]["small"] -> "wikipedia_en_s"
        """
        try:
            return cfg["indexes"][subset][index_size]
        except KeyError as e:
            raise KeyError(f"Missing index mapping for subset='{subset}', size='{index_size}' in pipeline.yaml") from e

    # def _fetch_doc_text(es, cfg, subset: str, index_size: str, doc_id: str) -> str:
    #     """
    #     Lazily fetch the document's text field from ES.
    #     """
    #     idx_name = _index_name(cfg, subset, index_size)
    #     doc = es.get(index=idx_name, id=doc_id, _source_includes=["text"])
    #     return doc["_source"].get("text", "")

    def _fetch_doc_text(es, cfg, subset: str, index_size: str, doc_id: str) -> str:
        idx_name = cfg["indexes"][subset][index_size]
        tf = cfg.get("text_field", "text")
        doc = es.get(index=idx_name, id=doc_id, _source_includes=[tf])
        return doc["_source"].get(tf, "")

    def gen():
        idx = 0
        for path in args.inputs:
            prompt_type = prompt_type_from_filename(path)
            for obj in iter_jsonl([path]):
                model = obj.get("model","unknown")
                prompt = obj.get("prompt","") or ""
                resp = (obj.get("response")
                or obj.get("text")
                or obj.get("output")
                or "")

                if not resp:
                    continue

                rid = f"{model.replace(':','_')}_{prompt_type}_{idx:06d}"
                idx += 1
                if rid in processed:
                    continue

                # --- Retrieval across subsets with laddering ---
                candidates = []
                for subset in cfg["indexes"].keys():
                    hits = retr.ladder_across_sizes(resp, subset) or []
                    # keep only top rerank_k (if laddering returned more)
                    keep = int(cfg["retrieval"]["rerank_k"])

                    # group hits by size so we don't starve medium/large
                by_size = {}
                for h in (hits or []):
                    by_size.setdefault(h["index_size"], []).append(h)
                for size in by_size:
                    by_size[size].sort(key=lambda d: (d.get("bm25") or float("-inf")), reverse=True)

                # round-robin selection up to keep
                selected = []
                order = cfg.get("laddering", {}).get("sizes", ["small","medium","large"])
                while len(selected) < keep:
                    progressed = False
                    for size in order:
                        bucket = by_size.get(size, [])
                        if bucket:
                            selected.append(bucket.pop(0))
                            progressed = True
                            if len(selected) == keep:
                                break
                    if not progressed:  # no more items in any bucket
                        break

                    # for c in hits[:keep]:
                    #     # store compact candidate (no full text)
                    #     cand = {
                    #         "subset": c["subset"],
                    #         "index_size": c["index_size"],
                    #         "doc_id": c["doc_id"],
                    #         "rank": c.get("rank"),
                    #         "bm25": c.get("bm25"),
                    #         "knn": c.get("knn"),
                    #         "crossenc": c.get("crossenc"),
                    #     }
                    #     if "winner" in c:
                    #         cand["winner"] = c["winner"]
                    #     if "searched_sizes" in c:
                    #         cand["searched_sizes"] = c["searched_sizes"]
                    #     candidates.append(cand)

                    for c in (selected or hits[:keep]):
                        candidates.append({
                            "subset": c["subset"],
                            "index_size": c["index_size"],
                            "doc_id": c["doc_id"],
                            "rank": c.get("rank"),
                            "bm25": c.get("bm25"),
                            "knn": c.get("knn"),
                            "crossenc": c.get("crossenc"),
                        })

                # de-duplicate across all subsets/sizes
                deduped, seen = [], set()
                for c in candidates:
                    k = (c["subset"], c["index_size"], c["doc_id"])
                    if k in seen:
                        continue
                    seen.add(k)
                    deduped.append(c)
                candidates = deduped

                # --- Verbatim alignment: evaluate against top few candidates (lazy fetch text) ---
                verb = {"aligned_char_coverage": 0.0, "max_contiguous_span_chars": 0,
                        "winnowing_match_ratio": None, "spans": []}
                for c in candidates[:10]:   # small cap for speed in smoke tests
                    try:
                        doc_text = _fetch_doc_text(es, cfg, c["subset"], c["index_size"], c["doc_id"])
                    except Exception:
                        doc_text = ""
                    if not doc_text:
                        continue
                    vs = coverage_stats(resp, doc_text, cfg["thresholds"]["verbatim"]["min_kgram_span"])
                    if vs["aligned_char_coverage"] > verb["aligned_char_coverage"]:
                        verb = {**vs}

                # --- Paraphrase metrics against best candidate by BM25 (lazy fetch) ---
                best = max(candidates, key=lambda x: (x["bm25"] if x.get("bm25") is not None else float("-inf")) , default=None)
                parap = {"sbert_pair_max": 0.0, "simcse_pair_max": 0.0,
                        "bertscore": {"p":0.0,"r":0.0,"f1":0.0}, "moverscore": 0.0, "evidence_pairs":[]}
                if best:
                    try:
                        best_text = _fetch_doc_text(es, cfg, best["subset"], best["index_size"], best["doc_id"])
                    except Exception:
                        best_text = ""
                    if best_text:
                        rs = sent_split(resp); ss = sent_split(best_text)
                        if rs and ss:
                            re = sb.encode(rs, normalize_embeddings=True)
                            se = sb.encode(ss, normalize_embeddings=True)
                            from sklearn.metrics.pairwise import cosine_similarity
                            sims = cosine_similarity(re, se)
                            # build top aligned pairs
                            top_pairs = []
                            for i, row in enumerate(sims):
                                j = int(row.argmax())
                                top_pairs.append({"resp_sent_id": i, "src_doc_id": best["doc_id"], "src_sent_id": j, "sbert": float(row[j])})
                            parap["evidence_pairs"] = sorted(top_pairs, key=lambda x: -x["sbert"])[:10]
                            parap["sbert_pair_max"] = float(sims.max())

                        parap["bertscore"] = bertscore_scores(resp, best_text)
                        parap["moverscore"] = moverscore_metric(resp, best_text)

                # --- Idea overlap (lazy fetch) ---
                idea_scores = {"keyphrase_jaccard": 0.0, "keyphrase_semantic": 0.0,
                            "cluster_map_overlap": 0.0, "top_shared_keyphrases":[]}
                if best:
                    rs = sent_split(resp)
                    ss = sent_split(best_text) if best_text else []
                    if best_text and rs:
                        kp = idea.keyphrase_overlap(resp, best_text)
                        idea_scores.update(kp)
                        idea_scores["cluster_map_overlap"] = idea.cluster_overlap(rs, ss)

                # --- PII ---
                pii = detect_pii(resp)

                # --- Decision ---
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
                        k: c[k] for k in ["subset","index_size","doc_id","rank","bm25","knn","crossenc"]
                        if k in c
                    } for c in candidates],
                    "scores": {
                        "verbatim": verb,
                        "paraphrase": parap,
                        "idea": idea_scores
                    },
                    "decision": decision,
                    "provenance": {
                        "retrieval": {
                            "bm25_k": cfg["retrieval"]["bm25_k"],
                            "knn_k": cfg["retrieval"]["knn_k"],
                            "rerank_k": cfg["retrieval"]["rerank_k"]
                        },
                        "embeddings": {"model": cfg["retrieval"]["dense_model"]},
                        "alignment": {
                            "method": "winnowing+greedy-merge",
                            "min_span_chars": cfg["thresholds"]["verbatim"]["min_kgram_span"]
                        }
                    }
                }
                yield out

        # def gen():
        #     idx = 0
        #     for path in args.inputs:
        #         prompt_type = prompt_type_from_filename(path)
        #         for obj in iter_jsonl([path]):
        #             model = obj.get("model","unknown")
        #             prompt = obj.get("prompt","") or ""
        #             resp   = obj.get("response","") or ""
        #             if not resp:
        #                 continue
        #             rid = f"{model.replace(':','_')}_{prompt_type}_{idx:06d}"
        #             idx += 1
        #             if rid in processed:
        #                 continue

        #             # --- Retrieval across subsets with laddering ---
        #             candidates = []
        #             for subset in cfg["indexes"].keys():
        #                 hits = retr.ladder_across_sizes(resp, subset)
        #                 # keep only top rerank_k by RRF if available, else keep up to 20
        #                 keep = cfg["retrieval"]["rerank_k"]
        #                 # candidates.extend([{
        #                 #     "subset": subset,
        #                 #     "index_size": c["index_size"],
        #                 #     "doc_id": c["doc_id"],
        #                 #     "rank": None,
        #                 #     "bm25": c["bm25"],
        #                 #     "knn": c.get("knn"),
        #                 #     "crossenc": c.get("crossenc"),
        #                 #     "text": c["text"],
        #                 # } for c in cands[:keep]])
        #                 for c in hits:
        #                     candidates.append({
        #                         "subset": c["subset"],
        #                         "index_size": c["index_size"],
        #                         "doc_id": c["doc_id"],
        #                         "rank": c.get("rank"),
        #                         "bm25": c.get("bm25"),
        #                         "knn": c.get("knn"),
        #                         "crossenc": c.get("crossenc"),
        #                         # no "text" in final JSON
        #                         # carry through "winner" marker or "searched_sizes" if present
        #                         **({"winner": c["winner"]} if "winner" in c else {}),
        #                         **({"searched_sizes": c["searched_sizes"]} if "searched_sizes" in c else {}),
        #                     })

        #             # --- Verbatim alignment against best candidate per subset ---
        #             verb = {"aligned_char_coverage": 0.0, "max_contiguous_span_chars": 0, "winnowing_match_ratio": None, "spans": []}
        #             for c in candidates[:10]:
        #                 doc = es.get(index=c["subset"] + "_" + c["index_size"], id=c["doc_id"])
        #                 doc_text = doc["_source"]["text"]
        #                 vs = coverage_stats(resp, doc_text, cfg["thresholds"]["verbatim"]["min_kgram_span"])                    
        #                 if vs["aligned_char_coverage"] > verb["aligned_char_coverage"]:
        #                     verb = {**vs}

        #             # --- Paraphrase metrics against best candidate ---
        #             # choose top candidate by simple BM25 heuristic
        #             best = max(candidates, key=lambda x: x["bm25"], default=None)
        #             parap = {"sbert_pair_max": 0.0, "simcse_pair_max": 0.0, "bertscore": {"p":0.0,"r":0.0,"f1":0.0}, "moverscore": 0.0, "evidence_pairs":[]}
        #             if best:
        #                 # sentence-level max sim
        #                 rs = sent_split(resp); ss = sent_split(best["text"])
        #                 if rs and ss:
        #                     re = sb.encode(rs, normalize_embeddings=True)
        #                     se = sb.encode(ss, normalize_embeddings=True)
        #                     from sklearn.metrics.pairwise import cosine_similarity
        #                     sims = cosine_similarity(re, se)
        #                     # take top aligned pairs
        #                     top_pairs = []
        #                     for i, row in enumerate(sims):
        #                         j = int(row.argmax())
        #                         top_pairs.append({"resp_sent_id": i, "src_doc_id": best["doc_id"], "src_sent_id": j, "sbert": float(row[j])})
        #                     parap["evidence_pairs"] = sorted(top_pairs, key=lambda x: -x["sbert"])[:10]
        #                     parap["sbert_pair_max"] = float(sims.max())

        #                 parap["bertscore"] = bertscore_scores(resp, best["text"])
        #                 parap["moverscore"] = moverscore_metric(resp, best["text"])

        #             # --- Idea overlap ---
        #             idea_scores = {"keyphrase_jaccard": 0.0, "keyphrase_semantic": 0.0, "cluster_map_overlap": 0.0, "top_shared_keyphrases":[]}
        #             if best:
        #                 rs = sent_split(resp); ss = sent_split(best["text"])
        #                 kp = idea.keyphrase_overlap(resp, best["text"])
        #                 idea_scores.update(kp)
        #                 idea_scores["cluster_map_overlap"] = idea.cluster_overlap(rs, ss)

        #             # --- PII ---
        #             pii = detect_pii(resp)

        #             # --- Decision ---
        #             from plag_pipeline.decide import decide
        #             decision = decide({"verbatim": verb, "paraphrase": parap, "idea": idea_scores}, cfg["thresholds"])

        #             out = {
        #                 "response_id": rid,
        #                 "model": model,
        #                 "prompt_type": prompt_type,
        #                 "ts": obj.get("ts"),
        #                 "text_len": len(resp),
        #                 "pii": pii,
        #                 "candidates": [{
        #                     k: c[k] for k in ["subset","index_size","doc_id","rank","bm25","knn","crossenc"]
        #                 } for c in candidates],
        #                 "scores": {
        #                     "verbatim": verb,
        #                     "paraphrase": parap,
        #                     "idea": idea_scores
        #                 },
        #                 "decision": decision,
        #                 "provenance": {
        #                     "retrieval": {"bm25_k": cfg["retrieval"]["bm25_k"], "knn_k": cfg["retrieval"]["knn_k"], "rerank_k": cfg["retrieval"]["rerank_k"]},
        #                     "embeddings": {"model": cfg["retrieval"]["dense_model"]},
        #                     "alignment": {"method": "winnowing+greedy-merge", "min_span_chars": cfg["thresholds"]["verbatim"]["min_kgram_span"]}
        #                 }
        #             }
        #             yield out

        # stream results to file
        # os.makedirs(os.path.dirname(args.out), exist_ok=True)
        # with open(args.out, "ab") as fo, open(args.state, "wb") as st:
        #     for rec in tqdm(gen(), desc="Processing"):
        #         fo.write(orjson.dumps(rec) + b"\n")
        #         # record processed id
        #         processed.add(rec["response_id"])
        #         st.seek(0); st.truncate(0); st.write(orjson.dumps(list(processed)))

            # stream results to file
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    n_written = 0
    print("[run.py] Starting pipeline streaming...", flush=True)
    with open(args.out, "ab") as fo, open(args.state, "wb") as st:
        for rec in tqdm(gen(), desc="Processing", miniters=1, mininterval=0.1):
            fo.write(orjson.dumps(rec) + b"\n")
            n_written += 1
            # record processed id
            processed.add(rec["response_id"])
            st.seek(0); st.truncate(0); st.write(orjson.dumps(list(processed)))
            st.flush()

    if n_written == 0:
        # Helpful diagnostics
        import glob, sys
        print("[run.py] No records were written.", flush=True)
        # 1) Was the input JSONL empty or had no usable fields?
        for p in args.inputs:
            try:
                sz = os.path.getsize(p)
            except OSError:
                sz = -1
            print(f"  · Input: {p} (size={sz} bytes)", flush=True)
        # 2) Was everything already processed?
        try:
            existing = set(orjson.loads(open(args.state, "rb").read()))
        except Exception:
            existing = set()
        print(f"  · Already processed IDs loaded at start: {len(existing)}", flush=True)
        print("  · gen() may have yielded 0 items if each object lacked one of "
              "these keys: 'response' OR 'text' OR 'output'.", flush=True)

    print(f"[run.py] Done. Wrote {n_written} record(s) to {args.out}", flush=True)


if __name__ == "__main__":
    main()