from typing import List, Dict, Any, Tuple, Optional
from elasticsearch import Elasticsearch
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from tqdm import tqdm


# retrieval.py
from typing import Dict, Any, List, Optional

class Retriever:
    def __init__(self, es, cfg: Dict[str, Any]):
        self.es = es
        self.cfg = cfg
        r = cfg.get("retrieval", {})
        self.bm25_k = int(r.get("bm25_k", 50))
        self.knn_k  = int(r.get("knn_k", 0))  # not used here
        self.rerank_k = int(r.get("rerank_k", 20))
        self.text_field = cfg.get("text_field", "text")
        self.size_order = cfg.get("laddering", {}).get("sizes", ["small", "medium", "large"])
        self.dense_model = r.get("dense_model", "intfloat/e5-large-v2")

    # ---- helpers ----
    def _index_name(self, subset: str, size: str) -> str:
        try:
            return self.cfg["indexes"][subset][size]
        except KeyError as e:
            raise KeyError(
                f"Missing index mapping for subset='{subset}', size='{size}' in pipeline.yaml"
            ) from e
        
    def hybrid_search(self, query: str, subset: str, index_size: str, limit: int = None):
        idx_name = self._index_name(subset, index_size)
        limit = int(limit or self.rerank_k)

        # BM25
        bmq = {"multi_match": {"query": query, "fields": ["title^2", "text"]}}
        bm = self.es.search(index=idx_name, query=bmq, size=self.bm25_k)
        bm_hits = [
            {
                "subset": subset,
                "index_size": index_size,
                "doc_id": h["_id"],
                "bm25": float(h.get("_score") or 0.0),
            }
            for h in bm["hits"]["hits"]
        ]

        # Optional KNN: only if your index has vectors
        knn_hits = []
        if self.knn_k:
            qv = self.encode(query)  # your existing embedder
            kn = self.es.search(
                index=idx_name,
                knn={"field": "embedding", "query_vector": qv, "k": self.knn_k, "num_candidates": max(self.knn_k, 100)},
                size=self.knn_k,
            )
            knn_hits = [
                {
                    "subset": subset,
                    "index_size": index_size,
                    "doc_id": h["_id"],
                    "knn": float(h.get("_score") or 0.0),
                }
                for h in kn["hits"]["hits"]
            ]

        # RRF merge (use your existing impl if you have one)
        return self.rrf_merge(bm_hits, knn_hits, top=limit)

    def _sizes_for(self, subset: str) -> List[str]:
        """Return only sizes that are actually mapped for this subset, preserving ladder order."""
        return [s for s in self.size_order if self._index_name(subset, s)]

    # ---- core search ----
    def _bm25_search(self, subset: str, size: str, query_text: str) -> List[Dict[str, Any]]:
        idx = self._index_name(subset, size)
        if not idx:
            return []
        try:
            res = self.es.search(
                index=idx,
                size=self.bm25_k,
                query={"match": {self.text_field: {"query": query_text}}},
                _source=False
            )
        except Exception:
            # fail closed for this index, keep going
            return []

        hits = []
        for rank, h in enumerate(res.get("hits", {}).get("hits", []), 1):
            hits.append({
                "subset": subset,
                "index_size": size,
                "doc_id": h["_id"],
                "rank": rank,
                "bm25": float(h.get("_score", 0.0)),
                # "text" intentionally omitted (lazy-loaded later)
            })
        return hits

    def ladder_across_sizes(self, query_text: str, subset: str) -> List[Dict[str, Any]]:
        """
        Search all configured sizes for this subset (per ladder order),
        merge, and deduplicate per (doc_id, index_size).
        """
        sizes = self._sizes_for(subset)
        all_hits: List[Dict[str, Any]] = []
        for size in sizes:
            all_hits.extend(self._bm25_search(subset, size, query_text))

        # de-dup by (doc_id, index_size) keeping the best bm25
        uniq: Dict[tuple, Dict[str, Any]] = {}
        for h in all_hits:
            k = (h["doc_id"], h["index_size"])
            if k not in uniq or h["bm25"] > uniq[k]["bm25"]:
                uniq[k] = h

        merged = list(uniq.values())
        # simple bm25 ordering; (you can add RRF or cross-enc here later)
        merged.sort(key=lambda d: d.get("bm25", -1.0), reverse=True)
        # keep only rerank_k at most
        return merged[: self.rerank_k]


# class Retriever:
#     def __init__(self, es: Elasticsearch, cfg: Dict[str, Any]):
#         self.cross = None
#         ce_name = cfg.get("retrieval", {}).get("cross_encoder") or cfg.get("reranker", {}).get("model")
#         if ce_name:
#             try:
#                 self.cross = CrossEncoder(ce_name)
#             except Exception:
#                 self.cross = None
#         self.es = es
#         self.cfg = cfg
#         self.text_field = cfg.get("text_field", "text")
#         dense_model = cfg["retrieval"]["dense_model"]
#         self.emb = SentenceTransformer(dense_model)

#     def _embed(self, text: str) -> np.ndarray:
#         return self.emb.encode([text], normalize_embeddings=True)[0].astype(np.float32)

#     # def hybrid_search(self, text: str, index: str, topk_bm25: int, topk_knn: int) -> List[Dict[str, Any]]:
#         vec = self._embed(text)
#         # BM25 search
#         q1 = {
#             "size": topk_bm25,
#             "query": {"match": {self.text_field: {"query": text}}},
#             "_source": [self.text_field]
#         }
#         r1 = self.es.search(index=index, body=q1)
#         bm25_hits = {h["_id"]: (i, h) for i, h in enumerate(r1["hits"]["hits"])}
#         # KNN search
#         q2 = {
#             "size": topk_knn,
#             "query": {
#                 "knn": {
#                     "field": "vector",
#                     "query_vector": vec.tolist(),
#                     "k": topk_knn,
#                     "num_candidates": max(topk_knn*2, 100)
#                 }
#             },
#             "_source": [self.text_field]
#         }
#         try:
#             r2 = self.es.search(index=index, body=q2)
#             knn_hits = {h["_id"]: (i, h) for i, h in enumerate(r2["hits"]["hits"])}
#         except Exception:
#             knn_hits = {}

#         # RRF combine
#         R = []
#         for _id in set(list(bm25_hits.keys()) + list(knn_hits.keys())):
#             r_b = bm25_hits.get(_id, (10**6, {"_score":0.0}))[0]
#             r_k = knn_hits.get(_id, (10**6, {"_score":0.0}))[0]
#             rrf = 1.0/(60 + r_b) + 1.0/(60 + r_k)
#             h = bm25_hits.get(_id, knn_hits.get(_id))[1]
#             h["rrf"] = rrf
#             R.append(h)
#         R.sort(key=lambda x: x["rrf"], reverse=True)
#         return R



#     def hybrid_search(self, text: str, index: str, topk_bm25: int, topk_knn: int) -> List[Dict[str, Any]]:
#         vec = self._embed(text)

#         # --- BM25 ---
#         q1 = {
#             "size": topk_bm25,
#             "query": {"match": {self.text_field: {"query": text}}},
#             "_source": [self.text_field]
#         }
#         r1 = self.es.search(index=index, body=q1)
#         bm25_hits = {}
#         for i, h in enumerate(r1["hits"]["hits"]):
#             _id = h["_id"]
#             bm25_hits[_id] = {
#                 "bm25_rank": i + 1,
#                 "bm25_score": float(h.get("_score", 0.0)),
#                 "source": h.get("_source", {})
#             }

#         # --- KNN ---
#         q2 = {
#             "size": topk_knn,
#             "query": {
#                 "knn": {
#                     "field": "vector",
#                     "query_vector": vec.tolist(),
#                     "k": topk_knn,
#                     "num_candidates": max(topk_knn * 2, 100)
#                 }
#             },
#             "_source": [self.text_field]
#         }
#         knn_hits = {}
#         try:
#             r2 = self.es.search(index=index, body=q2)
#             for i, h in enumerate(r2["hits"]["hits"]):
#                 _id = h["_id"]
#                 knn_hits[_id] = {
#                     "knn_rank": i + 1,
#                     "knn_score": float(h.get("_score", 0.0)),
#                     "source": h.get("_source", {})
#                 }
#         except Exception:
#             pass  # leave knn_hits empty if KNN unavailable

#         # --- RRF merge ---
#         k_b = 60.0
#         k_k = 60.0
#         merged: Dict[str, Dict[str, Any]] = {}
#         all_ids = set(bm25_hits.keys()) | set(knn_hits.keys())
#         for _id in all_ids:
#             b = bm25_hits.get(_id, {})
#             k = knn_hits.get(_id, {})
#             bm25_rank = b.get("bm25_rank", 10**6)
#             knn_rank  = k.get("knn_rank",  10**6)
#             rrf = (1.0 / (k_b + bm25_rank)) + (1.0 / (k_k + knn_rank))

#             merged[_id] = {
#                 "_id": _id,
#                 "bm25_rank": bm25_rank if bm25_rank != 10**6 else None,
#                 "bm25_score": b.get("bm25_score"),
#                 "knn_rank": knn_rank if knn_rank != 10**6 else None,
#                 "knn_score": k.get("knn_score"),
#                 "rrf": rrf,
#                 "text": (b or k).get("source", {}).get(self.text_field, "")
#             }

#         # sort by RRF
#         hits = sorted(merged.values(), key=lambda x: x["rrf"], reverse=True)
#         return hits


#     # retrieval.py  (inside class Retriever)

#     def ladder_across_sizes(self, query_text: str, subset: str):
#         cfg = self.cfg
#         sizes = cfg.get("laddering", {}).get("sizes", ["small", "medium", "large"])
#         exhaustive = bool(cfg.get("laddering", {}).get("exhaustive", False))
#         low_floor = float(cfg.get("laddering", {}).get("low_risk_floor", 1e9))

#         all_hits = []
#         best_rrf = -1.0

#         for size in sizes:
#             # get real index name from pipeline.yaml
#             index_name = cfg["indexes"][subset][size]

#             # ---- use whatever search helper you already have ----
#             if hasattr(self, "search_subset"):
#                 hits = self.search_subset(index_name=index_name, query_text=query_text)
#             elif hasattr(self, "_search_subset"):
#                 hits = self._search_subset(index_name=index_name, query_text=query_text)
#             else:
#                 # fallback BM25-only
#                 hits = self._bm25_only(index_name, query_text, int(cfg["retrieval"]["bm25_k"]))

#             # annotate + local rank
#             for r, h in enumerate(hits or [], start=1):
#                 # normalize fields
#                 h.setdefault("doc_id", h.get("_id") or h.get("id"))
#                 h.setdefault("bm25", h.get("_score") or h.get("score"))
#                 h["subset"] = subset
#                 h["index_size"] = size
#                 h.setdefault("rank", r)

#             all_hits.extend(hits or [])

#             # early stop ONLY when exhaustive is False
#             if not exhaustive:
#                 # simple RRF-ish signal from the top hit
#                 rrf = 1.0 / (1 + (hits[0]["rank"] if hits else 999999))
#                 if rrf > best_rrf:
#                     best_rrf = rrf
#                 if best_rrf >= low_floor:
#                     break

#         return all_hits

#     # simple fallback BM25 if you don't have a helper
#     def _bm25_only(self, index_name: str, query_text: str, k: int = 50):
#         q = {"query": {"match": {"text": query_text}}, "size": k}
#         res = self.es.search(index=index_name, body=q)
#         out = []
#         for i, hit in enumerate(res.get("hits", {}).get("hits", []), start=1):
#             out.append({
#                 "doc_id": hit.get("_id"),
#                 "bm25": hit.get("_score"),
#                 "rank": i
#             })
#         return out


# retrieval.py  (inside Retriever)
# def ladder_across_sizes(self, query_text: str, subset: str):
#     cfg = self.cfg
#     sizes = cfg.get("laddering", {}).get("sizes", ["small", "medium", "large"])
#     low_floor = float(cfg.get("laddering", {}).get("low_risk_floor", 1e9))
#     exhaustive = bool(cfg.get("laddering", {}).get("exhaustive", False))

#     all_hits = []
#     best_rrf = -1.0
#     best_size = None

#     for size in sizes:
#         # --- use mapped index name from pipeline.yaml
#         index_name = cfg["indexes"][subset][size]

#         # your internal search that returns dicts with at least: doc_id, bm25, knn?, crossenc?
#         hits = self._search_subset(index_name=index_name, query_text=query_text)

#         # tag and local-rank
#         for r, h in enumerate(hits, start=1):
#             h["subset"] = subset
#             h["index_size"] = size
#             # preserve bm25/knn/crossenc fields if present
#             h.setdefault("rank", r)

#         # update “best” signal if you compute any (optional)
#         # rrf example (if you don’t have cross-enc, just use bm25 rank):
#         if hits:
#             rrf = 1.0 / (1 + hits[0].get("rank", 1))
#             if rrf > best_rrf:
#                 best_rrf = rrf
#                 best_size = size

#         all_hits.extend(hits)

#         # early stop ONLY when exhaustive is False
#         if (best_rrf >= low_floor) and (not exhaustive):
#             break

#     # If you previously returned only the “winner” size, change it:
#     # return all sizes when exhaustive, else return whatever you accumulated until break.
#     return all_hits


    # def ladder_across_sizes(self, text: str, subset: str) -> List[Dict[str, Any]]:
    #     sizes     = self.cfg["laddering"]["sizes"]
    #     bm25_k    = self.cfg["retrieval"]["bm25_k"]
    #     knn_k     = self.cfg["retrieval"]["knn_k"]
    #     rerank_k  = self.cfg["retrieval"].get("rerank_k", 0)
    #     low_floor = float(self.cfg.get("laddering", {}).get("low_risk_floor", 0.0))
    #     exhaustive = bool(self.cfg.get("laddering", {}).get("exhaustive", False))


    #     all_hits: List[Dict[str, Any]] = []
    #     best_rrf = 0.0

    #     for size in sizes:
    #         index = self.cfg["indexes"][subset][size]
    #         hits = self.hybrid_search(text, index, bm25_k, knn_k)[: max(bm25_k, knn_k, 100)]

    #         if hits:
    #             best_rrf = max(best_rrf, hits[0]["rrf"])

    #         # Optional cross-encoder rerank on top RRF candidates
    #         final = hits
    #         if self.cross and rerank_k and rerank_k > 0:
    #             top_for_ce = hits[:rerank_k]
    #             pairs = [(text, h["text"]) for h in top_for_ce]
    #             try:
    #                 ce_scores = self.cross.predict(pairs, batch_size=self.cfg.get("reranker", {}).get("batch_size", 16))
    #             except Exception:
    #                 ce_scores = [None] * len(top_for_ce)

    #             # attach CE scores and re-sort
    #             for h, ce in zip(top_for_ce, ce_scores):
    #                 h["crossenc"] = float(ce) if ce is not None else None

    #             # keep CE-scored on top, then the rest by RRF
    #             with_ce = [h for h in top_for_ce]
    #             without_ce = hits[rerank_k:]
    #             with_ce.sort(key=lambda x: (x.get("crossenc") is not None, x.get("crossenc", -1e9)), reverse=True)
    #             final = with_ce + without_ce

    #         # produce output candidates & assign final rank
    #         for rank_idx, h in enumerate(final, start=1):
    #             all_hits.append({
    #                 "subset": subset,
    #                 "index_size": size,
    #                 "doc_id": h["_id"],
    #                 "rank": rank_idx,
    #                 "bm25": h.get("bm25_score"),
    #                 "knn":  h.get("knn_score"),
    #                 "crossenc": h.get("crossenc"),
    #                 # omit raw text in output to keep payload lean
    #             })

    #         # Early stop decision based on RRF (more stable than raw _score)
    #         # if best_rrf >= low_floor:
    #         #     break

    #         exhaustive = self.cfg.get("laddering", {}).get("exhaustive", False)
    #         if (best_rrf >= low_floor) and not exhaustive:
    #             break

    #     # keep a per-subset search log in the first candidate (or collect elsewhere)
    #     if all_hits:
    #         all_hits[0]["searched_sizes"] = self.cfg["laddering"]["sizes"]  # ["small","medium","large"]


    #     return all_hits