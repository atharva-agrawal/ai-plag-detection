from typing import List, Dict, Any, Optional
from elasticsearch import Elasticsearch

class Retriever:
    def __init__(self, es: Elasticsearch, cfg: Dict[str, Any]):
        self.es = es
        self.cfg = cfg
        r = cfg.get("retrieval", {})
        self.text_field = cfg.get("text_field", "text")
        self.bm25_k    = int(r.get("bm25_k", 50))
        self.rerank_k  = int(r.get("rerank_k", 20))  # cap per-subset after merge
        # laddering settings
        lad = cfg.get("laddering", {}) or {}
        self.size_order   = lad.get("sizes", ["small","medium","large"])
        self.exhaustive   = bool(lad.get("exhaustive", True))
        self.low_risk_floor = float(lad.get("low_risk_floor", 1e9))  # effectively no early-stop by default

    # ---- helpers ----
    # def _index_name(self, subset: str, size: str) -> Optional[str]:
    #     try:
    #         return self.cfg["indexes"][subset][size]
    #     except KeyError:
    #         return None

    def _index_name(self, subset: str, size: str) -> str:
        try:
            return self.cfg["indexes"][subset][size]
        except KeyError as e:
            raise KeyError(f"Missing index mapping for subset='{subset}', size='{size}'") from e

    # def _bm25_search(self, subset: str, size: str, query_text: str) -> List[Dict[str, Any]]:
    #     idx = self._index_name(subset, size)
    #     if not idx:
    #         print(f"[retrieval] SKIP (no index mapping): subset={subset} size={size}")
    #         return []
    #     try:
    #         res = self.es.search(
    #             index=idx,
    #             size=self.bm25_k,
    #             query={"match": {self.text_field: {"query": query_text}}},
    #             _source=False,
    #         )
    #     except Exception as e:
    #         print(f"[retrieval] ES search failed: subset={subset} size={size} index={idx} err={e}")
    #         return []

    #     out: List[Dict[str, Any]] = []
    #     for rank, h in enumerate(res.get("hits", {}).get("hits", []), 1):
    #         out.append({
    #             "subset": subset,
    #             "index_size": size,
    #             "doc_id": h.get("_id"),
    #             "rank": rank,
    #             "bm25": float(h.get("_score") or 0.0),
    #             # leave "knn"/"crossenc" out for now (None)
    #         })
    #     return out

    def _bm25_search_es(self, index_name: str, text_field: str, query_str: str, topk: int) -> list:
        """
        Return list of (doc_id, score). Never raise on ES errors; return [] and log.
        """
        timeout_s = int(self.cfg.get("retrieval", {}).get("es_timeout_s", 60))
        try:
            body = {
                "query": {"match": {text_field: {"query": query_str}}},
                "_source": False,
                "size": int(topk),
            }
            resp = self.es.search(index=index_name, body=body, request_timeout=timeout_s)
            hits = resp.get("hits", {}).get("hits", [])
            return [(h["_id"], float(h.get("_score", 0.0))) for h in hits]
        except Exception as e:
            # make this a warning, not a hard failure
            print(f"[bm25] WARN index={index_name} search failed: {e}")
            return []

    # def ladder_across_sizes(self, query_text: str, subset: str) -> List[Dict[str, Any]]:
    #     """
    #     Query ALL configured sizes for this subset (respecting size_order).
    #     If exhaustive=False, allow an early stop only if a floor is met.
    #     Returns a merged, de-duplicated list sorted by bm25 desc and capped at rerank_k.
    #     """
    #     print(f"[retrieval] subset={subset} sizes={self.size_order} exhaustive={self.exhaustive}")
    #     all_hits: List[Dict[str, Any]] = []
    #     best_signal = -1.0

    #     for size in self.size_order:
    #         hits = self._bm25_search(subset, size, query_text)
    #         all_hits.extend(hits)
    #         if hits:
    #             best_signal = max(best_signal, hits[0]["bm25"])

    #         # only consider breaking if explicitly non-exhaustive
    #         if (not self.exhaustive) and (best_signal >= self.low_risk_floor):
    #             print(f"[retrieval] early-stop: subset={subset} size={size} best_signal={best_signal}")
    #             break

    #     # de-dup per (doc_id, index_size) keeping best bm25
    #     uniq: Dict[tuple, Dict[str, Any]] = {}
    #     for h in all_hits:
    #         k = (h["doc_id"], h["index_size"])
    #         if k not in uniq or h["bm25"] > uniq[k]["bm25"]:
    #             uniq[k] = h

    #     merged = list(uniq.values())
    #     merged.sort(key=lambda d: d.get("bm25", -1.0), reverse=True)
    #     if self.rerank_k:
    #         merged = merged[: self.rerank_k]

    #     return merged

    def ladder_across_sizes(self, resp_text: str, subset: str) -> list:
        """
        ALWAYS search all configured sizes for the subset and return combined hits.
        """
        sizes_order = self.cfg.get("laddering", {}).get("sizes", ["small", "medium", "large"])
        text_field = self.cfg.get("text_field", "text")
        topk = int(self.cfg["retrieval"]["bm25_k"])

        all_hits = []
        for size in sizes_order:
            # skip sizes not present in mapping
            if subset not in self.cfg.get("indexes", {}) or size not in self.cfg["indexes"][subset]:
                continue
            index_name = self._index_name(subset, size)
            pairs = self._bm25_search_es(index_name, text_field, resp_text, topk)
            # normalize into candidate dicts
            for rank, (doc_id, score) in enumerate(pairs, 1):
                all_hits.append({
                    "subset": subset,
                    "index_size": size,
                    "doc_id": doc_id,
                    "rank": rank,
                    "bm25": score,
                    "knn": None,
                    "crossenc": None,
                })
        return all_hits
