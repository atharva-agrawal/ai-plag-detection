# Output JSON Schema (per response)

```json
{
  "response_id": "mistral_7b_curated_000123",
  "model": "mistral:7b",
  "prompt_type": "curated",
  "ts": "2025-08-14T10:32:55.963719Z",
  "text_len": 732,
  "pii": {
    "entities": [
      {"type":"EMAIL_ADDRESS","start":123,"end":141,"text":"<redacted>","score":0.87}
    ],
    "has_pii": true
  },
  "candidates": [
    {
      "subset": "wikipedia",
      "index_size": "small",
      "doc_id": "wiki_en_s:AF3D...9",
      "rank": 1,
      "bm25": 13.42,
      "knn": 0.71,
      "crossenc": 0.82
    }
  ],
  "scores": {
    "verbatim": {
      "aligned_char_coverage": 0.22,
      "max_contiguous_span_chars": 214,
      "winnowing_match_ratio": 0.31,
      "spans": [
        {"doc_id":"wiki_en_s:AF3D...9","resp_start":45,"resp_end":259,"src_start":1021,"src_end":1235}
      ]
    },
    "paraphrase": {
      "sbert_pair_max": 0.87,
      "simcse_pair_max": 0.84,
      "bertscore": {"p":0.85,"r":0.83,"f1":0.84},
      "moverscore": 0.63,
      "evidence_pairs": [
        {"resp_sent_id": 6, "src_doc_id": "wiki_en_s:AF3D...9", "src_sent_id": 34, "sbert": 0.87}
      ]
    },
    "idea": {
      "keyphrase_jaccard": 0.41,
      "keyphrase_semantic": 0.68,
      "cluster_map_overlap": 0.62,
      "top_shared_keyphrases": [
        {"phrase":"gravitational lensing","score":0.93,"doc_id":"arxiv_m:12AB..."}
      ]
    }
  },
  "decision": {
    "type": "verbatim",
    "reason": "aligned_char_coverage>τ_v and max_span>τ_span",
    "confidence": 0.86
  },
  "provenance": {
    "retrieval": {"bm25_k":50,"knn_k":50,"rerank_k":20},
    "embeddings": {"model": "intfloat/e5-large-v2", "dim": 1024},
    "alignment": {"method": "winnowing+greedy-merge", "min_span_chars": 50}
  }
}
```