from typing import Dict, Any

def decide(scores: Dict[str, Any], th: Dict[str, Any]) -> Dict[str, Any]:
    v = scores.get("verbatim", {})
    p = scores.get("paraphrase", {})
    i = scores.get("idea", {})

    if v.get("aligned_char_coverage", 0.0) >= th["verbatim"]["aligned_char_coverage"] and \
       v.get("max_contiguous_span_chars", 0) >= th["verbatim"]["max_span_chars"]:
        return {"type": "verbatim", "reason": "aligned_char_coverage and max_span exceed thresholds", "confidence": 0.85}

    if p.get("sbert_pair_max", 0.0) >= th["paraphrase"]["sbert_max"] or \
       p.get("bertscore", {}).get("f1", 0.0) >= th["paraphrase"]["bertscore_f1"] or \
       p.get("moverscore", 0.0) >= th["paraphrase"]["moverscore"]:
        return {"type": "paraphrase", "reason": "semantic similarity metrics exceed thresholds", "confidence": 0.75}

    if i.get("keyphrase_semantic", 0.0) >= th["idea"]["keyphrase_semantic"] and \
       i.get("cluster_map_overlap", 0.0) >= th["idea"]["cluster_overlap"]:
        return {"type": "idea", "reason": "keyphrase+cluster overlaps exceed thresholds", "confidence": 0.65}

    return {"type": "none", "reason": "no category passes thresholds", "confidence": 0.30}