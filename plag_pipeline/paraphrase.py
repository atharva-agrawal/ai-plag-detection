from typing import Dict, Any, List, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

def sentence_embedder(model_name="all-mpnet-base-v2"):
    return SentenceTransformer(model_name)

def pairwise_max_sim(a_emb: np.ndarray, b_emb: np.ndarray) -> float:
    sims = cosine_similarity(a_emb, b_emb)
    return float(sims.max()) if sims.size else 0.0

def bertscore_scores(resp_text: str, src_text: str) -> Dict[str, float]:
    try:
        from bert_score import score as bert_score
        P, R, F1 = bert_score([resp_text], [src_text], lang="en", verbose=False)
        return {"p": float(P[0]), "r": float(R[0]), "f1": float(F1[0])}
    except Exception:
        return {"p": 0.0, "r": 0.0, "f1": 0.0}

def moverscore_metric(resp_text: str, src_text: str) -> float:
    try:
        from moverscore_v2 import get_idf_dict, word_mover_score
        refs = [src_text]; hyps = [resp_text]
        idf_ref = get_idf_dict(refs); idf_hyp = get_idf_dict(hyps)
        ms = word_mover_score(refs, hyps, idf_ref, idf_hyp, stop_words=[], n_gram=1, remove_subwords=True)
        return float(ms[0])
    except Exception:
        return 0.0
