from typing import Dict, Any, List, Tuple
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class IdeaOverlap:
    def __init__(self, emb_model="all-mpnet-base-v2"):
        self.kw_model = KeyBERT(model=emb_model)
        self.emb = SentenceTransformer(emb_model)

    def keyphrases(self, text: str, topn: int = 15) -> List[str]:
        kp = self.kw_model.extract_keywords(text, keyphrase_ngram_range=(1,3), stop_words="english", top_n=topn)
        return [k for (k, s) in kp]

    def keyphrase_overlap(self, a: str, b: str) -> Dict[str, Any]:
        ka = self.keyphrases(a); kb = self.keyphrases(b)
        ja = len(set(ka) & set(kb)) / max(1, len(set(ka) | set(kb)))
        # semantic overlap
        ea = self.emb.encode(ka, normalize_embeddings=True) if ka else np.zeros((0,768))
        eb = self.emb.encode(kb, normalize_embeddings=True) if kb else np.zeros((0,768))
        if ea.size and eb.size:
            sims = cosine_similarity(ea, eb)
            sem = float(sims.max(axis=1).mean())
        else:
            sem = 0.0
        top_shared = []
        if ea.size and eb.size:
            for i, phrase in enumerate(ka[:5]):
                j = int(np.argmax(cosine_similarity(ea[i:i+1], eb)[0]))
                top_shared.append({"phrase": phrase, "score": float(cosine_similarity(ea[i:i+1], eb[j:j+1])[0][0])})
        return {"keyphrase_jaccard": ja, "keyphrase_semantic": sem, "top_shared_keyphrases": top_shared}

    def cluster_overlap(self, a_sents: List[str], b_sents: List[str]) -> float:
        if len(a_sents) < 3 or len(b_sents) < 3:
            return 0.0
        ea = self.emb.encode(a_sents, normalize_embeddings=True)
        eb = self.emb.encode(b_sents, normalize_embeddings=True)
        ka = max(2, int(np.sqrt(len(a_sents)))); kb = max(2, int(np.sqrt(len(b_sents))))
        ca = KMeans(n_clusters=ka, n_init=5, random_state=42).fit(ea).cluster_centers_
        cb = KMeans(n_clusters=kb, n_init=5, random_state=42).fit(eb).cluster_centers_
        sims = cosine_similarity(ca, cb)
        # greedy match
        used = set(); match = 0
        for i in range(sims.shape[0]):
            j = int(np.argmax(sims[i]))
            if j not in used and sims[i, j] >= 0.6:
                used.add(j); match += 1
        return match / max(1, sims.shape[0])