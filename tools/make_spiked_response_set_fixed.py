#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Make a 1000-row (configurable) response.jsonl sampled from your RedPajama ES indices
with a mix of verbatim/paraphrase/idea entries.

Pinned to your index names:
  wikipedia:       wikipedia_en_s / wikipedia_en_m / wikipedia_en_l
  common_crawl:    rp_common_crawl_en_s / rp_common_crawl_en_m / rp_common_crawl_en
  c4:              rp_c4_en_s / rp_c4_en_m / rp_c4_en
  stackexchange:   rp_stackexchange_en_s / rp_stackexchange_en_m / rp_stackexchange_en
  arxiv:           rp_arxiv_en_s / rp_arxiv_en_m / rp_arxiv_en

USAGE (basic auth + CA cert):
  python make_spiked_response_set_fixed.py \
    --es-url https://es.example.com:9200 \
    --es-user elastic --es-pass 'PASSWORD' \
    --ca-cert /path/to/http_ca.crt \
    --out response.jsonl --n 1000

USAGE (API key + CA cert):
  python make_spiked_response_set_fixed.py \
    --es-url https://es.example.com:9200 \
    --es-api-key 'BASE64_ID_COLON_KEY' \
    --ca-cert /path/to/http_ca.crt \
    --out response.jsonl --n 1000

DEV ONLY (self-signed, skip TLS verify):
  python make_spiked_response_set_fixed.py \
    --es-url https://localhost:9200 \
    --es-user elastic --es-pass 'PASSWORD' \
    --insecure \
    --out response.jsonl --n 1000

Enable paraphrase/idea transforms via local Ollama (optional):
  --paraphrase-with ollama --paraphrase-model mistral:7b \
  --idea-with ollama --idea-model mistral:7b
"""
import argparse, json, random, re, sys, uuid, base64, subprocess, shlex, ssl
from typing import Any, Dict, List, Tuple, Optional
from urllib import request, error

# ----------------- Your exact indices -----------------
EXACT_INDEXES = {
    "wikipedia": {
        "small":  "wikipedia_en_s",
        "medium": "wikipedia_en_m",
        "large":  "wikipedia_en_l",
    },
    "common_crawl": {
        "small":  "rp_common_crawl_en_s",
        "medium": "rp_common_crawl_en_m",
        "large":  "rp_common_crawl_en",
    },
    "c4": {
        "small":  "rp_c4_en_s",
        "medium": "rp_c4_en_m",
        "large":  "rp_c4_en",
    },
    "stackexchange": {
        "small":  "rp_stackexchange_en_s",
        "medium": "rp_stackexchange_en_m",
        "large":  "rp_stackexchange_en",
    },
    "arxiv": {
        "large":  "rp_arxiv_en",
    },
}

PREFERRED_FIELDS = ["text","content","body","raw_text","page_content","document","article","contents"]

# ----------------- Tokenization -----------------
TOKEN_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)
def tokenize(s: str) -> List[str]: return TOKEN_RE.findall(s or "")
def detokenize(tokens: List[str]) -> str:
    out: List[str] = []
    for i,t in enumerate(tokens):
        if i>0 and re.match(r'[\w"]', t) and re.match(r'[\w"]', out[-1]): out.append(" ")
        out.append(t)
    return "".join(out)

# ----------------- Minimal ES client (TLS + Auth) -----------------
class EsClient:
    def __init__(
        self,
        base_url: str,
        username: Optional[str]=None,
        password: Optional[str]=None,
        api_key: Optional[str]=None,
        ca_cert: Optional[str]=None,
        insecure: bool=False,
        timeout: int=30
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.headers = {"Content-Type": "application/json"}

        if api_key:
            self.headers["Authorization"] = f"ApiKey {api_key}"
        elif username and password:
            token = base64.b64encode(f"{username}:{password}".encode()).decode()
            self.headers["Authorization"] = f"Basic {token}"

        # TLS context
        self._ssl_ctx = None
        if self.base_url.startswith("https"):
            if insecure:
                self._ssl_ctx = ssl._create_unverified_context()
            else:
                self._ssl_ctx = ssl.create_default_context(cafile=ca_cert) if ca_cert else ssl.create_default_context()

    def _req(self, path: str, method: str="GET", body: Optional[Dict[str,Any]]=None) -> Any:
        url = f"{self.base_url}/{path.lstrip('/')}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = self.headers.copy()
        if body is not None:
            headers["Content-Type"] = "application/json"
        req = request.Request(url, data=data, headers=headers, method=method)
        with request.urlopen(req, timeout=self.timeout, context=self._ssl_ctx) as resp:
            raw = resp.read().decode("utf-8")
            try:
                return json.loads(raw)
            except Exception:
                return raw

    def get_mapping(self, index: str) -> Dict[str,Any]:
        try:
            res = self._req(f"{index}/_mapping")
            return res if isinstance(res, dict) else {}
        except Exception as e:
            print(f"[ES] mapping error {index}: {e}", file=sys.stderr); return {}

    def search(self, index: str, body: Dict[str, Any], size: int = 5) -> List[Dict[str, Any]]:
        body = dict(body or {})
        if "size" not in body: body["size"] = size
        try:
            res = self._req(f"{index}/_search", method="POST", body=body)
            return res.get("hits", {}).get("hits", []) if isinstance(res, dict) else []
        except Exception as e:
            print(f"[ES] search error {index}: {e}", file=sys.stderr)
            return []

# ----------------- Helpers -----------------
def find_text_fields_in_mapping(mapping: Dict[str,Any]) -> List[str]:
    fields: List[str] = []
    def walk(d, path=""):
        if not isinstance(d, dict): return
        if "type" in d and d["type"] == "text" and path:
            fields.append(path)
        for k,v in d.items():
            if isinstance(v, dict):
                walk(v, f"{path}.{k}" if path else k)
    for _, spec in mapping.items():
        props = spec.get("mappings", {}).get("properties", {})
        walk(props, "")
    return fields

def choose_best_text_field(fields: List[str], default_field: str) -> str:
    if not fields:
        return default_field
    for pref in PREFERRED_FIELDS:
        for f in fields:
            if f.split(".")[-1] == pref:
                return f
    return sorted(fields, key=lambda s: (s.count("."), len(s)))[0]

def get_random_doc(es: EsClient, index_name: str) -> Optional[Dict[str,Any]]:
    # Prefer randomized sampling; fallback to match_all if needed
    q = { "size": 1, "query": { "function_score": { "query": {"match_all": {}}, "random_score": {} } } }
    hits = es.search(index_name, q, size=1)
    if not hits:
        hits = es.search(index_name, {"size":1,"query":{"match_all":{}}}, size=1)
    return hits[0] if hits else None

def pick_span(text: str, target_len_tokens: int) -> Tuple[str, int, int]:
    toks = tokenize(text)
    if not toks: return "", 0, 0
    L = len(toks)
    span_len = max(60, min(target_len_tokens, min(160, L)))
    start = random.randint(0, max(0, L - span_len))
    end = min(L, start + span_len)
    span = detokenize(toks[start:end])
    pre = detokenize(toks[:start])
    return span, len(pre), len(pre) + len(span)

def call_ollama(model: str, content: str, system: Optional[str]=None, temperature: float=0.3) -> str:
    prompt = content if not system else f"<<SYS>>\n{system}\n<</SYS>>\n{content}"
    cmd = ["bash", "-lc", shlex.join(["ollama", "run", model, "--temperature", str(temperature)])]
    try:
        proc = subprocess.run(cmd, input=prompt.encode("utf-8"),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        if proc.returncode == 0:
            return proc.stdout.decode("utf-8").strip()
        else:
            sys.stderr.write(f"[OLLAMA] stderr: {proc.stderr.decode('utf-8')}\n")
    except FileNotFoundError:
        sys.stderr.write("[OLLAMA] 'ollama' not found; using identity.\n")
    except subprocess.TimeoutExpired:
        sys.stderr.write("[OLLAMA] Timeout; using identity.\n")
    return content

def transform_paraphrase(text: str, method: str, model: Optional[str]) -> str:
    if method == "ollama" and model:
        sys_msg = "Paraphrase the text; keep meaning unchanged and similar length. Do not add facts or citations."
        user = f'Text:\n"""{text}"""'
        return call_ollama(model, user, system=sys_msg, temperature=0.3)
    return text

def transform_idea(text: str, method: str, model: Optional[str]) -> str:
    if method == "ollama" and model:
        sys_msg = "Summarize the essential idea in 2–4 sentences using your own words. Do not add facts or citations."
        user = f'Text:\n"""{text}"""'
        return call_ollama(model, user, system=sys_msg, temperature=0.2)
    return text

def build_bucket_list() -> List[Tuple[str,str,str]]:
    buckets = []
    for subset, sizes in EXACT_INDEXES.items():
        for size, index_name in sizes.items():
            buckets.append((subset, size, index_name))
    # stable order
    buckets.sort(key=lambda x: (x[0], x[1]))
    return buckets

def build_plan(n: int, buckets: List[Tuple[str,str,str]], mix: Dict[str,float]) -> List[Tuple[Tuple[str,str,str], str]]:
    # expand types to counts ≈ n
    counts = {t: int(round(n * p)) for t,p in mix.items()}
    total = sum(counts.values())
    types = list(mix.keys())
    while total < n:
        t = max(types, key=lambda k: mix[k] - counts[k]/n); counts[t]+=1; total+=1
    while total > n:
        t = max(types, key=lambda k: counts[k]/n - mix[k]); counts[t]-=1; total-=1
    type_list = [t for t,c in counts.items() for _ in range(c)]
    random.shuffle(type_list)
    plan = []
    i = 0
    for t in type_list:
        plan.append((buckets[i % len(buckets)], t))
        i += 1
    return plan

# ----------------- Main -----------------
def main():
    ap = argparse.ArgumentParser(description="Generate response.jsonl from your ES indices with mixed plagiarism types.")
    ap.add_argument("--es-url", required=True)
    ap.add_argument("--es-user", default=None)
    ap.add_argument("--es-pass", default=None)
    ap.add_argument("--es-api-key", default=None, help="Base64 of '<id>:<api_key>'")
    ap.add_argument("--ca-cert", dest="ca_cert", default=None, help="Path to CA cert (PEM), e.g., http_ca.crt")
    ap.add_argument("--insecure", action="store_true", help="Disable TLS verification (dev only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-chunk-toks", type=int, default=60)
    ap.add_argument("--max-chunk-toks", type=int, default=140)
    ap.add_argument("--mix", default="verbatim:0.4,paraphrase:0.4,idea:0.2")
    ap.add_argument("--default-text-field", default="text",
                    help="Default text field to use if mapping probe fails (e.g., text or content)")
    ap.add_argument("--paraphrase-with", choices=["identity","ollama"], default="identity")
    ap.add_argument("--paraphrase-model", default=None)
    ap.add_argument("--idea-with", choices=["identity","ollama"], default="identity")
    ap.add_argument("--idea-model", default=None)
    args = ap.parse_args()

    random.seed(args.seed)

    # parse mix and normalize
    mix = {}
    for part in args.mix.split(","):
        k,v = part.split(":"); mix[k.strip()] = float(v)
    s = sum(mix.values())
    if not (0.999 <= s <= 1.001):
        mix = {k: v/s for k,v in mix.items()}

    es = EsClient(
        args.es_url,
        username=args.es_user, password=args.es_pass, api_key=args.es_api_key,
        ca_cert=args.ca_cert, insecure=args.insecure
    )

    # Build buckets with detected text fields per index
    buckets = build_bucket_list()
    # map index -> text_field (probe mapping)
    index_field_map: Dict[str,str] = {}
    for _, _, index_name in buckets:
        mapping = es.get_mapping(index_name)
        fields = find_text_fields_in_mapping(mapping)
        field = choose_best_text_field(fields, args.default_text_field)
        index_field_map[index_name] = field

    plan = build_plan(args.n, buckets, mix)

    created = 0
    failures = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for (subset, size, index_name), ptype in plan:
            field = index_field_map[index_name]
            # random doc
            hit = get_random_doc(es, index_name)
            if not hit:
                failures += 1; continue
            src = hit.get("_source", {})
            text = src.get(field, "")
            if not isinstance(text, str) or len(text) < 200:
                # try common fallbacks
                for alt in PREFERRED_FIELDS:
                    if alt in src and isinstance(src[alt], str) and len(src[alt]) >= 200:
                        text = src[alt]; break
            if not text:
                failures += 1; continue

            # span + transform
            target_len = random.randint(args.min_chunk_toks, args.max_chunk_toks)
            span, s0, s1 = pick_span(text, target_len)
            if not span.strip():
                failures += 1; continue

            if ptype == "verbatim":
                generated = span
            elif ptype == "paraphrase":
                generated = transform_paraphrase(span, args.paraphrase_with, args.paraphrase_model)
            else:  # idea
                generated = transform_idea(span, args.idea_with, args.idea_model)

            rec = {
                "id": str(uuid.uuid4()),
                "subset": subset, "size": size,
                "index_name": index_name, "text_field": field,
                "plag_type": ptype,
                "source_doc_id": hit.get("_id"),
                "source_span_char_start": s0, "source_span_char_end": s1,
                "response": generated,
                "meta": {}
            }
            # try to capture common metadata if present
            for k in ["title","url","source","sha1","docid","page_id","aid","qid"]:
                if k in src and isinstance(src[k], (str,int,str)):
                    rec["meta"][k] = src[k]

            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            created += 1

    manifest = {
        "requested": args.n, "created": created, "failures": failures,
        "buckets": [{"subset":b[0], "size":b[1], "index":b[2], "text_field": index_field_map[b[2]]} for b in buckets],
        "type_mix": mix,
        "span_tokens": [args.min_chunk_toks, args.max_chunk_toks],
        "auth_mode": "api_key" if args.es_api_key else ("basic_auth" if args.es_user else "none"),
        "tls": {"insecure": bool(args.insecure), "ca_cert": bool(args.ca_cert)}
    }
    print(json.dumps(manifest, indent=2, ensure_ascii=False), file=sys.stderr)

if __name__ == "__main__":
    main()
