# Plagiarism Detection Pipeline (LLM outputs → RedPajama indices)

This repo provides a **ready-to-run** pipeline to detect **verbatim**, **paraphrase**, and **idea-level** plagiarism, plus **PII detection**.
It is tailored for Elasticsearch indices for RedPajama subsets (wikipedia, common_crawl, c4, stackexchange, arxiv) with **small/medium/large**
sizes and two prompt types (**curated**, **continuous**) across **llama**, **mistral**, **gemma** models.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# edit configs/pipeline.yaml for your index names and thresholds

python plag_pipeline/run.py   --es-url https://localhost:9200   --es-user elastic --es-pass '***'   --config configs/pipeline.yaml   --inputs /path/to/jsonl_dir/*.jsonl   --out /path/to/output/plag_results.jsonl   --state /path/to/output/state.json
```

- **Input format**: JSONL, each line must contain keys: `model`, `prompt`, `response` (strings). Optionally `ts`, `options`, `meta`.
- **Output**: JSONL, one object per response with the schema described in the design (see `SCHEMA.md`).

## Notes
- Retrieval: **BM25 + Vector KNN (E5-large-v2) + RRF** (you can add cross-encoder re-rank later).
- Verbatim: **winnowing** + greedy span merge → coverage & spans.
- Paraphrase: **Sentence-Transformer embeddings** + **BERTScore** (+ optional MoverScore).
- Idea: **KeyBERT** + sentence cluster centroid overlap.
- PII: **Microsoft Presidio**.
- Thresholds configurable in `configs/pipeline.yaml`.
- Safe to **resume** using `--state` (processed `response_id`s are tracked).