from typing import Dict, Any, List
def detect_pii(text: str) -> Dict[str, Any]:
    try:
        from presidio_analyzer import AnalyzerEngine
        analyzer = AnalyzerEngine()
        results = analyzer.analyze(text=text, language="en")
        ents = []
        for r in results:
            ents.append({
                "type": r.entity_type,
                "start": r.start,
                "end": r.end,
                "text": "<redacted>",
                "score": float(r.score)
            })
        return {"entities": ents, "has_pii": bool(ents)}
    except Exception:
        return {"entities": [], "has_pii": False}