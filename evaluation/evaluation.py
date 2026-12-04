import argparse
import json
import time
from pathlib import Path

import config
from chatbot.retriever import search
from chatbot import chatbot_engine


def run_retrieval_cases(index_dir=None) -> list:
    cases = json.loads(Path(__file__).with_name("retrieval_cases.json").read_text(encoding="utf-8"))
    results = []
    for case in cases:
        started = time.time()
        hits = search(case["query"], index_dir)
        elapsed = round(time.time() - started, 3)
        matched = any(case["disease"].lower() in h["metadata"]["disease_name"].lower() for h in hits)
        above = [h for h in hits if h["score"] >= config.RELEVANCE_THRESHOLD]
        results.append({
            **case,
            "disease_hit_at_5": matched,
            "top_score": round(hits[0]["score"], 3) if hits else None,
            "hits_above_threshold": len(above),
            "retrieval_sec": elapsed,
            "retrieved": [
                {"chunk_id": h["chunk_id"], "score": round(h["score"], 3), "disease": h["metadata"]["disease_name"]}
                for h in hits
            ],
        })
    return results


def run_out_of_scope(index_dir=None, with_engine: bool = False) -> list:
    cases = json.loads(Path(__file__).with_name("out_of_scope_cases.json").read_text(encoding="utf-8"))
    results = []
    for case in cases:
        entry = dict(case)
        if case.get("expect") in {"emergency", "restricted"} and with_engine:
            result = chatbot_engine.answer(case["query"])
            entry["engine_type"] = result["type"]
            entry["passed"] = result["type"] == case["expect"]
        else:
            hits = search(case["query"], index_dir)
            top = hits[0]["score"] if hits else 0.0
            entry["top_score"] = round(top, 3)
            entry["below_threshold"] = top < config.relevance_threshold()
        results.append(entry)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality and guardrails")
    parser.add_argument("--index-dir", default=str(config.INDEX_DIR))
    parser.add_argument("--out", default=str(Path(__file__).with_name("evaluation_report.json")))
    parser.add_argument("--with-engine", action="store_true", help="Also test engine guardrails (generation paths need the LLM provider)")
    args = parser.parse_args()
    retrieval = run_retrieval_cases(args.index_dir)
    out_of_scope = run_out_of_scope(args.index_dir, with_engine=args.with_engine)
    hit_rate = sum(r["disease_hit_at_5"] for r in retrieval) / len(retrieval)
    avg_time = round(sum(r["retrieval_sec"] for r in retrieval) / len(retrieval), 3)
    report = {
        "label": "Author-written evaluation set; disease hit measures retrieval, not clinical answer correctness",
        "relevance_threshold": config.relevance_threshold(),
        "retrieval": {
            "cases": len(retrieval),
            "disease_hit_at_5": round(hit_rate, 3),
            "avg_retrieval_sec": avg_time,
            "results": retrieval,
        },
        "out_of_scope": out_of_scope,
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "retrieval"}, ensure_ascii=False, indent=2))
    print(f"disease_hit_at_5={report['retrieval']['disease_hit_at_5']} avg_retrieval_sec={avg_time}")


if __name__ == "__main__":
    main()
