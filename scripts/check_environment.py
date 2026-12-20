"""Stage 1 validation: imports, settings, data files, Neo4j/APOC/GDS,
MiniLM dimension, SciSpacy, LLM readiness.

Status words are honest: [PASS] only when the thing actually works,
[WARN] for optional pieces (rouge_score/bert_score), [FAIL/BLOCKED] with the
exact fix otherwise. Exit code is non-zero if any required check fails.
Secrets are never printed (only whether they are set).

  python scripts/check_environment.py
  python scripts/check_environment.py --quick   # skip embedding/SciSpacy loads
"""
import argparse, platform, sys
sys.path.insert(0, "src")
from graphrag.config import SETTINGS

REQUIRED_IMPORTS = ["streamlit", "neo4j", "sentence_transformers", "sklearn",
                    "matplotlib", "plotly", "pyvis", "networkx", "datasets"]
OPTIONAL_IMPORTS = ["rouge_score", "bert_score"]  # evaluation-only

results: list[tuple[str, bool, bool]] = []  # (name, ok, required)


def check(name, fn, required=True):
    try:
        detail = fn()
        ok = detail is not False
        print(f"[{'PASS' if ok else 'FAIL/BLOCKED'}] {name}: {detail}")
    except Exception as e:
        ok = False
        print(f"[{'FAIL/BLOCKED' if required else 'WARN'}] {name}: "
              f"{type(e).__name__}: {e}")
    results.append((name, ok, required))
    return ok


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true",
                   help="skip MiniLM/SciSpacy model loads")
    args = p.parse_args()
    print(f"Python {platform.python_version()} on {platform.system()}")
    check("python version 3.11/3.12",
          lambda: (f"{platform.python_version()} OK"
                   if (3, 11) <= sys.version_info[:2] < (3, 13)
                   else (_ for _ in ()).throw(RuntimeError(
                       "project pins require Python 3.11 or 3.12"))))
    for mod in REQUIRED_IMPORTS:
        check(f"import {mod}", lambda m=mod: __import__(m).__name__)
    for mod in OPTIONAL_IMPORTS:
        check(f"import {mod} (optional, evaluation only)",
              lambda m=mod: __import__(m).__name__, required=False)

    def settings_check():
        errors = SETTINGS.validate()
        if errors:
            raise RuntimeError("; ".join(errors))
        return SETTINGS.public_dict()
    check("settings (.env)", settings_check)

    def data_files():
        paths = {"articles": SETTINGS.data_dir / "processed" / "articles.jsonl",
                 "pubmedqa": SETTINGS.data_dir / "processed" / "pubmedqa.jsonl"}
        for s in ("fixed", "sentence", "semantic"):
            paths[f"chunks_{s}"] = SETTINGS.data_dir / "chunks" / f"chunks_{s}.jsonl"
        counts = {}
        for name, path in paths.items():
            counts[name] = (sum(1 for line in path.open(encoding="utf-8")
                                if line.strip()) if path.exists() else "MISSING")
        if "MISSING" in counts.values():
            raise RuntimeError(f"missing data files: {counts} "
                               "(run download/build stages)")
        return counts
    check("data files (row counts)", data_files, required=False)

    if not args.quick:
        def minilm():
            from graphrag.embeddings import get_embedder
            v = get_embedder(SETTINGS.embedding_model).encode(["test abstract"])[0]
            assert len(v) == 384, len(v)
            return "384-dim embedding OK"
        check("MiniLM embedding", minilm)

        def scispacy():
            from graphrag.entities import SciSpacyExtractor
            ents = SciSpacyExtractor().extract(
                "Metformin treats type 2 diabetes mellitus.")
            if not ents:
                raise RuntimeError("SciSpacy loaded but extracted no entities")
            return [e.name for e in ents]
        check("SciSpacy entities", scispacy)

    def neo4j():
        from graphrag.graph import GraphStore
        g = GraphStore(SETTINGS)
        try:
            ping, plugins, stats = g.ping(), g.plugin_status(), g.stats()
        finally:
            g.close()
        if not ping["connected"]:
            raise RuntimeError(f"Neo4j not connected at {ping['uri']}")
        missing = [k for k in ("apoc", "gds") if not plugins[k]]
        if missing:
            raise RuntimeError(f"Neo4j connected but plugins missing: {missing} "
                               f"({plugins['errors']})")
        return {**ping, "apoc_version": plugins["apoc_version"],
                "gds_version": plugins["gds_version"], "counts": stats}
    check("Neo4j + APOC/GDS + counts", neo4j)

    def llm():
        from graphrag.llm import LLMClient
        status = LLMClient(SETTINGS).status()
        if status["ready"] is not True:
            raise RuntimeError(status["guidance"])
        return status["guidance"]
    check("LLM ready (status probe, no generation)", llm)

    failed = [n for n, ok, req in results if req and not ok]
    warned = [n for n, ok, req in results if not req and not ok]
    print(f"\nSummary: {sum(1 for _, ok, _ in results if ok)}/{len(results)} "
          f"checks passed; required failures: {failed or 'none'}; "
          f"optional warnings: {warned or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())




