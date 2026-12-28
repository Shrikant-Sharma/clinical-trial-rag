"""Shared by the evaluation scripts: paths, the golden set, the retrieval variants, small file helpers."""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
# The tests point these two somewhere else, so they never touch the stored results.
RESULTS = Path(os.environ.get("EVAL_RESULTS_DIR") or EVAL / "results")
GOLDEN_SET = Path(os.environ.get("EVAL_GOLDEN_SET") or EVAL / "golden_set.jsonl")
sys.path.insert(0, str(ROOT))
for _stream in (sys.stdout, sys.stderr):                 # a character the terminal cannot show must not stop a run
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

# The four ways of retrieving that the evaluation compares. "dense_rerank" is what the app runs today.
VARIANTS = {
    "dense": {"reranker": False, "lexical": False, "label": "Dense only"},
    "dense_rerank": {"reranker": True, "lexical": False, "label": "Dense + reranker (the app today)"},
    "hybrid": {"reranker": False, "lexical": True, "label": "Hybrid (dense + BM25)"},
    "hybrid_rerank": {"reranker": True, "lexical": True, "label": "Hybrid + reranker"},
}
PRODUCTION = "dense_rerank"


def golden_set():
    """The evaluation questions, as a list of dicts. See eval/README.md for the fields."""
    return [json.loads(line) for line in GOLDEN_SET.read_text(encoding="utf-8").splitlines() if line.strip()]


TEXT = {".py", ".md", ".jsonl", ".json", ".yaml", ".yml", ".txt", ".csv"}


def sha256(path):
    """The fingerprint of a file. Text files are read with Windows line endings turned into plain ones,
    so the same file has the same fingerprint on Windows, on a Mac and on the GitHub runner."""
    data = Path(path).read_bytes()
    if Path(path).suffix in TEXT:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_json_or_none(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def same_system(path, made_with, what):
    """A results file is filled over several sittings. Every row in it must come from the same system, so the
    first sitting records what it ran with, and a later sitting that would run with anything else is refused."""
    begun = read_json_or_none(path)
    if begun is None:
        return False
    differs = [key for key in made_with if begun.get(key) != made_with[key]]
    if differs:
        sys.exit(f"{what} was started with a different {' and '.join(differs)}. Every row in one file must come from the "
                 f"same system. Put things back as they were to finish it, or delete {what} and start again.")
    return True


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_retrieval():
    """The embedding model, the FAISS index, the chunks, the reranker and the keyword index. About a minute the first time."""
    from src import rag
    from src.lexical import Lexical
    chunks = rag.load_chunks()
    return {"model": rag.load_model(), "index": rag.load_index(), "chunks": chunks,
            "reranker": rag.load_reranker(), "lexical": Lexical(chunks)}


def retrieve(deps, variant, query, k=5):
    """Top-k unique trials for a query under one variant, through the same function the app calls."""
    from src import rag
    v = VARIANTS[variant]
    return rag.retrieve(query, deps["model"], deps["index"], deps["chunks"], k=k,
                        reranker=deps["reranker"] if v["reranker"] else None,
                        lexical=deps["lexical"] if v["lexical"] else None)


# The files that define the system under test. A stored result records their fingerprints,
# and the release gate refuses a result whose fingerprints no longer match the files.
SYSTEM_FILES = ["src/rag.py", "src/agent.py", "src/lexical.py", "data/chunks.pkl", "data/faiss.index", "eval/golden_set.jsonl"]


# The files that define how an answer is scored. A change to any of them means judging again (step 3), not answering again.
JUDGE_FILES = ["eval/rubric.md", "eval/scoring.py"]


def fingerprints(names=None):
    return {name: sha256(ROOT / name) for name in (SYSTEM_FILES if names is None else names)}


def stale(recorded, names=None):
    """Names of files whose fingerprint today differs from the recorded one. Empty means the result is current."""
    now = fingerprints(SYSTEM_FILES if names is None else names)
    return sorted(name for name, value in now.items() if (recorded or {}).get(name) != value)


def versions():
    """The library versions a result was made with. Rankings can differ in the last place between versions."""
    import importlib.metadata as md
    import platform
    out = {"python": platform.python_version(), "system": platform.system()}
    for name in ("sentence-transformers", "transformers", "torch", "faiss-cpu", "numpy"):
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out
