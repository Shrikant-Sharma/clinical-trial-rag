"""
Wires hybrid retrieval into the app. Run it only if you decide that hybrid ships (DECISIONS.md, decision 3).

    python eval/ship_hybrid.py           makes five edits to app.py and one to eval/gate.yaml
    python eval/ship_hybrid.py --undo    takes them out again

The five edits to app.py: import the keyword index; build it once and cache it; give the agent builder a
second switch; add a checkbox under "Retrieval" in the sidebar, on by default; pass the keyword index to
both reasoning modes. The edit to eval/gate.yaml names hybrid_rerank as what ships, so the gate checks it.
Each edit must match the file exactly once, or nothing is written.

Afterwards: python tests/check_hybrid_app.py, then streamlit run app.py and ask "What is NCT05486988 studying?".
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

APP = [
    ("from src.agent import build_agent, run_agent\n",
     "from src.agent import build_agent, run_agent\nfrom src.lexical import Lexical\n"),

    ('''@st.cache_resource
def _load_agent(use_reranker: bool):
    """Build the LangGraph agent. Streamlit caches one graph per reranker setting."""
    rr = _load_reranker() if use_reranker else None
    return build_agent(client, model, index, chunks, reranker=rr)
''',
     '''@st.cache_resource(show_spinner="Building keyword index...")
def _load_lexical():
    """Build the BM25 keyword index over the chunks once per Streamlit session."""
    return Lexical(_load_chunks())


@st.cache_resource
def _load_agent(use_reranker: bool, use_hybrid: bool):
    """Build the LangGraph agent. Streamlit caches one graph per pair of retrieval settings."""
    rr = _load_reranker() if use_reranker else None
    lx = _load_lexical() if use_hybrid else None
    return build_agent(client, model, index, chunks, reranker=rr, lexical=lx)
'''),

    ('''            "for HER2+ breast cancer)."
        ),
    )
''',
     '''            "for HER2+ breast cancer)."
        ),
    )
    use_hybrid = st.checkbox(
        "Keyword search and trial-ID lookup (hybrid)",
        value=True,
        help=(
            "Adds BM25 keyword search to the dense search and merges the two rankings "
            "by reciprocal rank fusion. A trial named by its NCT ID is looked up directly, "
            "and an ID that is not in the corpus is refused. Measured on the golden set: "
            "eval/results/retrieval.md."
        ),
    )
'''),

    ("agent_graph = _load_agent(use_reranker)\n", "agent_graph = _load_agent(use_reranker, use_hybrid)\n"),

    ('''                    k=k, threshold=threshold, reranker=reranker,
''',
     '''                    k=k, threshold=threshold, reranker=reranker,
                    lexical=_load_lexical() if use_hybrid else None,
'''),
]
GATE = [("ships: dense_rerank ", "ships: hybrid_rerank")]


def edit(path, pairs, undo):
    raw = path.read_bytes()
    windows = b"\r\n" in raw
    text = raw.decode("utf-8").replace("\r\n", "\n")
    for old, new in pairs:
        if undo:
            old, new = new, old
        if text.count(old) != 1:
            state = "that is already done" if text.count(new) == 1 else "the file is not as expected"
            sys.exit(f"{path.name}: nothing written ({state}). Looked for:\n{old}")
        text = text.replace(old, new)
    return path, (text.replace("\n", "\r\n") if windows else text).encode("utf-8")


def main():
    undo = "--undo" in sys.argv
    planned = [edit(ROOT / "app.py", APP, undo), edit(ROOT / "eval" / "gate.yaml", GATE, undo)]
    for path, data in planned:                      # write only when every edit matched
        path.write_bytes(data)
    print(("Taken out of" if undo else "Wired into") + " app.py (5 edits) and eval/gate.yaml (1 edit).")
    if not undo:
        print("The gate now checks hybrid_rerank. Raise retrieval.hard_rank_hit_at_5_min in eval/gate.yaml to what you measured.")


if __name__ == "__main__":
    main()
