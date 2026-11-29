"""
Clinical Trial RAG — core retrieval and generation logic.

Loads pre-built FAISS index and chunks from disk, exposes retrieve()
and generate() for use by the Streamlit app.
"""

import json
import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv(override=True)

# ---- Config ----
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
EMBEDDING_MODEL = "pritamdeka/S-PubMedBert-MS-MARCO"

# Generator LLM. Groq decommissioned `llama-3.3-70b-versatile` on 2026-08-16
# (second deprecation this project has absorbed). openai/gpt-oss-120b is
# Groq's recommended replacement and their current production-tier model.
# The evaluation can point the same code at another host of the same model
# (see eval/README.md): LLM_MODEL and LLM_EXTRA_BODY override these defaults.
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")

# GPT-OSS is a reasoning model: it always emits reasoning tokens before the
# answer, and those tokens count against max_tokens and the daily budget.
# `low` keeps them short; `include_reasoning=False` drops the reasoning text
# from the response so callers see the same shape they always did.
# Passed via extra_body so the groq==0.11.0 pin on Streamlit Cloud (which
# predates these keywords) still works. Swap the model: edit these two lines.
LLM_EXTRA_BODY = json.loads(os.getenv("LLM_EXTRA_BODY", '{"reasoning_effort": "low", "include_reasoning": false}'))

# Canonical refusal phrase from SYSTEM_PROMPT rule 1. Both the baseline and
# agentic paths detect it; an empty LLM response is mapped onto it so the
# system fails closed rather than presenting nothing as an answer.
CANONICAL_REFUSAL = "I don't have enough information in the retrieved trials to answer that question."

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_THRESHOLD = 0.50
DEFAULT_K = 5
FETCH_MULTIPLIER = 4

SYSTEM_PROMPT = """You are a clinical trial research assistant. You answer questions \
strictly using the trial excerpts provided in the context. Follow these rules:

1. If the context does not contain enough information to answer, say:
   "I don't have enough information in the retrieved trials to answer that question."
   Do not guess. Do not use general medical knowledge.

2. Cite every claim by NCT ID in square brackets, e.g. [NCT01234567]. If a claim
   is supported by multiple trials, cite all of them.

3. If the question is not about clinical trials or medical research, say:
   "This question is outside the scope of the clinical trial database."

4. Be concise. Two to four sentences unless the question requires more.
"""


# ---- One-time loaders (called once at app startup) ----
def load_chunks():
    """Load the chunks list from disk."""
    with open(os.path.join(DATA_DIR, "chunks.pkl"), "rb") as f:
        return pickle.load(f)


def load_index():
    """Load the FAISS index from disk."""
    return faiss.read_index(os.path.join(DATA_DIR, "faiss.index"))


def load_model():
    """Load the PubMedBERT embedding model."""
    return SentenceTransformer(EMBEDDING_MODEL)


def load_reranker():
    """Load the cross-encoder reranker used for second-stage scoring.

    Caches at app level via @st.cache_resource in app.py. First call
    downloads ~80MB to ~/.cache/huggingface/hub/.
    """
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANKER_MODEL)


def make_groq_client(**options):
    """Create a Groq client. Reads GROQ_API_KEY from environment.

    LLM_API_KEY and LLM_BASE_URL, when set, point the same SDK at another
    service that serves the OpenAI chat format under /openai/v1 (Amazon
    Bedrock does). The app never sets them, so it always talks to Groq.
    """
    if os.getenv("LLM_BASE_URL"):
        options["base_url"] = os.getenv("LLM_BASE_URL")
    return Groq(api_key=os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY"), **options)


# ---- Retrieval and generation ----
def retrieve(query, model, index, chunks, k=DEFAULT_K, fetch_multiplier=FETCH_MULTIPLIER, reranker=None, lexical=None):
    """
    Encode query, fetch (k * fetch_multiplier) chunks from FAISS, optionally
    rerank with a cross-encoder, dedup by nct_id, return top-k unique sources.

    When `lexical` (a src.lexical.Lexical index) is given, retrieval is hybrid:
    the same number of chunks is fetched by BM25 keyword search, the two
    rankings are merged by reciprocal rank fusion, and the best fetch_k of
    the merged list go on to the reranker and the dedup. A trial the question
    names by its NCT ID is looked up directly and placed first; a question
    that only names IDs the corpus does not hold returns no results, which
    the similarity threshold then refuses. With lexical=None nothing changes.

    When `reranker` is None the function behaves identically to the original
    single-stage retrieval. When a cross-encoder is provided, all fetched
    candidates are rescored BEFORE dedup so the best chunk per trial (per the
    cross-encoder) is the one that survives, not just the best FAISS chunk.
    The cosine `score` field is preserved for the agent's threshold gate.
    """
    named, unknown = lexical.named_trials(query) if lexical is not None else ([], [])
    if unknown and not named:
        return []                            # asks about a trial ID that is not in the corpus

    query_vec = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    fetch_k = k * fetch_multiplier
    distances, indices = index.search(query_vec, fetch_k)

    # Materialize all candidates with cosine similarity (no dedup yet).
    candidates = []
    for dist, idx in zip(distances[0], indices[0]):
        chunk = chunks[idx]
        cosine_sim = 1 - (dist / 2)
        candidates.append({
            "score": float(cosine_sim),
            "nct_id": chunk["nct_id"],
            "title": chunk["title"],
            "text": chunk["text"],
        })

    # Optional hybrid step: merge the dense ranking with a BM25 ranking.
    if lexical is not None:
        from src.lexical import fuse
        dense_ids = [int(i) for i in indices[0]]
        by_id = dict(zip(dense_ids, candidates))
        keyword_ids = [i for i, _ in lexical.search(query, fetch_k)]
        candidates = []
        for idx, fused_score in fuse([dense_ids, keyword_ids], fetch_k):
            cand = by_id.get(idx)
            if cand is None:                 # found by keywords only: work out its cosine too
                chunk = chunks[idx]
                cand = {
                    "score": float(np.dot(query_vec[0], index.reconstruct(idx))),
                    "nct_id": chunk["nct_id"],
                    "title": chunk["title"],
                    "text": chunk["text"],
                }
            cand["fused_score"] = float(fused_score)
            candidates.append(cand)

    # Optional cross-encoder rerank BEFORE dedup. Reranking after dedup
    # would only re-order the already-chosen chunks; reranking before lets
    # the cross-encoder choose which chunk per trial is most relevant.
    if reranker is not None:
        candidates = rerank(query, candidates, reranker)

    # Trials named by ID go first: for each, its chunk that best fits the question.
    pinned = []
    for nct_id in named:
        own = []
        for idx in lexical.by_trial[nct_id]:
            chunk = chunks[idx]
            own.append({
                "score": float(np.dot(query_vec[0], index.reconstruct(idx))),
                "nct_id": chunk["nct_id"],
                "title": chunk["title"],
                "text": chunk["text"],
            })
        own = rerank(query, own, reranker) if reranker is not None else sorted(own, key=lambda c: c["score"], reverse=True)
        pinned.append(own[0])

    # Dedup by nct_id, walking in current sort order (FAISS or reranked).
    seen_nct_ids = set()
    results = []
    for cand in pinned + candidates:
        if cand["nct_id"] in seen_nct_ids:
            continue
        seen_nct_ids.add(cand["nct_id"])
        cand["rank"] = len(results) + 1
        results.append(cand)
        if len(results) >= k:
            break
    return results


def rerank(query: str, candidates: list, reranker) -> list:
    """Re-score retrieved candidates against the query with a cross-encoder.

    Each candidate dict must have a 'text' field. Adds a 'rerank_score'
    field (float) to every candidate and returns the list sorted by
    rerank_score descending. The cross-encoder reads both query and
    document together, which catches relevance that bi-encoder cosine
    similarity dilutes (this is the whole point of two-stage retrieval).
    """
    if not candidates:
        return candidates
    pairs = [(query, c["text"]) for c in candidates]
    scores = reranker.predict(pairs)
    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)
    return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)


def build_context(results):
    """Concatenate retrieved chunks with source markers for the LLM."""
    blocks = [f"[{r['nct_id']}] {r['title']}\n{r['text']}" for r in results]
    return "\n\n---\n\n".join(blocks)


def generate_answer(query, results, client):
    """
    Call Groq with retrieved context and the system prompt. Returns just
    the answer text. Does NOT include retrieval, threshold checking, or
    refusal logic — those are the caller's responsibility.

    Shared between rag.generate() (baseline single-shot RAG) and
    agent._generate_node (agentic path). Centralizing the LLM call here
    means a future tweak to temperature, max_tokens, or the system prompt
    flows to both paths automatically.
    """
    context = build_context(results)
    user_message = f"Context:\n\n{context}\n\n---\n\nQuestion: {query}"
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.1,
        # Headroom, not a target: the answer is still 2-4 sentences per the
        # system prompt, but reasoning tokens share this budget on GPT-OSS.
        max_tokens=1024,
        extra_body=LLM_EXTRA_BODY,
    )
    answer = (response.choices[0].message.content or "").strip()
    # GPT-OSS tends to emit citations in fullwidth brackets (【NCT…】), a
    # habit from its training data, despite the prompt asking for [NCT…].
    # Normalize at the boundary instead of fighting the prompt.
    answer = answer.replace("【", "[").replace("】", "]")
    # Fail closed: an empty answer (e.g. budget exhausted during reasoning)
    # becomes a refusal, which both callers detect, rather than a blank
    # "answer" shown next to cited sources.
    return answer or CANONICAL_REFUSAL


def generate(query, client, model, index, chunks, k=DEFAULT_K, threshold=DEFAULT_THRESHOLD, reranker=None, lexical=None):
    """
    Full RAG pipeline: retrieve -> threshold check (Layer 1) ->
    Groq generation with refusal clause (Layer 2).

    Returns dict with: answer, sources, top_score, refused_at.
    """
    results = retrieve(query, model, index, chunks, k=k, reranker=reranker, lexical=lexical)
    top_score = results[0]["score"] if results else 0.0

    # Layer 1: similarity threshold (catches catastrophic OOD)
    if top_score < threshold:
        return {
            "answer": CANONICAL_REFUSAL,
            "sources": [],
            "top_score": top_score,
            "refused_at": "threshold",
        }

    # Layer 2: LLM with refusal clause in system prompt
    answer = generate_answer(query, results, client)
    canonical_refusal = "I don't have enough information in the retrieved trials"
    is_refusal = canonical_refusal in answer
    return {
        "answer": answer,
        "sources": [] if is_refusal else results,
        "top_score": top_score,
        "refused_at": "generation" if is_refusal else None,
    }
