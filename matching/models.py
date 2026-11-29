"""The two models of the matching add-on. Both are the ones the live question-answering system already uses.

embed    a sentence-embedding model turns a text into one vector. Texts that mean similar things get vectors that
         point the same way, so a patient note can be set against every trial with one multiplication.
rerank   a cross-encoder reads a note and a trial together and gives the pair one score. It is slower and reads
         more closely, so it only sees the short list the first stage hands it.

Both are downloaded from Hugging Face on first use and run on the CPU. What they compute is kept in cache/, with a
fingerprint of the model, the token limit and the texts, so a second run reads the file instead of computing again.
"""
import hashlib
import json
import os
import time

import numpy as np

from matchlib import CACHE


def fingerprint(*parts):
    digest = hashlib.sha256()
    for part in parts:
        if isinstance(part, (list, tuple)):
            for item in part:
                digest.update(str(item).encode("utf-8"))
                digest.update(b"\x1e")
        else:
            digest.update(str(part).encode("utf-8"))
        digest.update(b"\x1f")
    return digest.hexdigest()[:16]


def _cached(name, key, compute, log=print):
    os.makedirs(CACHE, exist_ok=True)
    path, meta = os.path.join(CACHE, f"{name}_{key}.npy"), os.path.join(CACHE, f"{name}_{key}.json")
    if os.path.exists(path) and os.path.exists(meta):
        log(f"  {name}: read from cache/{os.path.basename(path)}")
        with open(meta, encoding="utf-8") as f:
            return np.load(path), json.load(f)
    started = time.time()
    values, info = compute()
    info["seconds"] = round(time.time() - started, 1)
    np.save(path, values)
    with open(meta, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    return values, info


def embed(texts, model_name, max_tokens, name="embeddings", batch=32, log=print):
    """One unit-length vector for each text. Returns (vectors, info). Text past max_tokens is not seen by the model."""
    def compute():
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, device="cpu")
        model.max_seq_length = max_tokens
        lengths = [len(ids) for ids in model.tokenizer(list(texts[:2000]), add_special_tokens=True, truncation=False)["input_ids"]]
        log(f"  {name}: {len(texts):,} texts through {model_name}, {max_tokens} tokens at most")
        vectors = model.encode(list(texts), batch_size=batch, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
        return vectors.astype(np.float32), {"model": model_name, "max_tokens": max_tokens, "texts": len(texts),
                                             "cut_short_pct_of_first_2000": round(100 * float(np.mean(np.array(lengths) > max_tokens)), 1)}
    return _cached(name, fingerprint(model_name, max_tokens, list(texts)), compute, log)


def rerank(pairs, model_name, max_tokens, name="reranker", batch=32, log=print):
    """One score for each (note, trial text) pair, higher is better. Returns (scores, info).

    The model reads note and trial as one input of max_tokens at most. If the two are too long together, the longer
    of the two is cut first, so a long trial text loses its end.
    """
    def compute():
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(model_name, max_length=max_tokens, device="cpu")
        log(f"  {name}: {len(pairs):,} pairs through {model_name}, {max_tokens} tokens at most")
        scores = model.predict([list(p) for p in pairs], batch_size=batch, show_progress_bar=False, convert_to_numpy=True)
        return np.asarray(scores, dtype=np.float32), {"model": model_name, "max_tokens": max_tokens, "pairs": len(pairs)}
    return _cached(name, fingerprint(model_name, max_tokens, [a + "\x1d" + b for a, b in pairs]), compute, log)
