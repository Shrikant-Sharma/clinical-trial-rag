"""
Clinical Trial RAG: keyword search (BM25) and rank fusion.

Dense retrieval (PubMedBERT + FAISS) is good at meaning and weak at exact
strings: a trial ID, a compound code such as GSK2118436, a number such as
"25 mm". BM25 is the reverse. This module adds a small BM25 index over the
same chunks and a way to merge its ranking with the dense one.

    BM25 score of a chunk for a query = sum over the query's words of
        idf(word) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / average_length))

    tf      how often the word occurs in the chunk
    idf     log(1 + (N - df + 0.5) / (df + 0.5)): rare words count for more
    k1, b   the usual defaults (1.5 and 0.75); they were not tuned

Reciprocal rank fusion merges rankings without comparing their scores:
    fused(chunk) = sum over the rankings that contain it of 1 / (60 + rank)
The constant 60 is the standard one and was not tuned either.

Each chunk is indexed as "<NCT ID> <title> <text>", so a question that
names a trial by its ID or by a word of its title can find every chunk of it.

A trial ID is a special case. No amount of scoring should be needed to find
NCT05486988 when the question names it, so named_trials() reads the IDs out
of the question and retrieve() looks those trials up directly. A question
that only names IDs the corpus does not hold gets no results at all, and the
similarity threshold then refuses it.

Common English words are dropped from questions and chunks (the standard
127-word list). Without that, a question word such as "what" looks rare in a
corpus of protocols, which never ask questions, and outranks the trial ID.
"""

import math
import re
from collections import Counter, defaultdict

K1 = 1.5
B = 0.75
RRF_CONSTANT = 60
WORD = re.compile(r"[a-z0-9]+")
TRIAL_ID = re.compile(r"NCT\d{8}")
STOPWORDS = frozenset("""
i me my myself we our ours ourselves you your yours yourself yourselves he him his himself she her hers
herself it its itself they them their theirs themselves what which who whom this that these those am is are
was were be been being have has had having do does did doing a an the and but if or because as until while
of at by for with about against between into through during before after above below to from up down in out
on off over under again further then once here there when where why how all any both each few more most
other some such no nor not only own same so than too very s t can will just don should now
""".split())


def words(text):
    """Lower-case runs of letters and digits, without the common words. "What is CT-0508?" gives ["ct", "0508"]."""
    return [w for w in WORD.findall(text.lower()) if w not in STOPWORDS]


class Lexical:
    """BM25 over the chunks. Built once at start-up; takes well under a second for 3,264 chunks."""

    def __init__(self, chunks):
        docs = [words(f"{c['nct_id']} {c['title']} {c['text']}") for c in chunks]
        self.n = len(docs)
        self.length = [len(d) for d in docs]
        self.average_length = sum(self.length) / max(self.n, 1)
        self.by_trial = defaultdict(list)            # NCT ID -> the indices of its chunks
        for i, c in enumerate(chunks):
            self.by_trial[c["nct_id"]].append(i)
        self.postings = defaultdict(list)            # word -> [(chunk index, times it occurs)]
        for i, doc in enumerate(docs):
            for word, tf in Counter(doc).items():
                self.postings[word].append((i, tf))
        self.idf = {w: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.postings.items()}

    def named_trials(self, query):
        """Trial IDs written in the question, split into those the corpus holds and those it does not."""
        ids = list(dict.fromkeys(TRIAL_ID.findall(query.upper())))
        return [i for i in ids if i in self.by_trial], [i for i in ids if i not in self.by_trial]

    def search(self, query, n):
        """The n best chunks for the query as [(chunk index, score)]. Chunks that share no word with it are left out."""
        scores = defaultdict(float)
        for word in set(words(query)):
            for i, tf in self.postings.get(word, ()):
                norm = tf + K1 * (1 - B + B * self.length[i] / self.average_length)
                scores[i] += self.idf[word] * tf * (K1 + 1) / norm
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def fuse(rankings, n):
    """Reciprocal rank fusion. `rankings` is a list of lists of chunk indices, best first. Returns [(chunk index, fused score)]."""
    fused = defaultdict(float)
    for ranking in rankings:
        for rank, i in enumerate(ranking, start=1):
            fused[i] += 1.0 / (RRF_CONSTANT + rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
