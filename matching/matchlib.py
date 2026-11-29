"""Shared pieces of the matching add-on: the data, the texts, keyword search, fusion, the age and sex rule, and the scores.

Nothing in this file needs a model, so everything here runs in a second and can be checked by hand.

The task: for one written patient description, rank trials so that the ones this patient is eligible for come first.
The labels are the benchmark's: 2 = eligible, 1 = excluded (the right condition, but a criterion rules the patient
out), 0 = not relevant.
"""
import collections
import datetime as dt
import json
import lzma
import os
import re

import numpy as np
import pandas as pd
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.environ.get("MATCHING_RESULTS", os.path.join(HERE, "results"))
CACHE = os.environ.get("MATCHING_CACHE", os.path.join(HERE, "cache"))
TRIALS = os.path.join(DATA, "trials.jsonl.xz")
TOPICS = os.path.join(DATA, "topics2021.xml")
QRELS = os.path.join(DATA, "qrels2021.txt")
PATIENTS = os.path.join(DATA, "patients.csv")
STOPWORDS = os.path.join(DATA, "stopwords.txt")

ELIGIBLE, EXCLUDED, NOT_RELEVANT = 2, 1, 0


def settings():
    with open(os.path.join(HERE, "settings.json"), encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- the data

UNIT_IN_YEARS = {"year": 1.0, "month": 1 / 12, "week": 7 / 365.25, "day": 1 / 365.25, "hour": 1 / 8766, "minute": 1 / 525960}


def age_limit(text):
    """A registry age such as '18 Years' or '6 Months' as (years, size of one unit in years). 'N/A' and '' give (None, None)."""
    found = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([A-Za-z]+?)s?\s*", text or "")
    if not found or found.group(2).lower() not in UNIT_IN_YEARS:
        return None, None
    unit = UNIT_IN_YEARS[found.group(2).lower()]
    return float(found.group(1)) * unit, unit


def load_trials(path=TRIALS):
    """One row for each trial, in the order of the file. Adds the age limits in years and the text each method reads."""
    with lzma.open(path, "rt", encoding="utf-8") as f:
        trials = pd.DataFrame([json.loads(line) for line in f])
    low = trials["minimum_age"].map(age_limit)
    high = trials["maximum_age"].map(age_limit)
    trials["min_age_years"] = [a if a is not None else -np.inf for a, _ in low]
    # "65 Years" as an upper limit takes in everyone who is still 65, so the limit is the end of that year (or month, or day)
    trials["max_age_years"] = [a + unit if a is not None else np.inf for a, unit in high]
    trials["sex"] = trials["gender"].where(trials["gender"].isin(["Female", "Male"]), "All")
    return trials


def keyword_text(trial):
    """Everything the keyword search reads."""
    return "\n".join([trial["title"], "; ".join(trial["conditions"]), "; ".join(trial["keywords"]), "; ".join(trial["interventions"]),
                      trial["summary"], trial["criteria"]])


def model_text(trial, summary_chars=400):
    """What the two models read. They see a limited number of tokens, so the order matters: the title, the conditions,
    the start of the summary, then the eligibility criteria."""
    summary = " ".join(trial["summary"].split())[:summary_chars]
    criteria = " ".join(trial["criteria"].split())
    return f"{trial['title']}. Conditions: {', '.join(trial['conditions'])}. {summary} {criteria}".strip()


def load_patients(path=TOPICS):
    """The patient descriptions: topic number and note."""
    with open(path, encoding="utf-8") as f:
        found = re.findall(r'<topic number="(\d+)">\s*(.*?)\s*</topic>', f.read(), flags=re.S)
    return pd.DataFrame({"topic": [int(n) for n, _ in found], "note": [" ".join(note.split()) for _, note in found]})


def load_labels(path=QRELS):
    """The expert labels: topic, trial, label."""
    rows = [line.split() for line in open(path, encoding="utf-8") if line.strip()]
    return pd.DataFrame({"topic": [int(r[0]) for r in rows], "nct_id": [r[2] for r in rows], "label": [int(r[3]) for r in rows]})


# ---------------------------------------------------------------- age and sex from a note

AGE_RULES = [(r"(\d+)\s*[- ]?\s*(year|yr)s?[- ]?\s*old", 1.0), (r"(\d+)\s*[- ]?\s*y(?:\.?\s?o\.?|/o)\b", 1.0), (r"(\d+)\s*[- ]?year\b", 1.0),
             (r"(\d+)\s*[- ]?\s*months?[- ]?\s*old", 1 / 12), (r"(\d+)\s*[- ]?\s*weeks?[- ]?\s*old", 7 / 365.25),
             (r"(\d+)\s*[- ]?\s*days?[- ]?\s*old", 1 / 365.25), (r"^\W*(\d{1,3})\s?[MF]\b", 1.0)]
MALE = r"\b(man|male|boy|gentleman)\b"
FEMALE = r"\b(woman|female|girl|lady)\b"


def patient_age_sex(note):
    """(age in years, sex, how the sex was found). Rules only: every result is meant to be read against the note once."""
    hits = [(m.start(), float(m.group(1)) * unit) for rule, unit in AGE_RULES for m in [re.search(rule, note, flags=re.I)] if m]
    age = min(hits)[1] if hits else None                      # the first age the note states
    opening = note[:160]
    short = re.search(r"\b\d{1,3}\s?(?:yo|y/o|y\.o\.)?\s?([MF])\b", opening)      # "48 M", "74M", "60 yo M", "22yo F"
    male, female = re.search(MALE, opening, flags=re.I), re.search(FEMALE, opening, flags=re.I)
    if male or female:
        first = min([m for m in (male, female) if m], key=lambda m: m.start())
        return age, ("Male" if first is male else "Female"), "a word in the opening"
    if short:
        return age, ("Male" if short.group(1) == "M" else "Female"), "a letter after the age"
    he = len(re.findall(r"\b(he|his|him)\b", note, flags=re.I))
    she = len(re.findall(r"\b(she|her|hers)\b", note, flags=re.I))
    if he != she:
        return age, ("Male" if he > she else "Female"), "pronouns in the note"
    return age, None, "not found"


def age_band(age, bands):
    """The name of the band an age falls in. Bands are [from, up to) in years, as in settings.json."""
    for name, (low, high) in bands.items():
        if age is not None and low <= age < high:
            return name
    return None


# ---------------------------------------------------------------- keyword search (BM25)

TOKEN = re.compile(r"[a-z0-9]+")
with open(STOPWORDS, encoding="utf-8") as _f:
    STOP = frozenset(_f.read().split())          # the 318 common English words of scikit-learn's list, stored so no library is needed


def tokens(text):
    """Lower-case words and numbers, without common English words and single characters. No stemming."""
    return [t for t in TOKEN.findall(text.lower()) if len(t) > 1 and t not in STOP]


class Keyword:
    """BM25 over a list of texts.

    A text scores for each query word it contains. A rare word counts more (idf), a repeated word counts less each
    time (k1), and a long text is not favoured (b). The defaults are the usual ones, and nothing here was tuned.
    """

    def __init__(self, texts, k1=1.2, b=0.75):
        vocab, rows, cols, counts = {}, [], [], []
        lengths = np.zeros(len(texts))
        for i, text in enumerate(texts):
            seen = collections.Counter(tokens(text))
            lengths[i] = sum(seen.values())
            for term, count in seen.items():
                rows.append(i)
                cols.append(vocab.setdefault(term, len(vocab)))
                counts.append(count)
        rows, cols, counts = np.array(rows), np.array(cols), np.array(counts, dtype=float)
        n = len(texts)
        in_texts = np.bincount(cols, minlength=len(vocab))                         # how many texts hold each word
        self.idf = np.log(1 + (n - in_texts + 0.5) / (in_texts + 0.5))
        length_part = k1 * (1 - b + b * lengths / max(lengths.mean(), 1e-9))
        weight = self.idf[cols] * counts * (k1 + 1) / (counts + length_part[rows])
        self.weights = sparse.csc_matrix((weight, (rows, cols)), shape=(n, len(vocab)))
        self.vocab = vocab

    def scores(self, query):
        """One score for every text. A query word counts once for each time the query has it."""
        seen = collections.Counter(t for t in tokens(query) if t in self.vocab)
        if not seen:
            return np.zeros(self.weights.shape[0])
        columns = [self.vocab[t] for t in seen]
        return np.asarray(self.weights[:, columns] @ np.array([seen[t] for t in seen], dtype=float)).ravel()


def best_first(scores, allowed=None):
    """Positions sorted by score, best first. Ties go to the lower position, so the order is the same on every machine.
    allowed: a True/False mask. Positions marked False are left out."""
    scores = np.asarray(scores, dtype=float)
    order = np.lexsort((np.arange(len(scores)), -scores))
    return order if allowed is None else order[np.asarray(allowed)[order]]


def fuse(rankings, k=60, depth=1000):
    """Reciprocal rank fusion. Each ranking is a list of positions, best first. An item gets 1 / (k + its rank) from
    each ranking that holds it in its first `depth` places, and the sums are sorted. Only places are used, never scores."""
    total = collections.defaultdict(float)
    for ranking in rankings:
        for place, item in enumerate(ranking[:depth], start=1):
            total[int(item)] += 1.0 / (k + place)
    return np.array(sorted(total, key=lambda item: (-total[item], item)), dtype=int)


# ---------------------------------------------------------------- the age and sex rule

def admits(trials, age, sex):
    """True for every trial whose own age and sex limits let this patient in. An unknown age or sex rules nothing out."""
    ok = np.ones(len(trials), dtype=bool)
    if age is not None:
        ok &= (trials["min_age_years"].to_numpy() <= age) & (age < trials["max_age_years"].to_numpy())
    if sex in ("Female", "Male"):
        ok &= trials["sex"].isin(["All", sex]).to_numpy()
    return ok


# ---------------------------------------------------------------- the scores

def score_list(ranked, labels, n=10, deep=100):
    """Scores of one patient's ranked list of trial ids. labels: {trial id: 0, 1 or 2} for the trials that were judged.

    ndcg        the benchmark's own measure at n: eligible counts 2, excluded 1, and places lower in the list count less
    eligible    how many of the first n are trials the patient is eligible for, as a share of n
    excluded    how many of the first n are trials the patient is excluded from
    unjudged    how many of the first n no expert looked at for this patient. They are counted as not relevant
    recall      the share of all the patient's eligible trials found in the first `deep`
    first       1 / the place of the first eligible trial in the first `deep` (0 if none)
    """
    top = [labels.get(t) for t in ranked[:n]]
    gain = np.array([0 if g is None else g for g in top], dtype=float)
    discount = 1 / np.log2(np.arange(2, n + 2))
    best = np.sort(np.array(list(labels.values()), dtype=float))[::-1][:n]
    ideal = float((best * discount[:len(best)]).sum())
    eligible_all = sum(1 for g in labels.values() if g == ELIGIBLE)
    deep_list = [labels.get(t) for t in ranked[:deep]]
    places = [i for i, g in enumerate(deep_list, start=1) if g == ELIGIBLE]
    return {"ndcg": float((gain * discount[:len(gain)]).sum()) / ideal if ideal > 0 else 0.0,
            "eligible": sum(1 for g in top if g == ELIGIBLE) / n, "excluded": sum(1 for g in top if g == EXCLUDED) / n,
            "not_relevant": sum(1 for g in top if g == NOT_RELEVANT) / n, "unjudged": sum(1 for g in top if g is None) / n,
            "recall": len(places) / eligible_all if eligible_all else 0.0, "first": 1 / places[0] if places else 0.0}


def judged_only(ranked, labels):
    """The same list with the trials no expert judged for this patient taken out."""
    return [t for t in ranked if t in labels]


def mean_range(values, draws=10000, seed=0, level=0.95):
    """The mean and a range for it, from resampling the patients."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, (1 - level) / 2)), float(np.quantile(means, 1 - (1 - level) / 2))


def gap_between_groups(a, b, draws=10000, seed=0, level=0.95):
    """Mean of group a minus mean of group b, with a range from resampling each group on its own."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    gaps = (a[rng.integers(0, len(a), size=(draws, len(a)))].mean(axis=1) - b[rng.integers(0, len(b), size=(draws, len(b)))].mean(axis=1))
    return float(a.mean() - b.mean()), float(np.quantile(gaps, (1 - level) / 2)), float(np.quantile(gaps, 1 - (1 - level) / 2))


def near_twins(patients, share=0.45):
    """Pairs of patients whose notes share at least `share` of their words (words in both over words in either).
    The benchmark holds several such pairs: the same case written twice with another age, sex or detail."""
    words = {p.topic: set(tokens(p.note)) for p in patients.itertuples()}
    topics = list(words)
    return [(a, b) for i, a in enumerate(topics) for b in topics[i + 1:] if len(words[a] & words[b]) / max(len(words[a] | words[b]), 1) >= share]


def label_agreement(pairs, labels):
    """For each pair of patients: the trials judged for both, and how many got the same label for both."""
    by_topic = {t: dict(zip(g["nct_id"], g["label"])) for t, g in labels.groupby("topic")}
    rows = []
    for a, b in pairs:
        shared = sorted(set(by_topic[a]) & set(by_topic[b]))
        either = [t for t in shared if by_topic[a][t] > 0 or by_topic[b][t] > 0]
        rows.append({"patients": f"{a} and {b}", "trials_judged_for_both": len(shared),
                     "same_label": sum(1 for t in shared if by_topic[a][t] == by_topic[b][t]),
                     "relevant_for_either": len(either), "same_label_among_those": sum(1 for t in either if by_topic[a][t] == by_topic[b][t])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- small helpers

def md_table(df, digits=3):
    """A data frame as a Markdown table."""
    def cell(v):
        if v is None:
            return ""
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:,.{digits}f}"
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        return str(v)
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    rule = "|" + "---|" * len(df.columns)
    return "\n".join([head, rule] + ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)])


def write(name, parts):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(parts) + "\n")
    print("wrote", os.path.join("results", name))


def today():
    return dt.date.today().isoformat()
