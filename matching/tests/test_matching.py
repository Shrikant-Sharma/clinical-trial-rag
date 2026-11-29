"""Offline checks for the matching add-on. No model and no network. From the repository's root:

    python -m pytest matching/tests -q

The two models are replaced by small stand-ins here, so the whole pipeline is checked in seconds.
"""
import importlib.util
import json
import lzma
import os
import sys
import types

import numpy as np
import pandas as pd
import pytest

MATCHING = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, MATCHING)

import matchlib  # noqa: E402
import models  # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location("step_" + name[:2], os.path.join(MATCHING, name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def toy_trials():
    rows = [("NCT1", "Asthma inhaler study in children", "asthma wheeze inhaler children", "All", "5 Years", "17 Years"),
            ("NCT2", "Asthma biologic for adults", "severe asthma adults biologic", "All", "18 Years", "N/A"),
            ("NCT3", "Breast cancer screening", "breast cancer mammogram women", "Female", "40 Years", "74 Years"),
            ("NCT4", "Prostate cancer surgery", "prostate cancer surgery men", "Male", "N/A", "N/A"),
            ("NCT5", "Newborn jaundice light therapy", "newborn jaundice phototherapy", "", "N/A", "28 Days"),
            ("NCT6", "Diabetes diet study", "type 2 diabetes diet metformin", "All", "18 Years", "65 Years")]
    return pd.DataFrame([{"nct_id": n, "title": t, "conditions": [t.split()[0]], "keywords": [], "interventions": [], "summary": s,
                          "criteria": "Inclusion Criteria: " + s, "gender": g, "minimum_age": lo, "maximum_age": hi,
                          "healthy_volunteers": "No", "study_type": "Interventional"} for n, t, s, g, lo, hi in rows])


def stored(tmp_path):
    path = tmp_path / "trials.jsonl.xz"
    with lzma.open(path, "wt", encoding="utf-8") as f:
        for row in toy_trials().to_dict("records"):
            f.write(json.dumps(row) + "\n")
    return matchlib.load_trials(str(path))


# ------------------------------------------------------------------ the data

def test_age_limit():
    assert matchlib.age_limit("18 Years") == (18.0, 1.0) and matchlib.age_limit("1 Year") == (1.0, 1.0)
    years, unit = matchlib.age_limit("6 Months")
    assert np.isclose(years, 0.5) and np.isclose(unit, 1 / 12)
    assert np.isclose(matchlib.age_limit("28 Days")[0], 28 / 365.25)
    assert matchlib.age_limit("N/A") == (None, None) and matchlib.age_limit("") == (None, None)


def test_trials_get_limits_in_years_and_a_sex(tmp_path):
    trials = stored(tmp_path).set_index("nct_id")
    assert trials.loc["NCT1", "min_age_years"] == 5 and trials.loc["NCT1", "max_age_years"] == 18       # "17 Years" runs to the day before 18
    assert trials.loc["NCT4", "min_age_years"] == -np.inf and trials.loc["NCT4", "max_age_years"] == np.inf
    assert list(trials["sex"]) == ["All", "All", "Female", "Male", "All", "All"]                        # an empty field rules nothing out


def test_the_stored_files_are_the_benchmark():
    step = load("00_get_data.py")
    with open(step.CHECKSUMS, encoding="utf-8") as f:
        assert step.content_hashes() == json.load(f)
    trials, patients, labels = matchlib.load_trials(), matchlib.load_patients(), matchlib.load_labels()
    assert len(patients) == 75 and len(labels) == 35832 and len(trials) == 26162
    assert labels["label"].value_counts().to_dict() == {0: 24243, 1: 6019, 2: 5570}
    assert set(labels["nct_id"]) == set(trials["nct_id"]) and trials["nct_id"].is_monotonic_increasing


def test_a_trial_record_is_read_field_by_field():
    step = load("00_get_data.py")
    raw = b"""<clinical_study><id_info><nct_id>NCT9</nct_id></id_info><brief_title> A   title </brief_title>
    <brief_summary><textblock>  First line
          second   line </textblock></brief_summary><condition>Asthma</condition><condition>Wheeze</condition>
    <intervention><intervention_name>Drug A</intervention_name></intervention>
    <eligibility><criteria><textblock>Inclusion Criteria:

       - adults </textblock></criteria><gender>All</gender><minimum_age>18 Years</minimum_age><maximum_age>N/A</maximum_age></eligibility>
    <study_type>Interventional</study_type></clinical_study>"""
    trial = step.trial_from_xml(raw)
    assert trial["nct_id"] == "NCT9" and trial["title"] == "A title" and trial["summary"] == "First line\nsecond line"
    assert trial["conditions"] == ["Asthma", "Wheeze"] and trial["interventions"] == ["Drug A"] and trial["keywords"] == []
    assert trial["criteria"] == "Inclusion Criteria:\n- adults" and trial["minimum_age"] == "18 Years" and trial["healthy_volunteers"] == ""


def test_the_two_texts_of_a_trial():
    trial = toy_trials().iloc[0].to_dict()
    trial["summary"] = "word " * 200
    assert matchlib.keyword_text(trial).count("word") == 200                      # the keyword search reads all of it
    text = matchlib.model_text(trial)
    assert text.startswith("Asthma inhaler study in children. Conditions: Asthma.") and text.endswith("children")
    assert text.count("word") == 80                                               # the models read the first 400 characters of the summary


# ------------------------------------------------------------------ age and sex from a note

@pytest.mark.parametrize("note, age, sex", [
    ("Patient is a 45-year-old man with a history of", 45, "Male"), ("48 M with a h/o HTN", 48, "Male"), ("74M hx of CAD", 74, "Male"),
    ("A 32 yo woman who presents", 32, "Female"), ("60 yo M with Hep C", 60, "Male"), ("Pt is a 22yo F otherwise healthy", 22, "Female"),
    ("This is a 57-year-old gentleman with CLL", 57, "Male"), ("41 year old man with history", 41, "Male"), ("Fernandez is a 41 year man who", 41, "Male"),
    ("A 3-day-old Asian female infant presents", 3 / 365.25, "Female"), ("A 5 months old male brought to", 5 / 12, "Male"),
    ("A 17 year old boy complains", 17, "Male"), ("The patient is a 15 year old girl with", 15, "Female"),
    ("70 y/o with COPD on oxygen. Daughter reported agitation. She has had decreased appetite", 70, "Female"),
    ("A 57-year old farmer was diagnosed a year ago. He experiences slowness", 57, "Male")])
def test_age_and_sex_from_a_note(note, age, sex):
    got_age, got_sex, _ = matchlib.patient_age_sex(note)
    assert np.isclose(got_age, age) and got_sex == sex


def test_a_note_that_says_neither():
    assert matchlib.patient_age_sex("Presents with cough and fever.") == (None, None, "not found")


def test_the_stored_patient_table_is_what_the_rules_give():
    table, kept = load("01_patients.py").build(), pd.read_csv(matchlib.PATIENTS)
    assert len(kept) == 75 and list(table["sex"]) == list(kept["sex"]) and list(table["age_band"]) == list(kept["age_band"])
    assert np.allclose(table["age_years"], kept["age_years"], atol=1e-3)
    assert kept["sex"].value_counts().to_dict() == {"Male": 38, "Female": 37}
    assert kept["age_band"].value_counts().to_dict() == {"adult": 56, "child": 11, "older adult": 8}


def test_age_bands_have_no_gap():
    bands = matchlib.settings()["age_bands"]
    assert [matchlib.age_band(a, bands) for a in (0.01, 17.99, 18, 64.9, 65, 90)] == ["child", "child", "adult", "adult", "older adult", "older adult"]
    assert matchlib.age_band(None, bands) is None


# ------------------------------------------------------------------ keyword search and fusion

def test_tokens():
    assert matchlib.tokens("The patient has Type 2 diabetes, HbA1c 9.5% and an s/p CABG.") == ["patient", "type", "diabetes", "hba1c", "cabg"]


def test_keyword_scores_by_hand():
    texts = ["asthma asthma inhaler", "asthma diet", "diabetes diet diet diet metformin trial"]
    index = matchlib.Keyword(texts, k1=1.2, b=0.75)
    idf = lambda holding: np.log(1 + (3 - holding + 0.5) / (holding + 0.5))
    mean_length = (3 + 2 + 6) / 3
    part = lambda count, length: count * 2.2 / (count + 1.2 * (0.25 + 0.75 * length / mean_length))
    scores = index.scores("asthma inhaler")
    assert np.allclose(scores, [idf(2) * part(2, 3) + idf(1) * part(1, 3), idf(2) * part(1, 2), 0.0])
    assert np.allclose(index.scores("diet diet"), 2 * index.scores("diet"))            # a word the note repeats counts again
    assert not index.scores("unknownword").any() and not index.scores("the of and").any()
    assert index.scores("metformin")[2] > index.scores("diet")[2] / 3                   # a rare word counts more than a common one


def test_best_first_breaks_ties_the_same_way_everywhere():
    assert list(matchlib.best_first([1.0, 3.0, 3.0, 2.0])) == [1, 2, 3, 0]
    assert list(matchlib.best_first([1.0, 3.0, 3.0, 2.0], allowed=[True, False, True, True])) == [2, 3, 0]


def test_fusion_by_hand():
    merged = matchlib.fuse([[0, 1, 2], [2, 0, 3]], k=60)
    sums = {0: 1 / 61 + 1 / 62, 1: 1 / 62, 2: 1 / 63 + 1 / 61, 3: 1 / 63}
    assert list(merged) == sorted(sums, key=lambda item: (-sums[item], item)) == [0, 2, 1, 3]
    assert list(matchlib.fuse([[5, 6, 7], [7, 6, 5]], k=60, depth=1)) == [5, 7]         # only the first `depth` places count


# ------------------------------------------------------------------ the age and sex rule

def test_the_rule_at_its_edges(tmp_path):
    trials = stored(tmp_path)
    ids = lambda age, sex: list(trials["nct_id"][matchlib.admits(trials, age, sex)])
    assert ids(17.9, "Male") == ["NCT1", "NCT4"] and ids(18, "Male") == ["NCT2", "NCT4", "NCT6"]
    assert ids(65.9, "Female") == ["NCT2", "NCT3", "NCT6"] and ids(66, "Female") == ["NCT2", "NCT3"]     # "65 Years" takes in all of 65
    assert ids(3 / 365.25, "Female") == ["NCT5"] and "NCT5" not in ids(0.1, "Female")                    # 28 days, then one more day
    assert ids(None, None) == list(trials["nct_id"]) and "NCT3" not in ids(None, "Male")                 # nothing known, nothing ruled out


def test_the_rule_keeps_almost_every_trial_the_experts_called_eligible():
    trials, labels, patients = matchlib.load_trials(), matchlib.load_labels(), pd.read_csv(matchlib.PATIENTS)
    place = {n: i for i, n in enumerate(trials["nct_id"])}
    barred = eligible = 0
    for p in patients.itertuples():
        mine = labels[(labels["topic"] == p.topic) & (labels["label"] == 2)]
        ok = matchlib.admits(trials, float(p.age_years), p.sex)
        eligible += len(mine)
        barred += int((~ok[[place[n] for n in mine["nct_id"]]]).sum())
    assert eligible == 5570 and barred / eligible < 0.02


# ------------------------------------------------------------------ the scores

def test_scores_of_one_list_by_hand():
    labels = {"a": 2, "b": 1, "c": 0, "d": 2, "e": 2}
    got = matchlib.score_list(["a", "x", "b", "c", "d"], labels, n=4, deep=5)
    discount = 1 / np.log2(np.arange(2, 6))
    assert np.isclose(got["ndcg"], (2 * discount[0] + 1 * discount[2]) / (2 * discount[0] + 2 * discount[1] + 2 * discount[2] + 1 * discount[3]))
    assert (got["eligible"], got["excluded"], got["not_relevant"], got["unjudged"]) == (0.25, 0.25, 0.25, 0.25)
    assert np.isclose(got["recall"], 2 / 3) and got["first"] == 1.0
    assert matchlib.score_list(["x", "c", "d"], labels, n=2, deep=3)["first"] == 1 / 3
    nothing = matchlib.score_list(["x", "y"], {"a": 0}, n=2, deep=2)
    assert nothing["ndcg"] == 0 and nothing["recall"] == 0 and nothing["first"] == 0


def test_judged_only_takes_out_what_no_expert_saw():
    assert matchlib.judged_only(["a", "x", "b"], {"a": 2, "b": 0}) == ["a", "b"]


def test_ranges_from_resampling():
    assert np.allclose(matchlib.mean_range([0.3] * 20, draws=200), (0.3, 0.3, 0.3))
    mean, low, high = matchlib.mean_range(np.arange(100) / 100, draws=2000, seed=1)
    assert np.isclose(mean, 0.495) and low < 0.46 < 0.53 < high and high - low < 0.15
    gap, low, high = matchlib.gap_between_groups([1.0] * 10, [0.0] * 10, draws=200)
    assert (gap, low, high) == (1.0, 1.0, 1.0)
    assert np.isnan(matchlib.gap_between_groups([], [1.0])[0]) and np.isnan(matchlib.mean_range([])[0])


def test_near_twins_and_how_often_their_labels_agree():
    patients = pd.DataFrame({"topic": [1, 2, 3], "note": ["woman with jaundice fever cough", "girl with jaundice fever cough", "man with knee pain"]})
    assert matchlib.near_twins(patients, share=0.45) == [(1, 2)]                     # three shared words of five
    labels = pd.DataFrame({"topic": [1, 1, 1, 1, 2, 2, 2, 2], "nct_id": list("abcd") + list("abce"), "label": [2, 1, 0, 2, 2, 2, 0, 1]})
    got = matchlib.label_agreement([(1, 2)], labels).iloc[0]
    assert (got["trials_judged_for_both"], got["same_label"], got["relevant_for_either"], got["same_label_among_those"]) == (3, 2, 2, 1)


def test_the_benchmark_has_its_twin_patients():
    twins = matchlib.near_twins(matchlib.load_patients())
    assert (39, 73) in twins and (38, 72) in twins and len(twins) == 10


# ------------------------------------------------------------------ the whole pipeline, with stand-ins for the two models

def stand_in_models(monkeypatch):
    """An 'embedding' that counts four words, and a 'reranker' that counts shared words."""
    words = ["asthma", "cancer", "jaundice", "diabetes"]

    def embed(texts, model_name, max_tokens, name="embeddings", batch=32, log=print):
        vectors = np.array([[t.lower().count(w) for w in words] for t in texts], dtype=np.float32) + 0.01
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True), {"model": model_name}

    def rerank(pairs, model_name, max_tokens, name="reranker", batch=32, log=print):
        return np.array([len(set(matchlib.tokens(a)) & set(matchlib.tokens(b))) for a, b in pairs], dtype=np.float32), {"model": model_name}

    monkeypatch.setitem(sys.modules, "models", types.SimpleNamespace(embed=embed, rerank=rerank))


PATIENT_ROWS = pd.DataFrame({"topic": [1, 2, 3], "age_years": [10.0, 50.0, 3 / 365.25], "sex": ["Male", "Female", "Female"],
                             "note": ["A 10 year old boy with asthma and wheeze using an inhaler", "A 50 year old woman with breast cancer and asthma",
                                      "A 3-day-old female newborn with jaundice"]})
TOY_SETTINGS = {"bm25": {"k1": 1.2, "b": 0.75}, "embedding_model": "stand-in", "embedding_max_tokens": 8, "reranker_model": "stand-in",
                "reranker_max_tokens": 8, "rrf_k": 60, "fusion_depth": 10, "candidates": 4}


def test_the_keyword_stage_runs_without_a_model(tmp_path):
    ranked, info = load("02_rank.py").rank_all(stored(tmp_path), PATIENT_ROWS, TOY_SETTINGS, stages=("keyword",))
    assert list(ranked) == ["keyword"] and ranked["keyword"][1][0] == 0 and ranked["keyword"][3][0] == 4
    assert info["words_in_the_index"] > 10


def test_the_whole_pipeline_with_stand_in_models(tmp_path, monkeypatch):
    stand_in_models(monkeypatch)
    trials = stored(tmp_path)
    ranked, _ = load("02_rank.py").rank_all(trials, PATIENT_ROWS, TOY_SETTINGS)
    assert list(ranked) == ["keyword", "dense", "hybrid", "rule", "reranked"]
    for p in PATIENT_ROWS.itertuples():
        allowed = matchlib.admits(trials, p.age_years, p.sex)
        assert allowed[ranked["rule"][p.topic]].all() and allowed[ranked["reranked"][p.topic]].all()     # the rule holds in both
        assert sorted(ranked["reranked"][p.topic]) == sorted(ranked["rule"][p.topic][:4])                # the reranker only reorders
        assert len(set(ranked["hybrid"][p.topic])) == len(ranked["hybrid"][p.topic]) == len(trials)
    ids = trials["nct_id"].to_numpy()
    assert ids[ranked["hybrid"][1][0]] in ("NCT1", "NCT2") and ids[ranked["rule"][1][0]] == "NCT1"       # the boy gets the children's trial
    assert "NCT2" in ids[ranked["hybrid"][1][:2]] and "NCT2" not in ids[ranked["rule"][1]]              # the adults' trial is barred for him
    assert ids[ranked["reranked"][3][0]] == "NCT5" and list(ids[ranked["rule"][3]]) == ["NCT5"]          # the newborn has one trial open


def test_scores_and_steps_from_rankings():
    step = load("03_score.py")
    rankings = pd.DataFrame([(1, "keyword", 1, "a"), (1, "keyword", 2, "x"), (1, "dense", 1, "b"), (1, "dense", 2, "a"),
                             (2, "keyword", 1, "c"), (2, "keyword", 2, "d"), (2, "dense", 1, "d"), (2, "dense", 2, "c")],
                            columns=["topic", "method", "place", "nct_id"])
    labels = pd.DataFrame({"topic": [1, 1, 2, 2], "nct_id": ["a", "b", "c", "d"], "label": [2, 1, 0, 2]})
    scores = step.per_patient(rankings, labels, n=1, deep=2)
    as_ranked = scores[scores["counted"] == "as ranked"].set_index(["method", "topic"])
    assert list(as_ranked.loc["keyword", "eligible"]) == [1.0, 0.0] and list(as_ranked.loc["dense", "eligible"]) == [0.0, 1.0]
    assert list(as_ranked.loc["dense", "excluded"]) == [1.0, 0.0] and list(as_ranked.loc["keyword", "recall"]) == [1.0, 1.0]
    judged = scores[(scores["counted"] == "judged only") & (scores["method"] == "keyword")]
    assert list(judged["unjudged"]) == [0.0, 0.0]
    overall = step.overall(scores, "as ranked", {"draws": 200, "seed": 0}).set_index("method")
    assert overall.loc["Keyword search (BM25)", "eligible"] == 0.5 and overall.loc["Embeddings", "excluded"] == 0.5
    gains = step.steps(scores, {"draws": 200, "seed": 0})
    first = gains.iloc[0]
    assert first["step"] == "Embeddings against Keyword search (BM25)" and first["eligible_gain"] == 0.0
    assert (first["patients_better"], first["patients_worse"], first["patients_same"]) == (1, 1, 0) and first["excluded_gain"] == 0.5
    extra = rankings.copy()
    extra.loc[(extra["topic"] == 1) & (extra["method"] == "dense"), "nct_id"] = ["x", "a"]          # an unjudged trial ahead of an eligible one
    counted = step.per_patient(extra, labels, n=1, deep=2)
    assert step.steps(counted, {"draws": 200, "seed": 0}).iloc[0]["eligible_gain"] == 0.0            # as ranked: one better, one worse
    assert step.steps(counted, {"draws": 200, "seed": 0}, "judged only").iloc[0]["eligible_gain"] == 0.5   # judged only: one better, one the same


# ------------------------------------------------------------------ the cache and the comparison

def test_a_fingerprint_changes_with_the_model_the_limit_and_the_text():
    base = models.fingerprint("model-a", 350, ["one", "two"])
    assert base == models.fingerprint("model-a", 350, ["one", "two"]) and len(base) == 16
    assert len({base, models.fingerprint("model-b", 350, ["one", "two"]), models.fingerprint("model-a", 256, ["one", "two"]),
                models.fingerprint("model-a", 350, ["one", "two!"]), models.fingerprint("model-a", 350, ["onetwo"])}) == 5


def test_the_cache_computes_once(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "CACHE", str(tmp_path))
    calls = []

    def compute():
        calls.append(1)
        return np.arange(3, dtype=np.float32), {"model": "m"}
    first, info = models._cached("vectors", "key", compute, log=lambda *_: None)
    again, info_again = models._cached("vectors", "key", compute, log=lambda *_: None)
    assert len(calls) == 1 and (first == again).all() and info_again["model"] == "m" and "seconds" in info_again


def test_compare_marks_what_moved_and_whether_it_could():
    compare = load("05_compare.py")
    reference = pd.DataFrame({"method": ["Keyword search (BM25)", "Embeddings"], "eligible": [0.256, 0.300], "ndcg": [0.449, 0.500]})
    mine = pd.DataFrame({"method": ["Keyword search (BM25)", "Embeddings"], "eligible": [0.2562, 0.303], "ndcg": [0.460, 0.5001]})
    verdict = compare.compare_tables(reference, mine, "scores_overall.csv").set_index(["row", "column"])["verdict"]
    assert verdict["Keyword search (BM25)", "eligible"] == "same" and verdict["Keyword search (BM25)", "ndcg"] == "moved, no model"
    assert verdict["Embeddings", "eligible"] == "moved, model" and verdict["Embeddings", "ndcg"] == "same"
    rule = compare.compare_tables(pd.DataFrame({"label": ["eligible"], "barred": [69]}), pd.DataFrame({"label": ["eligible"], "barred": [70]}),
                                  "rule_against_labels.csv")
    assert list(rule["verdict"]) == ["moved, no model"]
    gone = compare.compare_tables(reference, mine.iloc[:1], "scores_overall.csv")
    assert (gone[gone["row"] == "Embeddings"]["verdict"] == "missing").all()
