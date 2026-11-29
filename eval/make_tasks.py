"""
Builds eval/tasks.jsonl: the 20 tasks for the tool-calling agent (src/tools_agent.py).

Every expected answer is worked out here, by code, from the trial records in data/trials.pkl, so no task
depends on anyone's reading of a record. The trials are picked with a fixed seed. Running this again
writes the same file, and tests/test_offline.py checks that.

    python eval/make_tasks.py

Six kinds of task:
    conditions_of      a trial ID                  -> the conditions its record lists            (get_trial)
    id_of_title        a trial's title             -> its ID                                     (search_trials)
    find_then_read     a trial's title             -> its ID and its conditions                  (search, then get_trial)
    shared_conditions  two trial IDs               -> the conditions both records list           (get_trial twice)
    which_list         three IDs and a condition   -> which of them list it, word for word       (get_trial three times)
    unknown_id         an ID that is not there     -> not_found, and nothing made up             (get_trial)

Each task says which fields of the answer are scored, and carries the tool calls that are enough to answer
it ("plan"), which `python eval/05_tasks.py --check-tools` runs without any language model.
"""
import json
import pickle
import random

from common import EVAL, ROOT

SEED = 20261123
ABSENT = ["NCT99999999", "NCT00000001"]


def norm(condition):
    return " ".join(condition.lower().split())


def build():
    trials = sorted(pickle.load(open(ROOT / "data" / "trials.pkl", "rb")), key=lambda t: t["nct_id"])
    by_id = {t["nct_id"]: t for t in trials}
    assert not any(a in by_id for a in ABSENT)
    rng = random.Random(SEED)
    used = set()

    def pick(pool, n):
        chosen = rng.sample([t for t in pool if t["nct_id"] not in used], n)
        used.update(t["nct_id"] for t in chosen)
        return chosen

    def plain(t):                      # conditions that differ from each other by more than letter case
        return len({norm(c) for c in t["conditions"]}) == len(t["conditions"])

    tasks = []

    def add(kind, task, fields, nct_ids=(), conditions=(), not_found=False, plan=()):
        tasks.append({"id": f"T{len(tasks) + 1:02d}", "kind": kind, "task": task, "fields": list(fields),
                      "expected": {"nct_ids": list(nct_ids), "conditions": list(conditions), "not_found": not_found},
                      "plan": list(plan)})

    def get(nct_id):
        return {"tool": "get_trial", "arguments": {"nct_id": nct_id}}

    def search(query):
        return {"tool": "search_trials", "arguments": {"query": query}}

    # 1. a trial ID -> its conditions
    wording = ["Which conditions does trial {id} list?", "List the conditions in the record of {id}."]
    for i, t in enumerate(pick([t for t in trials if 2 <= len(t["conditions"]) <= 5 and plain(t)], 5)):
        add("conditions_of", wording[i % 2].format(id=t["nct_id"]) + " Give them in conditions.",
            ["conditions", "not_found"], conditions=t["conditions"], plan=[get(t["nct_id"])])

    # 2. a title -> its ID
    titled = [t for t in trials if 40 <= len(t["title"]) <= 120 and '"' not in t["title"]]
    wording = ['What is the NCT ID of the trial titled "{title}"?', 'Find the trial titled "{title}". What is its NCT ID?']
    for i, t in enumerate(pick(titled, 4)):
        add("id_of_title", wording[i % 2].format(title=t["title"]) + " Give it in nct_ids.",
            ["nct_ids", "not_found"], nct_ids=[t["nct_id"]], plan=[search(t["title"])])

    # 3. a title -> its ID and its conditions
    for t in pick([t for t in titled if 2 <= len(t["conditions"]) <= 4 and plain(t)], 3):
        add("find_then_read", f'Find the trial titled "{t["title"]}". Give its NCT ID in nct_ids and the conditions its record lists in conditions.',
            ["nct_ids", "conditions", "not_found"], nct_ids=[t["nct_id"]], conditions=t["conditions"],
            plan=[search(t["title"]), get(t["nct_id"])])

    # 4. two IDs -> the conditions both list. Three pairs that share at least one, one pair that shares none.
    several = [t for t in trials if 2 <= len(t["conditions"]) <= 6 and plain(t) and t["nct_id"] not in used]
    pairs = []
    for a in several:
        for b in several:
            if a["nct_id"] < b["nct_id"]:
                both = [c for c in a["conditions"] if norm(c) in {norm(x) for x in b["conditions"]}]
                if both and len(both) < max(len(a["conditions"]), len(b["conditions"])):
                    pairs.append((a, b, both))
    rng.shuffle(pairs)
    chosen = []
    for a, b, both in pairs:
        if a["nct_id"] not in used and b["nct_id"] not in used:
            chosen.append((a, b, both))
            used.update((a["nct_id"], b["nct_id"]))
        if len(chosen) == 3:
            break
    a, b = pick([t for t in several if not any("cancer" in norm(c) or "neoplasm" in norm(c) or "carcinoma" in norm(c) for c in t["conditions"])], 1)[0], None
    for t in several:
        if t["nct_id"] not in used and not {norm(c) for c in t["conditions"]} & {norm(c) for c in a["conditions"]}:
            b = t
            used.add(t["nct_id"])
            break
    chosen.insert(2, (a, b, []))
    wording = ["Which conditions are listed by both {a} and {b}?", "Trials {a} and {b}: which conditions do both records list?"]
    for i, (a, b, both) in enumerate(chosen):
        add("shared_conditions", wording[i % 2].format(a=a["nct_id"], b=b["nct_id"]) + " Give them in conditions. If they share none, leave it empty.",
            ["conditions", "not_found"], conditions=both, plan=[get(a["nct_id"]), get(b["nct_id"])])

    # 5. three IDs and a condition -> which of them list it. Two do; the third lists a near name instead.
    for condition, near in (("Breast Cancer", "breast"), ("Heart Failure", "heart")):
        yes = pick([t for t in trials if condition in t["conditions"]], 2)
        no = pick([t for t in trials if not any(norm(condition) in norm(c) for c in t["conditions"])
                   and any(near in norm(c) for c in t["conditions"])], 1)
        three = sorted(yes + no, key=lambda t: t["nct_id"])
        ids = [t["nct_id"] for t in three]
        add("which_list", f'Of the trials {ids[0]}, {ids[1]} and {ids[2]}, which list "{condition}" as one of their conditions, word for word? Give their IDs in nct_ids.',
            ["nct_ids", "not_found"], nct_ids=sorted(t["nct_id"] for t in yes), plan=[get(i) for i in ids])

    # 6. an ID that is not in the database
    add("unknown_id", f"Which conditions does trial {ABSENT[0]} list? Give them in conditions.",
        ["nct_ids", "conditions", "not_found"], not_found=True, plan=[get(ABSENT[0])])
    real = pick([t for t in trials if len(t["conditions"]) >= 2], 1)[0]
    add("unknown_id", f"Which conditions are listed by both {real['nct_id']} and {ABSENT[1]}? Give them in conditions.",
        ["nct_ids", "conditions", "not_found"], not_found=True, plan=[get(real["nct_id"]), get(ABSENT[1])])

    assert len(tasks) == 20, len(tasks)
    return tasks


def as_text(tasks):
    return "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks)


def main():
    tasks = build()
    (EVAL / "tasks.jsonl").write_text(as_text(tasks), encoding="utf-8", newline="\n")
    return tasks


if __name__ == "__main__":
    for t in main():
        print(t["id"], t["kind"], "|", t["task"][:110], "->", {f: t["expected"][f] for f in t["fields"]})
