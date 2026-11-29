"""Step 0. The data: 75 patient descriptions, the expert labels, and the trials those labels are about.

    python matching/00_get_data.py                      check the three stored files and print what is in them
    python matching/00_get_data.py --rebuild FOLDER     build data/trials.jsonl.xz again from the source (a 1.8 GB download)

Source: the TREC 2021 Clinical Trials track.
  data/topics2021.xml    75 patient descriptions, written for the track by people with medical training
  data/qrels2021.txt     35,832 labels: for a patient and a trial, 2 = eligible, 1 = excluded, 0 = not relevant
  data/trials.jsonl.xz   the 26,162 trials that have a label for at least one patient, as they stood in the
                         ClinicalTrials.gov snapshot of April 27, 2021 that the experts read
The track's full collection is that whole snapshot: 375,580 trials. This add-on ranks only the 26,162 that were
judged for somebody, so its task is easier than the track's and its scores cannot be set beside the track's.

The stored files are all a run needs. --rebuild is how trials.jsonl.xz was made: it downloads the five parts of the
snapshot into FOLDER (or uses them if they are there), keeps the judged trials and the fields listed below.
"""
import argparse
import hashlib
import json
import lzma
import os
import re
import time
import urllib.request
import zipfile
import xml.etree.ElementTree as ET

from matchlib import DATA, QRELS, TOPICS, TRIALS, load_labels, load_patients, load_trials

CLIENT = {"User-Agent": "Mozilla/5.0 (compatible; trial-matching-study/1.0)"}      # both sites refuse a client with no name
SOURCES = {"topics2021.xml": "https://trec.nist.gov/data/trials/topics2021.xml", "qrels2021.txt": "https://trec.nist.gov/data/trials/qrels2021.txt"}
PARTS = {f"ClinicalTrials.2021-04-27.part{i}.zip": f"https://www.trec-cds.org/2021_data/ClinicalTrials.2021-04-27.part{i}.zip" for i in range(1, 6)}
FIELDS = ["nct_id", "title", "conditions", "keywords", "interventions", "summary", "criteria", "gender", "minimum_age", "maximum_age",
          "healthy_volunteers", "study_type"]
CHECKSUMS = os.path.join(DATA, "checksums.json")


def clean(text):
    """Trim, keep line breaks as single line breaks, and squeeze runs of spaces."""
    return re.sub(r"[ \t\r\f\v]+", " ", re.sub(r"\s*\n\s*", "\n", (text or "").strip()))


def trial_from_xml(raw):
    root = ET.fromstring(raw)
    one = lambda path: clean(root.findtext(path))
    many = lambda path: [clean(e.text) for e in root.findall(path) if (e.text or "").strip()]
    return {"nct_id": one("id_info/nct_id"), "title": one("brief_title"), "conditions": many("condition"), "keywords": many("keyword"),
            "interventions": many("intervention/intervention_name"), "summary": one("brief_summary/textblock"),
            "criteria": one("eligibility/criteria/textblock"), "gender": one("eligibility/gender"),
            "minimum_age": one("eligibility/minimum_age"), "maximum_age": one("eligibility/maximum_age"),
            "healthy_volunteers": one("eligibility/healthy_volunteers"), "study_type": one("study_type")}


def fetch(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    started = time.time()
    with urllib.request.urlopen(urllib.request.Request(url, headers=CLIENT), timeout=120) as reply, open(path + ".part", "wb") as f:
        while True:
            block = reply.read(1 << 20)
            if not block:
                break
            f.write(block)
    os.replace(path + ".part", path)
    print(f"  fetched {os.path.basename(path)}: {os.path.getsize(path):,} bytes in {time.time() - started:.0f} seconds", flush=True)


def rebuild(folder):
    os.makedirs(folder, exist_ok=True)
    for name, url in {**SOURCES, **PARTS}.items():
        fetch(url, os.path.join(folder, name))
    judged = {line.split()[2] for line in open(os.path.join(folder, "qrels2021.txt"), encoding="utf-8") if line.strip()}
    rows, files = {}, 0
    for name in PARTS:
        with zipfile.ZipFile(os.path.join(folder, name)) as part:
            for member in part.namelist():
                if not member.endswith(".xml"):
                    continue
                files += 1
                nct = member.rsplit("/", 1)[-1][:-4]
                if nct in judged and nct not in rows:
                    rows[nct] = trial_from_xml(part.read(member))
                    assert rows[nct]["nct_id"] == nct, member
        print(f"  {name}: {files:,} trials read so far, {len(rows):,} kept", flush=True)
    assert set(rows) == judged, f"{len(judged - set(rows))} judged trials are not in the snapshot"
    with lzma.open(TRIALS, "wt", encoding="utf-8", preset=9) as f:
        for nct in sorted(rows):
            f.write(json.dumps({k: rows[nct][k] for k in FIELDS}, ensure_ascii=False) + "\n")
    for name in SOURCES:
        with open(os.path.join(folder, name), "rb") as src, open(os.path.join(DATA, name), "wb") as dst:
            dst.write(src.read())
    print(f"wrote data/trials.jsonl.xz: {len(rows):,} trials out of {files:,} in the snapshot")


def content_hashes():
    """A fingerprint of what each file says. For the trials it is taken from the text inside, not from the packed file."""
    out = {}
    for name, path in (("topics2021.xml", TOPICS), ("qrels2021.txt", QRELS)):
        with open(path, "rb") as f:
            out[name] = hashlib.sha256(f.read()).hexdigest()
    with lzma.open(TRIALS, "rb") as f:
        out["trials.jsonl (unpacked)"] = hashlib.sha256(f.read()).hexdigest()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", metavar="FOLDER", help="download the source into FOLDER and build the trials file again")
    parser.add_argument("--write-checksums", action="store_true", help="store the fingerprints of the three files")
    args = parser.parse_args()
    if args.rebuild:
        rebuild(args.rebuild)
    hashes = content_hashes()
    if args.write_checksums:
        with open(CHECKSUMS, "w", encoding="utf-8") as f:
            json.dump(hashes, f, indent=1)
    with open(CHECKSUMS, encoding="utf-8") as f:
        stored = json.load(f)
    for name, value in hashes.items():
        print(f"  {name}: {'as stored' if stored.get(name) == value else 'DIFFERS FROM THE STORED FINGERPRINT'}")
    trials, patients, labels = load_trials(), load_patients(), load_labels()
    counts = labels["label"].value_counts()
    print(f"{len(patients)} patients, {len(labels):,} labels ({counts[2]:,} eligible, {counts[1]:,} excluded, {counts[0]:,} not relevant), "
          f"{len(trials):,} trials. Every labelled trial is in the file: {set(labels['nct_id']) == set(trials['nct_id'])}.")


if __name__ == "__main__":
    main()
