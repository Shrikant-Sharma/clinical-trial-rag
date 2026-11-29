"""Step 1. Age and sex for each of the 75 patients, read from the note by rules.

    python matching/01_patients.py            check the rules against the stored table
    python matching/01_patients.py --write    write data/patients.csv again from the rules

The benchmark gives each patient as free text. The groups in step 4 and the age and sex rule in step 2 need an age
and a sex, so they are taken from the note: the first age it states, and the first word (or letter, or pronoun)
that says male or female. data/patients.csv is the stored result. Every line of it was read against its note
once, and it should be read again by whoever runs this: it takes ten minutes, and everything after depends on it.
"""
import argparse

import pandas as pd

from matchlib import PATIENTS, age_band, load_patients, patient_age_sex, settings


def build():
    bands = settings()["age_bands"]
    rows = []
    for patient in load_patients().itertuples():
        age, sex, how = patient_age_sex(patient.note)
        rows.append({"topic": patient.topic, "age_years": None if age is None else round(age, 4), "sex": sex, "age_band": age_band(age, bands),
                     "sex_found_by": how, "note_opening": patient.note[:80]})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="write data/patients.csv again from the rules")
    args = parser.parse_args()
    table = build()
    if args.write:
        table.to_csv(PATIENTS, index=False)
        print("wrote data/patients.csv")
    else:
        stored = pd.read_csv(PATIENTS)
        same = (stored[["topic", "sex", "age_band"]].equals(table[["topic", "sex", "age_band"]])
                and (stored["age_years"] - table["age_years"]).abs().max() < 1e-3)
        print("the rules give the stored table" if same else "THE RULES AND THE STORED TABLE DIFFER: read both against the notes")
    print(f"{len(table)} patients, {int(table['age_years'].isna().sum())} without an age, {int(table['sex'].isna().sum())} without a sex")
    print(table.groupby("sex").size().to_string(), table.groupby("age_band").size().to_string(), sep="\n")
    careful = table[table["sex_found_by"] != "a word in the opening"]
    print(f"\n{len(careful)} where the sex came from a letter or from pronouns. Read these first:")
    print(careful[["topic", "age_years", "sex", "sex_found_by", "note_opening"]].to_string(index=False))


if __name__ == "__main__":
    main()
