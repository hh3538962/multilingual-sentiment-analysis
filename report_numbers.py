"""
Report numbers: facts quoted in the report/README that are not in any other output file.

Run:  python report_numbers.py --pair en_fr      (or --pair ja_ar)
Output: outputs/<pair>/report_numbers.csv   columns: name, value, how_computed

READ-ONLY on the data: it only reads data/<pair>/raw, data/<pair>/clean and outputs/<pair>,
and writes this one new CSV. Nothing is retrained and no other file is changed.
"""
import os

import pandas as pd

from clean_eda import MIN_CHARS, clean_text, rating_to_label
from pairs import get_pair

BINS = [("0-2", 0, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11+", 11, 10**9)]


def words(text):
    return len(str(text).split()) if pd.notna(text) else 0


def en_fr_numbers(P, F, add):
    raw = {l: pd.read_csv(os.path.join(F["raw"], f"reviews_{l}_raw.csv")) for l in P["langs"]}

    # 1. French reviews older than 2026-10-01
    fr = raw["fr"]
    old = pd.to_datetime(fr.review_date) < "2026-10-01"
    add("fr_raw_reviews_older_than_2026-10-01_pct", round(100 * old.mean(), 1),
        f"reviews_fr_raw.csv: {int(old.sum())} of {len(fr)} raw French reviews have review_date before 2026-10-01")

    for l, name in P["langs"].items():
        d = raw[l]
        n_words = d.text.map(words)
        match = d.lang_match.astype(str) == "True"
        # 2. langdetect match rate by review length
        for label, lo, hi in BINS:
            m = n_words.between(lo, hi)
            add(f"{l}_langdetect_match_pct_{label}_words", round(100 * match[m].mean(), 1),
                f"reviews_{l}_raw.csv: share of the {int(m.sum())} raw {name} reviews with {label} words "
                f"(whitespace-separated) whose langdetect result is '{l}'")
        # 3. share of non-matching reviews per star
        for star in range(1, 6):
            s = d.rating == star
            add(f"{l}_langdetect_nonmatch_pct_{star}star", round(100 * (~match[s]).mean(), 1),
                f"reviews_{l}_raw.csv: share of the {int(s.sum())} raw {star}-star {name} reviews whose "
                f"langdetect result is not '{l}'")

    # 4. rows removed by each cleaning rule (from the frozen cleaning log)
    log = pd.read_csv(os.path.join(F["out"], "cleaning_log.csv"), encoding="utf-8-sig")
    for _, r in log[log.step != "raw rows"].iterrows():
        add(f"{r.language}: removed by '{r.step}'", int(r.rows_removed),
            f"cleaning_log.csv (rows_after = {int(r.rows_after)})")


def ja_ar_numbers(P, F, add):
    clean = pd.read_csv(os.path.join(F["clean"], "reviews_clean.csv"))
    # 1. duplicate groups whose surviving copy has a non-majority label.
    # Replay the extension's own steps up to duplicate removal (same functions, same order) to find
    # the groups, then take the label that actually survived from reviews_clean.csv.
    for l, name in P["langs"].items():
        d = pd.read_csv(os.path.join(F["raw"], f"reviews_{l}_raw.csv"))
        d = d[d.text.notna() & (d.text.astype(str).str.strip() != "")]
        d = d[d.rating.between(1, 5)]
        d = d[d.lang_match.astype(str) == "True"].copy()
        d["text_clean"] = d.text.astype(str).map(lambda t: clean_text(t, l))
        d = d[d.text_clean.str.len() >= MIN_CHARS].copy()
        d["label"] = d.rating.astype(int).map(rating_to_label)
        dup = d[d.text_clean.duplicated(keep=False)]
        kept = clean[clean.language == l].set_index("text_clean").label
        n_groups = n_wrong = rows_wrong = 0
        for text, g in dup.groupby("text_clean"):
            if text not in kept.index:
                continue                       # kept copy removed later ("no tokens left")
            n_groups += 1
            counts = g.label.value_counts()
            if counts.get(kept[text], 0) < counts.max():
                n_wrong += 1
                rows_wrong += len(g)
        add(f"{l}_duplicate_groups", n_groups,
            f"{name}: groups of identical cleaned texts (before duplicate removal) whose kept copy is in "
            f"reviews_clean.csv")
        add(f"{l}_duplicate_groups_kept_nonmajority_label", n_wrong,
            f"{name}: of those groups, how many kept a label with fewer copies than the group's most common "
            f"label (ties not counted); these groups cover {rows_wrong} raw reviews")

    # 2. test reviews whose tokens match a training review
    sp = pd.read_csv(os.path.join(F["clean"], "reviews_split.csv"))
    sp["text_tok"] = sp.text_tok.fillna("")
    tr, te = sp[sp.split == "train"], sp[sp.split == "test"]
    match = te.text_tok.isin(set(tr.text_tok))
    add("test_reviews_matching_a_training_review", int(match.sum()),
        f"reviews_split.csv: test reviews whose token text (text_tok) also occurs in the training split, "
        f"out of {len(te)} test reviews")
    for l, name in P["langs"].items():
        add(f"{l}_test_reviews_matching_a_training_review", int(match[te.language == l].sum()),
            f"same, {name} test reviews only")


def main():
    pair, P, F = get_pair("Numbers for the report that are not in other output files")
    rows = []
    add = lambda name, value, how: rows.append({"name": name, "value": value, "how_computed": how})
    if pair == "en_fr":
        en_fr_numbers(P, F, add)
    else:
        ja_ar_numbers(P, F, add)
    out = os.path.join(F["out"], "report_numbers.csv")
    # dtype=object keeps counts as whole numbers (239, not 239.0) next to percentages (21.6)
    pd.DataFrame(rows, dtype=object).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"saved {len(rows)} numbers to {out}")


if __name__ == "__main__":
    main()
