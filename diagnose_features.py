"""
Diagnostic: where is the model losing points, and do character n-grams help?

Run:  python diagnose_features.py --pair ja_ar   (or --pair en_fr; after train_models.py; ~1-3 minutes)
Input : data/<pair>/clean/reviews_split.csv   (same train/val/test split as train_models.py)
Output: outputs/<pair>/diagnostic_per_class.csv   per-class precision/recall/F1 (word TF-IDF + LR)
        outputs/<pair>/diagnostic_features.csv    word vs char vs word+char, 3-class and binary
Hyperparameter C is picked on VALIDATION; test is reported once per row.
"""
import os

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.svm import LinearSVC

from pairs import get_pair

LABELS = ["negative", "neutral", "positive"]


def vec_word():
    return TfidfVectorizer(token_pattern=r"(?u)\S+", lowercase=False, ngram_range=(1, 2),
                           min_df=2, max_features=30000, sublinear_tf=True)


def vec_char():
    return TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=3,
                           max_features=100000, sublinear_tf=True)


def features(tr, others, kind):
    parts_tr, parts_o = [], [[] for _ in others]
    if kind in ("word", "word+char"):
        v = vec_word().fit(tr.text_tok)
        parts_tr.append(v.transform(tr.text_tok))
        for i, o in enumerate(others):
            parts_o[i].append(v.transform(o.text_tok))
    if kind in ("char", "word+char"):
        v = vec_char().fit(tr.text_clean)
        parts_tr.append(v.transform(tr.text_clean))
        for i, o in enumerate(others):
            parts_o[i].append(v.transform(o.text_clean))
    f = lambda ps: ps[0] if len(ps) == 1 else hstack(ps).tocsr()
    return f(parts_tr), [f(p) for p in parts_o]


def run(sub, tag, rows):
    tr, va, te = (sub[sub.split == s] for s in ("train", "val", "test"))
    for kind in ("word", "char", "word+char"):
        Xtr, (Xva, Xte) = features(tr, [va, te], kind)
        for mname, make, grid in [
            ("Logistic Regression", lambda c: LogisticRegression(C=c, max_iter=2000, class_weight="balanced"),
             (0.5, 1, 5)),
            ("Linear SVM", lambda c: LinearSVC(C=c, class_weight="balanced"), (0.05, 0.1, 0.5)),
        ]:
            best = max(((f1_score(va.label, make(c).fit(Xtr, tr.label).predict(Xva), average="macro"), c)
                        for c in grid))
            m = make(best[1]).fit(Xtr, tr.label)
            rows.append({"task": tag, "features": kind, "model": mname, "C": best[1],
                         "val_macro_f1": round(best[0], 4),
                         "test_macro_f1": round(f1_score(te.label, m.predict(Xte), average="macro"), 4),
                         "n_test": len(te)})
            print(rows[-1])


def main():
    pair, P, F = get_pair("Diagnostic: per-class F1, word vs char n-grams")
    df = pd.read_csv(os.path.join(F["clean"], "reviews_split.csv"))
    df["text_clean"] = df.text_clean.fillna("")
    OUT = F["out"]
    os.makedirs(OUT, exist_ok=True)
    tr, te = df[df.split == "train"], df[df.split == "test"]
    Xtr, (Xte,) = features(tr, [te], "word")
    m = LogisticRegression(C=1, max_iter=2000, class_weight="balanced").fit(Xtr, tr.label)
    p = m.predict(Xte)
    pr, rc, f1, sup = precision_recall_fscore_support(te.label, p, labels=LABELS, zero_division=0)
    pd.DataFrame({"class": LABELS, "precision": pr, "recall": rc, "f1": f1, "support": sup}) \
        .round(4).to_csv(os.path.join(OUT, "diagnostic_per_class.csv"), index=False)
    print("\nPer-class (word TF-IDF + LR, test):")
    print(pd.read_csv(os.path.join(OUT, "diagnostic_per_class.csv")).to_string(index=False))

    rows = []
    print("\n--- 3-class ---")
    run(df, "3-class (neg/neu/pos)", rows)
    print("\n--- binary: neutral removed ---")
    run(df[df.label != "neutral"], "binary (neg/pos, neutral removed)", rows)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "diagnostic_features.csv"), index=False)
    print("\n=== SUMMARY ===")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
