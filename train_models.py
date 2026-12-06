"""
Step 4: four sentiment models, evaluation, multilingual strategy comparison (25 marks).

Run:  python train_models.py --pair ja_ar   (or --pair en_fr; Random Forest takes a few minutes)
Input : data/<pair>/clean/reviews_clean.csv
Output: models/<pair>/vectorizer.joblib, <model>.joblib, meta.json   -> used by the app
        data/<pair>/clean/reviews_split.csv       rows with train/val/test assignment
        and in outputs/<pair>/:
        model_results.csv                 overall test metrics (the report table)
        model_results_by_language.csv     language-wise test metrics
        best_hyperparameters.csv          chosen on the VALIDATION set
        strategy_comparison.csv           joint vs separate vs cross-lingual
        confusion_<model>.csv + figures/confusion_matrices.png
        error_examples.csv                surprising predictions for the report

Protocol (explain in report/viva):
  * 70/15/15 train/validation/test split, stratified by language+label, seed 42.
  * TF-IDF is fitted on the TRAIN split only -> no leakage into val/test.
  * Hyperparameters are chosen on validation macro-F1; the test set is touched once.
  * The model integrated in the app is the one with the best VALIDATION macro-F1.
  * Imbalance: class_weight='balanced' (LR, SVM, RF); Naive Bayes cannot weight classes.
"""
import hashlib
import json
import os
import re
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from pairs import get_pair

SEED = 42
LABELS = ["negative", "neutral", "positive"]

MODEL_GRIDS = {
    "Multinomial Naive Bayes": (lambda p: MultinomialNB(**p), [{"alpha": a} for a in (0.1, 0.5, 1.0)]),
    "Logistic Regression": (lambda p: LogisticRegression(max_iter=2000, class_weight="balanced", **p),
                            [{"C": c} for c in (0.5, 1.0, 5.0)]),
    "Linear SVM": (lambda p: LinearSVC(class_weight="balanced", **p), [{"C": c} for c in (0.05, 0.1, 0.5)]),
    "Random Forest": (lambda p: RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                                       n_jobs=-1, random_state=SEED, **p),
                      [{"min_samples_leaf": l} for l in (1, 3)]),
}
FILE_NAMES = {"Multinomial Naive Bayes": "nb", "Logistic Regression": "lr",
              "Linear SVM": "svm", "Random Forest": "rf"}


def make_vec(max_features=30000):
    return TfidfVectorizer(token_pattern=r"(?u)\S+", lowercase=False, ngram_range=(1, 2),
                           min_df=2, max_features=max_features, sublinear_tf=True)


# ---- personal-data screen for the error examples (English/French). These rows are shown in the
# report and the dashboard, so reviews with names, addresses, postcodes, phone numbers, e-mails or
# @usernames are skipped. The regex catches the obvious cases; rows found by reading are listed
# (as hashes only, never the text) in data/<pair>/pii_exclude.txt.
PII_RE = re.compile(
    r"[\w.+-]+@[\w-]+\.\w+"                                   # e-mail
    r"|(?<!\w)@\w{3,}"                                        # @username
    r"|\+?\d[\d .-]{7,}\d"                                    # phone number
    r"|\b\d{5}(?:-\d{4})?\b"                                  # French / US postcode
    r"|\b\d+,?\s+(?:rue|avenue|bd|boulevard|chemin|allée|street|st|road|rd|ave|lane)\b"  # address
    r"|\b(?:monsieur|madame|mademoiselle|mme|mlle|mr|mrs|ms|miss)\.?\s+[A-Z][a-z]+"      # title + name
    r"|\b(?:my name is|je m'appelle|je m’appelle|je suis monsieur|je suis madame)\b",
    re.IGNORECASE)


def looks_personal(text):
    return bool(PII_RE.search(str(text)))


def text_hash(text):
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16]


def load_pii_exclude(pair):
    path = os.path.join("data", pair, "pii_exclude.txt")
    if not os.path.exists(path):
        return set()
    return {line.split("#")[0].strip() for line in open(path, encoding="utf-8") if line.split("#")[0].strip()}


def metrics(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=LABELS, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y, p), "macro_precision": pr, "macro_recall": rc, "macro_f1": f1}


def main():
    pair, P, F = get_pair("Step 4: train and evaluate the four models")
    LANGS = P["langs"]
    CLEAN = os.path.join(F["clean"], "reviews_clean.csv")
    SPLIT = os.path.join(F["clean"], "reviews_split.csv")
    OUT, FIG, MODELS = F["out"], F["fig"], F["models"]
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(MODELS, exist_ok=True)
    df = pd.read_csv(CLEAN)
    key = df.language + "_" + df.label
    tr, tmp = train_test_split(df.index, test_size=0.30, stratify=key, random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.50, stratify=key[tmp], random_state=SEED)
    df["split"] = "train"
    df.loc[va, "split"] = "val"
    df.loc[te, "split"] = "test"
    df.to_csv(SPLIT, index=False, encoding="utf-8-sig")
    D = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    print({s: len(d) for s, d in D.items()})

    # ------------------------------------------------ joint TF-IDF (fit on train only)
    vec = make_vec()
    Xtr = vec.fit_transform(D["train"].text_tok)
    Xva, Xte = vec.transform(D["val"].text_tok), vec.transform(D["test"].text_tok)
    ytr, yva, yte = D["train"].label, D["val"].label, D["test"].label

    results, by_lang, hp_rows, preds, fitted = [], [], [], {}, {}
    for name, (make, grid) in MODEL_GRIDS.items():
        t0 = time.time()
        best = None
        for params in grid:
            m = make(params).fit(Xtr, ytr)
            f1 = metrics(yva, m.predict(Xva))["macro_f1"]
            print(f"  {name} {params}: val macro-F1 = {f1:.4f}")
            if best is None or f1 > best[0]:
                best = (f1, params, m)
        val_f1, params, model = best
        p = model.predict(Xte)
        preds[name], fitted[name] = p, model
        results.append({"model": name, **metrics(yte, p), "val_macro_f1": val_f1})
        hp_rows.append({"model": name, "best_params": json.dumps(params), "val_macro_f1": round(val_f1, 4)})
        for lang, lname in LANGS.items():
            mk = (D["test"].language == lang).values
            by_lang.append({"model": name, "language": lname, "n_test": int(mk.sum()),
                            **metrics(yte[mk], p[mk])})
        joblib.dump(model, os.path.join(MODELS, FILE_NAMES[name] + ".joblib"))
        print(f"==> {name} done in {time.time() - t0:.0f}s")
    joblib.dump(vec, os.path.join(MODELS, "vectorizer.joblib"))

    res = pd.DataFrame(results).round(4)
    res.to_csv(os.path.join(OUT, "model_results.csv"), index=False)
    pd.DataFrame(by_lang).round(4).to_csv(os.path.join(OUT, "model_results_by_language.csv"), index=False)
    pd.DataFrame(hp_rows).to_csv(os.path.join(OUT, "best_hyperparameters.csv"), index=False)

    # ------------------------------------------------ confusion matrices
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for ax, name in zip(axes.ravel(), MODEL_GRIDS):
        cm = confusion_matrix(yte, preds[name], labels=LABELS)
        pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(
            os.path.join(OUT, f"confusion_{FILE_NAMES[name]}.csv"))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(3)); ax.set_xticklabels(LABELS, rotation=30)
        ax.set_yticks(range(3)); ax.set_yticklabels(LABELS)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(name)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "confusion_matrices.png"), dpi=150)
    plt.close()

    # ------------------------------------------------ multilingual strategy comparison
    best_params = {r["model"]: json.loads(r["best_params"]) for r in hp_rows}
    strat = []
    for name, (make, _) in MODEL_GRIDS.items():
        for lang, lname in LANGS.items():
            trm = (D["train"].language == lang).values
            tem = (D["test"].language == lang).values
            joint_f1 = metrics(yte[tem], preds[name][tem])["macro_f1"]
            v = make_vec()
            Xl = v.fit_transform(D["train"].text_tok[trm])
            m = make(best_params[name]).fit(Xl, ytr[trm])
            sep_f1 = metrics(yte[tem], m.predict(v.transform(D["test"].text_tok[tem])))["macro_f1"]
            other = [l for l in LANGS if l != lang][0]  # the other language of the pair
            tom = (D["test"].language == other).values
            cross_f1 = metrics(yte[tom], m.predict(v.transform(D["test"].text_tok[tom])))["macro_f1"]
            vocab_o = set(make_vec().fit(D["train"].text_tok[(D["train"].language == other).values]).vocabulary_)
            overlap = len(vocab_o & set(v.vocabulary_)) / max(1, len(vocab_o))
            strat.append({"model": name, "evaluated_on": lname,
                          "joint_macro_f1": round(joint_f1, 4),
                          "separate_macro_f1": round(sep_f1, 4),
                          "cross_lingual_direction": f"trained on {LANGS[lang]} -> tested on {LANGS[other]}",
                          "cross_lingual_macro_f1": round(cross_f1, 4),
                          "vocab_overlap_with_other_language": round(overlap, 4)})
    pd.DataFrame(strat).to_csv(os.path.join(OUT, "strategy_comparison.csv"), index=False)

    # ------------------------------------------------ pick model + error analysis
    chosen = max(results, key=lambda r: r["val_macro_f1"])["model"]
    p = preds[chosen]
    ex = D["test"].assign(pred=p)
    wrong = ex[(ex.pred != ex.label) & ((ex.pred == "negative") & (ex.label == "positive")
                                        | (ex.pred == "positive") & (ex.label == "negative"))]
    exclude = load_pii_exclude(pair)
    picks = []
    for l in LANGS:
        w = wrong[wrong.language == l]
        if l in ("en", "fr"):
            # Personal-data screen: go through the flips in a fixed random order and skip any review
            # that matches the regex or whose hash is on the exclusion list (reviewed by hand).
            order = w.sample(frac=1, random_state=SEED)
            bad = order.text_raw.map(lambda t: looks_personal(t) or text_hash(t) in exclude)
            clean = order[~bad].head(10)
            last = order.index.get_loc(clean.index[-1]) if len(clean) else len(order) - 1
            print(f"  {LANGS[l]} error sample: skipped {int(bad.iloc[:last + 1].sum())} row(s) for personal data")
            picks.append(clean)
        else:
            # Japanese / Arabic: unchanged
            picks.append(w.sample(min(10, len(w)), random_state=SEED))  # random across all apps
    pick = pd.concat(picks)
    pick[["language", "app_id", "text_raw", "rating", "label", "pred"]].to_csv(
        os.path.join(OUT, "error_examples.csv"), index=False, encoding="utf-8-sig")

    meta = {"labels": LABELS, "chosen_model": chosen, "chosen_by": "best validation macro-F1",
            "files": FILE_NAMES, "test_results": res.to_dict(orient="records"),
            "split_sizes": {s: len(d) for s, d in D.items()}}
    json.dump(meta, open(os.path.join(MODELS, "meta.json"), "w"), indent=2)

    print("\n=== TEST RESULTS (overall) ===")
    print(res.to_string(index=False))
    print("\n=== language-wise macro-F1 ===")
    print(pd.DataFrame(by_lang).pivot(index="model", columns="language", values="macro_f1").round(4))
    print("\n=== joint vs separate vs cross-lingual ===")
    print(pd.DataFrame(strat).to_string(index=False))
    print(f"\nChosen for app (best validation macro-F1): {chosen}")


if __name__ == "__main__":
    main()
