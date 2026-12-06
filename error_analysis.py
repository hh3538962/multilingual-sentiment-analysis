"""
Optional step 7: explain the wrong predictions in outputs/<pair>/error_examples.csv.

Run:  python error_analysis.py --pair ja_ar      (or --pair en_fr; after train_models.py)
Output: outputs/<pair>/error_explained.csv

For every wrong test-set example picked by train_models.py, this script repeats what the
dashboard's "Why?" table does:
  1. clean + tokenise the raw review text (same functions as training and the app),
  2. turn the tokens into a TF-IDF vector with the saved vectoriser,
  3. ask all four saved models for their prediction,
  4. list the words that pushed the integrated model (Logistic Regression) towards its
     prediction, and the words that pushed towards the true label.
     contribution of a word = its TF-IDF value x the model's weight for that class.

Nothing is retrained and no metric is recomputed; it only reads saved files.
"""
import json
import os

import joblib
import pandas as pd

from clean_eda import clean_text, tokenise
from pairs import get_pair

TOP_N = 5  # how many words to list per explanation


def top_words(x, model, terms, cls, n=TOP_N):
    """Words in this review with the largest positive contribution towards class `cls`."""
    c = list(model.classes_).index(cls)
    idx = x.nonzero()[1]
    contrib = [(terms[i], x[0, i] * model.coef_[c, i]) for i in idx]
    contrib = sorted(contrib, key=lambda t: -t[1])[:n]
    return "; ".join(f"{w} ({v:+.2f})" for w, v in contrib if v > 0) or "(none)"


def main():
    pair, P, F = get_pair("Explain the wrong predictions in error_examples.csv")
    OUT, MODELS = F["out"], F["models"]
    meta = json.load(open(os.path.join(MODELS, "meta.json")))
    vec = joblib.load(os.path.join(MODELS, "vectorizer.joblib"))
    models = {name: joblib.load(os.path.join(MODELS, f + ".joblib")) for name, f in meta["files"].items()}
    lr = models["Logistic Regression"]
    # Explain with the integrated (chosen) model, like the dashboard's "Why?" table.
    # Random Forest has no per-class word weights, so LR is used for it instead.
    chosen = meta["chosen_model"]
    expl = models[chosen] if hasattr(models[chosen], "coef_") else lr
    expl_file = meta["files"][chosen] if expl is models[chosen] else "lr"
    terms = vec.get_feature_names_out()

    errors = pd.read_csv(os.path.join(OUT, "error_examples.csv"))
    rows = []
    for _, r in errors.iterrows():
        tokens = tokenise(clean_text(r.text_raw, r.language), r.language)
        x = vec.transform([" ".join(tokens)])
        row = {"language": r.language, "app_id": r.app_id, "text_raw": r.text_raw,
               "rating": r.rating, "true_label": r.label, "pred_in_csv": r.pred,
               "tokens": " ".join(tokens),
               "tokens_unknown_to_model": " ".join(t for t in tokens if t not in vec.vocabulary_)}
        for name, m in models.items():
            row["pred_" + meta["files"][name]] = m.predict(x)[0]
        row["lr_confidence"] = round(float(lr.predict_proba(x).max()), 3)
        if not hasattr(expl, "predict_proba"):
            # e.g. Linear SVM: no probability; its decision score for the predicted class instead
            # (higher = more confident; around 0 = close to the boundary)
            row[f"{expl_file}_decision_score"] = round(float(expl.decision_function(x).max()), 3)
        row["why_predicted"] = top_words(x, expl, terms, row["pred_" + expl_file])
        row["words_for_true_label"] = top_words(x, expl, terms, r.label)
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "error_explained.csv"), index=False, encoding="utf-8-sig")
    print(f"saved {len(out)} rows to {os.path.join(OUT, 'error_explained.csv')}")
    print(f"explained with: {chosen if expl is models[chosen] else 'Logistic Regression'}")
    print(f"{chosen} prediction matches error_examples.csv:",
          (out["pred_" + meta["files"][chosen]] == out.pred_in_csv).all())


if __name__ == "__main__":
    main()
