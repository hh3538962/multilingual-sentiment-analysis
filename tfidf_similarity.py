"""
Step 3: TF-IDF + cosine-similarity analysis (10 marks in the rubric).

Run:  python tfidf_similarity.py --pair ja_ar        (or --pair en_fr)
Input : data/<pair>/clean/reviews_clean.csv   (from clean_eda.py)
Output (all in outputs/<pair>/):
        tfidf_top_terms_<lang>.csv        top TF-IDF terms overall + per sentiment class
        similarity_centroids_<lang>.csv   cosine similarity between class centroids
        similarity_queries.csv            a query review and its most similar reviews
        similarity_summary.csv            average pairwise cosine per language
        figures/centroid_similarity.png

Note: this script is for ANALYSIS. The vectorizer used for the models is fitted on the
training split only (train_models.py), so there is no leakage into the evaluation.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from pairs import get_pair

LABELS = ["negative", "neutral", "positive"]
SEED = 42


def make_vec():
    # text_tok is already tokenised and space-separated
    return TfidfVectorizer(token_pattern=r"(?u)\S+", lowercase=False, ngram_range=(1, 2),
                           min_df=3, sublinear_tf=True)


def main():
    pair, P, F = get_pair("Step 3: TF-IDF + cosine similarity")
    LANGS = P["langs"]
    CLEAN = os.path.join(F["clean"], "reviews_clean.csv")
    OUT, FIG = F["out"], F["fig"]
    os.makedirs(FIG, exist_ok=True)
    df = pd.read_csv(CLEAN)
    rng = np.random.RandomState(SEED)
    sim_rows, summary_rows = [], []
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    for ax, (lang, name) in zip(axes, LANGS.items()):
        d = df[df.language == lang].reset_index(drop=True)
        vec = make_vec()
        X = vec.fit_transform(d.text_tok)
        terms = np.array(vec.get_feature_names_out())

        # ---- top TF-IDF terms (mean TF-IDF weight), overall and per class
        def top(mask, k=25):
            m = np.asarray(X[mask].mean(axis=0)).ravel()
            idx = m.argsort()[::-1][:k]
            return terms[idx], m[idx]

        rows = []
        t, w = top(np.ones(len(d), bool))
        rows += [("overall", a, round(float(b), 5)) for a, b in zip(t, w)]
        for lab in LABELS:
            t, w = top((d.label == lab).values)
            rows += [(lab, a, round(float(b), 5)) for a, b in zip(t, w)]
        pd.DataFrame(rows, columns=["group", "term", "mean_tfidf"]).to_csv(
            os.path.join(OUT, f"tfidf_top_terms_{lang}.csv"), index=False, encoding="utf-8-sig")

        # ---- cosine similarity between class centroids
        cents = np.vstack([np.asarray(X[(d.label == lab).values].mean(axis=0)) for lab in LABELS])
        cs = cosine_similarity(cents)
        pd.DataFrame(cs, index=LABELS, columns=LABELS).round(3).to_csv(
            os.path.join(OUT, f"similarity_centroids_{lang}.csv"), encoding="utf-8-sig")
        im = ax.imshow(cs, vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(3)); ax.set_xticklabels(LABELS, rotation=30)
        ax.set_yticks(range(3)); ax.set_yticklabels(LABELS)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cs[i, j]:.2f}", ha="center", va="center",
                        color="white" if cs[i, j] < 0.6 else "black")
        ax.set_title(f"{name}: class-centroid cosine")

        # ---- document similarity: query review -> most similar reviews
        cand = np.where(d.n_tokens.values >= min(8, int(d.n_tokens.median())))[0]
        for q in rng.choice(cand, size=3, replace=False):
            sims = cosine_similarity(X[q], X).ravel()
            sims[q] = -1
            for rank, j in enumerate(sims.argsort()[::-1][:3], 1):
                sim_rows.append({"language": name, "query_id": int(q),
                                 "query_text": d.text_raw[q], "query_label": d.label[q],
                                 "rank": rank, "match_text": d.text_raw[j],
                                 "match_label": d.label[j], "cosine": round(float(sims[j]), 3)})

        # ---- average pairwise cosine on a random sample (vocabulary homogeneity)
        s = rng.choice(len(d), size=min(800, len(d)), replace=False)
        S = cosine_similarity(X[s])
        avg = (S.sum() - len(s)) / (len(s) * (len(s) - 1))
        summary_rows.append({"language": name, "vocab_size": len(terms),
                             "avg_pairwise_cosine": round(float(avg), 4)})

    fig.colorbar(im, ax=axes, shrink=0.8)
    plt.savefig(os.path.join(FIG, "centroid_similarity.png"), dpi=150, bbox_inches="tight")
    plt.close()
    pd.DataFrame(sim_rows).to_csv(os.path.join(OUT, "similarity_queries.csv"),
                                  index=False, encoding="utf-8-sig")
    summ = pd.DataFrame(summary_rows)
    summ.to_csv(os.path.join(OUT, "similarity_summary.csv"), index=False, encoding="utf-8-sig")
    print(summ.to_string(index=False))
    print(f"\nSaved TF-IDF + similarity outputs to {OUT}\\")


if __name__ == "__main__":
    main()
