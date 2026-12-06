# Multilingual Sentiment Analysis of App Reviews

Sentiment analysis (negative / neutral / positive) of Google Play reviews in **English, French, Japanese and Arabic**, with four classic machine-learning models and an **offline PyQt6 desktop dashboard**.
Data and Text Mining course project, FAST-NUCES Chiniot-Faisalabad. Authors: **Muhammad Hassan** and **Salman**.

![Analyze page](screenshots/app_v3/1_analyze.png)

## What it does

- Collects reviews of the same 10 popular apps from the Google Play store in four languages.
- Cleans and explores the text, then builds TF-IDF features and compares classes and languages with cosine similarity.
- Trains and compares four models per language pair: **English + French** (the course's main pair) and **Japanese + Arabic** (an extension). The two pairs have separate data, models and results.
- Shows everything in a desktop dashboard that runs fully offline: type any review, the language is detected automatically, and all four models give their prediction.

| Dataset | Text analytics |
|---|---|
| ![Dataset page](screenshots/app_v3/2_dataset.png) | ![Text analytics page](screenshots/app_v3/3_text_analytics.png) |

![Interpretation page](screenshots/app_v3/5_interpretation.png)

## Methods

- **Labels** from the star rating: 1-2 stars negative, 3 neutral, 4-5 positive.
- **Cleaning** per language: Unicode normalisation, lowercasing, removal of links, emoji and punctuation, small stopword lists that never drop negations. Japanese is tokenised with fugashi/MeCab; Arabic is normalised (diacritics, alef/ya forms). Duplicates are removed.
- **Features:** one word TF-IDF (single words and word pairs) per language pair, fitted on the training set only.
- **Models:** Multinomial Naive Bayes, Logistic Regression, Linear SVM, Random Forest.
- **Evaluation:** 70 / 15 / 15 train / validation / test split, stratified by language and label (seed 42). Hyperparameters are chosen on validation macro-F1 and the test set is used once.
- **Multilingual strategy:** one joint model vs separate per-language models, and a **cross-lingual test** (train on one language, test on the other).

## Results

Test-set macro-F1 (from `outputs/<pair>/model_results.csv`). ★ = model used by the dashboard, chosen on validation score.

| Model | English + French (2,210 test reviews) | Japanese + Arabic (2,148 test reviews) |
|---|---|---|
| Multinomial Naive Bayes | 0.4766 | 0.4859 |
| Logistic Regression | 0.5320 | 0.5190 ★ |
| Linear SVM | 0.5221 ★ | 0.5164 |
| Random Forest | 0.5052 | 0.5028 |

Cross-lingual macro-F1, range over the four models (from `outputs/<pair>/strategy_comparison.csv`):

| Direction | Macro-F1 | Shared vocabulary |
|---|---|---|
| English → French | 0.2360 – 0.3994 | 5.7% |
| French → English | 0.2274 – 0.4360 | 5.3% |
| Japanese → Arabic | 0.1569 – 0.2162 | 0.2% |
| Arabic → Japanese | 0.1811 – 0.2151 | 0.1% |

In short: the scores are modest, the neutral class is the hardest, a joint model does about as well as separate per-language models, and bag-of-words models transfer poorly between languages, especially between Japanese and Arabic, which share almost no words.

## How to run

Requires Python 3.11 (tested on Windows).

```
pip install -r requirements.txt
```

Then double-click `run_app.bat`, or run `python app.py`. Versions in `requirements.txt` are pinned because saved scikit-learn models may not load in other versions.

The dashboard needs the dataset and trained models, which are not in this repository (see below). Recreate them by running the pipeline from the project folder, for each pair (`--pair en_fr` or `--pair ja_ar`):

```
python collect_reviews.py --pair en_fr --lang both
python clean_eda.py --pair en_fr
python tfidf_similarity.py --pair en_fr
python train_models.py --pair en_fr
python app.py
```

Optional diagnostics: `diagnose_features.py` and `error_analysis.py` (same `--pair` argument). Newly collected reviews will differ from ours, so the numbers will not match exactly.

## Data

The reviews were collected from public Google Play pages with the `google-play-scraper` library, for coursework only. The sources, dates and counts are listed in `data/<pair>/raw/collection_log.csv`.

**The dataset and the trained models are not included.** Review text is third-party content and can contain personal details, so it is not published; nor are files that quote individual reviews. The scripts above recreate everything. Usernames and user ids were never stored.

## License

Copyright © 2026 Muhammad Hassan and Salman. All rights reserved. The code is shared for educational viewing only; please ask before reusing it.
