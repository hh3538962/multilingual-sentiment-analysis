"""
Step 2: cleaning + exploratory analysis (EDA) for one language pair of Play Store reviews.

Run:  python clean_eda.py --pair ja_ar        (or --pair en_fr)
Input : data/<pair>/raw/reviews_<lang>_raw.csv for both languages of the pair
Output: data/<pair>/clean/reviews_clean.csv   -> cleaned-data file for submission
        outputs/<pair>/cleaning_log.csv       -> rows removed per reason (for report)
        outputs/<pair>/eda_summary.csv        -> counts, label distribution, lengths
        outputs/<pair>/top_terms_<lang>.csv   -> most frequent terms per language
        outputs/<pair>/cleaning_log_by_star.csv -> the same, split by star rating (checks for label bias)
        outputs/<pair>/figures/*.png          -> charts for report

Design decisions (explain these in the report / viva):
  * Label rule: rating 1-2 -> negative, 3 -> neutral, 4-5 -> positive.
  * Language filter:
      Japanese/Arabic: rows whose langdetect result differs from the requested language are removed.
      English/French: (1) mostly non-Latin text is removed; (2) reviews with 6+ words must be
      detected as the requested language; (3) shorter Latin-script reviews are kept, because
      langdetect is unreliable on 1-5 words ("good" -> Somali) and dropping them removed far
      more 5-star than 1-star reviews.
  * NFKC normalisation (full-width -> normal forms, important for Japanese).
  * Arabic: remove diacritics + tatweel, unify alef/ya forms.
  * English/French: curly apostrophes -> straight, letters repeated 3+ times -> 2, no stemming.
    English: n't -> "not" (can't -> can not, won't -> will not).
    French: accents kept; elisions l' d' j' c' qu' s' m' t' split off and dropped as stopwords;
    n' -> "ne" (so "n'est pas" keeps both negation words).
  * Negations are PRESERVED: they are never treated as stopwords
    (Arabic: لا لم لن ما ليس غير ...; Japanese: ない ず ぬ ...;
     English: not no never nor cannot without but; French: ne pas jamais rien plus aucun sans non).
  * Japanese is tokenised with fugashi (MeCab); fallback = character bigrams.
    Arabic, English and French are tokenised on whitespace after cleaning.
"""
import os
import re
import unicodedata
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pairs import get_pair

MIN_CHARS = 3  # drop reviews shorter than this after cleaning

# ---------------------------------------------------------------- tokenisers
try:
    import fugashi
    _TAGGER = fugashi.Tagger()
    JA_MODE = "fugashi"
except Exception as e:  # pragma: no cover
    _TAGGER = None
    JA_MODE = "char-bigram"
    print(f"[warn] fugashi unavailable ({e}); using character bigrams for Japanese.")

JA_KEEP_POS = {"名詞", "動詞", "形容詞", "形状詞", "副詞", "感動詞"}
JA_KEEP_NEG = {"ない", "なかっ", "ず", "ぬ"}  # negation auxiliaries must survive
JA_NEG_LEMMAS = {"ない", "ず"}              # also catches ん (分からん) and ません; NOT the nominaliser ん (行くんです)

AR_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
AR_STOP_RAW = ("في من على الى إلى عن أن ان إن هذا هذه ذلك تلك هو هي هم و يا كل مع قد كان "
               "كانت او أو ثم هنا هناك التي الذي الذين اللي ده دي").split()
# NOTE: negations (لا لم لن ما ليس غير) are intentionally NOT stopwords.


def ar_normalise(t):
    t = AR_DIACRITICS.sub("", t)
    t = t.replace("ـ", "")                       # tatweel
    t = re.sub("[أإآ]", "ا", t)
    t = t.replace("ى", "ي")
    return t


AR_STOP = {ar_normalise(w) for w in AR_STOP_RAW}

# English / French: small stoplists. Negation words (and "but"/"mais") are kept on purpose.
EN_NEG_KEEP = {"not", "no", "never", "nor", "cannot", "without", "but"}
EN_STOP = set("""a an the and or of to in on at for with by from as is are was were be been being am
it its this that these those i me my we us our you your he him his she her they them their
do does did have has had will would can could should shall may might must just also
there here than then if s m re ve ll d""".split())
FR_NEG_KEEP = {"ne", "pas", "jamais", "rien", "plus", "aucun", "sans", "non"}
FR_STOP = set("""le la les un une des du de d l j c qu s m t lorsqu puisqu quelqu quoiqu jusqu
et ou en dans sur pour par avec au aux
ce cet cette ces il elle ils elles on je tu nous vous me te se mon ma mes ton ta tes son sa ses
leur leurs que qui quoi est sont été être ai as avons avez ont y à ça cela""".split())
assert not (EN_STOP & EN_NEG_KEEP) and not (FR_STOP & FR_NEG_KEEP), "a negation word is in a stoplist"

URL_RE = re.compile(r"https?://\S+|www\.\S+")
HTML_RE = re.compile(r"<[^>]+>")
REPEAT_RE = re.compile(r"(.)\1{3,}")                  # soooooo -> sooo   (Japanese/Arabic)
LETTER_REPEAT_RE = re.compile(r"([^\W\d_])\1{2,}")     # goooood -> good   (English/French: letters only)
CURLY_APOS_RE = re.compile(r"[’‘ʼ`´]")                 # curly / odd apostrophes -> '
# l'appli -> l appli, lorsqu'on -> lorsqu on  (the elided word is then dropped as a stopword)
FR_ELISION_RE = re.compile(r"\b(lorsqu|puisqu|quelqu|quoiqu|jusqu|qu|l|d|j|c|s|m|t)'")
FR_NE_RE = re.compile(r"\bn'")                         # n'est -> ne est


def clean_latin(text, lang):
    """Cleaning for English and French (Latin script)."""
    t = CURLY_APOS_RE.sub("'", str(text))      # before NFKC, which would split ´ into space + accent
    t = unicodedata.normalize("NFKC", t)
    t = HTML_RE.sub(" ", URL_RE.sub(" ", t))
    t = t.lower()
    t = LETTER_REPEAT_RE.sub(r"\1\1", t)
    if lang == "en":
        t = re.sub(r"\bwon't\b", "will not", t)
        t = re.sub(r"\bcan't\b", "can not", t)
        t = re.sub(r"\bshan't\b", "shall not", t)
        t = re.sub(r"n't\b", " not", t)        # don't -> do not, isn't -> is not
    else:  # French
        t = t.replace("aujourd'hui", "aujourdhui")  # one word ("today"), not an elision
        t = FR_NE_RE.sub("ne ", t)
        t = FR_ELISION_RE.sub(r"\1 ", t)
    # same final step as the other languages: drop emoji/punctuation (incl. leftover apostrophes)
    t = "".join(c if (unicodedata.category(c)[0] in "LNM" or c.isspace()) else " " for c in t)
    return re.sub(r"\s+", " ", t).strip()


def mostly_non_latin(text):
    """True if fewer than half of the letters are Latin (e.g. Arabic or Bengali text in the English store)."""
    letters = [c for c in str(text) if c.isalpha()]
    if not letters:
        return False  # no letters at all (e.g. only emoji): left to the too-short rule
    latin = sum("LATIN" in unicodedata.name(c, "") for c in letters)
    return latin / len(letters) < 0.5


def clean_text(text, lang):
    if lang in ("en", "fr"):
        return clean_latin(text, lang)
    # Japanese / Arabic: unchanged
    t = unicodedata.normalize("NFKC", str(text))
    t = HTML_RE.sub(" ", URL_RE.sub(" ", t))
    if lang == "ar":
        t = ar_normalise(t)
    t = t.lower()
    t = REPEAT_RE.sub(r"\1\1\1", t)
    # keep letters, numbers, combining marks, whitespace; drop emoji/punctuation/symbols
    t = "".join(c if (unicodedata.category(c)[0] in "LNM" or c.isspace()) else " " for c in t)
    return re.sub(r"\s+", " ", t).strip()


def tokenise(text, lang):
    if lang == "ar":
        return [w for w in text.split() if w not in AR_STOP and len(w) > 1]
    if lang in ("en", "fr"):
        stop = EN_STOP if lang == "en" else FR_STOP
        return [w for w in text.split() if w not in stop and len(w) > 1]
    if lang != "ja":
        # Without this check, an unknown language would silently go through the Japanese tokeniser.
        raise NotImplementedError(f"No tokeniser for '{lang}'.")
    # Japanese
    if _TAGGER is None:
        s = text.replace(" ", "")
        return [s[i:i + 2] for i in range(len(s) - 1)] or ([s] if s else [])
    toks = []
    for w in _TAGGER(text):
        feat = w.feature
        pos1 = getattr(feat, "pos1", None)
        lemma = getattr(feat, "lemma", None)
        surf = w.surface
        # negation auxiliaries: ない, ず, and colloquial/polite ん (ません, 分からん) have lemma ない / ず
        is_neg = pos1 == "助動詞" and lemma in JA_NEG_LEMMAS
        if pos1 in JA_KEEP_POS or surf in JA_KEEP_NEG or is_neg:
            if surf.isdigit():
                continue
            toks.append(surf)
    return toks


def rating_to_label(r):
    return "negative" if r <= 2 else ("neutral" if r == 3 else "positive")


def dedup_pair(df, lang_order, key="text_tok"):
    """English/French duplicate rule, applied to BOTH languages together.

    Two reviews count as duplicates if their final token strings are identical, whatever the
    language ("good" appears in English and in French-store reviews). For each group of duplicates:
      * label = the most common label among ALL copies ("good" x538 is mostly 4-5 stars).
        If the two most common labels are tied, the text is ambiguous: all copies are dropped.
      * language = the language that has most of the copies (a tie goes to the first language
        of the pair, English). One copy with that language and the majority label is kept.
    This way no token string can be in both train and test, within or across languages.
    Returns (kept rows, tied rows, summary dict).
    """
    labels = df["rating"].astype(int).map(rating_to_label)
    dup = df[key].duplicated(keep=False)
    keep_index = list(df.index[~dup])                # texts that occur once are simply kept
    tied_index = []
    s = {"duplicate_groups": 0, "cross_language_groups": 0, "resolved_by_majority": 0,
         "dropped_on_tie": 0, "rows_in_tied_groups": 0, "language_ties": 0, "kept_in_other_language": 0}
    for _, g in df[dup].groupby(key, sort=False):
        s["duplicate_groups"] += 1
        s["cross_language_groups"] += int(g["language"].nunique() > 1)
        lab = labels[g.index]
        c = lab.value_counts()
        if len(c) > 1 and c.iloc[0] == c.iloc[1]:   # label tie -> ambiguous, drop every copy
            s["dropped_on_tie"] += 1
            s["rows_in_tied_groups"] += len(g)
            tied_index += list(g.index)
            continue
        s["resolved_by_majority"] += 1
        winner = c.index[0]
        lc = g["language"].value_counts()
        if len(lc) > 1 and lc.iloc[0] == lc.iloc[1]:
            s["language_ties"] += 1
            lang = next(l for l in lang_order if l in set(lc.index))  # first language of the pair
        else:
            lang = lc.index[0]
        cand = g[(lab == winner) & (g["language"] == lang)]
        if cand.empty:  # that language has no copy with the majority label: use another language's copy
            cand = g[lab == winner]
            s["kept_in_other_language"] += 1
        keep_index.append(cand.index[0])
    kept = df.loc[sorted(keep_index)]               # keep the original row order
    return kept, df.loc[tied_index], s


# ---------------------------------------------------------------------- main
def main():
    pair, P, F = get_pair("Step 2: cleaning + EDA")
    LANGS = P["langs"]
    RAW_DIR, CLEAN_DIR, OUT_DIR, FIG_DIR = F["raw"], F["clean"], F["out"], F["fig"]
    os.makedirs(CLEAN_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    log, frames = [], []
    star_log = []  # same steps as `log`, but counted separately for each star rating
    dedup_rows = []  # English/French only: how duplicate groups were resolved (whole pair)

    for lang, name in LANGS.items():
        df = pd.read_csv(os.path.join(RAW_DIR, f"reviews_{lang}_raw.csv"))
        n0 = len(df)
        log.append((name, "raw rows", n0, n0))

        def log_stars(before_df, after_df, reason):
            for star in range(1, 6):
                b = int((before_df["rating"] == star).sum())
                a = int((after_df["rating"] == star).sum())
                star_log.append((name, reason, star, b - a, a))

        star_log += [(name, "raw rows", s, 0, int((df["rating"] == s).sum())) for s in range(1, 6)]

        def step(df, mask_keep, reason):
            before = len(df)
            new = df[mask_keep(df)].copy()
            log.append((name, reason, before - len(new), len(new)))
            log_stars(df, new, reason)
            return new

        df = step(df, lambda d: d["text"].notna() & (d["text"].astype(str).str.strip() != ""),
                  "missing/empty text")
        df = step(df, lambda d: d["rating"].between(1, 5), "invalid rating")
        if lang in ("en", "fr"):
            df = step(df, lambda d: ~d["text"].astype(str).map(mostly_non_latin),
                      "mostly non-Latin script")
            df = step(df, lambda d: (d["text"].astype(str).str.split().str.len() < 6)
                      | (d["detected_lang"] == lang),
                      f"6+ words and detected language != {lang}")
        else:
            df = step(df, lambda d: d["lang_match"].astype(str) == "True",
                      f"detected language != {lang}")
        df["text_raw"] = df["text"].astype(str)
        df["text_clean"] = df["text_raw"].map(lambda t: clean_text(t, lang))
        df = step(df, lambda d: d["text_clean"].str.len() >= MIN_CHARS,
                  f"too short (<{MIN_CHARS} chars) after cleaning")
        if lang in ("en", "fr"):
            # Tokenise FIRST: duplicates are found later on the final token string (what the models
            # see), across BOTH languages, by dedup_pair() after this loop.
            df["tokens"] = df["text_clean"].map(lambda t: tokenise(t, lang))
            df = step(df, lambda d: d["tokens"].map(len) > 0, "no tokens left")
            df["text_tok"] = df["tokens"].map(" ".join)
        else:
            # Japanese / Arabic: unchanged (dedup on cleaned text, keeps the FIRST copy;
            # known limitation, see CLAUDE.md)
            before_df = df
            df = df.drop_duplicates(subset=["text_clean"])
            log.append((name, "duplicate texts", len(before_df) - len(df), len(df)))
            log_stars(before_df, df, "duplicate texts")
            df["tokens"] = df["text_clean"].map(lambda t: tokenise(t, lang))
            df = step(df, lambda d: d["tokens"].map(len) > 0, "no tokens left")
            df["text_tok"] = df["tokens"].map(" ".join)
        df["language"] = lang
        df["label"] = df["rating"].astype(int).map(rating_to_label)
        df["n_chars"] = df["text_clean"].str.len()
        df["n_tokens"] = df["tokens"].map(len)
        frames.append(df)

    all_df = pd.concat(frames, ignore_index=True)

    if set(LANGS) == {"en", "fr"}:
        # Whole-pair dedup (see dedup_pair), then log what it removed per language and star.
        before = all_df
        all_df, tied_rows, summ = dedup_pair(all_df, list(LANGS))
        no_tie = before.drop(tied_rows.index)
        for lang, name in LANGS.items():
            b, n, a = (x[x.language == lang] for x in (before, no_tie, all_df))
            for reason, x, y in [("duplicate token strings with tied labels (all copies dropped)", b, n),
                                 ("duplicate token strings, whole pair (one copy kept, majority label)", n, a)]:
                log.append((name, reason, len(x) - len(y), len(y)))
                star_log.extend((name, reason, s, int((x.rating == s).sum() - (y.rating == s).sum()),
                                 int((y.rating == s).sum())) for s in range(1, 6))
        order = {name: i for i, name in enumerate(LANGS.values())}
        log.sort(key=lambda r: order[r[0]])          # stable: keeps step order within a language
        star_log.sort(key=lambda r: order[r[0]])
        dedup_rows.append({"pair": pair, **summ})

    keep = ["language", "app_id", "text_raw", "text_clean", "text_tok", "rating",
            "label", "review_date", "n_chars", "n_tokens"]
    all_df[keep].to_csv(os.path.join(CLEAN_DIR, "reviews_clean.csv"),
                        index=False, encoding="utf-8-sig")

    pd.DataFrame(log, columns=["language", "step", "rows_removed", "rows_after"]) \
        .to_csv(os.path.join(OUT_DIR, "cleaning_log.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(star_log, columns=["language", "step", "rating", "rows_removed", "rows_after"]) \
        .to_csv(os.path.join(OUT_DIR, "cleaning_log_by_star.csv"), index=False, encoding="utf-8-sig")
    if dedup_rows:  # only written for English/French
        pd.DataFrame(dedup_rows).to_csv(os.path.join(OUT_DIR, "dedup_summary.csv"), index=False)
        print("\n=== duplicate groups (majority-label rule) ===")
        print(pd.DataFrame(dedup_rows).to_string(index=False))

    # ------------------------------------------------------------ EDA tables
    rows = []
    for lang, name in LANGS.items():
        d = all_df[all_df.language == lang]
        r = {"language": name, "records": len(d),
             "mean_chars": round(d.n_chars.mean(), 1), "median_chars": d.n_chars.median(),
             "mean_tokens": round(d.n_tokens.mean(), 1), "median_tokens": d.n_tokens.median()}
        for lab in ["negative", "neutral", "positive"]:
            r[f"{lab}_count"] = int((d.label == lab).sum())
            r[f"{lab}_pct"] = round(100 * (d.label == lab).mean(), 1)
        rows.append(r)
        # top terms
        cnt = Counter(t for toks in d.tokens for t in toks)
        pd.DataFrame(cnt.most_common(50), columns=["term", "count"]) \
            .to_csv(os.path.join(OUT_DIR, f"top_terms_{lang}.csv"), index=False,
                    encoding="utf-8-sig")
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(OUT_DIR, "eda_summary.csv"), index=False, encoding="utf-8-sig")

    # --------------------------------------------------------------- figures
    labels = ["negative", "neutral", "positive"]
    pct = pd.DataFrame({LANGS[l]: [100 * (all_df[(all_df.language == l)].label == lab).mean()
                                   for lab in labels] for l in LANGS}, index=labels)
    ax = pct.plot(kind="bar", rot=0, figsize=(6, 4))
    ax.set_ylabel("% of reviews"); ax.set_title("Sentiment distribution by language")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "sentiment_by_language.png"), dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    for lang, name in LANGS.items():
        ax.hist(all_df[all_df.language == lang].n_chars.clip(upper=500), bins=40,
                alpha=0.6, label=name)
    ax.set_xlabel("review length (characters, capped at 500)"); ax.set_ylabel("reviews")
    ax.set_title("Review length by language"); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "length_by_language.png"), dpi=150)
    plt.close()

    # rating mix per app per language (check data is comparable)
    pv = all_df.groupby(["app_id", "language"]).size().unstack(fill_value=0)
    pv.to_csv(os.path.join(OUT_DIR, "records_per_app_per_language.csv"))

    if "ja" in LANGS:
        print(f"Japanese tokeniser: {JA_MODE}")
    print("\n=== cleaning log ===")
    print(pd.DataFrame(log, columns=["language", "step", "rows_removed", "rows_after"])
          .to_string(index=False))
    print("\n=== EDA summary ===")
    print(summary.T.to_string(header=False))
    print(f"\nSaved cleaned data to {CLEAN_DIR}\\reviews_clean.csv; tables in {OUT_DIR}\\")


if __name__ == "__main__":
    main()
