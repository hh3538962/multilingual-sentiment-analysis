"""
Step 1: collect Google Play reviews in both languages of a pair, for the SAME 10 apps.

Run:  python collect_reviews.py --pair en_fr --lang en      (then --lang fr, or --lang both)
Refuses to run if data/<pair>/raw/reviews_<lang>_raw.csv already exists for a requested language,
so collected data is never overwritten. collection_log.csv is appended to, so separate runs
(English first, French later) all end up in the same log.
Output (data/<pair>/raw/):
    reviews_<lang>_raw.csv (one per language) -> raw data file(s) for submission
    collection_log.csv                       -> sources, URLs, dates, counts (for the report)

Privacy: usernames / user ids / profile images are NOT stored (project forbids private data).
Labels: derived later from star rating (1-2 negative, 3 neutral, 4-5 positive) -> document in report.
Check the Google Play Terms of Service and mention scraping method + restrictions in your report.
"""
import os
import sys
import time
from datetime import date

import pandas as pd
from google_play_scraper import Sort, reviews
from langdetect import DetectorFactory, detect

from pairs import PAIRS, folders, pair_parser

DetectorFactory.seed = 0  # reproducible language detection

# Same apps for both languages -> clean same-domain comparison.
APPS = [
    "com.whatsapp",
    "com.zhiliaoapp.musically",   # TikTok
    "com.instagram.android",
    "com.ubercab",
    "com.netflix.mediaclient",
    "com.spotify.music",
    "com.amazon.mShop.android.shopping",
    "com.snapchat.android",
    "org.telegram.messenger",
    "com.google.android.youtube",
]

# Up to 200 reviews per star rating per app -> 10 apps x 5 stars x 200 = up to 10,000 per language.
# Fetched as 2 pages of 100. Note: the data was collected with this set to 120, but
# google-play-scraper (v1.2.7) ignores `count` on continuation calls and reuses the first
# page size (100) stored in the token, so 120 also produced 100 + 100 = 200. Setting 200
# here makes the code say what actually happened; the requests sent are identical.
PER_APP_PER_SCORE = 200


def fetch(app_id, lang, country, score, n):
    """Fetch up to n reviews of one star rating for one app."""
    out, token = [], None
    while len(out) < n:
        batch, token = reviews(
            app_id, lang=lang, country=country, sort=Sort.NEWEST,
            count=min(100, n - len(out)), filter_score_with=score,
            continuation_token=token,
        )
        out.extend(batch)
        if not token or not batch:
            break
        time.sleep(1)
    return out


def safe_detect(text):
    try:
        return detect(text)
    except Exception:
        return "unk"


def append_log(log_rows, path):
    """Add rows to collection_log.csv, keeping rows from earlier runs (e.g. English, then French)."""
    if os.path.exists(path):
        # plain utf-8 when appending: utf-8-sig would put a second BOM in the middle of the file
        pd.DataFrame(log_rows).to_csv(path, mode="a", header=False, index=False, encoding="utf-8")
    else:
        pd.DataFrame(log_rows).to_csv(path, index=False, encoding="utf-8-sig")


def main():
    ap = pair_parser("Step 1: collect Google Play reviews")
    ap.add_argument("--lang", required=True,
                    help="which language to collect: one language code of the pair (e.g. en) or 'both'")
    args = ap.parse_args()
    P, OUT_DIR = PAIRS[args.pair], folders(args.pair)["raw"]
    allowed = list(P["langs"]) + ["both"]
    if args.lang not in allowed:
        sys.exit(f"--lang must be one of {allowed} for --pair {args.pair}")
    langs = list(P["langs"]) if args.lang == "both" else [args.lang]

    # Guard, checked for ALL requested languages before any request is sent:
    # never overwrite a language that was already collected.
    for lang in langs:
        path = os.path.join(OUT_DIR, f"reviews_{lang}_raw.csv")
        if os.path.exists(path):
            sys.exit(f"{path} already exists; stopping so it is not overwritten. Nothing was collected.")

    # (language code, store country, expected langdetect code); langdetect uses the same codes
    TARGETS = [(lang, P["country"][lang], lang) for lang in langs]
    os.makedirs(OUT_DIR, exist_ok=True)

    for lang, country, expected in TARGETS:
        rows, log_rows = [], []
        for app_id in APPS:
            app_total = 0
            for score in range(1, 6):
                try:
                    got = fetch(app_id, lang, country, score, PER_APP_PER_SCORE)
                except Exception as e:
                    print(f"[warn] {app_id} {lang} score={score}: {e}")
                    got = []
                for r in got:
                    rows.append({
                        "app_id": app_id,
                        "language_requested": lang,
                        "country": country,
                        "text": r.get("content"),
                        "rating": r.get("score"),
                        "review_date": r.get("at"),
                        "thumbs_up": r.get("thumbsUpCount"),
                        "app_version": r.get("reviewCreatedVersion"),
                    })
                app_total += len(got)
                time.sleep(1)
            print(f"{lang} | {app_id}: {app_total} reviews")
            log_rows.append({
                "language": lang,
                "source_url": f"https://play.google.com/store/apps/details?id={app_id}&hl={lang}&gl={country}",
                "collection_date": date.today().isoformat(),
                "method": "google-play-scraper (Python library), newest reviews, per-star filter",
                "records_fetched": app_total,
            })

        df = pd.DataFrame(rows)
        df["detected_lang"] = df["text"].fillna("").map(safe_detect)
        df["lang_match"] = df["detected_lang"] == expected
        path = os.path.join(OUT_DIR, f"reviews_{lang}_raw.csv")
        df.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"==> saved {len(df)} rows to {path} "
              f"({df['lang_match'].mean():.0%} detected as {expected})")
        # log right after each language is saved, so the log always matches the files on disk
        append_log(log_rows, os.path.join(OUT_DIR, "collection_log.csv"))


if __name__ == "__main__":
    main()
