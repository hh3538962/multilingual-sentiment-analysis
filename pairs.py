"""
Language pairs and folder layout, shared by every script.

Each pair has its own folders, so one pair's results never overwrite the other's:
    data/<pair>/raw    data/<pair>/clean    models/<pair>    outputs/<pair>  (+ outputs/<pair>/figures)

Every script is run with   --pair en_fr   (official pair)   or   --pair ja_ar   (extension).
"""
import argparse
import os

PAIRS = {
    "en_fr": {"title": "English + French", "status": "official",
              "langs": {"en": "English", "fr": "French"},
              "country": {"en": "us", "fr": "fr"}},       # Google Play store country per language
    "ja_ar": {"title": "Japanese + Arabic", "status": "extension",
              "langs": {"ja": "Japanese", "ar": "Arabic"},
              "country": {"ja": "jp", "ar": "sa"}},
}


def folders(pair):
    """Folder paths for one pair, relative to the project folder."""
    return {
        "raw": os.path.join("data", pair, "raw"),
        "clean": os.path.join("data", pair, "clean"),
        "models": os.path.join("models", pair),
        "out": os.path.join("outputs", pair),
        "fig": os.path.join("outputs", pair, "figures"),
    }


def pair_parser(description):
    """Command-line parser with the --pair option. Scripts can add their own options to it."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--pair", required=True, choices=list(PAIRS),
                    help="en_fr = official pair, ja_ar = extension")
    return ap


def get_pair(description):
    """Read --pair from the command line. Returns (pair code, pair settings, pair folders)."""
    pair = pair_parser(description).parse_args().pair
    return pair, PAIRS[pair], folders(pair)
