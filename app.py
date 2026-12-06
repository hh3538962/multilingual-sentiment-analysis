"""
Offline desktop dashboard: multilingual sentiment analysis, one app for both language pairs.

Run:  python app.py                    (opens English + French)
      python app.py --pair ja_ar       (optional: open Japanese + Arabic first)
The pair can also be switched in the window. Typed text is language-detected automatically.
Needs (all produced by the earlier scripts, nothing is downloaded at runtime), for each pair:
    data/<pair>/clean/reviews_clean.csv, data/<pair>/clean/reviews_split.csv
    outputs/<pair>/*.csv, models/<pair>/*.joblib, models/<pair>/meta.json
    data/<pair>/pii_exclude.txt (optional: reviews never to show, as text hashes)
Every number shown is computed from those files / the saved models. Nothing is hard-coded.
"""
import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import (QApplication, QButtonGroup, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel,
                             QListWidget, QMainWindow, QMessageBox, QPushButton, QScrollArea,
                             QHeaderView, QStackedWidget, QTableWidget, QTableWidgetItem, QTextEdit, QVBoxLayout,
                             QWidget)
from langdetect import DetectorFactory, detector_factory
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as Canvas
from matplotlib.figure import Figure
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.metrics.pairwise import cosine_similarity

from clean_eda import clean_text, tokenise  # same preprocessing as training
from pairs import PAIRS, folders

BASE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
LABELS = ["negative", "neutral", "positive"]
# Languages of the pair currently shown, e.g. {"en": "English", "fr": "French"}. Updated on every switch.
LANG_NAME = {}
NAME_LANG = {}
ALL_LANGS = {code: name for P in PAIRS.values() for code, name in P["langs"].items()}
PAIR_OF = {code: pair for pair, P in PAIRS.items() for code in P["langs"]}  # "fr" -> "en_fr"
PAIR_LABEL = {pair: P["title"] for pair, P in PAIRS.items()}   # "English + French", "Japanese + Arabic"
# One colour per class, used everywhere (charts and the prediction badge). Dark enough for white text.
# Muted orange / grey / blue (not red / green, so colour-blind readers can tell them apart). Light enough for
# dark text on top. Used only where a chart shows sentiment.
COLORS = {"negative": "#D9A07B", "neutral": "#C7C7CC", "positive": "#94B0D1"}
LANG_COLORS = ["#1D1D1F", "#A1A1A6"]   # first and second language of the pair: black and grey

# Plain-language words for how sure the prediction is. These thresholds only choose the WORDS shown;
# they do not change any prediction. "agree" = how many of the 4 models give the same answer as the
# integrated model; "p" = the integrated model's probability (only some models have one).
VERY_SURE = (4, 0.60)     # all 4 models agree and p >= 60% (or no p)
FAIRLY_SURE = (3, 0.45)   # at least 3 agree and p >= 45% (or no p); anything else is "unsure"

# Short hover explanations for column headers (first matching key wins).
TIPS = {
    "validation": "Score on the validation reviews, used only to choose settings and the integrated model.",
    "accuracy": "Accuracy: the share of reviews the model labelled correctly.",
    "precision": "Precision: when the model says a class (e.g. negative), how often it is right.",
    "recall": "Recall: of all reviews that really are a class, how many the model found.",
    "f1": "Macro-F1: precision and recall combined into one score per class, then averaged over the three "
          "classes, so the small neutral class counts as much as the big ones. 0 = useless, 1 = perfect.",
    "cross": "Cross-lingual: the model is trained on one language and tested on the other.",
    "joint": "Joint: one model trained on both languages together.",
    "separate": "Separate: a model trained on this language only.",
    "overlap": "Share of one language's vocabulary that also appears in the other language.",
    "support": "How many test reviews belong to this class.",
    "cosine": "Cosine similarity: how alike two texts are in their words, from 0 (nothing shared) to 1 (same).",
    "contribution": "How much this word pushed the model toward its answer (negative = pushed against it).",
    "tf-idf": "TF-IDF: a word's weight - high when it is common in a review but rare across all reviews.",
    "tokens": "Average number of words (tokens) per review after cleaning.",
}
NEUTRAL_TIP = "Neutral = 3-star reviews. They often mix praise and complaints, so they are the hardest class."

GLOSSARY = """<h3>Glossary</h3>
<p><b>Review label</b> - taken from the stars: 1-2 stars = negative, 3 = neutral, 4-5 = positive.</p>
<p><b>Neutral</b> - 3-star reviews. They often mix praise and complaints, so they are the hardest to recognise.</p>
<p><b>Test reviews</b> - reviews kept aside and never shown to the models while they learned. All scores are measured on them.</p>
<p><b>Accuracy</b> - the share of test reviews the model labelled correctly.</p>
<p><b>Precision</b> - when the model says "negative", how often that is right.</p>
<p><b>Recall</b> - of all reviews that really are negative, how many the model found.</p>
<p><b>Macro-F1</b> - one score (0 to 1) that combines precision and recall and treats all three classes as equally important.</p>
<p><b>Integrated model</b> - the model the app uses for its answer; chosen on separate validation reviews, not on the test reviews.</p>
<p><b>Cross-lingual</b> - training on one language and testing on the other, to see whether what was learned carries over.</p>
<p><b>TF-IDF</b> - a way of turning words into numbers: a word counts more if it is frequent in a review but rare overall.</p>
<p><b>Cosine similarity</b> - how alike two texts are in their words, from 0 (nothing shared) to 1 (identical).</p>"""

# "Try an example": short reviews written by us (not taken from the data, no personal details).
EXAMPLES = {
    "en": ["Great app, works perfectly and is easy to use.", "It is okay, but it crashes now and then.",
           "Terrible update, nothing loads anymore."],
    "fr": ["Super application, très facile à utiliser.", "Correcte, mais il y a beaucoup trop de publicités.",
           "Nul, l'application ne marche plus depuis la mise à jour."],
    "ja": ["とても使いやすくて最高のアプリです。", "普通ですが、ときどき動作が重くなります。",
           "アップデート後、まったく起動しません。最悪です。"],
    "ar": ["تطبيق ممتاز وسهل الاستخدام جدا", "التطبيق مقبول لكن الإعلانات كثيرة",
           "التطبيق سيئ جدا ولا يعمل بعد التحديث"],
}

# ------------------------------------------------------------------- theme
# The look of every widget (colours, font, sizes, borders) is in theme.qss, applied once below.
# The theme is set here, not taken from Windows, so the app looks the same on every computer.
# These few colours are only for the Qt palette and the matplotlib charts; keep them equal to theme.qss.
WHITE = "#FFFFFF"     # background
TEXT = "#1D1D1F"      # text
MUTED = "#6E6E73"     # secondary text
LINE = "#E5E5EA"      # dividers
HOVER = "#F5F5F7"     # selected rows / items

# Charts: white background, dark text, light grey frame, same font as the window.
matplotlib.rcParams.update({
    "figure.facecolor": WHITE, "axes.facecolor": WHITE, "savefig.facecolor": WHITE,
    "axes.edgecolor": "#C7C7CC", "axes.labelcolor": MUTED, "axes.titlecolor": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.titlesize": 13, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": TEXT, "ytick.labelcolor": TEXT,
    "text.color": TEXT, "legend.frameon": False, "legend.labelcolor": TEXT,
    "font.family": "Segoe UI",
})


def no_frame(ax):
    """Heatmaps: no frame lines at all."""
    for sp in ax.spines.values():
        sp.set_visible(False)


def apply_theme(app):
    """Fusion style + white palette + theme.qss (the one stylesheet for the whole app)."""
    app.setStyle("Fusion")
    pal = QPalette()
    R = QPalette.ColorRole
    for role, col in [(R.Window, WHITE), (R.WindowText, TEXT), (R.Base, WHITE), (R.AlternateBase, WHITE),
                      (R.Text, TEXT), (R.Button, WHITE), (R.ButtonText, TEXT), (R.Highlight, HOVER),
                      (R.HighlightedText, TEXT), (R.ToolTipBase, WHITE), (R.ToolTipText, TEXT),
                      (R.PlaceholderText, MUTED)]:
        pal.setColor(role, QColor(col))
    app.setPalette(pal)
    app.setStyleSheet((BASE / "theme.qss").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ helpers
def tip_for(text):
    """Hover explanation for a column header, or "" if there is none."""
    low = str(text).lower()
    return next((tip for key, tip in TIPS.items() if key in low), "")


def fill(t, headers, rows):
    t.clear()
    t.setColumnCount(len(headers))
    t.setRowCount(len(rows))
    t.setHorizontalHeaderLabels(headers)
    for j, h in enumerate(headers):          # hover explanations on the column headers
        t.horizontalHeaderItem(j).setToolTip(tip_for(h))
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            it = QTableWidgetItem(f"{v:.4f}" if isinstance(v, float) else str(v))
            it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
            if str(v) == "neutral":
                it.setToolTip(NEUTRAL_TIP)
            t.setItem(i, j, it)
    # Fit the table to its width: long-text columns (over 30 characters) share the spare width and wrap,
    # short ones take the width of their contents. With no long column, the first column (names) takes its
    # contents' width and the other columns share the rest.
    hdr = t.horizontalHeader()
    hdr.setStretchLastSection(False)
    long_cols = {j for j in range(len(headers)) if any(len(str(r[j])) > 30 for r in rows)}
    for j in range(len(headers)):
        stretch = j in long_cols or (not long_cols and j > 0)
        hdr.setSectionResizeMode(j, QHeaderView.ResizeMode.Stretch if stretch
                                 else QHeaderView.ResizeMode.ResizeToContents)
    t.setWordWrap(True)
    t.resizeRowsToContents()
    return t


def make_table(headers=(), rows=()):
    t = QTableWidget()
    t.setShowGrid(False)          # no grid lines; theme.qss draws a thin divider under each row
    t.verticalHeader().setVisible(False)
    t.setMinimumHeight(170)
    t.horizontalHeader().sectionResized.connect(lambda *_: t.resizeRowsToContents())  # re-wrap on resize
    return fill(t, list(headers), list(rows))


def card(title, value, below=""):
    f = QFrame()
    f.setObjectName("card")  # styled by the "QFrame#card" rule in theme.qss
    lay = QVBoxLayout(f)
    lay.setContentsMargins(24, 24, 24, 24)   # card padding
    a, b = QLabel(title), QLabel(str(value))
    a.setObjectName("small")
    b.setObjectName("metric")
    if title:
        lay.addWidget(a)
    lay.addWidget(b)
    if below:                                # one short plain line under the number
        c = QLabel(below)
        c.setWordWrap(True)
        lay.addWidget(c)
    lay.addStretch()
    return f


def heading(text, tip=""):
    l = QLabel(text)
    l.setObjectName("section")
    l.setWordWrap(True)
    l.setToolTip(tip)
    return l


def note(text):
    """Small grey explanation line, e.g. under a heading."""
    l = QLabel(text)
    l.setObjectName("small")
    l.setWordWrap(True)
    return l


def caption(what, takeaway):
    """Box at the top of every tab: what the tab shows + one key takeaway from the real numbers."""
    f = QFrame()
    f.setObjectName("caption")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(24, 24, 24, 24)   # card padding
    lay.setSpacing(4)
    for prefix, text in (("What this shows", what), ("Key takeaway", takeaway)):
        l = QLabel(f"<b>{prefix}:</b> {text}")
        l.setWordWrap(True)
        lay.addWidget(l)
    return f


def tab_layout(w, kind=QVBoxLayout):
    """Same spacing on every page (the page margins are set in Window.build)."""
    lay = kind(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(16)
    return lay


# ------------------------------------------------------- personal data
# Review text shown in the app (similar reviews, error table) is masked at display time,
# and reviews listed in data/<pair>/pii_exclude.txt (as hashes) are never shown at all.
MASKS = [(re.compile(r"[\w.+-]+@[\w-]+\.\w+"), "[email]"),
         (re.compile(r"\+?\d[\d .-]{7,}\d"), "[phone]"),
         (re.compile(r"\b\d{5}(?:-\d{4})?\b"), "[postcode]")]


def mask_pii(text):
    t = str(text)
    for rx, repl in MASKS:
        t = rx.sub(repl, t)
    return t


def text_hash(text):
    """Same hash as train_models.text_hash (first 16 hex characters of SHA-256)."""
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16]


def load_exclude(pair):
    path = BASE / "data" / pair / "pii_exclude.txt"
    if not path.exists():
        return set()
    return {ln.split("#")[0].strip() for ln in open(path, encoding="utf-8") if ln.split("#")[0].strip()}


# ------------------------------------------------------- language detection
JA_RE = re.compile(r"[぀-ヿ一-鿿]")   # hiragana, katakana, kanji
AR_RE = re.compile(r"[؀-ۿ]")          # Arabic block
MIN_WORDS_LATIN = 3                    # langdetect is unreliable below this ("trop cher" -> English, p=1.0)
MIN_PROB_LATIN = 0.90
DetectorFactory.seed = 0               # same answer every time


def detect_language(text):
    """Return (language code or None, explanation). None means: warn, do not guess."""
    jp, ar = len(JA_RE.findall(text)), len(AR_RE.findall(text))
    if jp or ar:  # same rule as before for Japanese / Arabic
        return ("ja" if jp >= ar else "ar"), "detected by script"
    latin = sum(1 for c in text if c.isalpha() and "LATIN" in unicodedata.name(c, ""))
    if latin == 0:
        return None, "No Japanese, Arabic or Latin letters found, so the language cannot be detected."
    n_words = len(text.split())
    if n_words < MIN_WORDS_LATIN:
        return None, (f"Only {n_words} word(s): too short to tell English from French reliably. "
                      f"Choose the language in the box next to the button.")
    if detector_factory._factory is None:
        detector_factory.init_factory()
    det = detector_factory._factory.create()
    det.set_prior_map({"en": 0.5, "fr": 0.5})   # only English or French are possible here
    det.append(text)
    top = det.get_probabilities()[0]
    if top.prob < MIN_PROB_LATIN:
        return None, (f"Unclear whether this is English or French (best guess {ALL_LANGS[top.lang]}, "
                      f"p={top.prob:.2f}). Choose the language in the box next to the button.")
    return top.lang, f"detected by langdetect, English vs French, p={top.prob:.2f}"


# ---------------------------------------------------------------------- data
class Data:
    def __init__(self, pair):
        self.pair, self.P = pair, PAIRS[pair]
        F = folders(pair)
        p = lambda folder, name: BASE.joinpath(F[folder], name)
        self.df = pd.read_csv(p("clean", "reviews_clean.csv"))
        self.split = pd.read_csv(p("clean", "reviews_split.csv"))
        self.out = lambda n, **kw: pd.read_csv(p("out", n), **kw)
        self.has_out = lambda n: p("out", n).exists()
        self.meta = json.load(open(p("models", "meta.json")))
        self.vec = joblib.load(p("models", "vectorizer.joblib"))
        self.models = {n: joblib.load(p("models", f + ".joblib")) for n, f in self.meta["files"].items()}
        self.chosen = self.meta["chosen_model"]
        self.terms = np.array(self.vec.get_feature_names_out())
        self.X_all = self.vec.transform(self.df.text_tok.fillna(""))
        self.freq = {l: Counter(t for s in self.df[self.df.language == l].text_tok.fillna("")
                                for t in s.split()) for l in self.P["langs"]}
        exclude = load_exclude(pair)
        self.hidden = set(self.df.index[self.df.text_raw.map(text_hash).isin(exclude)]) if exclude else set()
        self.exclude = exclude
        # per-class metrics of the chosen model on the untouched test split
        te = self.split[self.split.split == "test"]
        pred = self.models[self.chosen].predict(self.vec.transform(te.text_tok.fillna("")))
        self.test_true, self.test_pred = te.label.values, pred
        pr, rc, f1, sup = precision_recall_fscore_support(te.label, pred, labels=LABELS, zero_division=0)
        self.per_class = pd.DataFrame({"class": LABELS, "precision": pr, "recall": rc, "f1": f1, "support": sup})


# ------------------------------------------------------------------- window
# Sidebar pages in order. Analyze (first) is the old "Sentiment analytics" tab: the review box + class chart.
PAGES = ["Analyze", "Dataset", "Text analytics", "Models", "Interpretation"]


class Window(QMainWindow):
    def __init__(self, start_pair):
        super().__init__()
        self.setWindowTitle("Multilingual Sentiment Analysis")
        # fit the screen (also small laptop screens such as 1366x768)
        avail = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1400, avail.width() - 40), min(900, avail.height() - 40))
        # 1280x720 minimum, but never larger than the usable screen (a scaled laptop screen can be smaller)
        self.setMinimumSize(min(1280, avail.width()), min(720, avail.height()))
        self.cache = {}           # pair -> Data, so switching back is instant
        self.lang_choice = "Auto-detect"
        central = QWidget()
        self.body = QHBoxLayout(central)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(0)
        self.body.addWidget(self.make_sidebar())
        self.pages = None         # the page area, rebuilt for each pair in build()
        self.setCentralWidget(central)
        self.build(start_pair)

    # ----------------------------------------------------------- sidebar
    def make_sidebar(self):
        f = QFrame()
        f.setObjectName("sidebar")
        f.setFixedWidth(260)
        lay = QVBoxLayout(f)
        lay.setContentsMargins(16, 20, 16, 16)
        lay.setSpacing(8)
        # language pair: two-option segmented control
        seg = QFrame()
        seg.setObjectName("segment")
        row = QHBoxLayout(seg)
        row.setContentsMargins(3, 3, 3, 3)
        row.setSpacing(2)
        self.seg_group = QButtonGroup(self)   # exclusive: exactly one pair is checked
        self.seg_btn = {}
        for pair in PAIRS:                    # en_fr first = default
            b = QPushButton(PAIR_LABEL[pair])
            b.setObjectName("seg")
            b.setCheckable(True)
            b.clicked.connect(lambda _, pair=pair: self.build(pair, page=self.nav.currentRow()))
            self.seg_group.addButton(b)
            self.seg_btn[pair] = b
            row.addWidget(b)
        lay.addWidget(seg)
        lay.addSpacing(8)
        self.nav = QListWidget()              # one row per page
        self.nav.setObjectName("nav")
        self.nav.addItems(PAGES)
        lay.addWidget(self.nav, 1)
        self.h_info = QLabel()                # chosen model, number of reviews
        self.h_info.setObjectName("small")
        self.h_info.setWordWrap(True)
        lay.addWidget(self.h_info)
        help_btn = QPushButton("Glossary")
        help_btn.setObjectName("secondary")
        help_btn.setToolTip("Glossary: what the words and scores mean")
        help_btn.clicked.connect(self.show_glossary)
        lay.addWidget(help_btn)
        names = QLabel("Muhammad Hassan · Salman")
        names.setObjectName("small")
        lay.addWidget(names)
        return f

    def show_glossary(self):
        box = QMessageBox(self)
        box.setWindowTitle("Glossary")
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(GLOSSARY)
        box.exec()

    # ------------------------------------------------- (re)build for a pair
    def build(self, pair, page=0):
        """Load (or reuse) the pair's data and models and rebuild all five pages (page 0 = Analyze)."""
        if pair not in self.cache:
            try:
                self.cache[pair] = Data(pair)
            except Exception as e:
                QMessageBox.critical(self, "Missing files",
                                     f"Could not load {PAIR_LABEL[pair]}:\n{e}\n\nRun clean_eda.py, "
                                     f"tfidf_similarity.py and train_models.py with --pair {pair} first.")
                self.seg_btn[self.d.pair if hasattr(self, "d") else pair].setChecked(True)
                return False
        self.d = d = self.cache[pair]
        LANG_NAME.clear(); LANG_NAME.update(d.P["langs"])
        NAME_LANG.clear(); NAME_LANG.update({v: k for k, v in d.P["langs"].items()})
        self.h_info.setText(f"Integrated model: {d.chosen} · {len(d.df):,} cleaned reviews · runs offline")
        self.seg_btn[pair].setChecked(True)
        pages = QStackedWidget()
        # same order as PAGES
        for name, fn in zip(PAGES, [self.tab_sentiment, self.tab_dataset, self.tab_text,
                                    self.tab_models, self.tab_interp]):
            page_w = QWidget()
            v = QVBoxLayout(page_w)
            v.setContentsMargins(32, 28, 32, 24)
            v.setSpacing(16)
            title = QLabel(name)
            title.setObjectName("pageTitle")
            v.addWidget(title)
            inner = QWidget()
            fn(inner)
            v.addWidget(inner, 1)
            sa = QScrollArea()
            sa.setWidgetResizable(True)
            sa.setWidget(page_w)
            pages.addWidget(sa)
        if self.pages is not None:
            self.nav.currentRowChanged.disconnect()
            self.body.replaceWidget(self.pages, pages)
            self.pages.deleteLater()
        else:
            self.body.addWidget(pages, 1)
        self.pages = pages
        self.nav.currentRowChanged.connect(pages.setCurrentIndex)
        self.nav.setCurrentRow(page)
        pages.setCurrentIndex(page)
        self.statusBar().showMessage(f"Showing {PAIR_LABEL[pair]}.")
        return True

    # ---------------------------------------------------------- 1. dataset
    def tab_dataset(self, w):
        d, df = self.d, self.d.df
        log = d.out("cleaning_log.csv")
        raw = log[log.step == "raw rows"].set_index("language").rows_after
        lay = tab_layout(w)
        share = df.label.value_counts(normalize=True)
        lay.addWidget(caption(
            "how many app reviews we collected, how many were left after cleaning, and how they split into "
            "negative, neutral and positive (from the star ratings).",
            f"{len(df):,} reviews remain after cleaning: {share['negative']:.0%} negative, "
            f"{share['neutral']:.0%} neutral and {share['positive']:.0%} positive."))
        row = QHBoxLayout()
        row.addWidget(card("Reviews after cleaning", f"{len(df):,}"))
        for l, n in LANG_NAME.items():
            row.addWidget(card(f"{n} reviews", f"{(df.language == l).sum():,}"))
        row.addWidget(card("Removed in cleaning", f"{int(raw.sum()) - len(df):,}"))
        lay.addLayout(row)
        body = QHBoxLayout()
        left = QVBoxLayout()
        left.addWidget(heading("Reviews per language and class"))
        rows = []
        for l, n in LANG_NAME.items():
            s = df[df.language == l]
            rows.append([n, len(s), int(raw[n]), int(raw[n]) - len(s)] +
                        [int((s.label == c).sum()) for c in LABELS] + [f"{s.n_tokens.mean():.1f}"])
        left.addWidget(make_table(["Language", "Clean", "Raw", "Removed",
                                   "Negative", "Neutral", "Positive", "Tokens"], rows))
        left.addWidget(heading("Cleaning steps"))
        left.addWidget(make_table(["Language", "Step", "Removed", "Left"], log.fillna("").values.tolist()))
        body.addLayout(left, 3)
        fig = Figure(figsize=(5, 4), dpi=70, layout="constrained")
        ax = fig.add_subplot(111)
        x = np.arange(3)
        for k, (l, n) in enumerate(LANG_NAME.items()):
            vals = [(df[df.language == l].label == c).sum() for c in LABELS]
            ax.bar(x + k * 0.28, vals, 0.25, label=n, color=LANG_COLORS[k])
        ax.set_xticks(x + 0.14)
        ax.set_xticklabels(LABELS)
        ax.set_title("Reviews per class")
        ax.set_ylabel("Number of reviews")
        ax.legend()
        cv = Canvas(fig); cv.setMinimumSize(380, 300); body.addWidget(cv, 2)
        lay.addLayout(body)

    # ----------------------------------------------------- 2. text analytics
    def tab_text(self, w):
        d = self.d
        lay = tab_layout(w)
        sims = {n: d.out(f"similarity_centroids_{l}.csv", index_col=0) for l, n in LANG_NAME.items()}
        lay.addWidget(caption(
            "which words people use most, which words are typical of each class, and how alike the "
            "three classes are in their wording. You can also look up reviews similar to any text.",
            "Neutral reviews use almost the same words as negative ones (similarity "
            + ", ".join(f"{n} {s.loc['neutral', 'negative']:.2f}" for n, s in sims.items())
            + " on a 0-1 scale), which is why neutral reviews are hard to recognise."))
        top = QHBoxLayout()
        top.addWidget(QLabel("Language:"))
        self.cb_lang = QComboBox()
        self.cb_lang.addItems(LANG_NAME.values())
        top.addWidget(self.cb_lang)
        top.addWidget(QLabel("Typical words for:"))
        self.cb_grp = QComboBox()
        self.cb_grp.addItems(["overall"] + LABELS)
        top.addWidget(self.cb_grp)
        top.addStretch()
        lay.addLayout(top)
        mid = QHBoxLayout()
        v1, v2 = QVBoxLayout(), QVBoxLayout()
        v1.addWidget(heading("Most used words"))
        self.t_freq = make_table(["Term", "Count"])
        v1.addWidget(self.t_freq)
        v2.addWidget(heading("Typical words (TF-IDF)", tip_for("tf-idf")))
        self.t_tfidf = make_table(["Term", "Mean TF-IDF"])
        v2.addWidget(self.t_tfidf)
        mid.addLayout(v1)
        mid.addLayout(v2)
        pic = QVBoxLayout()
        pic.addWidget(heading("Class similarity", tip_for("cosine")))
        pic.addWidget(note("How alike the three classes are in their words: 1 = same words, 0 = none shared."))
        # Drawn here from the CSVs (same numbers as figures/centroid_similarity.png), in the app's greys.
        fig = Figure(figsize=(6.2, 3), dpi=70, layout="constrained")
        for k, (l, n) in enumerate(LANG_NAME.items()):
            cs = d.out(f"similarity_centroids_{l}.csv", index_col=0).loc[LABELS, LABELS].values
            ax = fig.add_subplot(1, 2, k + 1)
            ax.imshow(cs, vmin=0, vmax=1, cmap="Greys")
            no_frame(ax)
            ax.set_xticks(range(3)); ax.set_xticklabels(LABELS, rotation=30)
            ax.set_yticks(range(3)); ax.set_yticklabels(LABELS)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{cs[i, j]:.2f}", ha="center", va="center",
                            color="white" if cs[i, j] > 0.6 else TEXT)
            ax.set_title(n)  # the heading above already says "class-centroid cosine"
        cv = Canvas(fig); cv.setMinimumSize(430, 220); pic.addWidget(cv)
        self.lbl_avg = QLabel()
        self.lbl_avg.setWordWrap(True)
        pic.addWidget(self.lbl_avg)
        pic.addStretch()
        mid.addLayout(pic)
        lay.addLayout(mid, 3)
        lay.addWidget(heading("Find similar reviews", tip_for("cosine")))
        lay.addWidget(note("Type a review in the language chosen above, or leave the box empty for a random one. "
                           "The 5 most similar reviews are listed."))
        row = QHBoxLayout()
        self.te_query = QTextEdit()
        self.te_query.setMaximumHeight(60)
        row.addWidget(self.te_query)
        b1 = QPushButton("Find similar reviews")
        b1.clicked.connect(self.do_similarity)
        row.addWidget(b1)
        lay.addLayout(row)
        self.t_sim = make_table(["Cosine", "Label", "Review"])
        lay.addWidget(self.t_sim, 2)
        self.lbl_sim = QLabel("")
        lay.addWidget(self.lbl_sim)
        self.cb_lang.currentIndexChanged.connect(self.refresh_text)
        self.cb_grp.currentIndexChanged.connect(self.refresh_text)
        self.refresh_text()

    def refresh_text(self):
        d = self.d
        l = NAME_LANG[self.cb_lang.currentText()]
        fill(self.t_freq, ["Term", "Count"], d.freq[l].most_common(30))
        tf = d.out(f"tfidf_top_terms_{l}.csv")
        g = tf[tf.group == self.cb_grp.currentText()]
        fill(self.t_tfidf, ["Term", "Mean TF-IDF"], g[["term", "mean_tfidf"]].values.tolist())
        s = d.out("similarity_summary.csv")
        s = s[s.language == self.cb_lang.currentText()].iloc[0]
        self.lbl_avg.setText(f"{s.language}: {int(s.vocab_size):,} different words. Two random reviews have a "
                             f"word similarity of only {s.avg_pairwise_cosine:.4f} on average "
                             f"(0-1 scale): people describe things in very different words.")
        self.lbl_avg.setObjectName("small")

    def do_similarity(self):
        d = self.d
        l = NAME_LANG[self.cb_lang.currentText()]
        sub = d.df[(d.df.language == l) & ~d.df.index.isin(d.hidden)]  # never show excluded reviews
        txt = self.te_query.toPlainText().strip()
        if txt:
            toks = tokenise(clean_text(txt, l), l)
            q = d.vec.transform([" ".join(toks)])
            qid = None
        else:
            qid = np.random.choice(sub.index[sub.n_tokens >= min(8, int(sub.n_tokens.median()))])
            q = d.X_all[qid]
            self.te_query.setPlainText(mask_pii(d.df.text_raw[qid]))
        if q.nnz == 0:
            self.lbl_sim.setText("None of these words appear in the training reviews, so no similar reviews "
                                 "can be found. Check that the language above matches your text.")
            fill(self.t_sim, ["Cosine", "Label", "Review"], [])
            return
        sims = cosine_similarity(q, d.X_all[sub.index]).ravel()
        order = sims.argsort()[::-1]
        rows, k = [], 0
        for o in order:
            idx = sub.index[o]
            if qid is not None and idx == qid:
                continue
            rows.append([round(float(sims[o]), 3), d.df.label[idx], mask_pii(d.df.text_raw[idx])])
            k += 1
            if k == 5:
                break
        fill(self.t_sim, ["Cosine", "Label", "Review"], rows)
        self.lbl_sim.setText("Similarity (0-1) compares the words of the reviews (TF-IDF cosine similarity). "
                             "E-mails, phone numbers and postcodes are masked.")

    # ------------------------------------------------ 3. sentiment analytics
    def tab_sentiment(self, w):
        d, df = self.d, self.d.df
        outer = tab_layout(w)
        biggest = {n: df[df.language == l].label.value_counts(normalize=True) for l, n in LANG_NAME.items()}
        outer.addWidget(caption(
            "the share of negative, neutral and positive reviews in each language, and a box where you can "
            "type any review (or try an example) to see what the models think.",
            " ".join(f"In {n}, the biggest group is {s.idxmax()} reviews ({s.max():.0%})." for n, s in biggest.items())))
        # 1) the review box, full width
        outer.addWidget(heading("Check a review"))
        self.te_in = QTextEdit()
        self.te_in.setMaximumHeight(80)
        self.te_in.setPlaceholderText("Type or paste a review in English, French, Japanese or Arabic …")
        outer.addWidget(self.te_in)
        brow = QHBoxLayout()
        b = QPushButton("Check this review")
        b.clicked.connect(self.do_predict)
        brow.addWidget(b, 1)
        clr = QPushButton("Clear")
        clr.setObjectName("secondary")
        clr.clicked.connect(self.clear_input)
        brow.addWidget(clr)
        brow.addWidget(QLabel("Language:"))
        self.cb_detect = QComboBox()
        self.cb_detect.addItems(["Auto-detect"] + list(ALL_LANGS.values()))
        self.cb_detect.setCurrentText(self.lang_choice)
        self.cb_detect.currentTextChanged.connect(lambda t: setattr(self, "lang_choice", t))
        brow.addWidget(self.cb_detect)
        outer.addLayout(brow)
        # 2) the answer: a large pill-shaped badge, centred, with one sentence under it
        vbox = QVBoxLayout()
        vbox.setSpacing(10)
        self.lbl_badge = QLabel("")
        self.lbl_badge.setObjectName("verdict")
        self.lbl_badge.setVisible(False)
        vbox.addWidget(self.lbl_badge, 0, Qt.AlignmentFlag.AlignHCenter)
        self.lbl_verdict = QLabel("")
        self.lbl_verdict.setObjectName("verdictText")
        self.lbl_verdict.setWordWrap(True)
        self.lbl_verdict.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        vbox.addWidget(self.lbl_verdict)
        outer.addLayout(vbox)
        self.lbl_pred = QLabel("")           # details in smaller text
        self.lbl_pred.setObjectName("small")
        self.lbl_pred.setWordWrap(True)
        self.lbl_pred.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        outer.addWidget(self.lbl_pred)
        # "Try an example" buttons, below the verdict so the answer stays in view without scrolling.
        # Our own short reviews, 3 per language, in a grid that shares the width.
        # Labels are shortened; the full review is the tooltip.
        outer.addWidget(note("Or try an example:"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        for r, (code, texts) in enumerate(EXAMPLES.items()):
            grid.addWidget(QLabel(ALL_LANGS[code]), r, 0)
            for c, t in enumerate(texts, start=1):
                eb = QPushButton(t if len(t) <= 24 else t[:22] + "…")
                eb.setObjectName("example")
                eb.setToolTip(t)
                eb.clicked.connect(lambda _, t=t, code=code: self.try_example(t, code))
                grid.addWidget(eb, r, c)
                grid.setColumnStretch(c, 1)
        outer.addLayout(grid)
        # 3) details (left) and the class chart (right)
        lay = QHBoxLayout()
        lay.setSpacing(24)
        outer.addLayout(lay)
        right = QVBoxLayout()
        right.addWidget(heading("What each model says"))
        self.t_pred = make_table(["Model", "Prediction", "Confidence"])
        self.t_pred.setMinimumHeight(140)
        right.addWidget(self.t_pred)
        right.addWidget(heading("Words that pushed the decision", tip_for("contribution")))
        self.lbl_why = QLabel("")
        self.lbl_why.setObjectName("small")
        self.lbl_why.setWordWrap(True)
        right.addWidget(self.lbl_why)
        self.t_why = make_table(["Term", "Contribution"])
        self.t_why.setMinimumHeight(140)
        right.addWidget(self.t_why)
        lay.addLayout(right, 3)
        left = QVBoxLayout()
        left.addWidget(heading("Reviews per class"))
        fig = Figure(figsize=(5, 4), dpi=70, layout="constrained")
        ax = fig.add_subplot(111)
        bottom = np.zeros(2)
        for c in LABELS:
            vals = np.array([100 * (df[df.language == l].label == c).mean() for l in LANG_NAME])
            ax.barh(list(LANG_NAME.values()), vals, 0.45, left=bottom, color=COLORS[c], label=c)
            for i, v in enumerate(vals):
                ax.text(bottom[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", color=TEXT)
            bottom += vals
        ax.set_xlabel("Share of reviews (%)")
        ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
        cv = Canvas(fig); cv.setMinimumSize(340, 300); left.addWidget(cv)
        mean = df.groupby("language").rating.mean()
        left.addWidget(note("Average star rating: " + ", ".join(f"{LANG_NAME[l]} {mean[l]:.2f} of 5"
                                                                for l in LANG_NAME)))
        left.addStretch()
        lay.addLayout(left, 2)

    def try_example(self, text, code):
        """Example button: fill the box, set the language, and check the review."""
        self.lang_choice = ALL_LANGS[code]
        self.cb_detect.setCurrentText(self.lang_choice)
        self.te_in.setPlainText(text)
        self.do_predict()

    def show_verdict(self, label, sentence):
        self.lbl_badge.setText(label.upper())
        self.lbl_badge.setVisible(True)
        self.lbl_verdict.setText(sentence)

    def clear_input(self):
        """Clear button: empty the text box and remove the last answer."""
        self.te_in.clear()
        self.clear_prediction("")
        self.lbl_verdict.setText("")

    def clear_prediction(self, message):
        self.lbl_badge.setVisible(False)
        self.lbl_verdict.setText("⚠ " + message)
        self.lbl_pred.setText("")
        fill(self.t_pred, ["Model", "Prediction", "Confidence"], [])
        fill(self.t_why, ["Term", "Contribution"], [])
        self.lbl_why.setText("")
        self.statusBar().showMessage(message)

    def do_predict(self):
        txt = self.te_in.toPlainText().strip()
        if not txt:
            return
        # 1. which language?
        if self.lang_choice == "Auto-detect":
            l, how = detect_language(txt)
            if l is None:
                self.clear_prediction(how)  # warn instead of guessing
                return
        else:
            l, how = {v: k for k, v in ALL_LANGS.items()}[self.lang_choice], "chosen by hand"
        # 2. language of the other pair -> switch pair, then predict there
        if l not in LANG_NAME:
            target = PAIR_OF[l]
            if self.build(target, page=0):
                self.te_in.setPlainText(txt)
                self.do_predict()
                self.statusBar().showMessage(f"Detected {ALL_LANGS[l]} ({how}) → switched to "
                                             f"{PAIR_LABEL[target]}.")
            return
        # 3. predict with this pair's models
        d = self.d
        toks = tokenise(clean_text(txt, l), l)
        X = d.vec.transform([" ".join(toks)])
        msg = f"Language: {LANG_NAME[l]} ({how}) · words the model looked at: {' '.join(toks) or '(none)'}"
        self.lbl_pred.setText(msg)
        self.statusBar().showMessage(f"Language: {LANG_NAME[l]} ({how}) · pair: {PAIR_LABEL[d.pair]}.")
        rows, preds = [], {}
        for n, m in d.models.items():
            p = m.predict(X)[0]
            preds[n] = p
            if hasattr(m, "predict_proba"):
                conf = f"{m.predict_proba(X).max():.0%}"
            else:
                conf = "n/a (margin-based)"
            rows.append([n + ("  ★ integrated" if n == d.chosen else ""), p, conf])
        fill(self.t_pred, ["Model", "Prediction", "Confidence"], rows)
        # plain-language answer (wording only; the prediction is the integrated model's, unchanged)
        label = preds[d.chosen]
        agree = sum(p == label for p in preds.values())
        chosen_m = d.models[d.chosen]
        prob = chosen_m.predict_proba(X).max() if hasattr(chosen_m, "predict_proba") else None
        if X.nnz == 0:
            sentence = ("The model is unsure: none of these words appeared in the training reviews, "
                        "so this is only a guess.")
        else:
            ok = lambda need: agree >= need[0] and (prob is None or prob >= need[1])
            level = "very sure" if ok(VERY_SURE) else ("fairly sure" if ok(FAIRLY_SURE) else "unsure")
            why = f"{agree} of the 4 models agree" + (f"; the integrated model gives it {prob:.0%}" if prob is not None else "")
            # one sentence; the badge above already says the label
            sentence = f"The model is {level}: {why}" + (", so treat this as a guess." if level == "unsure" else ".")
        self.show_verdict(label, sentence)
        m = d.models[d.chosen]
        if not (hasattr(m, "coef_") or hasattr(m, "feature_log_prob_")):
            m = d.models["Logistic Regression"]  # tree ensembles have no per-class word weights
        pred = m.predict(X)[0]
        c = list(m.classes_).index(pred)
        idx = X.nonzero()[1]
        if hasattr(m, "coef_"):
            w_c = lambda i: m.coef_[c, i]
        else:  # Naive Bayes: log-odds of the word for this class vs the other classes
            others = [k for k in range(len(m.classes_)) if k != c]
            w_c = lambda i: m.feature_log_prob_[c, i] - m.feature_log_prob_[others, i].mean()
        contrib = sorted(((d.terms[i], float(X[0, i] * w_c(i))) for i in idx), key=lambda t: -t[1])[:8]
        self.lbl_why.setText(f"Positive numbers pushed the model toward '{pred}', negative numbers pushed against "
                             f"it ({[n for n, mm in d.models.items() if mm is m][0]} word weights).")
        fill(self.t_why, ["Term", "Contribution"], contrib)

    # --------------------------------------------------- 4. model evaluation
    def tab_models(self, w):
        d = self.d
        res = d.out("model_results.csv")
        lay = tab_layout(w)
        acc = float(res.set_index("model").loc[d.chosen, "accuracy"])
        pc = d.per_class.set_index("class").f1
        lay.addWidget(caption(
            "how well each of the four models did on test reviews they had never seen, which reviews they "
            "mixed up, and whether a model trained on one language works on the other.",
            f"The model the app uses ({d.chosen}) labels {acc:.0%} of unseen reviews correctly. It is best at "
            f"{pc.idxmax()} reviews and worst at {pc.idxmin()} ones."))
        lay.addWidget(heading("Test results", tip_for("validation")))
        lay.addWidget(note(f"All four models on unseen test reviews. The app uses {d.chosen}, chosen on separate "
                           f"validation reviews (last column)."))
        t_res = make_table(["Model", "Accuracy", "Macro precision", "Macro recall", "Macro F1",
                            "Validation macro F1"], res.values.tolist())
        # Fixed height = header + all rows, so all four models are always visible (no inner scrolling).
        t_res.setFixedHeight(t_res.horizontalHeader().sizeHint().height()
                             + sum(t_res.rowHeight(i) for i in range(t_res.rowCount())) + 4)
        lay.addWidget(t_res)
        lay.addWidget(heading("Results per language"))     # full width: 7 columns
        bl = d.out("model_results_by_language.csv")
        t_lang = make_table(["Model", "Language", "n test", "Accuracy", "Precision",
                             "Recall", "Macro F1"], bl.values.tolist())
        t_lang.setMinimumHeight(260)
        lay.addWidget(t_lang)
        body = QHBoxLayout()
        left = QVBoxLayout()
        left.addWidget(heading(f"Results per class ({d.chosen})", NEUTRAL_TIP))
        left.addWidget(make_table(d.per_class.columns.tolist(), d.per_class.values.tolist()))
        body.addLayout(left, 3)
        right = QVBoxLayout()
        top = QHBoxLayout()
        top.addWidget(heading("Confusion matrix",
                              "Each square counts test reviews: the row is what the review really is, the "
                              "column is what the model said. The diagonal = correct answers."))
        self.cb_cm = QComboBox()
        self.cb_cm.addItems(list(d.models))
        self.cb_cm.setCurrentText(d.chosen)
        top.addWidget(self.cb_cm)
        right.addLayout(top)
        self.fig_cm = Figure(figsize=(4, 3.6), dpi=70, layout="constrained")
        self.cv_cm = Canvas(self.fig_cm)
        self.cv_cm.setMinimumSize(340, 300)
        right.addWidget(self.cv_cm)
        body.addLayout(right, 2)
        lay.addLayout(body, 3)
        self.cb_cm.currentIndexChanged.connect(self.draw_cm)
        self.draw_cm()
        lay.addWidget(heading("Cross-lingual transfer", tip_for("cross")))
        lay.addWidget(note("Does a model trained on one language work on the other? Macro-F1 of joint, separate "
                           "and cross-lingual models."))
        st = d.out("strategy_comparison.csv")
        lay.addWidget(make_table(["Model", "Tested on", "Joint F1", "Separate F1", "Cross-lingual direction",
                                  "Cross-lingual F1", "Vocab overlap"], st.values.tolist()), 2)
        lay.addWidget(heading("Wrong predictions"))
        lay.addWidget(note("Said positive for a negative review, or the reverse. E-mails, phone numbers and "
                           "postcodes are masked."))
        er = d.out("error_examples.csv")
        er = er[~er.text_raw.map(text_hash).isin(d.exclude)]       # never show excluded reviews
        er = er.assign(text_raw=er.text_raw.map(mask_pii))
        lay.addWidget(make_table(["Language", "App", "Review", "Stars", "True", "Predicted"],
                                 er[["language", "app_id", "text_raw", "rating", "label", "pred"]].values.tolist()), 3)

    def draw_cm(self):
        name = self.cb_cm.currentText()
        f = self.d.meta["files"][name]
        cm = self.d.out(f"confusion_{f}.csv", index_col=0).values
        self.fig_cm.clear()
        ax = self.fig_cm.add_subplot(111)
        ax.imshow(cm, cmap="Greys")
        no_frame(ax)
        ax.set_xticks(range(3)); ax.set_xticklabels(LABELS, rotation=30)
        ax.set_yticks(range(3)); ax.set_yticklabels(LABELS)
        ax.set_xlabel("What the model said"); ax.set_ylabel("What the review really is")
        ax.set_title(f"Confusion matrix · {name}")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else TEXT)
        self.cv_cm.draw()

    # ------------------------------------------------------ 5. interpretation
    def tab_interp(self, w):
        d = self.d
        lay = tab_layout(w)
        S = interp_summary(d)
        # 1) four key numbers
        row = QHBoxLayout()
        row.setSpacing(16)
        for value, line in S["cards"]:
            row.addWidget(card("", value, line), 1)
        lay.addLayout(row)
        # 2) in-language vs cross-lingual macro-F1, per direction
        fig = Figure(figsize=(8, 2.4), dpi=70, layout="constrained")
        ax = fig.add_subplot(111)
        y = np.arange(len(S["chart"]))
        for k, (col, name, color) in enumerate([(1, "in-language", LANG_COLORS[0]),
                                                (2, "cross-lingual", LANG_COLORS[1])]):
            vals = [r[col] for r in S["chart"]]
            ax.barh(y - 0.17 + k * 0.34, vals, 0.3, color=color, label=name)
            for i, v in enumerate(vals):
                ax.text(v + 0.005, y[i] - 0.17 + k * 0.34, f"{v:.2f}", va="center", color=TEXT)
        ax.set_yticks(y); ax.set_yticklabels([r[0] for r in S["chart"]])
        ax.invert_yaxis()
        ax.set_xlim(0, max(r[1] for r in S["chart"]) * 1.15)
        ax.set_xlabel("Macro-F1 on the tested language (mean of the four models)")
        ax.set_title("In-language vs cross-lingual macro-F1")
        ax.legend(ncol=2, loc="lower right")
        cv = Canvas(fig)
        cv.setFixedHeight(220)
        lay.addWidget(cv)
        # 3) three short cards
        row = QHBoxLayout()
        row.setSpacing(16)
        for title, bullets in S["sections"]:
            f = QFrame()
            f.setObjectName("card")
            c = QVBoxLayout(f)
            c.setContentsMargins(24, 24, 24, 24)
            c.setSpacing(10)
            c.addWidget(heading(title))
            for b in bullets:
                l = QLabel("• " + b)
                l.setWordWrap(True)
                l.setTextFormat(Qt.TextFormat.RichText)
                c.addWidget(l)
            c.addStretch()
            row.addWidget(f, 1)
        lay.addLayout(row)
        # 4) the full text, folded away
        btn = QPushButton("Show details")
        btn.setObjectName("secondary")
        btn.setCheckable(True)
        te = QTextEdit()
        te.setReadOnly(True)
        te.setPlainText(interpretation(d))
        te.setMinimumHeight(520)
        te.setVisible(False)
        btn.toggled.connect(lambda on: (te.setVisible(on), btn.setText("Hide details" if on else "Show details")))
        lay.addWidget(btn, 0, Qt.AlignmentFlag.AlignLeft)
        lay.addWidget(te)
        lay.addStretch()


def in_language_f1(st, direction):
    """Mean macro-F1 of the four models trained AND tested on the language this direction is tested on."""
    tested = direction.split("tested on ")[1]
    return st[st.evaluated_on == tested].separate_macro_f1.mean()


def interp_summary(d):
    """Short version of interpretation(): 4 key numbers, chart data and 3 lists of bullets.
    Every number comes from the selected pair's CSV files, split and models."""
    names = d.P["langs"]
    res = d.out("model_results.csv").set_index("model")
    bl = d.out("model_results_by_language.csv")
    st = d.out("strategy_comparison.csv")
    pc = d.per_class.set_index("class")
    sp = d.split
    tr, te = sp[sp.split == "train"], sp[sp.split == "test"]
    majority = tr.label.value_counts().idxmax()
    base = f1_score(te.label, [majority] * len(te), average="macro", labels=LABELS)
    acc = res.loc[d.chosen, "accuracy"]
    weak, strong = pc.f1.idxmin(), pc.f1.idxmax()
    gap = (st.joint_macro_f1 - st.separate_macro_f1).abs().mean()
    cross, inlang = st.cross_lingual_macro_f1.mean(), st.separate_macro_f1.mean()
    lang_f1 = bl.groupby("language").macro_f1.mean()
    hi, lo = lang_f1.idxmax(), lang_f1.idxmin()
    B = lambda x: f"<b>{x}</b>"
    cards = [
        (f"{acc:.0%}", f"accuracy of {d.chosen}, the model the app uses"),
        (f"{pc.f1['neutral']:.2f}", "neutral-class F1: " + ("the hardest class" if weak == "neutral"
                                                           else f"(hardest class: {weak})")),
        (f"{gap:.3f}", "joint vs separate macro-F1 difference: one model is enough"),
        (f"{cross:.2f}", f"cross-lingual macro-F1, against {inlang:.2f} in-language: models don't transfer well"),
    ]
    chart = [(dr.replace("trained on ", "").replace(" -> tested on ", " → "),
              in_language_f1(st, dr), g.cross_lingual_macro_f1.mean())
             for dr, g in st.groupby("cross_lingual_direction", sort=False)]
    show = [
        f"{d.chosen} labels {B(f'{acc:.0%}')} of unseen test reviews correctly; always guessing "
        f"'{majority}' gives macro-F1 {B(f'{base:.2f}')}.",
        f"The four models score close together: macro-F1 from {B(f'{res.macro_f1.min():.2f}')} "
        f"to {B(f'{res.macro_f1.max():.2f}')}.",
        f"'{strong}' reviews are easiest (F1 {B(f'{pc.f1[strong]:.2f}')}); '{weak}' reviews are hardest "
        f"(F1 {B(f'{pc.f1[weak]:.2f}')}).",
        f"{hi} scores higher than {lo}: mean macro-F1 {B(f'{lang_f1[hi]:.2f}')} vs "
        f"{B(f'{lang_f1[lo]:.2f}')}.",
    ]
    conclude = [
        f"One joint model is enough: it differs from separate per-language models by only "
        f"{B(f'{gap:.3f}')} macro-F1.",
        f"A model trained on one language drops to {B(f'{cross:.2f}')} macro-F1 on the other, "
        f"against {B(f'{inlang:.2f}')} in-language.",
        f"The two languages share only {B(f'{st.vocab_overlap_with_other_language.mean():.1%}')} of their "
        f"vocabulary, so word-based models carry little sentiment across.",
        f"Trust predictions most for '{strong}' and least for '{weak}': a rough signal, not a verdict.",
    ]
    limits = []
    if d.has_out("error_review.csv"):
        er = d.out("error_review.csv")
        noise = int(er.category.str.contains("label noise").sum())
        limits.append(f"Labels come from stars: in {B(len(er))} wrong predictions we checked, {B(noise)} texts "
                      f"disagreed with their stars.")
    (a, na), (b, nb) = names.items()
    short = {l: 100 * (d.df[d.df.language == l].n_tokens <= 3).mean() for l in names}
    limits.append(f"Short reviews carry little signal: {B(f'{short[a]:.0f}%')} of {na} and "
                  f"{B(f'{short[b]:.0f}%')} of {nb} reviews have 3 words or fewer.")
    overlap = int(te.text_tok.isin(set(tr.text_tok)).sum())
    if overlap:
        limits.append(f"{B(overlap)} test reviews have the same words as a training review, which slightly "
                      f"favours the scores.")
    limits.append("Reviews come from Google Play for 10 apps only, so results may not hold for other domains.")
    return {"cards": cards, "chart": chart,
            "sections": [("What the results show", show), ("What you can conclude", conclude),
                         ("Limitations", limits)]}


def interpretation(d):
    """Every sentence is built from the selected pair's CSV files, split and models."""
    names = d.P["langs"]                                     # {"en": "English", "fr": "French"}
    res = d.out("model_results.csv").sort_values("macro_f1", ascending=False)
    bl = d.out("model_results_by_language.csv")
    st = d.out("strategy_comparison.csv")
    eda = d.out("eda_summary.csv").set_index("language")
    sp = d.split
    tr, te = sp[sp.split == "train"], sp[sp.split == "test"]
    n_te = len(te)
    best, worst = res.iloc[0], res.iloc[-1]
    spread = best.macro_f1 - worst.macro_f1
    majority = tr.label.value_counts().idxmax()
    base = f1_score(te.label, [majority] * n_te, average="macro", labels=LABELS)
    L = [f"{d.P['title'].upper()} — WHAT THE RESULTS SHOW "
         f"(computed from {n_te:,} untouched test reviews)\n"]

    # models
    spread3 = best.macro_f1 - res.iloc[-2].macro_f1          # spread without the weakest model
    L.append(f"• Best test macro-F1: {best.model} ({best.macro_f1:.3f}); lowest: {worst.model} "
             f"({worst.macro_f1:.3f}); spread {spread:.3f}. " +
             ("A gap this small is within sampling noise for this test size, so the four models should be "
              "treated as comparable rather than ranked." if spread < 0.05 else
              f"Without {worst.model} the other three are within {spread3:.3f} of each other."))
    L.append(f"• For comparison, always predicting the most common training label ('{majority}') gives "
             f"macro-F1 {base:.3f}.")
    chosen_test = float(res.set_index("model").loc[d.chosen, "macro_f1"])
    note = "" if d.chosen == best.model else (f" It is not the best model on the test set ({best.model} is, "
                                              f"by {best.macro_f1 - chosen_test:.3f}); switching after "
                                              f"seeing test results would be tuning on the test set.")
    L.append(f"• The integrated model is {d.chosen}, chosen by validation macro-F1 so the test set stayed "
             f"unseen.{note}")

    # classes, incl. neutral
    pc = d.per_class.set_index("class")
    weak, strong = pc.f1.idxmin(), pc.f1.idxmax()
    cls = (f"• Class behaviour ({d.chosen}): '{strong}' is the easiest class (F1 {pc.f1[strong]:.2f}); "
           f"'{weak}' is the hardest (F1 {pc.f1[weak]:.2f}, recall {pc.recall[weak]:.2f}).")
    if weak == "neutral":
        cs = [d.out(f"similarity_centroids_{l}.csv", index_col=0) for l in names]
        neg = ", ".join(f"{n} {c.loc['neutral', 'negative']:.2f}" for n, c in zip(names.values(), cs))
        pos = ", ".join(f"{n} {c.loc['neutral', 'positive']:.2f}" for n, c in zip(names.values(), cs))
        cls += (f" The average neutral review is very close in wording to the average negative one "
                f"(centroid cosine {neg}) and to the positive one ({pos}), so 3-star reviews share most of "
                f"their words with the other classes.")
    L.append(cls)

    # languages
    lang_f1 = bl.groupby("language").macro_f1.mean()
    hi, lo = lang_f1.idxmax(), lang_f1.idxmin()
    better = int((bl.pivot(index="model", columns="language", values="macro_f1")[hi]
                  > bl.pivot(index="model", columns="language", values="macro_f1")[lo]).sum())
    L.append(f"• Languages: {hi} scores higher than {lo} (mean macro-F1 over the four models "
             f"{lang_f1[hi]:.3f} vs {lang_f1[lo]:.3f}; higher for {better} of 4 models).")

    # joint vs separate
    gap = (st.joint_macro_f1 - st.separate_macro_f1)
    L.append(f"• Joint vs separate models: the difference is {gap.abs().mean():.3f} macro-F1 on average "
             f"(largest {gap.abs().max():.3f}), so one joint model serves both languages without a clear penalty.")

    # cross-lingual, both directions
    for direction, g in st.groupby("cross_lingual_direction", sort=False):
        L.append(f"• Cross-lingual, {direction}: macro-F1 {g.cross_lingual_macro_f1.min():.3f}–"
                 f"{g.cross_lingual_macro_f1.max():.3f} over the four models (mean "
                 f"{g.cross_lingual_macro_f1.mean():.3f}), against {in_language_f1(st, direction):.3f} for models "
                 f"trained on the tested language itself; vocabulary overlap "
                 f"{g.vocab_overlap_with_other_language.iloc[0]:.1%}.")

    # what is shared: frequent shared words vs sentiment words
    (a, na), (b, nb) = names.items()
    cnt = {l: Counter(t for s in tr[tr.language == l].text_tok.fillna("") for t in s.split()) for l in names}
    shared = sorted(set(cnt[a]) & set(cnt[b]), key=lambda w: -min(cnt[a][w], cnt[b][w]))
    m = d.models[d.chosen] if hasattr(d.models[d.chosen], "coef_") else d.models["Logistic Regression"]
    vocab = d.vec.vocabulary_
    classes = list(m.classes_)

    def strongest(lang, k=15):
        """The k unigrams pushing most to 'positive' and the k pushing most to 'negative' in this language."""
        uni = [w for w, c in cnt[lang].items() if c >= 5 and w in vocab]
        out = []
        for cl in ("positive", "negative"):
            wts = m.coef_[classes.index(cl)]
            out += sorted(uni, key=lambda w: -wts[vocab[w]])[:k]
        return out

    model_name = d.chosen if m is d.models[d.chosen] else "Logistic Regression"
    strong_words = {l: strongest(l) for l in names}
    n_strong = sum(len(v) for v in strong_words.values())
    shared_strong = sorted({w for l, other in ((a, b), (b, a)) for w in strong_words[l] if cnt[other][w] >= 5})
    # "used in both": the rarer language has at least 20% of the other's count (excellent 28/18);
    # otherwise the word is common in one language and only appears a few times in the other (not 2122/5).
    both = [w for w in shared_strong if min(cnt[a][w], cnt[b][w]) >= 0.2 * max(cnt[a][w], cnt[b][w])]
    one_sided = [w for w in shared_strong if w not in both]
    unshared = []  # examples: 2 positive + 2 negative strong words per language that are not shared
    for l in names:
        half = len(strong_words[l]) // 2           # first half = positive, second half = negative
        for part in (strong_words[l][:half], strong_words[l][half:]):
            unshared += [w for w in part if w not in shared_strong][:2]
    fmt = lambda ws: ", ".join(f"{w} ({cnt[a][w]}/{cnt[b][w]})" for w in ws)
    top_shared = fmt(shared[:10])
    L.append(f"• What the two languages share: the words used most often in BOTH {na} and {nb} training "
             f"reviews are {top_shared or '(none)'} (counts {na}/{nb}).")
    if not shared_strong:
        L.append(f"• Sentiment words: none of the {n_strong} strongest sentiment words of the {model_name} model "
                 f"({len(strong_words[a])} per language) occurs at least 5 times in the other language "
                 f"(e.g. {', '.join(unshared[:6])}). Transfer can only use the few shared words above.")
    else:
        L.append(f"• Sentiment words: of the {n_strong} strongest sentiment words of the {model_name} model "
                 f"({len(strong_words[a])} per language), {len(shared_strong)} also occur at least 5 times in the "
                 f"other language. Used a lot in both: {fmt(both) or '(none)'}. Common in one language but only a "
                 f"few times in the other: {fmt(one_sided) or '(none)'}. Not shared at all, e.g.: "
                 f"{', '.join(unshared[:8])}.")
        L.append(f"• So the transfer that does happen runs through names and other words both languages use, "
                 f"a few identically spelled sentiment words and words borrowed from one language into the "
                 f"other; most of each language's own sentiment vocabulary does not carry over.")

    # conclusions
    L.append("\nWHAT USERS CAN CONCLUDE\n")
    L.append(f"• Predictions are most reliable for '{strong}' and least reliable for '{weak}'; treat them as a "
             f"rough polarity signal, not a verdict on a single review.")
    if d.has_out("error_review.csv"):
        er = d.out("error_review.csv")
        noise = int(er.category.str.contains("label noise").sum())
        empty = int(er.category.str.contains("no known words").sum())
        L.append(f"• Labels come from star ratings. In the manual review of {len(er)} wrong positive↔negative "
                 f"predictions, {noise} were label noise (the text disagrees with the stars) and {empty} had no "
                 f"word the model knows (see the Models page).")

    # limitations, measured on this pair's data
    L.append("\nLIKELY LIMITATIONS\n")
    short = ", ".join(f"{n} {100 * (d.df[d.df.language == l].n_tokens <= 3).mean():.0f}%" for l, n in names.items())
    med = ", ".join(f"{n} {eda.loc[n, 'median_tokens']:.0f}" for n in names.values())
    L.append(f"• Short reviews carry little signal: median length in tokens is {med}; reviews with 3 tokens or "
             f"fewer: {short}.")
    trset = set(tr.text_tok)
    overlap = int(te.text_tok.isin(trset).sum())
    L.append(f"• Test reviews whose token text also occurs in the training set: {overlap} of {n_te:,}"
             + (" (none: duplicates were removed on the final tokens)." if overlap == 0 else
                " (these slightly favour the scores)."))
    dates = pd.to_datetime(d.df.review_date, errors="coerce")
    span = ", ".join(f"{n} {dates[d.df.language == l].min():%Y-%m-%d} to {dates[d.df.language == l].max():%Y-%m-%d}"
                     for l, n in names.items())
    L.append(f"• Reviews cover different periods per language ({span}) and come from Google Play for "
             f"10 apps, so results may not generalise to other domains.")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="Offline sentiment dashboard")
    ap.add_argument("--pair", choices=list(PAIRS), default="en_fr",
                    help="pair shown first (default: en_fr); can be switched in the window")
    args, qt_args = ap.parse_known_args()
    app = QApplication([sys.argv[0]] + qt_args)
    apply_theme(app)
    win = Window(args.pair)
    win.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
