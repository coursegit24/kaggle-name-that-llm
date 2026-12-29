"""Feature extraction for LLM authorship attribution (Name That LLM).

All features are computed from the response text alone, because the hidden
test set exposes only (id, text). Prompt ids are used only for grouping folds.
"""
import re
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
SENT_RE = re.compile(r"(?<=[.!?])[\"'”’)]*\s+")

HEDGES = ["may", "might", "could", "perhaps", "possibly", "likely", "often", "generally",
          "typically", "somewhat", "arguably", "usually", "tend", "tends", "suggest", "suggests",
          "can", "sometimes", "probably", "appear", "appears", "seem", "seems"]
DISCOURSE = ["however", "moreover", "furthermore", "thus", "therefore", "indeed", "notably",
             "ultimately", "yet", "still", "also", "rather", "instead", "meanwhile", "consequently",
             "hence", "in fact", "for example", "for instance", "in other words", "overall",
             "while", "although", "though", "because", "but", "and", "or", "so"]
FUNC = ["the", "of", "to", "a", "in", "that", "is", "it", "as", "with", "for", "on", "by", "this",
        "which", "not", "are", "be", "from", "at", "its", "their", "an", "was", "has", "have",
        "more", "than", "into", "when", "what", "they", "we", "our", "one", "only", "even"]

PUNCT = {
    "emdash": "—", "endash": "–", "ellipsis_uni": "…", "semicolon": ";", "colon": ":",
    "excl": "!", "quest": "?", "comma": ",", "period": ".", "lparen": "(", "hyphen": "-",
    "rsquo": "’", "lsquo": "‘", "ldquo": "“", "rdquo": "”", "straight_apos": "'",
    "straight_dq": '"', "slash": "/", "amp": "&", "pct": "%",
}


def _safe_div(a, b):
    return a / b if b else 0.0


def stylometry_one(text: str) -> dict:
    t = text if isinstance(text, str) else ""
    n_chars = len(t)
    words = WORD_RE.findall(t)
    lw = [w.lower().replace("’", "'") for w in words]
    n_words = len(words)
    f = {}
    f["n_chars"] = n_chars
    f["log_chars"] = np.log1p(n_chars)
    f["n_words"] = n_words
    f["log_words"] = np.log1p(n_words)
    per_k = 1000.0 / max(n_chars, 1)
    per_w = 100.0 / max(n_words, 1)
    # punctuation / typography (per 1000 chars)
    for name, ch in PUNCT.items():
        f["p_" + name] = t.count(ch) * per_k
    f["p_ellipsis_ascii"] = t.count("...") * per_k
    f["p_spaced_hyphen"] = t.count(" - ") * per_k
    f["p_double_space"] = t.count("  ") * per_k
    f["ends_period"] = float(t.rstrip().endswith("."))
    f["starts_upper"] = float(bool(t[:1].isupper()))
    # markdown structure
    f["md_bold"] = len(re.findall(r"\*\*[^*]+\*\*", t)) * per_k
    f["md_italic"] = len(re.findall(r"(?<!\*)\*[^*\s][^*]*\*(?!\*)", t)) * per_k
    f["md_header"] = len(re.findall(r"(?m)^#{1,6}\s", t))
    f["md_bullet"] = len(re.findall(r"(?m)^\s*[-*•]\s", t))
    f["md_numbered"] = len(re.findall(r"(?m)^\s*\d+[.)]\s", t))
    f["md_code_fence"] = t.count("```")
    f["md_inline_code"] = t.count("`")
    f["newline"] = t.count("\n")
    # lexical diversity
    uniq = set(lw)
    f["ttr"] = _safe_div(len(uniq), n_words)
    counts = pd.Series(lw).value_counts() if lw else pd.Series(dtype=int)
    f["hapax_ratio"] = _safe_div(float((counts == 1).sum()), len(uniq))
    f["root_ttr"] = _safe_div(len(uniq), np.sqrt(max(n_words, 1)))
    wl = np.array([len(w) for w in words]) if words else np.array([0])
    f["word_len_mean"] = float(wl.mean())
    f["word_len_std"] = float(wl.std())
    f["long_word_ratio"] = float((wl >= 8).mean())
    f["short_word_ratio"] = float((wl <= 3).mean())
    f["cap_word_ratio"] = float(np.mean([w[0].isupper() for w in words])) if words else 0.0
    f["digit_ratio"] = sum(c.isdigit() for c in t) * per_k
    # sentence / paragraph burstiness
    sents = [s for s in SENT_RE.split(t.strip()) if s.strip()]
    sl = np.array([len(WORD_RE.findall(s)) for s in sents]) if sents else np.array([0])
    f["n_sents"] = len(sents)
    f["sent_len_mean"] = float(sl.mean())
    f["sent_len_std"] = float(sl.std())
    f["sent_len_max"] = float(sl.max())
    f["sent_len_min"] = float(sl.min())
    f["sent_len_cv"] = _safe_div(float(sl.std()), float(sl.mean()))
    paras = [p for p in re.split(r"\n\s*\n|\n", t) if p.strip()]
    f["n_paras"] = len(paras)
    f["chars_per_sent"] = _safe_div(n_chars, len(sents))
    # contractions
    contr = sum(1 for w in lw if "'" in w)
    f["contraction_rate"] = contr * per_w
    f["nt_rate"] = sum(1 for w in lw if w.endswith("n't")) * per_w
    # hedging / discourse / function words (per 100 words)
    cnt = pd.Series(lw).value_counts().to_dict() if lw else {}
    f["hedge_rate"] = sum(cnt.get(h, 0) for h in HEDGES) * per_w
    tl = " " + " ".join(lw) + " "
    for d in DISCOURSE:
        f["d_" + d.replace(" ", "_")] = tl.count(" " + d + " ") * per_w
    for fw in FUNC:
        f["fw_" + fw] = cnt.get(fw, 0) * per_w
    # opening / closing word signatures
    f["first_word_len"] = len(lw[0]) if lw else 0
    f["last_sent_len"] = float(sl[-1])
    return f


def stylometry_frame(texts) -> pd.DataFrame:
    return pd.DataFrame([stylometry_one(t) for t in texts])


class MultiViewVectorizer:
    """Word (1-2/1-3), case-preserved word, char_wb and char n-gram TF-IDF views."""

    def __init__(self, views="multi", min_df=2, sublinear=True):
        self.views = views
        common = dict(min_df=min_df, sublinear_tf=sublinear, dtype=np.float32)
        if views == "baseline":
            self.vecs = {"word": TfidfVectorizer(ngram_range=(1, 2), **common)}
        else:
            self.vecs = {
                "word": TfidfVectorizer(ngram_range=(1, 3), **common),
                "word_case": TfidfVectorizer(ngram_range=(1, 2), lowercase=False, **common),
                "char_wb": TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), **common),
                "char": TfidfVectorizer(analyzer="char", ngram_range=(2, 6), **common),
            }

    def fit(self, texts):
        for v in self.vecs.values():
            v.fit(texts)
        return self

    def transform(self, texts):
        return sparse.hstack([v.transform(texts) for v in self.vecs.values()], format="csr")

    def fit_transform(self, texts):
        return self.fit(texts).transform(texts)


class StyloScaler:
    def fit(self, df):
        self.cols = list(df.columns)
        self.sc = StandardScaler().fit(df.values)
        return self

    def transform(self, df):
        return self.sc.transform(df[self.cols].values).astype(np.float32)
