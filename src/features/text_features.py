"""Text features of the top-down model that are counted, not annotated.

    python -m src.features.text_features [--cohort irap wrap] [--out_dir DIR]

Writes ``<cohort>_text_features.csv`` to ``P.TEXT_FEATURES_DIR`` (or DIR), one row
per transcript of the cohort's dataset.

Disfluencies (family A) and conventional lexical measures (family B):

- ``filled_pauses``, ``false_starts``, ``repetitions``
- ``TTR`` (distinct words / words), ``open_closed_ratio`` (open-class /
  closed-class words), ``pronoun_noun_ratio`` (pronouns / (pronouns + nouns)),
  ``mean_zipf`` (mean Zipf frequency of the words wordfreq knows).

IRAP (Hebrew), from the judged transcripts with the transcribers' marks
(``P.IRAP_TRANSCRIPTS``):

- Disfluencies are the transcribers' marks: a filled pause is a hesitation word
  (e.g. a stretched "eh") or a ``^`` prolongation mark on a word; a false start is
  a word ending in ``-``; a repetition is a ``=segment=`` mark (one per closing
  ``=``), not counting marks around a filler alone.
- The lexical measures are computed on the fully cleaned text (repeated
  segments, false starts, fillers, bracketed non-verbal events and remaining
  marks removed), parsed by DictaBERT-parse. TTR counts lemmas over word tokens;
  the POS ratios count every token's universal POS tag (a ``cop`` dependency
  counts as an open-class copula); Zipf frequencies are looked up for the word
  tokens. Parses are cached in ``P.DICTABERT_CACHE``.

WRAP (English):

- ``mean_zipf`` over the surface words of the ``%mor`` tier (punctuation-only
  entries dropped, ``_``-joined compounds split, possessive ``'s`` removed).
- ``correct_ciu``: the number of distinct content information units (1-23) the
  transcribers coded as ``[+ N]`` postcodes.
- The other family A/B features are WRAP's own CLAN measures from
  ``P.WRAP_SPEECH_FEATURES_XLSX``: Filled_Pauses, Retracing (false starts),
  Repetition, TTR, Open_Closed and Pronoun_Index.
"""
from __future__ import annotations

import argparse
import atexit
import hashlib
import re
import shelve
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.paths import P

COHORTS = ("irap", "wrap")
KEYS = {"irap": ["record_id", "redcap_event_name"], "wrap": ["participant_id", "VisNo"]}
FEATURES = ["filled_pauses", "false_starts", "repetitions", "TTR", "open_closed_ratio",
            "pronoun_noun_ratio", "mean_zipf"]
OUTPUT_NAME = "{cohort}_text_features.csv"

# --- IRAP: transcriber marks -------------------------------------------------------
HEB_FILLER_RE = re.compile(r"^(?:אה-הא|אההא|אהמ+|אמ+|אהה+|ממ+|מהמ)$")
FILLER_PATTERNS = [r"\bאה-הא\b", r"\bאההא\b", r"\bאהמ+\b", r"\bאמ+\b", r"\bאהה+\b",
                   r"\bממ+\b", r"\bמהמ\b"]
PROLONGATION = "^"
WORD_RE = re.compile(r"[A-Za-zא-ת0-9]+(?:['’׳-][A-Za-zא-ת0-9]+)*-?")
SENTENCE_RE = re.compile(r"[.!?;\n]+")
#: The closing ``=`` of a ``=repeated segment=`` mark (one per repetition).
REPETITION_CLOSE_RE = re.compile(r"(?<=\S)=(?!\w)")
REPETITION_SPAN_RE = re.compile(r"(?<![^\s'])=(?P<segment>[^=\s][^=]*?)=(?!\w)")


def tokenize_sentences(text: str) -> list[list[str]]:
    return [toks for part in SENTENCE_RE.split(text) if (toks := WORD_RE.findall(part))]


def irap_disfluencies(text) -> dict:
    """Filled pauses, false starts and repetitions from the transcribers' marks."""
    out = {"filled_pauses": 0, "false_starts": 0, "repetitions": 0}
    if not isinstance(text, str):
        return out
    filler_marks = sum(all(HEB_FILLER_RE.match(w)
                           for w in m["segment"].replace(PROLONGATION, "").split())
                       for m in REPETITION_SPAN_RE.finditer(text))
    out["repetitions"] = len(REPETITION_CLOSE_RE.findall(text)) - filler_marks
    # A prolongation mark is a filled pause; removed first so it never splits a word.
    out["filled_pauses"] = text.count(PROLONGATION)
    text = text.replace(PROLONGATION, "")
    for tokens in tokenize_sentences(text):
        for token in tokens:
            if token.endswith("-") and len(token) > 1:
                out["false_starts"] += 1
            elif HEB_FILLER_RE.match(token.lower()):
                out["filled_pauses"] += 1
    return out


def irap_clean(text) -> str:
    """The transcript without repetitions, false starts, fillers, non-verbal events or marks."""
    if not isinstance(text, str) or not text.strip():
        return text
    s = pd.Series([text])
    s = s.str.replace(r"(?<!\S)#?NAME\?(?!\S)", "", regex=True)   # spreadsheet error cells
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()
    s = s.str.replace(r"=[^=]+=", "", regex=True).str.strip()       # repeated segments
    while True:                                                     # false starts, chained
        stripped = s.str.replace(r"\b\w+\^?-(?!\w)", "", regex=True)
        if stripped.equals(s):
            break
        s = stripped
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    for pat in FILLER_PATTERNS:
        s = s.str.replace(pat, "", regex=True)
    s = s.str.replace(r"\^", "", regex=True)
    s = s.str.replace(r"\s{2,}", " ", regex=True).str.strip()
    for pat in (r"<[^>]*>", r"\([^)]*\)", r"\[[^\]]*\]"):           # non-verbal events
        s = s.str.replace(pat, "", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    for pat in (r"<SN>", r"<CN>", r"\(\(", r"\)\)", r"[()]",
                r"~", r"\+", r"\^", r"#", r"\$", r"=", r"@"):
        s = s.str.replace(pat, "", regex=True)
    return s.str.replace(r"\s+", " ", regex=True).str.strip().iloc[0]


# --- IRAP: DictaBERT-parse ----------------------------------------------------------
DICTABERT = "dicta-il/dictabert-parse"
OPEN_CLASS = {"ADJ", "ADV", "COP", "NOUN", "PROPN", "VERB"}
CLOSED_CLASS = {"ADP", "AUX", "CCONJ", "DET", "NUM", "PART", "PRON", "SCONJ"}
_cache = None
_model = None


def _shelf():
    global _cache
    if _cache is None:
        Path(P.DICTABERT_CACHE).parent.mkdir(parents=True, exist_ok=True)
        _cache = shelve.open(str(P.DICTABERT_CACHE))
        atexit.register(_cache.close)
    return _cache


def parse(text: str) -> list[list[tuple[str, str, str, str]]]:
    """(form, lemma, upos, deprel) per token, per sentence (sentences split on . ! ? newline)."""
    if not isinstance(text, str) or not text.strip():
        return []
    cache = _shelf()
    key = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if key in cache:
        return cache[key]
    global _model
    if _model is None:
        from transformers import AutoModel, AutoTokenizer
        _model = (AutoModel.from_pretrained(DICTABERT, trust_remote_code=True).eval(),
                  AutoTokenizer.from_pretrained(DICTABERT, trust_remote_code=True))
    chunks = [c.strip() for c in re.split(r"[.!?\n]+", text) if c.strip()]
    parsed = []
    if chunks:
        for lines in _model[0].predict(chunks, _model[1], output_style="ud"):
            sentence = []
            for line in lines:
                fields = line.split("\t")
                if line and not line.startswith("#") and len(fields) >= 8 and "-" not in fields[0]:
                    sentence.append((fields[1], fields[2], fields[3], fields[7]))
            parsed.append(sentence)
    cache[key] = parsed
    return parsed


def zipf_mean(tokens: list[str], lang: str) -> float:
    """Mean Zipf frequency over the tokens wordfreq knows (NaN if none)."""
    from wordfreq import zipf_frequency
    zipfs = np.array([zipf_frequency(t, lang) for t in tokens], dtype=float)
    known = zipfs[zipfs > 0]
    return float(np.mean(known)) if len(known) else np.nan


def irap_lexical(text) -> dict:
    parsed = parse(text)
    tag = lambda upos, deprel: "COP" if deprel == "cop" else upos  # noqa: E731
    # Word tokens: the parse's tokens whose form (stray "_" removed) is a word.
    words = [((form or "").strip("_"), lemma) for sentence in parsed
             for form, lemma, _, _ in sentence if WORD_RE.search((form or "").strip("_"))]
    lemmas = {form if (not lemma or lemma == "[BLANK]" or lemma.startswith("##")) else lemma
              for form, lemma in words}
    pos = Counter(tag(upos, deprel) for sentence in parsed for _, _, upos, deprel in sentence)
    open_n = sum(n for t, n in pos.items() if t in OPEN_CLASS)
    closed_n = sum(n for t, n in pos.items() if t in CLOSED_CLASS)
    nouns = pos.get("NOUN", 0) + pos.get("PROPN", 0)
    pron = pos.get("PRON", 0)
    return {
        "TTR": len(lemmas) / len(words) if words else 0.0,
        "open_closed_ratio": open_n / closed_n if pos and closed_n else np.nan,
        "pronoun_noun_ratio": pron / (pron + nouns) if pos and pron + nouns else np.nan,
        "mean_zipf": zipf_mean([form for form, _ in words], "he") if words else np.nan,
    }


def irap_features() -> pd.DataFrame:
    keys = pd.read_csv(P.IRAP_DATASET, dtype={"record_id": str},
                       usecols=KEYS["irap"], encoding="utf-8-sig")
    texts = pd.read_csv(P.IRAP_TRANSCRIPTS, dtype={"record_id": str}, encoding="utf-8-sig")
    df = keys.merge(texts[KEYS["irap"] + ["participant_string"]], on=KEYS["irap"],
                    how="left", validate="one_to_one")
    if df["participant_string"].isna().any():
        raise SystemExit(f"{P.IRAP_TRANSCRIPTS} lacks a transcript for a dataset row")
    rows = [{**irap_disfluencies(t), **irap_lexical(irap_clean(t))}
            for t in df["participant_string"]]
    return pd.concat([df[KEYS["irap"]], pd.DataFrame(rows, columns=FEATURES)], axis=1)


# --- WRAP --------------------------------------------------------------------------
CIU_POSTCODE_RE = re.compile(r"\[\+\s*(\d+)\]")
N_CIU = 23
#: Column of the speech-features export -> feature.
SPEECH_FEATURE_COLUMNS = {"Filled_Pauses": "filled_pauses", "Retracing": "false_starts",
                          "Repetition": "repetitions", "TTR": "TTR",
                          "Open_Closed": "open_closed_ratio",
                          "Pronoun_Index": "pronoun_noun_ratio"}


def wrap_correct_ciu(raw_chat_text) -> int:
    """Distinct content information units (1-23) coded as ``[+ N]`` postcodes."""
    if not isinstance(raw_chat_text, str):
        return 0
    return len({int(n) for n in CIU_POSTCODE_RE.findall(raw_chat_text)} & set(range(1, N_CIU + 1)))


def wrap_zipf_tokens(mor_words) -> list[str]:
    out = []
    for tok in (mor_words or "").split() if isinstance(mor_words, str) else []:
        if not re.search(r"[A-Za-z]", tok):
            continue
        for piece in tok.split("_"):
            if piece:
                m = re.match(r"^(.+)'s$", piece, re.IGNORECASE)
                out.append(m.group(1) if m else piece)
    return out


def wrap_speech_features() -> pd.DataFrame:
    x = pd.read_excel(P.WRAP_SPEECH_FEATURES_XLSX, header=1).rename(columns=SPEECH_FEATURE_COLUMNS)
    x["participant_id"] = x["WRAPNo"].map(lambda v: str(v).zfill(4) if str(v).isdigit() else str(v))
    x["VisNo"] = pd.to_numeric(x["visno"], errors="coerce").astype("Int64")
    x = x[KEYS["wrap"] + list(SPEECH_FEATURE_COLUMNS.values())]
    if x.duplicated(KEYS["wrap"]).any():
        raise SystemExit(f"{P.WRAP_SPEECH_FEATURES_XLSX} is not unique on (WRAPNo, visno)")
    return x


def wrap_features() -> pd.DataFrame:
    keys = pd.read_csv(P.WRAP_DATASET, dtype={"participant_id": str}, usecols=KEYS["wrap"])
    keys["VisNo"] = keys["VisNo"].astype("Int64")
    t = pd.read_csv(P.WRAP_TRANSCRIPTS, dtype=str, encoding="utf-8-sig")
    t["VisNo"] = pd.to_numeric(t["wrap_visit"], errors="coerce").astype("Int64")
    if len(keys) != len(t):   # the dataset keeps every transcript with text
        t = t[t["clean_text"].fillna("").str.strip() != ""]
    # Row for row: transcript keys need not be unique (an unreadable visit number).
    if not (keys["participant_id"].to_numpy() == t["participant_id"].to_numpy()).all():
        raise SystemExit(f"{P.WRAP_DATASET} and {P.WRAP_TRANSCRIPTS} are not row-aligned")
    df = keys.reset_index(drop=True)
    t = t.reset_index(drop=True)
    df["mean_zipf"] = [zipf_mean(w, "en") if (w := wrap_zipf_tokens(m)) else np.nan
                       for m in t["mor_words"]]
    df["correct_ciu"] = [wrap_correct_ciu(r) for r in t["raw_chat_text"]]
    df = df.merge(wrap_speech_features(), on=KEYS["wrap"], how="left")
    return df[KEYS["wrap"] + FEATURES + ["correct_ciu"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", nargs="+", choices=COHORTS, default=list(COHORTS))
    ap.add_argument("--out_dir", type=Path, default=None,
                    help="default: data_paths.TEXT_FEATURES_DIR")
    args = ap.parse_args()
    out_dir = args.out_dir or P.TEXT_FEATURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for cohort in args.cohort:
        df = irap_features() if cohort == "irap" else wrap_features()
        path = out_dir / OUTPUT_NAME.format(cohort=cohort)
        df.to_csv(path, index=False)
        print(f"wrote {path}: {len(df)} rows")


if __name__ == "__main__":
    main()
