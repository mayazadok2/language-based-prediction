"""Annotate the Cookie Theft transcripts with yes/no prompts, using a local LLM.

Each prompt in ``prompts/`` is sent as the system message, with one transcript as
the user message, to Qwen3.5-9B, and the answer is parsed into 1 (yes) / 0 (no).
The model runs locally on a GPU; no transcript leaves the machine.

Two prompt sets (``--variable_set``):

- ``yes_no``: ``prompts/yes_no_prompts.csv``, the 11 yes/no variables, written
  to ``<cohort>_annotations.csv``.
- ``ciu``: ``prompts/ciu_prompts.csv``, one prompt per content information unit
  (``src.features.ciu_items``), written to ``<cohort>_annotations_ciu.csv``.
  IRAP's ``correct_ciu`` is their sum. WRAP's comes from the transcribers' CIU
  codes instead; the WRAP CIU prompts are run only on the subset that was also
  annotated by hand (``--keys``), for the alternative annotator test.

Population: the cohort's modelled rows, computed from the dataset as the
pipeline selects them: a non-empty transcript, a complete cognitive battery,
and a label for at least one main task (APOE4 or the amyloid measure).

Each prompt is answered in up to three rounds, each one only on the rows that
no earlier round resolved (an unparseable answer, or one cut off at the token
limit):

1. thinking mode, up to 1024 new tokens (every row);
2. thinking mode, up to 4096 new tokens;
3. non-thinking mode, up to 1024 new tokens.

A row's label is the earliest round's, else NA. Sampling follows the model
card: thinking T=1.0, top_p=0.95; non-thinking T=0.7, top_p=0.8; top_k=20 in
both; ``--seed`` fixes the random state.

Every answer is appended to ``<out_dir>/raw/round<N>/<variable>.jsonl`` as it is
generated, so a stopped job resumes where it left off when run again with the
same ``--out_dir``. The label CSV is rebuilt from these files at the end.

Usage:
    python -m src.features.annotate --cohort irap
    python -m src.features.annotate --cohort irap --variable_set ciu
    python -m src.features.annotate --cohort wrap
    python -m src.features.annotate --cohort wrap --variable_set ciu --keys <keys.csv>
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.ciu_items import CIU_COLUMNS
from src.paths import P

REPO = Path(__file__).resolve().parents[2]
PROMPT_FILES = {"yes_no": REPO / "prompts" / "yes_no_prompts.csv",
                "ciu": REPO / "prompts" / "ciu_prompts.csv"}
OUTPUT_SUFFIX = {"yes_no": "", "ciu": "_ciu"}
MODEL = "Qwen/Qwen3.5-9B"

#: Per cohort: dataset, transcript column, row key (as written to the output),
#: the dataset's name for the key's participant column, the column that is
#: present only for a complete cognitive battery, and the main-task label columns.
COHORTS = {
    "irap": {"dataset": "IRAP_DATASET", "text": "participant_string",
             "keys": ["record_id", "redcap_event_name"], "id_col": "record_id",
             "labels": ["apoe_result", "abpetsuvr09_totalroi"]},
    "wrap": {"dataset": "WRAP_DATASET", "text": "clean_text",
             "keys": ["record_id", "VisNo"], "id_col": "participant_id",
             "labels": ["apoe_result", "pib_index"]},
}

#: (thinking mode, max new tokens) of each round.
ROUNDS = [(True, 1024), (True, 4096), (False, 1024)]
SAMPLING = {
    True: {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
           "min_p": 0.0, "repetition_penalty": 1.0},
    False: {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
            "min_p": 0.0, "repetition_penalty": 1.0},
}

log = logging.getLogger("annotate")


# --- Inputs ----------------------------------------------------------------------

def cognition_complete(cohort: str, df: pd.DataFrame) -> pd.Series:
    """Rows with the complete cognitive battery the cognitive model is fit on."""
    if cohort == "irap":
        # Present exactly when all 13 tests are (domain means do not skip NA).
        return df["overall_cognition_z"].notna()
    from src.data.cognition import wrap_completeness_mask
    return wrap_completeness_mask(df)


def modelled_rows(cohort: str) -> pd.DataFrame:
    """The cohort's modelled transcripts: key columns plus ``text``, sorted by key."""
    spec = COHORTS[cohort]
    df = pd.read_csv(getattr(P, spec["dataset"]), dtype={spec["id_col"]: str})
    df = df.rename(columns={spec["id_col"]: "record_id"})
    if "VisNo" in df.columns:
        df["VisNo"] = pd.to_numeric(df["VisNo"], errors="coerce").astype("Int64")
    text = df[spec["text"]].fillna("").astype(str)
    keep = (text.str.strip() != "") & cognition_complete(cohort, df) \
        & df[spec["labels"]].notna().any(axis=1)
    pop = df.loc[keep, spec["keys"]].assign(text=text[keep])
    return pop.sort_values(spec["keys"]).reset_index(drop=True)


def restrict_to_keys(pop: pd.DataFrame, keys_csv: Path, key_cols: list[str]) -> pd.DataFrame:
    """The rows of ``pop`` listed in ``keys_csv`` (a CSV of the key columns)."""
    keys = pd.read_csv(keys_csv, dtype={"record_id": str}, encoding="utf-8-sig")[key_cols]
    if "VisNo" in keys.columns:
        keys["VisNo"] = pd.to_numeric(keys["VisNo"], errors="coerce").astype("Int64")
    out = pop.merge(keys, on=key_cols)
    if len(out) != len(keys):
        raise SystemExit(f"{len(keys) - len(out)} of the {len(keys)} rows in {keys_csv} "
                         "are not in the modelled population")
    return out.sort_values(key_cols).reset_index(drop=True)


def load_prompts(variable_set: str) -> pd.DataFrame:
    prompts = pd.read_csv(PROMPT_FILES[variable_set], dtype=str, keep_default_na=False)
    if variable_set == "ciu" and prompts["variable"].tolist() != CIU_COLUMNS:
        raise SystemExit(f"{PROMPT_FILES['ciu']} must list the CIU items in "
                         "src.features.ciu_items.CIU_COLUMNS order")
    return prompts


def row_key(row: pd.Series, key_cols: list[str]) -> str:
    return "|".join(str(row[c]) for c in key_cols)


# --- Model -----------------------------------------------------------------------

def load_model(model_name: str, dtype: str):
    """Tokenizer and model on one device, text only.

    Qwen3.5 is an image-text-to-text checkpoint; the causal-LM class is the
    fallback for transformers builds that register it that way.
    """
    import torch
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    errors = []
    for cls_name in ("AutoModelForImageTextToText", "AutoModelForCausalLM"):
        try:
            cls = getattr(transformers, cls_name)
            model = cls.from_pretrained(model_name, dtype=getattr(torch, dtype)).to(device).eval()
            log.info("loaded %s via %s on %s", model_name, cls_name, model.device)
            return tok, model
        except Exception as exc:  # noqa: BLE001 - report both attempts
            errors.append(f"{cls_name}: {type(exc).__name__}: {exc}")
    raise SystemExit(f"could not load {model_name}: " + " | ".join(errors))


def generate_batch(tok, model, system_prompt: str, texts: list[str], thinking: bool,
                   max_new_tokens: int, max_input_tokens: int) -> list[tuple[str, int]]:
    """One batched generation: (completion, number of generated tokens) per text."""
    import torch

    chats = [tok.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": t}],
        tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        for t in texts]
    enc = tok(chats, return_tensors="pt", padding=True, truncation=True,
              max_length=max_input_tokens, add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=max_new_tokens,
                             pad_token_id=tok.pad_token_id, **SAMPLING[thinking])
    new = out[:, enc["input_ids"].shape[1]:]
    completions = tok.batch_decode(new, skip_special_tokens=True)
    return [(c, int((row != tok.pad_token_id).sum())) for c, row in zip(completions, new)]


# --- Answers ---------------------------------------------------------------------

_YES = {"yes", "y", "true", "כן"}
_NO = {"no", "n", "false", "לא"}


def split_thinking(text: str, thinking: bool) -> tuple[str, str]:
    """(reasoning, answer). In thinking mode the answer follows ``</think>``;
    without it the completion holds no answer."""
    if not thinking:
        return "", text.strip()
    if "</think>" not in text:
        return text.strip(), ""
    reasoning, _, answer = text.partition("</think>")
    return reasoning.replace("<think>", "").strip(), answer.strip()


def parse_yes_no(answer: str) -> int | None:
    """yes -> 1, no -> 0, judged on the whole answer or else its first word;
    anything else -> None."""
    if not answer:
        return None
    low = answer.strip().strip("*_`\"' \n\t").lower().rstrip(".").strip()
    first = re.split(r"[^0-9a-z֐-׿]+", low, maxsplit=1)[0]
    for word in (low, first):
        if word in _YES:
            return 1
        if word in _NO:
            return 0
    return None


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:  # a line cut off when a job was stopped
                continue
    return records


def resolved_keys(path: Path) -> set[str]:
    """Rows with a label in this file."""
    return {r["_key"] for r in read_jsonl(path) if r.get("label") is not None}


def answered_keys(path: Path) -> set[str]:
    """Rows this round has answered and need not repeat on resume: every row except
    those cut off at the token limit."""
    return {r["_key"] for r in read_jsonl(path) if not r.get("truncated")}


# --- Driver ----------------------------------------------------------------------

def jsonl_path(out_dir: Path, round_no: int, variable: str) -> Path:
    return out_dir / "raw" / f"round{round_no}" / f"{variable}.jsonl"


def annotate(prompts: pd.DataFrame, pop: pd.DataFrame, key_cols: list[str],
             out_dir: Path, args) -> None:
    """Run the rounds, appending each answer to its round's JSONL."""
    keys = pop.apply(lambda r: row_key(r, key_cols), axis=1)
    tok = model = None
    for round_no, (thinking, max_new_tokens) in enumerate(ROUNDS, start=1):
        for variable, prompt in zip(prompts["variable"], prompts["prompt"]):
            path = jsonl_path(out_dir, round_no, variable)
            done = set().union(*(resolved_keys(jsonl_path(out_dir, r, variable))
                                 for r in range(1, len(ROUNDS) + 1)))
            done |= answered_keys(path)
            pending = pop[~keys.isin(done)]
            if pending.empty:
                continue
            log.info("round %d, %s: %d/%d rows", round_no, variable, len(pending), len(pop))
            if tok is None:
                tok, model = load_model(args.model, args.dtype)
            # Batches of similar length waste less compute on padding.
            pending = pending.iloc[np.argsort([len(t) for t in pending["text"]], kind="stable")]
            path.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            with path.open("a", encoding="utf-8") as fh:
                for start in range(0, len(pending), args.batch_size):
                    chunk = pending.iloc[start:start + args.batch_size]
                    results = generate_batch(tok, model, prompt, chunk["text"].tolist(),
                                             thinking, max_new_tokens, args.max_input_tokens)
                    for (_, row), (completion, n_tokens) in zip(chunk.iterrows(), results):
                        reasoning, answer = split_thinking(completion, thinking)
                        # Cut off: reached the limit without producing an answer.
                        truncated = n_tokens >= max_new_tokens and not answer
                        rec = {"_key": row_key(row, key_cols),
                               **{c: str(row[c]) for c in key_cols},
                               "answer": answer, "reasoning": reasoning,
                               "truncated": truncated, "n_tokens": n_tokens,
                               "label": parse_yes_no(answer)}
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    done_n = start + len(chunk)
                    log.info("  %d/%d (%.2f rows/s)", done_n, len(pending),
                             done_n / max(time.time() - t0, 1e-6))


def collect(prompts: pd.DataFrame, pop: pd.DataFrame, key_cols: list[str],
            out_dir: Path) -> pd.DataFrame:
    """One row per transcript, one column per variable: the earliest round's label."""
    out = pop[key_cols].copy()
    keys = pop.apply(lambda r: row_key(r, key_cols), axis=1)
    for variable in prompts["variable"]:
        label = pd.Series(pd.NA, index=out.index, dtype="Int64")
        for round_no in range(1, len(ROUNDS) + 1):
            recs = read_jsonl(jsonl_path(out_dir, round_no, variable))
            by_key = {r["_key"]: r["label"] for r in recs}  # the last answer per row
            this_round = keys.map(by_key).astype("Int64")
            label = label.fillna(this_round)
        out[variable] = label
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", choices=sorted(COHORTS), required=True)
    ap.add_argument("--variable_set", choices=sorted(PROMPT_FILES), default="yes_no")
    ap.add_argument("--variables", nargs="+", default=None,
                    help="annotate only these variables of the set (default: all)")
    ap.add_argument("--keys", type=Path, default=None,
                    help="CSV of row keys: annotate only these rows of the population")
    ap.add_argument("--out_dir", type=Path, default=None,
                    help="default: <ANNOTATIONS_DIR>/<cohort>, or "
                         "<ANNOTATIONS_DIR>/<cohort>_ciu_subset with --keys")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_input_tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    key_cols = COHORTS[args.cohort]["keys"]
    prompts = load_prompts(args.variable_set)
    if args.variables:
        unknown = sorted(set(args.variables) - set(prompts["variable"]))
        if unknown:
            raise SystemExit(f"unknown variables {unknown}")
        prompts = prompts[prompts["variable"].isin(args.variables)].reset_index(drop=True)
    pop = modelled_rows(args.cohort)
    if args.keys:
        pop = restrict_to_keys(pop, args.keys, key_cols)
    out_dir = args.out_dir or (P.ANNOTATIONS_DIR / (f"{args.cohort}_ciu_subset" if args.keys
                                                    else args.cohort))
    log.info("%s: %d transcripts x %d prompts -> %s", args.cohort, len(pop), len(prompts), out_dir)

    from transformers import set_seed
    set_seed(args.seed)
    annotate(prompts, pop, key_cols, out_dir, args)

    table = collect(prompts, pop, key_cols, out_dir)
    out_csv = out_dir / f"{args.cohort}_annotations{OUTPUT_SUFFIX[args.variable_set]}.csv"
    table.to_csv(out_csv, index=False, encoding="utf-8-sig")
    for variable in prompts["variable"]:
        col = table[variable]
        log.info("  %-28s %d/%d labelled, yes-rate %s", variable, col.notna().sum(), len(col),
                 f"{col.mean():.2f}" if col.notna().any() else "n/a")
    log.info("wrote %s", out_csv)


if __name__ == "__main__":
    main()
