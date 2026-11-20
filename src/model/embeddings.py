"""Text embeddings from the paper's encoder and decoder models, cached on disk.

An embedding is the model's sentence embedding (sentence-transformers models) or
the attention-masked mean of its last hidden states (the others). Each
(model, row set) is cached as ``<cache>/embeddings/<model>_<key>.npy``, where
the key hashes the sequence of participant ids, so a cached file is reused
only for the same rows in the same order. Extraction needs a GPU in practice
(``python -m src.model.embeddings --cohort irap`` fills the cache); loading
from the cache does not.
"""
import hashlib
import logging
import math
import os
import re
from pathlib import Path

import numpy as np

from src.paths import P

logger = logging.getLogger(__name__)

RANDOM_SEED = 42

SENTENCE_TRANSFORMER_MODELS = [
    "intfloat/multilingual-e5-base",
    "intfloat/multilingual-e5-large",
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "imvladikon/sentence-transformers-alephbert",
    "BAAI/bge-m3",
]
MEAN_POOL_MODELS = ["onlplab/alephbert-base", "avichr/heBERT", "dicta-il/dictabert-large"]
GEMMA3_MODELS = ["google/gemma-3-4b-it"]
CAUSAL_LM_MODELS = ["mistralai/Mistral-7B-v0.3", "meta-llama/Llama-3.1-8B",
                    "HebArabNlpProject/Hebatron"]

#: Every model, in screening order (which breaks ties between equal scores).
ALL_MODELS = SENTENCE_TRANSFORMER_MODELS + MEAN_POOL_MODELS + GEMMA3_MODELS + CAUSAL_LM_MODELS
#: WRAP's transcripts are English: the multilingual and English models only.
WRAP_MODELS = [m for m in ALL_MODELS if m in {
    "intfloat/multilingual-e5-base", "intfloat/multilingual-e5-large",
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "sentence-transformers/all-mpnet-base-v2", "BAAI/bge-m3", "google/gemma-3-4b-it",
    "mistralai/Mistral-7B-v0.3", "meta-llama/Llama-3.1-8B"}]
MODELS = {"irap": ALL_MODELS, "wrap": WRAP_MODELS}


def _safe_name(model_name):
    return re.sub(r"[^A-Za-z0-9_\-]", "_", model_name)


def _torch():
    os.environ.setdefault("HF_HOME", str(P.HF_HOME))
    import torch
    return torch


def _embed_sentence_transformer(texts, model_name, device, batch_size=64):
    torch = _torch()
    from sentence_transformers import SentenceTransformer
    torch.manual_seed(RANDOM_SEED)
    model = SentenceTransformer(model_name, device=device)
    if "e5" in model_name.lower():           # E5 models expect a task prefix
        texts = ["query: " + t for t in texts]
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                              convert_to_numpy=True, device=device)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return embeddings


def _mean_pool(last_hidden_state, attention_mask):
    """Attention-mask-weighted mean over tokens: (B, L, H) -> (B, H)."""
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


def _ensure_pad_token(tokenizer):
    """Give *tokenizer* a pad token; True if one had to be added (resize the model)."""
    if tokenizer.pad_token is not None:
        return False
    for cand in (tokenizer.eos_token, tokenizer.unk_token, tokenizer.bos_token):
        if cand is not None:
            tokenizer.pad_token = cand
            return False
    tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    return True


def _pooled_batches(model, tokenizer, texts, device, batch_size, hidden_states):
    """Mean-pooled embeddings of *texts*, batch by batch."""
    torch = _torch()
    out_batches = []
    for i in range(0, len(texts), batch_size):
        encoded = tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                            max_length=512, return_tensors="pt")
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            if hidden_states:
                last = model(**encoded, output_hidden_states=True).hidden_states[-1]
            else:
                last = model(**encoded).last_hidden_state
        out_batches.append(_mean_pool(last, encoded["attention_mask"]).float().cpu().numpy())
    return np.vstack(out_batches)


def _embed_mean_pool(texts, model_name, device, batch_size=32):
    """Encoder (BERT-style) models."""
    torch = _torch()
    from transformers import AutoModel, AutoTokenizer
    torch.manual_seed(RANDOM_SEED)
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()
    embeddings = _pooled_batches(model, tokenizer, texts, device, batch_size, False)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return embeddings


def _embed_causal(texts, model_name, device, batch_size=4, trust_remote_code=False):
    """Decoder models: mean of the last hidden states."""
    torch = _torch()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(RANDOM_SEED)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    pad_added = _ensure_pad_token(tokenizer)
    kwargs = {"trust_remote_code": True} if trust_remote_code else {}
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype,
                                                 output_hidden_states=True, **kwargs)
    if pad_added:
        model.resize_token_embeddings(len(tokenizer))
    # One device for the whole model and its inputs.
    model = model.to(device).eval()
    embeddings = _pooled_batches(model, tokenizer, texts, device, batch_size, True)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return embeddings


def _embed_gemma3(texts, model_name, device):
    return _embed_causal(texts, model_name, device)


def _embed_causal_lm(texts, model_name, device):
    return _embed_causal(texts, model_name, device, trust_remote_code=True)


class EmbeddingFactory:
    """Load embeddings from the cache, extracting (and caching) any that are missing."""

    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir) / "embeddings"

    def cache_path(self, model_name, group_ids):
        key = hashlib.sha256("".join(str(g) for g in group_ids).encode()).hexdigest()[:8]
        return self.cache_dir / f"{_safe_name(model_name)}_{key}.npy"

    def get(self, model_name, texts, group_ids):
        """(N, D) embeddings of *texts*; *group_ids* (one per text) key the cache."""
        path = self.cache_path(model_name, group_ids)
        if path.exists():
            cached = np.load(path)
            if cached.shape[0] == len(texts):
                logger.info("Loading cached embeddings: %s", path)
                return cached
            logger.warning("Ignoring cache %s: %d rows for %d texts; extracting.",
                           path, cached.shape[0], len(texts))

        torch = _torch()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Extracting embeddings with %s on %s", model_name, device)
        texts = [t if (t and not _is_nan(t)) else "" for t in texts]
        if model_name in SENTENCE_TRANSFORMER_MODELS:
            embeddings = _embed_sentence_transformer(texts, model_name, device)
        elif model_name in MEAN_POOL_MODELS:
            embeddings = _embed_mean_pool(texts, model_name, device)
        elif model_name in GEMMA3_MODELS:
            embeddings = _embed_gemma3(texts, model_name, device)
        elif model_name in CAUSAL_LM_MODELS:
            embeddings = _embed_causal_lm(texts, model_name, device)
        else:
            raise ValueError(f"Unknown model '{model_name}'.")

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, embeddings)
        logger.info("Saved embeddings to %s  shape=%s", path, embeddings.shape)
        return embeddings


def _is_nan(value):
    try:
        return math.isnan(value)
    except (TypeError, ValueError):
        return False


def main(argv=None):
    """Extract (into the cache) every embedding a cohort's runs read."""
    import argparse
    from src.model.pipeline import COHORTS, dataset_path, load_data

    parser = argparse.ArgumentParser(prog="python -m src.model.embeddings", description=main.__doc__)
    parser.add_argument("--cohort", required=True, choices=list(MODELS))
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=None, metavar="MODEL",
                        help="Default: the cohort's models.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    spec = COHORTS[args.cohort]
    df = load_data(dataset_path(args.cohort, []), args.cohort)
    factory = EmbeddingFactory(P.EMBEDDING_CACHE_DIR[args.cohort])
    texts = df[spec["text_col"]].fillna("").tolist()
    for model_name in args.models or MODELS[args.cohort]:
        factory.get(model_name, texts, df[spec["group_col"]].values)


if __name__ == "__main__":
    main()
