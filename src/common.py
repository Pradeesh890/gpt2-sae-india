"""Shared helpers: load GPT-2, load an SAE, stream token batches."""
import torch
from datasets import load_dataset
from transformer_lens import HookedTransformer
from sae_lens import SAE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HOOK = "blocks.8.hook_resid_pre"          # the residual stream entering layer 8
DATASET = "apollo-research/Skylion007-openwebtext-tokenizer-gpt2"


def load_model():
    model = HookedTransformer.from_pretrained("gpt2", device=DEVICE)
    model.eval()
    return model


def load_sae(release="gpt2-small-res-jb", sae_id=HOOK, path=None):
    """Load a pretrained SAE (release + sae_id) or your own from a local folder (path)."""
    if path is not None:
        sae = SAE.load_from_disk(path, device=DEVICE)
    else:
        sae = SAE.from_pretrained(release=release, sae_id=sae_id, device=DEVICE)
    sae.eval()
    return sae


def token_batches(model, n_batches=50, batch_size=32, seq_len=128, skip=0):
    """Yield [batch_size, seq_len] token tensors from OpenWebText, each row starting with BOS.

    skip = number of rows to skip first (use a different value for held-out data).
    Skipping streams past rows one by one, so skip=50_000 takes a minute or two.
    """
    ds = load_dataset(DATASET, split="train", streaming=True)
    bos = model.tokenizer.bos_token_id
    rows = []
    for i, row in enumerate(ds):
        if i < skip:
            continue
        col = "input_ids" if "input_ids" in row else "tokens"
        rows.append([bos] + list(row[col][: seq_len - 1]))
        if len(rows) == batch_size:
            yield torch.tensor(rows, device=DEVICE)
            rows = []
            n_batches -= 1
            if n_batches == 0:
                return
