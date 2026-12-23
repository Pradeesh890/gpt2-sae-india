"""Shared helpers: load GPT-2, load an SAE, stream token batches."""
import glob

import torch
from datasets import load_dataset
from transformer_lens import HookedTransformer
from sae_lens import SAE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HOOK = "blocks.8.hook_resid_pre"          # the residual stream entering layer 8
DATASET = "apollo-research/Skylion007-openwebtext-tokenizer-gpt2"
HELD_OUT_FILE = "data/train-00072-of-00073.parquet"
MY_RELEASE = "AiWizard890/gpt2-small-sae-l8-bt-k32"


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


def token_batches(model, n_batches=50, batch_size=32, seq_len=128, skip=0, held_out=False):
    """Yield [batch_size, seq_len] token tensors from OpenWebText, each row starting with BOS.

    held_out=True reads the last of the dataset's 73 files. Training streamed from the start and
    used the first 128 tokens of ~781,000 rows (about the first 7 files), so the last file is unseen.
    skip = number of rows to skip first. Skipping streams past rows one by one.
    """
    files = {"data_files": {"train": HELD_OUT_FILE}} if held_out else {}
    ds = load_dataset(DATASET, split="train", streaming=True, **files)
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


def find_file(name):
    """Path of a results file: from this repo, or from a Kaggle notebook attached as input."""
    hits = glob.glob(f"results/{name}") + glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        raise FileNotFoundError(f"{name}: run the earlier notebook, or attach its output as input")
    return hits[0]
