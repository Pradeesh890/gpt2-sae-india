"""Find what each SAE feature responds to: top examples, promoted tokens, snippets."""
import random
import re

import torch

from src.common import DEVICE, HOOK, token_batches

TOP = 20                                  # keep the 20 strongest examples per feature

CONCEPTS = {                              # concepts to look for and steer with
    "cricket": ["cricket", "cricketer", "cricketers", "wicket", "wickets", "batsman", "batsmen"],
    "India": ["india", "indian", "indians", "delhi", "mumbai", "modi"],
    "food": ["recipe", "recipes", "cook", "cooking", "cooked", "sauce", "cheese", "chicken", "delicious"],
    "music": ["album", "albums", "song", "songs", "guitar", "band", "bands", "music", "musical"],
    "space": ["planet", "planets", "orbit", "nasa", "galaxy", "asteroid", "asteroids", "spacecraft"],
    "money": ["rupee", "rupees", "dollar", "dollars", "currency", "bank", "banks"],
}


def has_word(text, words):
    """True if any of the words appears as a whole word ("band" must not match "abandoned")."""
    return re.search(rf"(?<![a-z])(?:{'|'.join(words)})(?![a-z])", text.lower()) is not None


def layer8(model, tokens):
    """Residual stream entering layer 8, BOS dropped. Stops there, so it skips the last third of GPT-2."""
    _, cache = model.run_with_cache(tokens, names_filter=HOOK, stop_at_layer=9)
    return cache[HOOK][:, 1:]


@torch.no_grad()
def collect_top_examples(model, saes, n_batches=500, batch_size=32):
    """Stream ~2M tokens; for every feature of every SAE keep the TOP sequences where it fired hardest.

    saes = {name: sae}. All SAEs read the same GPT-2 pass, because GPT-2 is the slow part on a CPU.
    """
    tables, all_tokens, offset = {}, [], 0
    for name, sae in saes.items():
        D = sae.cfg.d_sae
        tables[name] = {"vals": torch.full((TOP, D), -1.0, device=DEVICE),
                        "seq": torch.zeros((TOP, D), dtype=torch.long, device=DEVICE),
                        "pos": torch.zeros((TOP, D), dtype=torch.long, device=DEVICE),
                        "density": torch.zeros(D, device=DEVICE)}
    for tokens in token_batches(model, n_batches=n_batches, batch_size=batch_size):
        x = layer8(model, tokens)
        seq_ids = torch.arange(offset, offset + tokens.shape[0], device=DEVICE)
        for name, sae in saes.items():
            t = tables[name]
            f = sae.encode(x)                                # [B, S-1, D]
            t["density"] += (f > 0).sum(dim=(0, 1))
            best_val, best_pos = f.max(dim=1)                # [B, D] strongest token per sequence
            vals = torch.cat([t["vals"], best_val])                                  # [TOP+B, D]
            seqs = torch.cat([t["seq"], seq_ids[:, None].expand(-1, f.shape[-1])])
            poss = torch.cat([t["pos"], best_pos + 1])                               # +1: we dropped BOS
            t["vals"], idx = vals.topk(TOP, dim=0)
            t["seq"], t["pos"] = seqs.gather(0, idx), poss.gather(0, idx)
        all_tokens.append(tokens.cpu())
        offset += tokens.shape[0]
    all_tokens = torch.cat(all_tokens)
    n_tok = offset * (all_tokens.shape[1] - 1)
    for t in tables.values():
        t["density"] /= n_tok
        t.update({k: v.cpu() for k, v in t.items()}, tokens=all_tokens)
    return tables


class FeatureBook:
    """Look up features of one SAE using a saved top-examples table."""

    def __init__(self, model, sae, table):
        self.model, self.sae, self.t = model, sae, table
        self.density = table["density"]
        # Features with at least 15 real examples: 10 to write a label, 5 to test it
        self.usable = (table["vals"][14] > 0).nonzero().squeeze(1).tolist()

    def snippet(self, seq_idx, pos, window=12):
        toks = self.t["tokens"][seq_idx]
        left = self.model.to_string(toks[max(1, pos - window):pos])
        mid = self.model.to_string(toks[pos:pos + 1])
        right = self.model.to_string(toks[pos + 1:pos + 4])
        return f"{left}[[{mid}]]{right}".replace("\n", "\\n")

    def examples(self, fid, start=0, n=10):
        out = []
        for r in range(start, min(start + n, TOP)):
            if self.t["vals"][r, fid] <= 0:
                break
            out.append(self.snippet(self.t["seq"][r, fid].item(), self.t["pos"][r, fid].item()))
        return out

    @torch.no_grad()
    def promoted_tokens(self, fid, k=10):
        logits = self.sae.W_dec[fid] @ self.model.W_U    # which next tokens this feature pushes up
        return [self.model.to_string(i) for i in logits.topk(k).indices]

    def show(self, fid, n=6):
        print(f"\nFeature {fid} | fires on {self.density[fid].item():.2e} of tokens")
        print("Promotes:", self.promoted_tokens(fid))
        for v, s in zip(self.t["vals"][:n, fid].tolist(), self.examples(fid, n=n)):
            print(f"{v:7.2f} | {s}")

    @torch.no_grad()
    def random_negatives(self, fid, n=5, max_rounds=8):
        """Snippets where this feature does not fire.

        Prefer sequences where it never fires. A very common feature may fire in every sequence; after half the
        rounds, accept a bracketed token where it is silent. Returns fewer than n if it fires on nearly every token.
        """
        out = []
        for round_ in range(max_rounds):
            seqs = torch.tensor([random.randrange(len(self.t["tokens"])) for _ in range(32)])
            acts = self.sae.encode(layer8(self.model, self.t["tokens"][seqs].to(DEVICE)))[..., fid].cpu()
            for s, a in zip(seqs.tolist(), acts):                        # a[0] is token position 1
                pos = random.randrange(20, self.t["tokens"].shape[1] - 4)
                if a.max() == 0 or (round_ >= max_rounds // 2 and a[pos - 1] == 0):
                    out.append(self.snippet(s, pos))
                    if len(out) == n:
                        return out
        return out

    def concept_search(self, keywords, k=3, near=3):
        """Features whose top 20 examples most often have a keyword within `near` tokens of the peak.

        Ties go to the feature that fires more often, because it is likely to be the broader concept.
        """
        vocab = [self.model.tokenizer.decode([i]) for i in range(self.model.cfg.d_vocab)]
        toks, seq, pos = self.t["tokens"], self.t["seq"], self.t["pos"]
        windows = torch.stack([toks[seq, (pos + d).clamp(1, toks.shape[1] - 1)]
                               for d in range(-near, near + 1)], dim=-1).tolist()   # [TOP][D][window]
        share = {fid: sum(has_word("".join(vocab[i] for i in windows[r][fid]), keywords) for r in range(TOP)) / TOP
                 for fid in self.usable}
        best = sorted(share, key=lambda f: (share[f], self.density[f].item()), reverse=True)[:k]
        return [(f, round(share[f], 2)) for f in best]
