"""Auto-label SAE features with an open LLM, then score each label on examples it never saw.

The guide uses Gemini. This uses Qwen2.5-7B-Instruct inside the notebook instead: no API key or rate limit.
"""
import glob
import json
import os
import random
import re

import torch
LABEL_MODEL = "Qwen/Qwen2.5-7B-Instruct"
TYPES = ["single token", "topic", "grammar", "code", "formatting", "name or place", "other"]

EXPLAIN_PROMPT = """You are labelling features of a sparse autoencoder trained on GPT-2.
Below are text snippets where the feature fires strongly. The token it fires on is in [[double brackets]].
It also pushes up these next tokens: {promoted}

Snippets:
{snips}

What do the bracketed tokens and their contexts have in common? Be specific.
"type" must be one of: {types}.
Reply with only JSON: {{"label": "<3-8 words>", "description": "<one sentence>", "type": "<type>", "confidence": <1-5>}}"""

DETECT_PROMPT = """A feature is described as: "{label}" ({description})
For each numbered snippet, decide if the [[bracketed]] token in its context matches that description.
{snips}
Reply with only JSON listing the numbers of the matching snippets, or an empty list: {{"matches": [<numbers>]}}"""


class Labeller:
    """GPU: the full model through transformers. CPU: the 4-bit copy of the same model through llama.cpp."""

    def __init__(self, max_memory=None):
        self.gpu = torch.cuda.is_available()
        self.name = LABEL_MODEL if self.gpu else f"{LABEL_MODEL}-GGUF (q4_k_m)"
        if self.gpu:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(LABEL_MODEL, padding_side="left")
            self.lm = AutoModelForCausalLM.from_pretrained(LABEL_MODEL, dtype=torch.float16, device_map="auto",
                                                           max_memory=max_memory).eval()
        else:
            from huggingface_hub import snapshot_download
            from llama_cpp import Llama
            folder = snapshot_download(f"{LABEL_MODEL}-GGUF", allow_patterns="*q4_k_m*")
            first_part = sorted(glob.glob(f"{folder}/*.gguf"))[0]        # llama.cpp finds the other part itself
            self.lm = Llama(first_part, n_ctx=4096, n_threads=os.cpu_count(), verbose=False)

    @torch.no_grad()
    def _reply_gpu(self, prompts, max_new_tokens, batch_size=8):
        for i in range(0, len(prompts), batch_size):
            chats = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                  add_generation_prompt=True) for p in prompts[i:i + batch_size]]
            enc = self.tok(chats, return_tensors="pt", padding=True).to(self.lm.device)
            gen = self.lm.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
            yield from self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def _reply_cpu(self, prompts, max_new_tokens):
        for p in prompts:
            out = self.lm.create_chat_completion([{"role": "user", "content": p}], max_tokens=max_new_tokens, temperature=0)
            yield out["choices"][0]["message"]["content"]

    def ask(self, prompts, max_new_tokens=120):
        """Greedy answers, parsed as JSON. None where the reply was not valid JSON."""
        out = []
        for text in (self._reply_gpu if self.gpu else self._reply_cpu)(prompts, max_new_tokens):
            m = re.search(r"\{.*\}", text, re.S)
            try:
                out.append(json.loads(m.group(0)))
            except (AttributeError, json.JSONDecodeError):
                out.append(None)
        return out

    def label_and_score(self, book, fids, seed=0):
        """Label from top examples 1-10, test on examples 11-15 plus 5 non-firing snippets. 0.5 = chance."""
        random.seed(seed)
        explained = self.ask([EXPLAIN_PROMPT.format(
            promoted=book.promoted_tokens(f), types=", ".join(TYPES),
            snips="\n".join(f"- {s}" for s in book.examples(f, 0, 10))) for f in fids])
        good = [(f, e) for f, e in zip(fids, explained) if isinstance(e, dict) and e.get("label")]
        tests = []
        for f, _ in good:
            t = [(s, True) for s in book.examples(f, 10, 5)] + [(s, False) for s in book.random_negatives(f)]
            random.shuffle(t)
            tests.append(t)
        found = self.ask([DETECT_PROMPT.format(
            label=e["label"], description=e.get("description", ""),
            snips="\n".join(f"{i}. {s}" for i, (s, _) in enumerate(t))) for (_, e), t in zip(good, tests)])
        labels = {}
        for (f, e), t, d in zip(good, tests, found):
            matches = d.get("matches") if isinstance(d, dict) else None
            if not isinstance(matches, list):
                continue                                  # unreadable reply: leave out, do not score as chance
            picked = {int(m) for m in matches if str(m).isdigit()}
            hits = sum(i in picked for i, (_, y) in enumerate(t) if y)
            false_alarms = sum(i in picked for i, (_, y) in enumerate(t) if not y)
            n_neg = sum(not y for _, y in t)
            if n_neg < 5:
                continue                                  # fires on nearly every token: nothing to test against
            labels[f] = {**e, "feature": f, "density": book.density[f].item(),
                         "detection_acc": (hits + n_neg - false_alarms) / len(t),
                         "hits": hits, "false_alarms": false_alarms}
        print(f"labelled and scored {len(labels)} of {len(fids)} features")
        return labels
