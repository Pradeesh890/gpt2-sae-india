"""Gradio demo for the Hugging Face Space: see which SAE features fire, and steer GPT-2 with one.

Upload this file, requirements.txt and feature_labels.json (built by app/build_labels.py) to the Space.
"""
import json
from pathlib import Path

try:
    import spaces                       # Hugging Face ZeroGPU: lends a GPU while a decorated function runs. Import before torch.
    gpu = spaces.GPU
except ImportError:                     # any other computer: the decorator does nothing
    def gpu(duration):
        return lambda function: function

import gradio as gr
import torch
from sae_lens import SAE
from transformer_lens import HookedTransformer

HOOK = "blocks.8.hook_resid_pre"
MY_RELEASE = "AiWizard890/gpt2-small-sae-l8-bt-k32"
ALWAYS_ON = [275, 824, 1464, 1935, 4310, 4452, 5512, 5692, 6220, 7717, 10039]      # fire on more than 10% of all tokens (Phase 5), so they say nothing about the text

model = HookedTransformer.from_pretrained("gpt2", device="cpu")
sae = SAE.from_pretrained(release=MY_RELEASE, sae_id=HOOK, device="cpu")
raw = json.loads((Path(__file__).parent / "feature_labels.json").read_text(encoding="utf-8"))
LABELS = {int(k): v["label"] for k, v in raw.items()}
# Features good enough to steer with: labels that passed the scoring test, steering picks first
STEERABLE = [f"{k}: {v['label']}" for k, v in sorted(raw.items(), key=lambda kv: not kv[1].get("steer"))
             if v.get("steer") or v.get("detection_acc", 0) >= 0.8]

with torch.no_grad():
    _, c = model.run_with_cache("The weather in the city was pleasant and people were out.", names_filter=HOOK)
    TYPICAL_NORM = c[HOOK][0, 1:].norm(dim=-1).mean().item()

# A second copy of GPT-2 for the GPU, if there is one. On ZeroGPU it only works inside functions marked with @gpu.
gpu_model = HookedTransformer.from_pretrained("gpt2", device="cpu").to("cuda") if torch.cuda.is_available() else None


def name(fid):
    return f"{fid}: {LABELS.get(fid, 'no label yet')}"


@torch.no_grad()
def promotes(fid, k=5):
    """The next words this feature pushes GPT-2 towards. Useful when there is no label."""
    top = (sae.W_dec[fid] @ model.W_U).topk(k).indices
    return ", ".join(model.to_string(i).strip() for i in top)


@torch.no_grad()
def inspect(text):
    if not text.strip():
        return [], [], "Type some text first."
    tokens = model.to_tokens(text)[:, :256]
    _, cache = model.run_with_cache(tokens, names_filter=HOOK)
    f = sae.encode(cache[HOOK][0, 1:])                    # [n_tokens, d_sae]
    f[:, ALWAYS_ON] = 0
    toks = model.to_str_tokens(tokens[0])[1:]
    peak, strongest = f.max(dim=0)                        # each feature's highest activation, and on which token
    fired = [i for i in peak.topk(200).indices.tolist() if peak[i] > 0]
    named = [i for i in fired if i in LABELS][:10]        # features with a label come first
    shown = named + [i for i in fired if i not in LABELS][:10]
    if not shown:
        return [], [], "No feature fired on this text."
    table = [[name(i), toks[strongest[i]], round(peak[i].item(), 1), promotes(i)] for i in shown]
    best = shown[0]
    acts = f[:, best] / peak[best]                        # 0..1 for colouring
    highlight = [(t, float(a)) for t, a in zip(toks, acts.tolist())]
    return table, highlight, f"Coloured by feature {name(best)}"


@torch.no_grad()
def write_both(gpt2, prompt, fid, strength, seed):
    """The same prompt and seed, without and with the push."""
    direction = (sae.W_dec[fid] / sae.W_dec[fid].norm()).to(gpt2.cfg.device)

    def hook(act, hook):
        start = 1 if act.shape[1] > 1 else 0              # first pass: skip position 0. After that, one new token at a time
        act[:, start:] += strength * TYPICAL_NORM * direction
        return act

    outs = []
    for hooks in ([], [(HOOK, hook)]):
        torch.manual_seed(seed)
        with gpt2.hooks(fwd_hooks=hooks):
            outs.append(gpt2.generate(prompt, max_new_tokens=40, temperature=0.8, top_p=0.9, verbose=False))
    return outs[0], outs[1]


@gpu(duration=20)
def write_both_on_gpu(*args):
    return write_both(gpu_model, *args)


def steer(prompt, feature, strength, seed):
    if not prompt.strip() or not feature:
        return "Type a prompt and pick a feature first.", ""
    args = (prompt[:500], int(feature.split(":")[0]), strength, int(seed or 0))
    if gpu_model is not None:
        try:
            return write_both_on_gpu(*args)
        except Exception as error:                        # usually the visitor's free GPU runs are used up: use the CPU instead
            print(f"GPU run failed, using the CPU: {type(error).__name__}: {error}")
    return write_both(model, *args)


with gr.Blocks(title="Inside GPT-2's brain") as demo:
    gr.Markdown("# Inside GPT-2's brain\nA sparse autoencoder splits GPT-2 small's layer-8 activations into "
                "12,288 features. Type text to see which ones fire, or turn one up to steer what GPT-2 writes. "
                "Labels were mostly written by an AI model and cover only some features.")
    with gr.Tab("Inspect"):
        text = gr.Textbox(label="Your text", value="Virat Kohli scored a century in Mumbai")
        btn = gr.Button("Find features")
        table = gr.Dataframe(headers=["feature", "strongest on", "activation", "pushes GPT-2 towards"],
                             label="Features that fired (named ones first, then the strongest others)")
        note = gr.Markdown()
        hl = gr.HighlightedText(label="Where the first feature in the table fires")
        btn.click(inspect, inputs=text, outputs=[table, hl, note])
    with gr.Tab("Steer"):
        prompt = gr.Textbox(label="Prompt", value="Yesterday I went to the market and")
        feat = gr.Dropdown(STEERABLE, label="Feature", value=next((s for s in STEERABLE if s.startswith("8878:")), STEERABLE[0]))
        strength = gr.Slider(0, 2, value=0.5, step=0.05, label="Strength (x typical activation)")
        seed = gr.Number(value=0, label="Random seed")
        go = gr.Button("Generate")
        base = gr.Textbox(label="Normal GPT-2")
        steered = gr.Textbox(label="Steered GPT-2")
        go.click(steer, inputs=[prompt, feat, strength, seed], outputs=[base, steered])

if __name__ == "__main__":
    demo.launch()
