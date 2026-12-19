# Notes

Write 3-5 lines after every phase: what you did, what surprised you, what broke.

## Setup

## Phase 1: Look inside GPT-2

- Tokenizer: "Mumbai" is 1 token, "Kohli" is 2. Indian names often split into pieces,
  so later I must look at all of an entity's tokens, not just one.
- BOS (<|endoftext|>) has residual norm ~3119 at layer 8 vs ~100 for normal tokens (~30x).
  It is an attention "resting spot", not a word, so I always drop position 0.
- Logit lens on "The capital of Karnataka is the city of": layers 0-7 guess " the",
  layer 9 " Karn", layer 10 " Bengal", layer 11 " Bangalore". The fact is built
  from layer ~8 onwards, which is why the SAE goes at layer 8.
- Neurons (layer 8 MLP, 4 test texts): neuron 3000 fires on cricket, stocks and code;
  neuron 500 on cricket and code. One neuron, several unrelated meanings = polysemantic.
  Small sample, so this illustrates the problem rather than measuring it.

Can I explain these? (Phase 1 "done when")
- `blocks.8.hook_resid_pre`: the residual stream entering layer 8. Each token has a 768-number
  vector, a shared whiteboard every layer reads from and adds to. This is it after layers 0-7
  and before layer 8: everything worked out so far, and the input my SAE breaks into features.
- Why skip BOS: not a real word, just a default spot for attention to go. Its vector is ~30x
  bigger, so it would dominate the loss and the statistics. Dropping it keeps the numbers about real text.
- Logit lens: decode each layer's residual stream with GPT-2's final layer norm and unembedding,
  as if it had to answer early. Generic guesses until layer 8, then " Karn" → " Bengal" →
  " Bangalore" in layers 9-11. Knowledge builds up gradually; middle-to-late layers hold the concepts.

## Phase 2: Explore a ready-made SAE

jbloom SAE (gpt2-small-res-jb, 24,576 features)

- Baseline on the Kohli sentence: mean L0 ~57, explained variance 0.83.
  First token has L0 11 (little context yet); later tokens 39-94.
- Feature 8070 (top on " Mumbai") = "Mumbai and Shanghai", not "Indian cities".
- Feature 6871: #2 on " Mumbai" AND top-5 on an India cricket sentence -> candidate
  general India feature, check in Phase 7 (Q2).
- Clean feature: [id + one line]. Confusing feature: [id + one line].
- Repeating features across 10 prompts: 15885 (both code prompts), 6069 (both prompts
  starting "The ..." -> sentence-start "The"?), 13031 (Python def AND biryani/samosas?! unclear)

## Phase 3: Train your own SAE

## Phase 4: Measure your SAE

## Phase 5: Find and label features

## Phase 6: Steering and ablation

## Phase 7: How GPT-2 represents India

## Phase 8: Live demo

## Phase 9: Write-up
