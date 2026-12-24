# Notes

Write 3-5 lines after every phase: what you did, what surprised you, what broke.

## Setup

## Phase 1: Look inside GPT-2

- Tokenizer: "Mumbai" is 1 token, "Kohli" is 2. Indian names often split into pieces,
  so later I must look at all of an entity's tokens, not just one.
- BOS (<|endoftext|>) has residual norm ~3119 at layer 8 vs ~100 for normal tokens (~30x).
  It is an attention "resting spot", not a word, so I always drop position 0.
- Logit lens on "The capital of Karnataka is the city of": layers 0-7 guess " the",
  layer 8 " Ash", layer 9 " Karn", layer 10 " Bengal", layer 11 " Bangalore". The fact is built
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

- Trained a BatchTopK SAE on `blocks.8.hook_resid_pre`: 12,288 features, k=32, 100M tokens of OpenWebText,
  215 minutes on Kaggle. Uploaded to Hugging Face as `AiWizard890/gpt2-small-sae-l8-bt-k32`.
- End of training: L0 32, only 19 of 12,288 features dead, MSE 42.8.
- W&B showed explained variance 0.990. Do not quote that number: the training rows still had position 0 in them,
  and its huge norm (see Phase 1) probably inflates it. Phase 4 drops position 0 and gets 0.84.
- Also trained k=16 and k=64 versions (`p3_sweep`, same settings, 100M tokens, about 3.5 hours each, side by side on two GPUs) for the trade-off
  plot in Phase 4. They are not on Hugging Face; the files are in the output of my private Kaggle notebook `sae-run-p3-sweep`.

## Phase 4: Measure your SAE

Held-out text, 162,560 tokens, position 0 dropped (`results/eval.json`):

| | mine (k=32) | jbloom |
| --- | --- | --- |
| Features | 12,288 | 24,576 |
| L0 (active features per token) | 30.2 | 66.9 |
| CE loss recovered | 0.983 | 0.979 |
| GPT-2 loss with the SAE swapped in (normal: 3.595) | 3.726 | 3.750 |
| Explained variance | 0.842 | 0.852 |
| MSE | 1.205 | 1.124 |
| Features that never fired in this sample | 2.9% | 0.03% |

- Main result: my SAE harms GPT-2's predictions slightly less than jbloom's (0.024 nats lower loss, standard error
  0.001 over 40 batches) with half the features and less than half as many active per token.
- jbloom rebuilds the activations slightly better (explained variance, MSE) and has fewer silent features. So mine is not
  better at everything. The design is different too (BatchTopK is a newer method), so this is not a test of my training alone.
- Not overfitted: training text gives almost the same numbers (loss recovered 0.982, explained variance 0.841).
- Changed from the guide: skipping 50,000 rows would have tested on training text, because training used only the first
  128 tokens of about 781,000 rows. I used the last of the dataset's 73 files. jbloom's config says
  300M tokens of the same OpenWebText, so it may have seen my test text. That could only help jbloom's score.
- "CE loss recovered" compares against zeroing the layer, which is a very low bar, so 0.98 sounds better than it is.
  The plain loss increase (+0.13 nats for mine) is the more honest number.
- First run was on a Kaggle CPU because the GPU queue was stuck for 11+ hours. The second run, with k=16 and k=64 added, took 8 minutes on a GPU
  and gave the same numbers for the two old SAEs.

Changing only `k` (`results/plots/tradeoff.png`):

| | k=16 | k=32 | k=64 | jbloom |
| --- | --- | --- | --- | --- |
| L0 | 13.9 | 30.2 | 62.8 | 66.9 |
| Extra GPT-2 loss (nats) | +0.232 | +0.131 | +0.081 | +0.156 |
| Explained variance | 0.794 | 0.842 | 0.876 | 0.852 |

- More active features = better rebuild, but with smaller gains each time: 16 to 32 saves 0.101 nats, 32 to 64 saves 0.050.
- k=64 is the fair comparison with jbloom (about the same L0). Mine wins on loss and explained variance there, so jbloom's better
  explained variance against k=32 came at least partly from using more active features. Still not a pure test: the designs differ.
- k=16 is worse than jbloom on both, with about a fifth of the active features.

## Phase 5: Find and label features

**5a, finding features** (`p5_features`, 2M tokens; labels are in `p5_labels`)

- 11,902 of my 12,288 features have at least 15 real examples; 2.2% never fired. jbloom: 24,569 of 24,576.
- Easy to name: 679 = the verb "follow", 5125 = "than" in comparisons, 7115 = the comma after `he said`,
  8224 = "Follow @..." at the end of articles.
- 6509 fires on "Atlanta" and on "Confederate": the American South, not one word. That is a concept, not a token.
- 6220 fires on 100% of tokens. It carries no topic, so ignore it when it shows up in later experiments (Phase 6 shows what it does).
- What broke: my first concept search matched parts of words. "band" matched "abandoned", so an "abandon" feature
  was picked for music, and "Indiana" counted as India. Fixed with whole-word matching before running Phase 6.
- No cricket feature: the best candidate mentions cricket in only 10% of its top examples. Before I removed the keyword
  "innings", the search returned a baseball feature. So steering in Phase 6 skips cricket.

**5b, labelling** (`p5_labels`, 50 random features from each SAE)

An AI model reads some examples of a feature and writes a label and a one-line description. Then it gets new snippets and must say, using only
those two, where the feature fires.
0.5 is guessing.

| | mine | jbloom |
| --- | --- | --- |
| Average score | 0.77 (standard error 0.03) | 0.75 (0.02) |
| Labels scoring 0.8 or more | 64% | 54% |

- The two SAEs are about equally easy to label. A gap of 0.02 is smaller than the error, so I can't say mine is better.
- Good labels: "Chief Officer" (10277), "Ben names" (11445), "beach context" (5835), "Wish expression" (8394, the "I" after "I wish").
- A good score does not mean a good label. 3896 got 0.8 with the label "the feature"; really it is "the/a" after a comparison ("the stronger the ...").
  6442 got 0.8 with an empty label. In both, the description was better than the label and probably earned the score.
- The worst one, 478 ("punctuation mark", 0.2), is a piece of a curly quote mark. The label is roughly right but far too wide.
- Changed from the guide: Qwen2.5-7B (4-bit copy, on a CPU) instead of Gemini, so no API key is needed. A stronger model would probably write better labels,
  so 0.77 also measures Qwen, not only my SAE. The same model wrote and tested the labels.
- Still open: my own check of 20 labels (`results/human_check.md`).

## Phase 6: Steering and ablation

**Steering.** I chose the features by a fixed rule before seeing any output: the feature whose top examples mention the concept most often.
40 texts per strength. Table: share of texts that mention the concept (whole words, prompt not counted).

| Concept (feature) | no push | 0.25 | 0.4 | 0.5 | 1.0 | random direction, best of all strengths |
| --- | --- | --- | --- | --- | --- | --- |
| money (8878) | 0% | 10% | 70% | 95% | 20% | 0% |
| food (2301) | 0% | 28% | 60% | 58% | 8% | 8% |
| space (8212) | 0% | 20% | 50% | 43% | 0% | 0% |
| music (642) | 0% | 50% | 33% | 38% | 0% | 0% |
| India (7064) | 0% | 8% | 15% | 15% | 0% | 0% |

- Steering works for four of the five concepts. The best strength is about 0.25-0.5; at 1.0 the text falls apart ("planetariumariumarium").
- It costs quality. At 0.5, GPT-2's own loss on the text rises from 2.3 to about 3. A random push of the same size costs nearly as much (2.97),
  so most of that damage comes from the size of the push, not from the concept.
- India was the weakest here, but that depends on the prompts: with the Phase 7 prompts the same feature (7064) reached 36%.
- These features are narrow: "food" is really the word "recipe", "money" is "dollar", "space" is "planet". The score counts keywords, so it shows that
  the word was pushed, not that GPT-2 wrote a sensible story about it.
- Low loss is not always good: for space at 1.0 it drops to 1.8 because the text repeats itself, and repetition is easy to predict.
- Cricket was skipped, because my SAE has no clear cricket feature (see 5a).

**Ablation.** For 10 facts I removed each of the 10 most active features (at every token) and measured the chance of the right answer.

- Karnataka -> Bangalore: 3.5% drops to 1.5% (-58%) without 11636, a feature for big-city names. France -> Paris loses 42% and Japan -> Tokyo 39%
  without the same feature. That is the clearest result: one feature about cities helps with three city facts.
- "Mumbai, Delhi and Chennai are cities in" -> India: -77% without 6052 (the word "in") and -53% without 5026 ("in" before a region).
- Mostly these are not fact features. Next to the answer, the strong features are about grammar ("in", "of", "play a ..."). None of them looks like
  "Karnataka's capital". GPT-2 probably brings that in at later layers, which fits the logit lens in Phase 1.
- Removing a feature sometimes *raises* the right answer (6220 on the Taj Mahal: +483%), so I report all ten and not just the best drop.
- 6220, the always-on feature, breaks things most (rupee -99%, Tamil -97%). Its strength is 74-102 in a sentence where the whole activation is about 100 long.
  So it is a big constant part of every activation, not a fact about India. Removing it damages the model in general.
- Weak spots: 10 prompts only, and GPT-2 was unsure about several (Taj Mahal -> India starts at 0.7%, so its percentages mean little).

## Phase 7: How GPT-2 represents India

Setup: 5 topics (cities, names, food, sport, money), 4 sentences each. Every Indian item has a Western partner (control).
I added a third group the guide doesn't have, **foils**: foreign but not Indian (Samarkand, Mehmet, bibimbap). Without it, a "foreign word"
feature looks like an India feature. Half the items were used to find features and the other half to confirm them.
Rule set before the run: a feature counts as India-specific only if it fires on at most 10% of foil prompts.

**Q1. Which features fire more on Indian entities?** Mainly feature 6292.

| Feature 6292 | cities | names | food | sport | money |
| --- | --- | --- | --- | --- | --- |
| Fires on Indian prompts | 100% | 100% | 92% | 100% | 100% |
| Fires on Western prompts | 0% | 0% | 0% | 0% | 0% |
| Fires on foil prompts | 42% | 44% | 30% | 0% | 62% |
| Average strength, Indian / foil | 23.8 / 2.8 | 22.1 / 2.9 | 9.8 / 1.4 | 17.0 / 0 | 19.5 / 3.4 |

- It pushes GPT-2 towards Sharma, Singh, Kumar, Punjab, lakh, crore, Modi.
- 7064 is narrower: mostly the words "India" and "Indian", including Indianapolis, Indian River County and the (US) Indian Health Service.
  It never fired on a foil or a Western item, but it also misses all the food.
- Six more money features passed the rule (677, 3681, 4626, 5993, 7928, 11710). On web text they are about "Tor", "ru", "Patrick", "u",
  Yemen: pieces of words, not India. The money set has only 6 items that share words, so passing there means little.

**Q2. One general India feature, or many?** By my rule: no. No feature in either SAE was India-specific in 2+ topics, because 6292 also
fires on foils. But it fires on them about 6-9x more weakly, so "strongly India, weakly foreign" describes it better than "not India".
The Phase 2 candidate, jbloom 6871, is not the general one: it fires on 39% of Indian city prompts, 6% of names and no food.

**Steering with the two India features** (`p7b_steering_check`, 80 texts per strength, 40 for each random direction).
Share of texts that name India, an Indian state or one of the big Indian cities:

| Strength | 0 | 0.25 | 0.5 | 0.75 | 1.0 |
| --- | --- | --- | --- | --- | --- |
| 6292 | 1% | 38% | 40% | 21% | 3% |
| 7064 | 1% | 28% | 36% | 18% | 0% |
| 3 random directions | - | 0% | 0% | 0% | 0% |

- They do different things. 7064 makes GPT-2 say "India" or "Indian" (20 of 80 texts at 0.25). 6292 never says it there (0 of 80), but sets the
  story in India: Jharkhand, Himachal Pradesh, BJP, Nagpur, invented names like "Shishant Kulkar".
- 40% is still too low for 6292. I read 12 random texts at 0.5, and about 10 were clearly Indian.
- At 1.0 the text falls apart into invented Indian-sounding words, which no list can count.
- This is a recount. My first list had only 24 words and gave 6292 20% at 0.25 and 13% at 0.5, because it missed most Indian states.
  The new list comes from outside the texts, but I made it after seeing the first results.

**Q3. Is Hinglish rebuilt as well as English?** No, but the reason isn't Hinglish. Error compared with English (40 matched sentences, 95% interval):

| | mine | jbloom |
| --- | --- | --- |
| Hinglish | +41% (32 to 49) | +53% (41 to 65) |
| Spanish | +45% (37 to 53) | +61% (50 to 74) |

Spanish is just as bad, so the SAEs are worse at non-English text in general. I would have got this wrong without the Spanish sentences.

**Q4. Do two SAEs learn the same India features?** For the main one, yes: mine 6292 and jbloom 19713 match at cosine 0.99.
7064 matches jbloom 6871 at 0.80. Over all my features the median best match is 0.75 (random directions: 0.14).

**Checks I added after seeing the results** (exploration, not planned tests): the foil strengths, the random directions, the steering recount, and this one.
In web text, an India word is near 32% of 6292's strongest 5% of firings and 7% of its weakest half (any random spot: 0.7%).
The 32% is probably too low, because my word list misses names like "Raghvendra". Weak firings are mostly not about India.

**Limits:** few items per topic, templates and Hinglish/Spanish sentences written for this project, one layer of one small model.

**What surprised me:** the automatic label for the best India feature was wrong. Qwen called 6292 "Names of people", which scored 0.5 (a coin flip).
I named it by hand from its examples.

**What broke:** the counting, twice. First "Indiana" counted as India, until I switched to whole words. Then the word list was too short, and I only
noticed by reading the texts. Lesson: read the outputs, don't trust a score alone.

## Phase 8: Live demo

- `app/app.py` has two tabs. Inspect: type a text and see which features fire. Steer: push one feature and compare with normal GPT-2.
- On "Virat Kohli scored a century in Mumbai", 6292 lights up on "Virat Kohli" and "Mumbai" and stays silent on "scored a century".
- Changed from the guide: 11 features that fire on more than 10% of all tokens are hidden, because they always came first and said nothing.
  Labelled features come first, and every feature shows the words it pushes GPT-2 towards.
- 71 features have a label. I replaced 15 labels by hand where the AI label was wrong, empty or too vague (`app/build_labels.py`).
- Live at https://huggingface.co/spaces/AiWizard890/gpt2-sae-india
- What broke: the guide's free CPU Space now needs a paid plan, so the Space got the free ZeroGPU hardware and crashed ("No @spaces.GPU function
  detected"). Steer now uses that GPU.
- What broke next: visitors who aren't logged in get only a few GPU runs. So Inspect runs without a GPU, and Steer switches to the slower CPU when a
  visitor's runs are used up.
- My first version of that switch didn't work on the live site. It caught `gr.Error`, but ZeroGPU raises its own error, which only becomes a
  `gr.Error` after leaving my function. My local test had faked the wrong error, so it passed. Now any GPU error switches to the CPU.
- Checked on the live site without logging in, after the GPU runs were used up: Inspect takes about 2 seconds and Steer about 14.

## Phase 9: Write-up

- `README.md` is the full write-up. Every number in it comes from a file in `results/` or a notebook output.
- Main things I learned: always add a control (foils, Spanish, random directions). Each one changed a conclusion.
