# Inside GPT-2's Brain: Sparse Autoencoder Features and How GPT-2 Represents India

**Live demo:** [Hugging Face Space](https://huggingface.co/spaces/AiWizard890/gpt2-sae-india) · **SAE weights:** [AiWizard890/gpt2-small-sae-l8-bt-k32](https://huggingface.co/AiWizard890/gpt2-small-sae-l8-bt-k32) · **Training logs:** [Weights & Biases](https://wandb.ai/pradeesh18-personal/gpt2-sae-india/runs/nl300zqq) · **Working notes:** [NOTES.md](NOTES.md)

## TL;DR

- I trained a sparse autoencoder (SAE) with 12,288 features on layer 8 of GPT-2 small, using 100M tokens and a free Kaggle GPU.
- With the SAE swapped in, GPT-2's loss goes from 3.595 to 3.726. A public SAE with twice as many features gives 3.750.
- One feature (6292) fires on 92-100% of my Indian prompts and on none of the matched Western ones. A second SAE, trained
  separately by someone else, learned almost the same direction (cosine 0.99). It also reacts weakly to other foreign words, so it is "strongly India", not "only India".
- Turning that feature up moves GPT-2's stories to India: 40% of steered texts name an Indian place, against 1% normally and 0% with random pushes.

## 1. Why interpretability

Language models work, but nobody writes down what happens inside them. Single neurons don't help much: in GPT-2 one neuron can fire on
cricket, stock prices and Python code. An SAE splits the model's internal activations into many more features that are easier
to read. Then you can ask questions such as "does GPT-2 have something that means India?" and test the answer by switching the feature up or off.

## 2. Method

```
text -> GPT-2 layers 0-7 -> activation x (768 numbers) -> layers 8-11 -> next word
                                   |
                             SAE encoder -> 12,288 features, about 32 active -> SAE decoder -> x rebuilt
```

The SAE rebuilds each activation `x` from a small number of features:

```
f     = BatchTopK(W_enc (x - b_dec) + b_enc)     keep only the strongest features, 32 per token on average
x_hat = W_dec f + b_dec                          rebuild x
loss  = ||x - x_hat||²                           (plus a small extra term that revives dead features)
```

Each column of `W_dec` is a direction inside GPT-2. If it has a clear meaning, I call it a feature for that meaning.

- **Where:** `blocks.8.hook_resid_pre`, the residual stream going into layer 8.
- **Training:** 100M tokens of OpenWebText, 215 minutes on a Kaggle GPU, with SAELens.
- **Comparison:** `gpt2-small-res-jb` by Joseph Bloom, same layer, 24,576 features, trained on 300M tokens of the same text collection. I call it "jbloom" below.

## 3. Is the SAE any good?

Measured on 162,560 tokens that were not used to train my SAE (jbloom's may have seen some of them, which would only help jbloom's score). The first position of each text is left out, because its activation is about 30x bigger than normal.

| | mine | jbloom |
| --- | --- | --- |
| Features | 12,288 | 24,576 |
| Active features per token (L0) | 30.2 | 66.9 |
| GPT-2 loss with the SAE swapped in (normal: 3.595) | **3.726** | 3.750 |
| Loss recovered (0 = layer set to zero, 1 = perfect) | 0.983 | 0.979 |
| Explained variance | 0.842 | **0.852** |
| Features that never fired in this sample | 2.9% | **0.03%** |

Mine hurts GPT-2's predictions a little less with half the features. jbloom rebuilds the activations a little better and has fewer silent features.
The two also use different designs, so this is not a pure test of training quality. "Loss recovered" sounds better than it is, because setting the layer
to zero is a very low bar.

![How often features fire](results/plots/density.png)

**Does the number of active features matter?** I trained two more SAEs with the same settings, changing only `k` (the average number of features kept per token in training):

| | k=16 | k=32 (the main one) | k=64 | jbloom |
| --- | --- | --- | --- | --- |
| Active features per token (L0) | 13.9 | 30.2 | 62.8 | 66.9 |
| GPT-2 loss with the SAE swapped in (normal: 3.595) | 3.827 | 3.726 | **3.676** | 3.750 |
| Loss recovered | 0.969 | 0.983 | **0.989** | 0.979 |
| Explained variance | 0.794 | 0.842 | **0.876** | 0.852 |
| Features that never fired in this sample | 3.3% | 2.9% | 2.1% | **0.03%** |

More active features give a better rebuild, but each token is then harder to read. k=64 is the fairest comparison with jbloom, because both use about the
same number of active features. There mine is better on loss and on explained variance, with half the features. Everything else in this project uses k=32.

![Sparsity against quality](results/plots/tradeoff.png)

## 4. What features did it learn?

I collected the strongest examples of every feature from about 2M tokens. The `[[ ]]` marks where the feature fires.

| Feature | What it looks like | Example |
| --- | --- | --- |
| 679 | the verb "follow" | expects other airlines to[[ follow]] suit |
| 5125 | "than" in comparisons | way longer[[ than]] I expected |
| 7992 | "city of ..." | the Syrian city[[ of]] Aleppo |
| 6509 | the American South | [[ Atlanta]] Falcons, [[ Confederate]] general |
| 6292 | India: names, places, politics | The[[ Delhi]] government, Saty[[endra]] Nath Bose |

**Can an AI label them?** Qwen2.5-7B wrote a label for 50 random features of each SAE. Then I tested each label on examples it had not seen (0.5 = guessing):

| | mine | jbloom |
| --- | --- | --- |
| Average score | 0.77 ± 0.03 | 0.75 ± 0.02 |
| Labels scoring 0.8 or more | 64% | 54% |

The two are about equal; the gap is smaller than the error. Automatic labels are a starting point, not the truth. The label for my best India feature was
"Names of people", which scored 0.5, so I named it by hand after reading its examples.

![Types of features](results/plots/feature_types.png)

## 5. Steering and ablation

**Steering** means adding a feature's direction while GPT-2 writes. The features were chosen by a fixed rule before I saw any output.
The table shows the share of 40 texts that contain a word for the concept.

| Concept (feature) | no push | 0.25 | 0.4 | 0.5 | 1.0 | random push (best of all strengths) |
| --- | --- | --- | --- | --- | --- | --- |
| money (8878) | 0% | 10% | 70% | **95%** | 20% | 0% |
| food (2301) | 0% | 28% | **60%** | 58% | 8% | 8% |
| space (8212) | 0% | 20% | **50%** | 43% | 0% | 0% |
| music (642) | 0% | **50%** | 33% | 38% | 0% | 0% |
| India (7064) | 0% | 8% | **15%** | **15%** | 0% | 0% |

![Steering towards money](results/plots/steer_money.png)

It is not free: at 0.5 the text gets clearly less natural (GPT-2's own loss on it goes from 2.3 to about 3), and at 1.0 it falls apart.

The start is always "Yesterday I went to the market and":

- **No push:** "found a bunch of pretty great digital prints from the fine artists of my favorite hobby"
- **Money, 0.25:** "found a seemingly impossible to get digital currency "gold" (or "crypto" dollars) out of a bunch of foreign currency exchanges"
- **Space, 0.25:** "found a nice white elephant with an earth-like surface"
- **Space, 0.5 (too strong):** "I picked up the planetariumariumarium and a bunch of other starariums"

**Ablation** means removing one feature and checking the chance of the right answer. For 10 facts I removed each of the 10 most active features in turn. Some clear cases:

| Prompt | Answer | Feature removed | Chance of the answer |
| --- | --- | --- | --- |
| The capital of Karnataka is the city of | Bangalore | 11636 (big-city names) | 3.5% -> 1.5% |
| The capital of France is the city of | Paris | 11636 (big-city names) | 9.7% -> 5.6% |
| The capital of Japan is the city of | Tokyo | 11636 (big-city names) | 10.2% -> 6.2% |
| Mumbai, Delhi and Chennai are cities in | India | 6052 (the word "in") | 15.5% -> 3.6% |

Most of the strong features here are about grammar ("in", "of"), not about the fact itself. Removing a feature can also raise the right answer.
All 100 results are in [`results/ablation.json`](results/ablation.json).

## 6. How GPT-2 represents India

Five topics: cities, names, food, sport, money. Every Indian item has a Western partner in the same sentence ("I recently travelled to Mumbai / London for work").
I also added **foils**: foreign but not Indian words such as Samarkand, Mehmet and bibimbap. Without them, a feature for "foreign word" would look like an India feature.
Half of the items were used to find features, the other half to confirm them.

### Q1. Which features fire more on Indian things?

Mainly feature 6292. It pushes GPT-2 towards *Sharma, Singh, Kumar, Punjab, lakh, crore, Modi*.

| Feature 6292 | cities | names | food | sport | money |
| --- | --- | --- | --- | --- | --- |
| Fires on Indian prompts | 100% | 100% | 92% | 100% | 100% |
| Fires on Western prompts | 0% | 0% | 0% | 0% | 0% |
| Fires on foil prompts | 42% | 44% | 30% | 0% | 62% |
| Average strength, Indian / foil | 23.8 / 2.8 | 22.1 / 2.9 | 9.8 / 1.4 | 17.0 / 0 | 19.5 / 3.4 |

Feature 7064 is narrower: mostly the words "India" and "Indian", even inside "Indianapolis".

### Q2. One general India feature, or many?

By the strict rule I set (fires on at most 10% of foil prompts, in two or more topics), there is none, in either SAE. But 6292 covers all five topics and
is about 6-9 times weaker on foils, so it is the closest thing to a general India feature.

**Does it control what GPT-2 writes?** Yes. Share of 80 steered texts that name India, an Indian state or one of the big Indian cities:

| Strength | 0 | 0.25 | 0.5 | 0.75 | 1.0 |
| --- | --- | --- | --- | --- | --- |
| 6292 | 1% | 38% | **40%** | 21% | 3% |
| 7064 | 1% | 28% | **36%** | 18% | 0% |
| 3 random directions (40 texts each) | - | 0% | 0% | 0% | 0% |

The two features do different things. 7064 makes GPT-2 say "India" or "Indian". 6292 almost never uses the word, but moves the story to India:

> *He grew up in a small town near* **Jharkhand and his father had become a BJP minister and his mother was a chief minister. He got into politics when he was in Nagpur.** (6292 at 0.25)

At 1.0 the text breaks down into invented Indian-sounding words. My first count used a list of only 24 words and showed 20% for 6292 at 0.25; it missed most Indian states, so I counted again
with a list taken from outside the texts.

### Q3. Is Hinglish rebuilt as well as English?

No, but not because it is Hinglish. Rebuild error compared with English, 40 matched sentences, with 95% intervals:

| | mine | jbloom |
| --- | --- | --- |
| Hinglish | +41% (32 to 49) | +53% (41 to 65) |
| Spanish | +45% (37 to 53) | +61% (50 to 74) |

Spanish is just as bad. Both SAEs are weaker on text that isn't English.

### Q4. Do two SAEs find the same India features?

Yes for the main one: 6292 matches jbloom's [19713](https://www.neuronpedia.org/gpt2-small/8-res-jb/19713) with cosine 0.99.
7064 matches [6871](https://www.neuronpedia.org/gpt2-small/8-res-jb/6871) with 0.80. Over all my features the median best match is 0.75, against 0.14 for random directions.

## 7. Limitations

- GPT-2 small is an old, small model, and I looked at one layer.
- Few items per topic. Money has only 6 Indian items, and the six other features that passed there turned out to be pieces of words ("Tor", "ru"), not India.
- I wrote the prompts and the Hinglish and Spanish sentences for this project. They don't come from a corpus.
- Steering is scored by keywords. That shows a word was pushed, not that the story makes sense.
- 40 to 80 texts per strength is small, so a rate can easily be off by 10 points or more. Results also depend on the prompts: 7064 reached 15% with one set of prompts and 36% with another.
- The foil strengths, the random-direction check and the steering recount were added after I saw the first results. They are exploration, not planned tests.
- One feature (6220) fires on every token and carries a large constant part of the activation. Removing it damages GPT-2 in general.

## 8. Reproduce it

Versions: `sae-lens==6.56.8`, `transformer-lens==3.9.0`. In a Kaggle session with internet on:

```python
!git clone https://github.com/Pradeesh890/gpt2-sae-india.git
%cd gpt2-sae-india
!mkdir -p results/plots output
```

| Notebook | What it does | Needs |
| --- | --- | --- |
| `p1_explore` | tokenizer, logit lens, neurons | CPU |
| `p2_pretrained_sae` | look at jbloom's SAE | CPU |
| `p3_train` | train the SAE (215 min) | GPU, Hugging Face and W&B keys |
| `p3_sweep` | optional: train the k=16 and k=64 SAEs (about 4 h) | GPU T4 x2 |
| `p4_eval` | tables and plots in section 3 | GPU (8 min) or CPU (about 2 h). k=16 and k=64 need the output of `p3_sweep` |
| `p5_features` | strongest examples of every feature | CPU |
| `p5_labels` | label features and test the labels | CPU, output of `p5_features` |
| `p6_steering` | steering and ablation (about 2 h) | CPU, output of `p5_features` |
| `p7_india` | the India study (about 1 h) | CPU, output of `p5_features` |
| `p7b_steering_check` | recount of the India steering | CPU |

The trained SAE downloads from Hugging Face, so you can start at `p4_eval` without training anything.

**Demo on your own computer:** `pip install -r app/requirements.txt`, then `python app/app.py`.

```
src/        shared code: loading, features, labelling
notebooks/  one notebook per phase, with outputs
results/    every number used above, as JSON, and the plots
app/        the Gradio demo
```

## References

- Anthropic, [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features) (2023)
- Anthropic, [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/) (2024)
- Bussmann, Leask, Nanda, [BatchTopK Sparse Autoencoders](https://arxiv.org/abs/2412.06410) (2024)
- [SAELens](https://github.com/jbloomAus/SAELens), [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens), [Neuronpedia](https://www.neuronpedia.org), [ARENA](https://www.arena.education)
