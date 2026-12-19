# Inside GPT-2's Brain: Sparse Autoencoder Features and How GPT-2 Represents India

> Work in progress. The full write-up comes in Phase 9.

## Layout

```
gpt2-sae-india/
├── README.md            # the write-up (Phase 9)
├── NOTES.md             # 3-5 lines after every phase
├── requirements.txt
├── src/
│   ├── __init__.py
│   └── common.py        # load model, load SAE, stream data
├── notebooks/           # one notebook per phase (p1 to p7)
├── results/             # eval.json, feature_labels.json, plots/
└── app/                 # Hugging Face Space demo (Phase 8)
```

## Running on Kaggle

Code lives in `src/`, experiments in `notebooks/`. Push from your laptop, then in each Kaggle session:

```python
!git clone https://github.com/Pradeesh890/gpt2-sae-india.git
%cd gpt2-sae-india
!mkdir -p results/plots output
```
