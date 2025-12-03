# Transformer for Finnish → English Machine Translation

##  Vision  
Transformer implemented **from scratch** in PyTorch for Finnish → English machine translation, comparing two positional encoding strategies:

- **Rotary Positional Embeddings (RoPE)**
- **Relative Position Bias**

Decoding strategies used:
- Greedy
- Beam Search (B=3)
- Top-k Sampling (k=15, temperature=0.8)

BPE tokenization (vocabulary size: 32k).

---

##  Project Structure  

├── encoder.py # Encoder implementation
├── decoder.py # Decoder implementation
├── train.py # Training pipeline
├── test.py # Evaluation + BLEU scoring
├── utils.py # Helper functions
├── checkpoints/ # Saved model weights
├── report.pdf # Final analysis report
└── README.md # This file

---

##  Access Trained Models  
The trained model checkpoints for RoPE and Relative Bias are available here:

[Google Drive Folder – Model Checkpoints](https://drive.google.com/drive/folders/1OXOTggTqbrshNRVPSH3hIDzRV9IQkO5_?usp=drive_link)

---

##  Results Overview

**BLEU Score Comparison**

| Positional Encoding | Greedy | Beam (B=3) | Top-k (k=15) |
|---------------------|--------|------------|--------------|
| **RoPE**            | 4.65   | **5.35**   | 4.80         |
| **Relative Bias**   | 2.43   | 2.83       | 4.25         |

### Highlights:
- **RoPE outperforms Relative Bias** across all decoding modes.
- **Beam Search + RoPE** achieves the best BLEU (5.35).
- **Relative Bias** improves most with **Top-k sampling**, indicating that stochastic methods help compensate for noisier outputs.

---

##  Convergence Trends

- **RoPE**: Faster training convergence and better validation loss trajectory.
- **Relative Bias**: Requires more epochs; benefits more from stochastic decoding strategies.

---

##  Research Insights

- **RoPE** (Su et al., 2021) excels in capturing long-range dependencies and generalizing to complex linguistic structures—crucial for Finnish.
- **Relative Bias** (Shaw et al., 2018) is strong in local context modeling but less suited for morphologically rich, long dependency tasks like translation.
- Observations align with studies in **Transformer-XL** and **DeBERTa**, showing relative biases mainly help local-text tasks, while RoPE-style encodings are better for broader sequence modeling.

---

##  How to Use

```bash
# Training
python train.py --positional_encoding rope --epochs 22
python train.py --positional_encoding relative_bias --epochs 26

# Evaluation
python test.py --decode greedy
python test.py --decode beam --beam_size 3
python test.py --decode topk --k 15 --temperature 0.8


Divya Srivastava, 2024201009