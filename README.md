# RNA-chainsaw 

**miRNA classification from sequence and secondary structure, using DNA-BERT and a Graph Convolutional Network**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Contents

- [Overview](#overview)
- [How It Works](#how-it-works)
- [Getting Started](#getting-started)
- [Datasets](#datasets)
- [Training](#training)
- [Results](#results)
- [Inference](#inference)
- [Visualization](#visualization)
- [Repository Layout](#repository-layout)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)

---

## Overview

MirLLM-Graph decides whether an RNA sequence is a miRNA by looking at it in two ways: a language model reads the nucleotide sequence, and a graph network reads how the molecule folds.

| Capability | Description |
| ---------- | ----------- |
| Hybrid model | DNA-BERT-6 (110M parameters) combined with a GCN |
| Structural input | Dot-bracket secondary structure converted into a graph |
| Hardware | Runs on CPU, CUDA or Apple Silicon (MPS) |
| Exploration | Interactive graph views of single sequences and whole datasets |
| Pipeline | Covers data preparation, training and inference |

---

## How It Works

```mermaid
flowchart TB
    S[RNA sequence] --> T[Tokenizer]
    DB[Dot-bracket structure] --> GB[Graph builder]
    S --> GB

    T --> BERT[DNA-BERT-6]
    BERT --> CLS[CLS embedding, 768-d]

    GB --> GCN[2 GCN layers]
    GCN --> POOL[Global pooling, 128-d]

    CLS --> CAT[Concatenate, 896-d]
    POOL --> CAT
    CAT --> MLP[MLP, 256 hidden units]
    MLP --> OUT[miRNA / non-miRNA]
```

1. **Sequence branch:** DNA-BERT-6 encodes the sequence, and the CLS token gives a 768-dimensional embedding.
2. **Structure branch:** nucleotides become nodes, while backbone links and base pairs become edges. Two GCN layers and global pooling give a 128-dimensional embedding.
3. **Fusion:** the two embeddings are concatenated and passed to an MLP with two output classes.

---

## Getting Started

**You will need**

- Python 3.9 or newer
- At least 8 GB of RAM (16 GB or more recommended for MPS/CUDA)
- ViennaRNA, only if you want to predict structures

**Install**

```bash
git clone <your-repo-url>
cd "project#3"

python3 -m venv mirna
source mirna/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
pip install pyg-lib torch-scatter torch-sparse   # PyTorch Geometric extras

python test_installation.py
```

The test script checks package imports, device detection, structure parsing, graph building, model initialization and dataset loading.

**Run end to end**

```bash
python download_data.py
python -m src.train --data_path data/mirna_dataset.csv --output_dir outputs/ --num_epochs 10
```

---

## Datasets

### Sources

| Source | Used for | Notes |
| ------ | -------- | ----- |
| [miRBase](https://www.mirbase.org/download/) | Positive samples | `mature.fa`, about 40K sequences |
| [RNAcentral](https://rnacentral.org/) | Negative samples | tRNA, rRNA and lncRNA, excluding miRNA |

`python download_data.py` downloads and processes the data for you.

### Bringing your own data

Provide a CSV file with the following columns:

| Column | Type | Required | Meaning |
| ------ | ---- | -------- | ------- |
| `sequence` | string | Yes | RNA sequence |
| `label` | int | Yes | 1 = miRNA, 0 = non-miRNA |
| `structure` | string | No | Dot-bracket notation, same length as the sequence |
| `id` | string | No | Sample name |

```python
import pandas as pd

df = pd.DataFrame({
    'id': ['hsa-let-7a-5p', 'negative-001'],
    'sequence': ['UGAGGUAGUAGGUUGUAUAGUU', 'ACGUACGUACGUACGUACGU'],
    'structure': ['(((((......)))))......', '(((......)))........'],  # illustrative
    'label': [1, 0],
})

df.to_csv('data/my_data.csv', index=False)
```

### Predicting missing structures

```bash
brew install viennarna            # macOS
sudo apt-get install vienna-rna   # Linux

python generate_structures.py --input data/mirna_dataset.csv
```

This adds a `structure` column to the file.

---

## Training

```bash
python -m src.train \
    --data_path data/mirna_dataset.csv \
    --output_dir outputs/ \
    --batch_size 16 \
    --num_epochs 10 \
    --num_workers 4
```

MPS or CUDA is selected automatically when available.

For long runs, train in the background and follow the log:

```bash
nohup python -m src.train \
    --data_path data/mirna_dataset.csv \
    --output_dir outputs/ \
    --batch_size 16 \
    --num_epochs 10 > training.log 2>&1 &

tail -f training.log
```

Training writes two files:

- `outputs/best_model.pt`: checkpoint with the highest validation F1
- `outputs/results.json`: metrics and training history

---

## Results

| Validation metric | Score |
| ----------------- | ----- |
| Accuracy | 73.7% |
| F1 score | 66.8% |
| AUC-ROC | 67.8% |

### Training speed (approximate)

| Device | Batch size | Time per epoch | Speedup over CPU |
| ------ | ---------- | -------------- | ---------------- |
| CPU (8 cores) | 8 | ~12 hours | 1x |
| Apple M1/M2/M3 (MPS) | 16 | ~40 minutes | ~18x |
| NVIDIA V100 (CUDA) | 32 | ~15-25 minutes | ~29-48x |

---

## Inference

```python
import torch
from torch.utils.data import DataLoader

from src.config import ModelConfig
from src.dataset import MiRNADataset
from src.model import HybridMirNA

device = torch.device(
    'cuda' if torch.cuda.is_available()
    else 'mps' if torch.backends.mps.is_available()
    else 'cpu'
)

model = HybridMirNA(ModelConfig()).to(device)
checkpoint = torch.load('outputs/best_model.pt', map_location=device, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

loader = DataLoader(MiRNADataset('data/test.csv'), batch_size=16)

predictions = []
with torch.no_grad():
    for batch in loader:
        logits = model(
            batch['input_ids'].to(device),
            batch['attention_mask'].to(device),
            batch['graph'].to(device),
        )
        predictions.extend(logits.argmax(dim=1).cpu().tolist())

print(f"Predicted {sum(predictions)} miRNAs out of {len(predictions)} samples")
```

---

## Visualization

### Single-sequence structure graphs

```bash
python visualize_interactive.py \
    --data_path data/mirna_dataset.csv \
    --num_samples 20 \
    --layout spring

open rna_visualizations.html
```

You can pan, zoom and hover over nucleotides. Backbone and base-pair edges are both shown, and each sample carries its label. Nucleotide colors are A = red, C = cyan, G = yellow and U = green.

### Dataset similarity network

```bash
python visualize_network.py \
    --data_path data/mirna_dataset.csv \
    --num_samples 100 \
    --similarity_threshold 0.3

open rna_network.html
```

**Reading the network**

| Element | Meaning |
| ------- | ------- |
| Node | One RNA sample, sized by sequence length |
| Edge | Cosine similarity of 3-mer frequencies above the threshold |
| Blue node | miRNA |
| Dark node | non-miRNA |
| Dense cluster | Similar sequences, possibly a family |
| Isolated node | A sequence unlike the others |
| Bridge node | A sequence linking two clusters |

Clusters reflect k-mer similarity only, so they suggest rather than establish shared function or structure.

**Options**

- `--similarity_threshold`: lower values (0.2) add edges, higher values (0.5) remove them
- `--num_samples`: more samples give more detail but render more slowly
- `--layout`: for example `circular` or `kamada_kawai`

---

## Repository Layout

```
project#3/
├── src/
│   ├── __init__.py              # Package initialization
│   ├── config.py                # Model configuration
│   ├── structure_utils.py       # Dot-bracket parsing and RNAfold
│   ├── graph_builder.py         # PyG graph construction
│   ├── model.py                 # HybridMirNA (DNA-BERT + GCN)
│   ├── dataset.py               # Dataset loader
│   ├── train.py                 # Training and validation loop
│   ├── visualizer.py            # Single-sequence graphs
│   └── network_visualizer.py    # Similarity network analysis
├── data/mirna_dataset.csv       # Created by download_data.py
├── outputs/                     # Checkpoint and metrics
├── download_data.py
├── generate_structures.py
├── visualize_interactive.py
├── visualize_network.py
├── test_installation.py
├── quick_start.sh
├── requirements.txt
└── README.md
```

---

## Troubleshooting

| Problem | Fix |
| ------- | --- |
| `No module named 'torch_geometric'` | `pip install torch-geometric` |
| `RNAfold not found` | Install ViennaRNA (see [Datasets](#datasets)) |
| Out of memory | Use `--batch_size 4`, or set `max_seq_length = 64` in `src/config.py` |
| MPS errors on Mac | Set `device = torch.device('cpu')` in `src/train.py`, or `freeze_llm = True` in `src/config.py` to save memory |
| `Dataset not found` | Run `python download_data.py` or pass your own CSV |
| Empty visualization HTML | Run `generate_structures.py` so the `structure` column exists, then regenerate |
| Slow network view | Lower `--num_samples` or raise `--similarity_threshold` |

---

## Roadmap

Contributions are welcome, especially on:

- [ ] Attention visualization
- [ ] Cross-validation
- [ ] Interpretability (SHAP, Grad-CAM)
- [ ] Multi-class classification
- [ ] Pre-trained model weights
- [ ] Streamlit interface
- [ ] Docker support

---

## Citation

```bibtex
@software{mirllm_graph_2024,
  title={MirLLM-Graph: Hybrid miRNA Classification},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/mirllm-graph}
}
```

## License

Released under the MIT License. See the LICENSE file.

## Acknowledgments

DNA-BERT, PyTorch Geometric, ViennaRNA and miRBase.

## Support

- Email: your.email@example.com
- [GitHub Issues](https://github.com/yourusername/mirllm-graph/issues)
- [GitHub Discussions](https://github.com/yourusername/mirllm-graph/discussions)
