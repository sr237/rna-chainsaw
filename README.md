# miRNA_Classifier

This project asks whether combining precursor miRNA sequence with predicted RNA secondary structure can distinguish pre-miRNA hairpins from non-miRNA RNA. It uses a DNA-BERT-6 sequence branch and a graph branch with typed backbone and base-pair edges. No headline result or confidence interval is available: this checkout contains no dataset or saved run, and Windows Application Control blocked PyTorch from loading, so training and tests could not execute. I do not report a performance score.

## Background

MicroRNAs are short regulatory RNAs processed from longer precursor transcripts. A precursor miRNA (pre-miRNA) commonly forms a stem-loop structure that contributes to processing and recognition. Sequence alone may not capture this structural context, while structure alone discards nucleotide identity. This project represents each precursor as overlapping DNA 6-mers and as a nucleotide graph with predicted base-pair edges.

## Data

`download_data.py` is configured to download miRBase `hairpin.fa`, use its precursor entries as positives, create one dinucleotide-shuffled control per precursor, and predict both classes with the RNAfold command-line program. It asserts that the two classes have identical length arrays and records the retrieval date and sample counts in `data/provenance.json`. The download was not run, so the miRBase release/date, counts per class, species counts, and length test statistic are unknown. The builder does not include RNAcentral records; shuffled controls are synthetic and are not a substitute for real non-miRNA ncRNA.

`src/splits.py` groups sequences by shared 6-mer Jaccard similarity and sends complete groups to each split. This is an approximate homology screen, not an alignment-based family assignment. `src/train.py` saves `outputs/cluster_assignments.csv` and `outputs/split_indices.npz` for each run. The split implementation has not yet been exercised on the project dataset.

## Methods

```mermaid
graph LR
  S[RNA sequence] --> K[U to T, overlapping 6-mers]
  K --> B[DNA-BERT-6]
  S --> G[5-channel nucleotide graph]
  D[Dot-bracket structure] --> G
  G --> E[GINE with typed backbone/base-pair edges]
  B --> F[Concatenation or cross-attention]
  E --> F
  F --> C[Binary classifier]
```

The configured defaults are frozen DNA-BERT-6, two GINE layers, concatenation fusion, cross-entropy with class weights `(1, 1)`, batch size 16, 10 epochs, AdamW, learning rates `2e-5` for an unfrozen language model and `1e-3` for the other parameters, weight decay `0.01`, seed 42, and early stopping on validation F1 with patience 3. The frozen encoder is excluded from the optimizer. `--gnn` selects GINE, relational GCN, or GAT; all three paths use edge relation information. `--fusion` selects concatenation or cross-attention, and `--loss` selects cross-entropy, focal loss, or label smoothing. Training seeds Python, NumPy, and PyTorch and requests deterministic operations. These are code defaults, not a trained model configuration. Training epochs completed, hardware, and wall time are unknown because training could not run.

## Results

There are no verified results in `outputs/`. `mean ± SD` and confidence intervals are unavailable because no folds, seeds, or test evaluation were run.

| Evaluation | AUROC (mean ± SD; 95% CI) | AUPRC (mean ± SD; 95% CI) | MCC (mean ± SD; 95% CI) | F1 (mean ± SD; 95% CI) |
| --- | --- | --- | --- | --- |
| Classical baselines | Not run | Not run | Not run | Not run |
| Deep model | Not run | Not run | Not run | Not run |
| Ablations | Not run | Not run | Not run | Not run |
| Held-out species | Not run | Not run | Not run | Not run |

The training code is set to write point estimates and bootstrap 95% intervals for AUROC, AUPRC, MCC, and F1 to `outputs/results.json`; this file has not been produced. No calibration curve or attribution figure is available. No biological interpretation is claimed.

## Limitations

RNAfold outputs are computational predictions, not experimentally measured structures. Dinucleotide shuffling controls adjacent-base counts but does not reproduce the diversity of real non-miRNA ncRNA and may create sequences that are not biological transcripts. RNAcentral hard-negative acquisition, species-stratified sampling, a CNN/BiLSTM baseline, held-out-species validation, integrated-gradients/edge explanations, and a calibration plot are not implemented. Classical baseline and ablation runners exist but have not been run; their results are not available. The homology grouping heuristic is approximate. There is no wet-lab validation.

## Reproduce

From the repository root, install the pinned dependencies and ViennaRNA so `RNAfold` is on `PATH`, then run:

```bash
python -m pip install -r requirements.txt
python download_data.py
python -m src.train --data_path data/mirna_dataset.csv --output_dir outputs --device auto --num_epochs 10 --seed 42
python run_baselines.py --data data/mirna_dataset.csv --output outputs/baselines.csv
python -m pytest -q
```

`python -m pip install -r requirements.txt` installed the earlier pinned set. The final SciPy and Requests pins have not been reinstalled. PyTorch then failed to load because Windows Application Control blocked `torch_python.dll` (WinError 4551); consequently pytest, installation checks, data download, and training did not pass here. The commands above are instructions, not a verified reproduction, and no expected runtime has been measured. Once the commands complete, inspect `outputs/results.json`, `outputs/cluster_assignments.csv`, `outputs/split_indices.npz`, and `outputs/baselines.csv` before reporting metrics. `outputs/ablation.csv` requires running `python run_ablation.py --data data/mirna_dataset.csv` separately and has not been generated.

For FASTA scoring after training, run `python predict.py input.fa --checkpoint outputs/best_model.pt --output predictions.csv`. Launch the local interface with `streamlit run app.py`.

## Repository layout

`src/` contains the dataset, graph, model, split, metrics, and training code. `tests/` contains unit checks. `download_data.py` prepares a precursor dataset. `predict.py` and `app.py` provide command-line and Streamlit inference. `visualize_interactive.py` and `visualize_network.py` generate exploratory visualizations; they have not been revalidated against the new data pipeline.

## License

The project code is distributed under the MIT License in `LICENSE`.

## References

- Ji Y, Zhou Z, Liu H, Davuluri RV. DNABERT: pre-trained Bidirectional Encoder Representations from Transformers model for DNA-language in genome. *Bioinformatics*. 2021;37(15):2112–2120. [doi:10.1093/bioinformatics/btab083](https://doi.org/10.1093/bioinformatics/btab083).
- Lorenz R, et al. ViennaRNA Package 2.0. *Algorithms for Molecular Biology*. 2011;6:26. [doi:10.1186/1748-7188-6-26](https://doi.org/10.1186/1748-7188-6-26).
- Kozomara A, Birgaoanu M, Griffiths-Jones S. miRBase: from microRNA sequences to function. *Nucleic Acids Research*. 2019;47(D1):D155–D162. [doi:10.1093/nar/gky1141](https://doi.org/10.1093/nar/gky1141).
- Fey M, Lenssen JE. Fast Graph Representation Learning with PyTorch Geometric. *ICLR Workshop on Representation Learning on Graphs and Manifolds*. 2019. [arXiv:1903.02428](https://arxiv.org/abs/1903.02428).
