# Resume notes

The repository currently supports claims about implemented code paths, not model performance:

- The data loader converts RNA U to DNA T and formats overlapping DNA 6-mers with spaces; it raises if the tokenizer emits `[UNK]`. Evidence: `src/dataset.py` (`normalize_sequence`, `seq_to_kmers`, `MiRNADataset.__getitem__`). The real pretrained tokenizer was not verified in this environment.
- Graphs use five one-hot nucleotide channels and edge relation IDs for backbone, base-pair, and self-loop edges. GINE and relational GCN use relation types; GAT receives edge type as an edge feature. Evidence: `src/graph_builder.py`, `src/model.py`.
- Training code creates approximate sequence-homology groups, saves split membership, uses validation F1 for checkpoint selection, and applies early stopping. Evidence: `src/splits.py`, `src/train.py`.
- The downloader is configured for miRBase precursor hairpins and per-record dinucleotide-shuffled controls, with RNAfold structure prediction and an exact paired length assertion. Evidence: `download_data.py`. It was not run; no dataset count, species count, length statistic, or model score is supported.
- A classical baseline runner, deep ablation runner, FASTA scorer, and Streamlit interface are present. Evidence: `run_baselines.py`, `run_ablation.py`, `predict.py`, `app.py`. None has produced a result in `outputs/`.

## Verification checklist

- [ ] `pip install -r requirements.txt` using `python -m pip` completed before the final scipy/requests pin changes. Re-run clean installation to verify the final requirement set.
- [ ] `python -m compileall -q .` passed before the latest edits; rerun after edits.
- [ ] `python -m pytest -q` did not collect tests: Windows Application Control blocked loading `torch_python.dll` (WinError 4551). Run on an unrestricted CI runner.
- [ ] `python test_installation.py` reached its summary before edits but the Windows cp1252 console could not encode a check mark; the output did not provide a valid verdict. ASCII output has since replaced those summary symbols. Re-run when Torch can load.
- [ ] No tiny end-to-end training run: there is no local CSV, and pretrained model/tokenizer access and Torch execution are unverified.
- [ ] miRBase download, RNAfold, RNAcentral acquisition, real-data baselines, five-seed ablations, held-out-species validation, calibration, attribution, and visualization validation remain unrun or incomplete. Their numerical results must not be placed on a resume until saved in `outputs/`.
