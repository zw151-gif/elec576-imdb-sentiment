# Movie review sentiment on IMDb

Reproduce a paired comparison of a two-layer bidirectional LSTM with GloVe embeddings, BERT-base-uncased, and a compact BERT-Tiny control. The models use the official IMDb test set of 25,000 reviews. Validation uses 2,500 stratified examples from the official training split. All 22,500 remaining labeled reviews are used for fitting.

## Reproduce

Use Python 3.12, curl and an environment with PyTorch. From the repository root:

    python -m pip install -r requirements.txt
    python prepare.py
    python experiment.py lstm --epochs 3 --threads 3 --batch 64
    python experiment.py tiny --epochs 3 --threads 3 --batch 64
    python experiment.py base --epochs 2 --threads 8 --batch 24
    python analyze.py --models lstm tiny base

To run on a GPU, install a CUDA-compatible build of PyTorch and add `--device cuda` to the training commands. Timing will differ. Data preparation verifies the corpus, GloVe vectors, vocabulary files and model weights using SHA-256 hashes. It reads only the labeled train and test reviews. Intermediate downloads, raw reviews and fitted checkpoints stay local.

## Evaluation

Each run trains on the first 96 input positions and evaluates the first and last windows on validation after each epoch. The most accurate epoch/window pair is used once on the official test split. Results include a JSON metric history and a CSV of per-review labels, probabilities and predictions. Rows join across runs by the original class/filename key. The 10,000-resample paired percentile interval resamples reviews conditional on fitted models.

Training durations cover gradient-update loops, excluding downloads, preprocessing, validation and final evaluation. See the report for class-specific and qualitative analyses. The raw scores and configuration live in the results directory.

## Sources

- Stanford Large Movie Review Dataset, Maas et al., ACL 2011: https://ai.stanford.edu/~amaas/data/sentiment/
- GloVe, Pennington et al., EMNLP 2014: https://nlp.stanford.edu/projects/glove/
- BERT, Devlin et al., NAACL 2019: https://aclanthology.org/N19-1423/
- BERT-base weights: https://huggingface.co/google-bert/bert-base-uncased
- Compact checkpoint: https://huggingface.co/prajjwal1/bert-tiny

## Build the presentation materials

After the three runs complete, run the paired analysis command above, then run:

    python compare.py
    python handouts.py deliverables
    cd paper
    tectonic report.tex

The report is typeset with IEEEtran in conference mode. The build needs the DejaVu Sans/Serif font family for the standalone poster and notes. The poster PDF and high-resolution PNG have identical content.
