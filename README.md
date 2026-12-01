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
    python robustness.py


To run on a GPU, install a CUDA-compatible build of PyTorch and add `--device cuda` to the training commands. Timing will differ. Data preparation verifies the corpus, GloVe vectors, vocabulary files and model weights using SHA-256 hashes. It reads only the labeled train and test reviews. Intermediate downloads, raw reviews and fitted checkpoints stay local.

## Evaluation

Each run trains on the first 96 input positions and evaluates the first and last windows on validation after each epoch. The most accurate epoch/window pair is used once on the official test split. Results include a JSON metric history and a CSV of per-review labels, probabilities and predictions. Rows join across runs by the original class/filename key. The 10,000-resample paired percentile interval resamples reviews conditional on fitted models.

The serving benchmark times raw-text predictions on four PyTorch CPU threads, including tokenization. It records p50/p95 single-request latency, batch throughput, checkpoint size, and warm process RSS. It also scores 128 paired synthetic reviews across negation, mixed sentiment, opinion targets, and irony cues. The raw probe predictions accompany the overall metrics.

Training durations cover gradient-update loops, excluding downloads, preprocessing, validation and final evaluation. See the report for class-specific and qualitative analyses. The raw scores and configuration live in the results directory.

## Sources

- Stanford Large Movie Review Dataset, Maas et al., ACL 2011: https://ai.stanford.edu/~amaas/data/sentiment/
- GloVe, Pennington et al., EMNLP 2014: https://nlp.stanford.edu/projects/glove/
- BERT, Devlin et al., NAACL 2019: https://aclanthology.org/N19-1423/
- BERT-base weights: https://huggingface.co/google-bert/bert-base-uncased
- Compact checkpoint: https://huggingface.co/prajjwal1/bert-tiny

## CPU routing and independent error review

After fitting, run these commands from the repository root. The report uses IEEEtran conference mode and the poster uses DejaVu fonts. Use the same host and
four CPU threads for the deployment comparison. Keep the checkpoints in results/.

    python split_audit.py
    python robustness.py
    python cascade.py
    python routing_predictions.py
    python duplicate_sensitivity.py
    python tiny_latency.py
    python cascade_figures.py
    python compare.py
    python handouts.py deliverables
    (cd paper && tectonic report.tex)

The validation margins set the three escalation thresholds. Test classification
uses all 25,000 paired scores, after checking checkpoint replay. Timings use
1,000 identical raw reviews for every policy. Preserve results/cascade.json
with the hardware-specific measurements when producing a report.

Run `python annotation_packets.py` once in a clean output directory and then
`python annotation_review.py`. Give each reader their named CSV and instructions
only. Keep annotation_packets/key.csv with the coordinator until ratings are
locked. To score the four returned files, use
`python annotation_review.py PATH_TO_COMPLETED_PACKETS` from the repository root.

The final natural-review audit is a single automated excerpt coding pass. After generating the anonymous packets and visible windows, run `python review_cues.py` to verify each selected phrase against its source and reproduce the table. The separate four-reader packet is an unused protocol. No human agreement statistic is reported.
