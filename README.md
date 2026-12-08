# Adaptive Page Retrieval for Attention

*Srihari K (codedbysrihari) · Self-directed research project, 2026. Not peer reviewed.*

How many records does a cross-attention reader need to score to retrieve one digit? This 9,778-parameter PyTorch model groups memory into four-record pages and chooses how many pages to open for each query. On synthetic key–value recall, it recovered the correct digit on 94.34–96.24% of test queries while computing 37.45–42.10% fewer query-time similarity scores than dense attention.

[Interactive demo](https://codedbysrihari.github.io/labs/adaptive-memory.html) · [Training code](train_recall.py) · [Results](#results) · [Checkpoint and raw counts](results/recall.json)

In the browser demo, choose a memory length and query key to see which pages the router opens. Compare the predicted digit and number of scores with the dense reader on the same memory.

## Run it

Tested on CPU with Python 3.11, PyTorch 2.2.2 and NumPy 1.26.4. The repository includes the trained weights and calibration thresholds. From the repository root, run the following commands in a macOS or Linux shell.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python recall.py demo --length 32 --seed 42
python recall.py benchmark --verify
```

The demo prints the query key, expected digit, selected page IDs, both predictions and the score count. Change the seed to generate another memory. The benchmark regenerates the test queries, runs the adaptive, one-page, two-page and dense readers on the same examples, and checks all counts against the saved report.

To train from scratch and evaluate the resulting checkpoint, run

```sh
python train_recall.py --output runs/recall.json
python recall.py --checkpoint runs/recall.json benchmark --verify
```

## Results

Each row covers 2,048 held-out queries, one per random memory. The dense reader recovered all 6,144 digits using the same reader weights.

| Records | Adaptive correct | Adaptive accuracy | Target page read | Mean pages read | Adaptive scores/query | Dense scores/query | Fewer scores |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1,932 / 2,048 | 94.34% | 94.09% | 1.50 | 10.01 | 16 | 37.45% |
| 32 | 1,971 / 2,048 | 96.24% | 95.75% | 2.96 | 19.84 | 32 | 38.01% |
| 64 | 1,962 / 2,048 | 95.80% | 95.56% | 5.26 | 37.06 | 64 | 42.10% |

For a memory of length `L`, opening `k` pages costs `L / 4 + 4k` similarity scores. The first term counts every query-to-page dot product. The second counts query-to-record dot products inside the selected pages. Dense attention scores all `L` records. Several keys can share a digit, so a correct answer is possible even when the target page is missed.

## Experiment design

- **Task.** Sample distinct keys from a vocabulary of 96, assign each an independent random digit, and ask for the digit of a uniformly sampled key in that memory. The key vocabulary is shared across splits. The key–digit assignments are resampled for each example.
- **Index and router.** Sum four unit-normalized 12-dimensional key embeddings per page. Score every page signature against the normalized query embedding, scale by six, and apply softmax.
- **Reader.** Gather records from the selected pages and apply 24-dimensional scaled dot-product cross-attention. A residual feed-forward block with layer normalization produces ten digit logits.
- **Training.** Train on 32-record memories for 700 AdamW updates with batch size 96 and learning rate 0.005. The loss combines digit classification, target page classification and target record classification with weights 1, 0.6 and 0.15. Model initialization uses seed 17 and training data use seed 18.
- **Calibration.** Use 512 separate memories per evaluation length and a 95% page-inclusion target. For each example, measure the router probability mass ranked ahead of the true page. Take the 488th smallest calibration score. At inference, read pages in rank order while the mass preceding each page is at most this threshold. Calibration uses seed 4021 and testing uses seed 9013.

## Limitations

The experiment measures retrieval of random digit assignments within a fixed vocabulary. Generalization to natural text and longer memories is untested. The score counts exclude index construction, sorting, gathering and feed-forward computation. Index construction cost and wall-clock latency were not measured.
