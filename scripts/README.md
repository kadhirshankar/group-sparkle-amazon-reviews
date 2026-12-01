# Scripts

Run these commands from the repository root:

```sh
python scripts/prepare_data.py
python scripts/train_m2_baselines.py
```

The first command creates the shared 50,000-row seed-49 sample. The second runs both model files, assembles their comparison, and writes M2 tables, figures, and error-analysis examples under `outputs/m2/`.

Each model can also be trained independently:

```sh
python scripts/train_naive_bayes.py
python scripts/train_logistic_regression.py
```

Train the Milestone 3 feedforward neural network (PyTorch). It writes results to `outputs/m3/` and the model to `models/`:

```sh
python scripts/train_neural_network.py
```

Fine-tune DistilBERT (about 30 minutes on an Apple Silicon Mac GPU). It writes results to `outputs/m3/` and the model to `models/distilbert/`:

```sh
python scripts/train_distilbert.py
```

For an accuracy-focused run, install a CUDA-enabled build of PyTorch if you use an NVIDIA GPU. The script selects CUDA, Apple MPS, or CPU in that order and prints the selected device.

```sh
python scripts/train_distilbert.py --epochs 4 --selection-metric accuracy --class-weighting none --validation-only --output-dir outputs/distilbert-accuracy
```

Compare that run with `--class-weighting balanced` in a separate output directory. If review titles will be available at prediction time, also try `--include-summary`. Each run writes `distilbert_history.csv` with validation accuracy, macro F1, and the selected epoch. To evaluate the chosen configuration on the shared test split, rerun it without `--validation-only` and pass `--models-dir models/distilbert-accuracy` to keep the model in a separate directory. The test report also includes class-level recall.

The title-and-body configuration below uses bfloat16 on a compatible CUDA GPU. It groups reviews of similar length during training to reduce padding, excludes normalized text overlaps between splits, and scores the selected validation checkpoint on the 9,279-review test split.

```sh
python scripts/train_distilbert.py --epochs 4 --batch-size 32 --max-tokens 192 --learning-rate 3e-5 --warmup-ratio 0.06 --mixed-precision --bucket-by-length --selection-metric accuracy --class-weighting none --include-summary --exclude-normalized-overlap --output-dir outputs/accuracy-distilbert --models-dir models/accuracy-distilbert
```

Use `--pretrained` with a local checkpoint directory to train offline. For inference with the title-and-body model, join the title and review body with two line breaks, apply `src.text_preprocessing.clean_text`, and truncate to 192 tokens. The output labels in model order are Negative, Neutral, and Positive.

The RTX 4060 run selected epoch 2 at 91.16% validation accuracy. It achieved 90.63% accuracy and 0.729 macro F1 on the held-out test split. Neutral recall was 32.71%. The training command saves the checkpoint under `models/accuracy-distilbert/distilbert` and the full metrics under `outputs/accuracy-distilbert/`.

The generated model pipelines and report artifacts are intentionally excluded from Git.
