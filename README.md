# Multilingual Neural Dialogue Generation: English and Italian

NLP course project, Option 2. One executed notebook trains and evaluates three dialogue-generation architectures on the English and Italian halves of XDailyDialog: six model runs, one protocol, one evaluation.

**Authors:** Mahmoud Mansour, Mohamed Reda, Israa Hamdy, Lojain Hussien, Omnia Mahmoud.

## Repository contents

- `notebooks/nlp-dialogue-generation-en-it.ipynb`: the executed V3 notebook, with its outputs saved. 37 cells, 20 of the 22 code cells carrying output, and the six figures embedded in the results and qualitative sections. Every number below comes from this run.
- `notebooks/README.md`: a short note on that notebook.
- `metrics/`: the CSV tables the run wrote. `evaluation_metrics.csv` has every model, language and decoder; the rest are `results_best.csv`, `results_bleu.csv`, `results_cost.csv`, `results_cross_language.csv`, `experiments.csv`, `training_metrics.csv` (one row per epoch) and `data_quality.csv`.
- `qualitative/qualitative_en.csv`, `qualitative/qualitative_it.csv`: the same test conversations through all three models, detokenised.
- `figures/`: the six PNG figures from the run: `eda_lengths.png`, `eda_labels.png`, `training_curves_en.png`, `training_curves_it.png`, `comparison_en.png`, `comparison_it.png`.
- `requirements.txt`: the pinned CPU requirements file from the notebook's downloadable bundle.

## Dataset

The run used the Kaggle input dataset [nlp-xdailydialog-en-it](https://www.kaggle.com/datasets/mahmoud5mansour/nlp-xdailydialog-en-it). It contains translated and aligned English and Italian dialogue files. Each dialogue is one line, with utterances separated by `__eou__`, followed by topic, act and emotion fields. The notebook reports 10,548 / 995 / 996 dialogues per language for the train, dev and test splits. The two language files are aligned by line number and use the same split.

The dataset is not copied into this repository.

## Models

Each language uses the same three architectures and decoding strategies (greedy, beam and sampling):

| Model | Implementation |
|---|---|
| Seq2Seq GRU with Bahdanau attention | Written from scratch in PyTorch. |
| Transformer encoder-decoder | Written from scratch in PyTorch. It does not use `nn.Transformer*` or `nn.MultiheadAttention`; the notebook asserts this at runtime. |
| mT5-small | `google/mt5-small` fine-tuned with Hugging Face Transformers and its SentencePiece tokenizer. The notebook adds an `[en]` or `[it]` language tag to each context. |

## Test results

Test-set metrics below use the beam decoder. `BLEU` is the notebook's detokenized, case-insensitive score. The best-validation epoch is the epoch with the lowest `val_loss` in `metrics/training_metrics.csv`.

| Language | Model | Test perplexity | Beam BLEU | Beam ROUGE-L | Best validation epoch | Best validation loss |
|---|---|---:|---:|---:|---:|---:|
| English | Seq2Seq | 25.59 | 1.12 | 0.1256 | 4 | 3.2243 |
| English | Transformer | 23.40 | 1.59 | 0.1309 | 7 | 3.1302 |
| English | mT5-small | 15.50 | 1.18 | 0.1140 | 5 | 2.3563 |
| Italian | Seq2Seq | 35.52 | 0.80 | 0.0742 | 3 | 3.5174 |
| Italian | Transformer | 31.77 | 0.94 | 0.0767 | 6 | 3.4046 |
| Italian | mT5-small | 17.61 | 0.97 | 0.0551 | 5 | 2.4615 |

Perplexity uses different tokenization across architectures: mT5's perplexity is per SentencePiece subword, while the Seq2Seq and Transformer perplexities are per word from the notebook's own tokenizer. The two are not on the same scale, so the perplexity column is only comparable within a tokenization. The other decoder scores and test rows are in `metrics/evaluation_metrics.csv`.

## Hyperparameter experiments

The notebook compares one English-only variant per architecture at the same three-epoch budget. The validation-loss change is `variant - base`, so a negative value is lower loss.

| Model | Change | Base validation loss | Variant validation loss | Change | Variant dev BLEU |
|---|---|---:|---:|---:|---:|
| Seq2Seq | Dropout 0.3 to 0.5 | 3.2393 | 3.3349 | +0.0956 | 0.78 |
| Transformer | Learning rate 5e-4 to 1e-3 | 3.3276 | 3.3218 | -0.0058 | 0.29 |
| mT5-small | Learning rate 3e-4 to 1e-4 | 2.3939 | 2.5768 | +0.1829 | 0.23 |

The full results are in `metrics/experiments.csv`.

## Run the notebook

1. Open `notebooks/nlp-dialogue-generation-en-it.ipynb` in Kaggle.
2. Add the dataset linked above as an input, enable Internet, and select a GPU T4 runtime.
3. Use **Save & Run All (Commit)**. The notebook checks and records the alignment, trains the six model-language runs, evaluates the three decoders and runs the hyperparameter experiments.
4. If a run is interrupted, run the notebook again. It saves each completed epoch and run state, skips finished runs and continues until all six models are reported present.

## Environment

The published V3 run took 10h 43m 41s on Kaggle with 2x Tesla T4. Its notebook metadata reports Python 3.13.16, and the execution output reports PyTorch 2.11.0+cu130.

`requirements.txt` is copied unchanged from the published `nlp-en-it/requirements.txt` bundle. It is the bundle's pinned CPU set, not a full freeze of the Kaggle GPU image. The file itself says to choose the CPU or CUDA PyTorch build that matches the machine.

## Team model and experiment responsibilities

| Team member | Model or experiment responsibility |
|---|---|
| Mahmoud Mansour | Seq2Seq GRU and Bahdanau attention runs in English and Italian. |
| Israa Hamdy | Scratch Transformer encoder-decoder runs in English and Italian. |
| Omnia Mahmoud | Fine-tuning mT5-small in English and Italian. |
| Lojain Hussien | English Seq2Seq dropout 0.5 and Transformer learning-rate 1e-3 experiments. |
| Mohamed Reda | English mT5 learning-rate 1e-4 experiment. |

## Limits noted in the notebook

The Italian dialogues are human translations of the English DailyDialog conversations, so cross-language differences include translation style and length. The corpus is everyday small talk, not task-oriented or technical dialogue. BLEU and ROUGE-L compare against one reference reply, and no human evaluation was done. The notebook also reports that Italian mT5 can collapse to short stock replies under greedy decoding; it should be read with beam decoding.
