# Multilingual Neural Dialogue Generation: English and Italian

**NLP course project, Option 2 (Neural Dialogue Generation).** Six dialogue models, three architectures in each of two languages, trained and evaluated on XDailyDialog, with a live demo.

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](#environment)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](#environment)
[![Dataset](https://img.shields.io/badge/dataset-XDailyDialog%20en%2Fit-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/mahmoud5mansour/nlp-xdailydialog-en-it)
[![Notebook](https://img.shields.io/badge/notebook-executed%20V3-F37626?logo=jupyter&logoColor=white)](notebooks/nlp-dialogue-generation-en-it.ipynb)
[![Live demo](https://img.shields.io/badge/live%20demo-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/Mahmoud5Mansour/nlp-dialogue-demo)

**Authors:** Mahmoud Mansour, Mohamed Reda, Israa Hamdy, Lojain Hussien, Omnia Mahmoud

![XDailyDialog](preview-xdaily.png)

## Contents

- [The task](#the-task)
- [Dataset](#dataset)
- [Models](#models)
- [Training](#training)
- [Results](#results)
- [Model comparison](#model-comparison)
- [Qualitative examples](#qualitative-examples)
- [Live demo](#live-demo)
- [Reproducing the run](#reproducing-the-run)
- [Environment](#environment)
- [Repository layout](#repository-layout)
- [AI-tool declaration](#ai-tool-declaration)
- [Team and contributions](#team-and-contributions)
- [Limitations](#limitations)

## The task

Given a conversation context, produce the next reply, in the language the conversation is being held in. The course brief (Option 2) asks for a dialogue system that works in at least two languages and that compares three models: a sequence-to-sequence model written from scratch, a Transformer encoder-decoder written from scratch, and a pretrained model.

This repository holds the result: one executed notebook that trains all six model-language combinations, evaluates each with three decoders, runs one hyperparameter experiment per architecture, and publishes every table and figure it produces. English and Italian are used out of the four languages XDailyDialog provides; the choice is explained in [Limitations](#limitations).

## Dataset

[XDailyDialog](https://www.kaggle.com/datasets/mahmoud5mansour/nlp-xdailydialog-en-it), the English and Italian halves. Each dialogue is one line: utterances separated by `__eou__`, followed by topic, act and emotion ids.

| Split | Dialogues per language | Blank lines | Malformed | Duplicate dialogues (en / it) |
|---|---:|---:|---:|---:|
| train | 10,548 | 0 | 0 | 39 / 36 |
| dev | 995 | 0 | 0 | 0 / 0 |
| test | 996 | 0 | 0 | 0 / 0 |

The two language files are aligned by line number, so dialogue *i* is the same conversation in both, and the split is identical across languages. The loader counts what it drops rather than dropping it silently; those counts are in `metrics/data_quality.csv`.

![Utterance lengths and vocabulary growth](figures/eda_lengths.png)
*Utterance length distribution and vocabulary growth on the training split, both languages.*

![Dialogue acts and emotions](figures/eda_labels.png)
*Dialogue act and emotion distributions. The length caps the models use are set from these distributions: 128 source and 40 reply tokens for English, 112 and 34 for Italian, 128 and 32 for mT5.*

The dataset is not copied into this repository; it is added to the notebook as a Kaggle input.

## Models

Three architectures, the same three in each language, each with greedy, beam and sampling decoding:

| Model | Implementation |
|---|---|
| Seq2Seq GRU with Bahdanau attention | Written from scratch in PyTorch. Encoder, additive attention and decoder, with `nn.GRU` as the recurrent primitive. |
| Transformer encoder-decoder | Written from scratch in PyTorch. Multi-head attention, sinusoidal positional encoding, encoder and decoder layers and masks are all in the notebook; it does not use `nn.Transformer*` or `nn.MultiheadAttention`, and the notebook asserts that at runtime. |
| mT5-small | `google/mt5-small` fine-tuned with Hugging Face Transformers and its SentencePiece tokenizer. Each context is prefixed with an `[en]` or `[it]` language tag. Fine-tuning only, no pretraining. |

The same greedy, beam and sampling interface is implemented for all three, so the decoders are compared under one protocol.

## Training

One protocol for all six runs: seed 42, Adam, validation loss after every epoch, best weights kept on improvement, early stopping at patience 3, and every epoch appended to `metrics/training_metrics.csv` as it finishes. Each run also writes a `run_state.json`, so an interrupted notebook resumes instead of restarting.

| Model | Learning rate | Batch size | Epochs run | Train time | Best validation loss |
|---|---:|---:|---:|---:|---:|
| English Seq2Seq | 1e-3 | 64 | 7 | 73.5 min | 3.2243 |
| English Transformer | 5e-4 | 64 | 10 | 24.3 min | 3.1302 |
| English mT5-small | 3e-4 | 16 | 5 | 129.5 min | 2.3563 |
| Italian Seq2Seq | 1e-3 | 64 | 6 | 62.0 min | 3.5174 |
| Italian Transformer | 5e-4 | 64 | 9 | 20.8 min | 3.4046 |
| Italian mT5-small | 3e-4 | 16 | 5 | 129.2 min | 2.4615 |

The full run took 10h 43m 41s on Kaggle with 2x Tesla T4. Per-run cost is also in `metrics/results_cost.csv`.

## Results

Test set, beam decoder. `BLEU` is the notebook's detokenized, case-insensitive score. Best validation epoch is the epoch with the lowest `val_loss` in `metrics/training_metrics.csv`.

| Language | Model | Test perplexity | Beam BLEU | Beam ROUGE-L | Best validation epoch | Best validation loss |
|---|---|---:|---:|---:|---:|---:|
| English | Seq2Seq | 25.59 | 1.12 | 0.1256 | 4 | 3.2243 |
| English | Transformer | 23.40 | 1.59 | 0.1309 | 7 | 3.1302 |
| English | mT5-small | 15.50 | 1.18 | 0.1140 | 5 | 2.3563 |
| Italian | Seq2Seq | 35.52 | 0.80 | 0.0742 | 3 | 3.5174 |
| Italian | Transformer | 31.77 | 0.94 | 0.0767 | 6 | 3.4046 |
| Italian | mT5-small | 17.61 | 0.97 | 0.0551 | 5 | 2.4615 |

**Perplexity is not on one scale.** mT5's perplexity is per SentencePiece subword; the Seq2Seq and Transformer perplexities are per word from the notebook's own tokenizer. Read the column within a tokenization, not across.

Beam is not the best decoder for every model. The from-scratch models score higher with greedy decoding (English Transformer 1.90 BLEU, Italian Transformer 1.07, English Seq2Seq 1.45, Italian Seq2Seq 0.81), while mT5 is best with beam. All three decoders for every model are in `metrics/evaluation_metrics.csv`, and the best decoder per model is in `metrics/results_best.csv`.

## Model comparison

![Training and validation loss, English](figures/training_curves_en.png)
*Training and validation loss per epoch, English. The from-scratch models reach their best validation loss at epochs 4 and 7 and then get worse; mT5 starts far lower because it starts from pretrained weights, and improves slowly over its five epochs.*

![Training and validation loss, Italian](figures/training_curves_it.png)
*Training and validation loss per epoch, Italian. Both from-scratch models peak earlier than their English counterparts, at epochs 3 and 6.*

![Model comparison, English](figures/comparison_en.png)
*BLEU by decoder, test perplexity and distinct-2 per model, English.*

![Model comparison, Italian](figures/comparison_it.png)
*BLEU by decoder, test perplexity and distinct-2 per model, Italian.*

The same model does not transfer equally across languages. Beam BLEU drops from English to Italian by 0.21 for mT5, 0.32 for Seq2Seq and 0.65 for the Transformer; the full grid is in `metrics/results_cross_language.csv`.

One hyperparameter per architecture, English only, at a fixed three-epoch budget so both arms cost the same. The change is `variant - base`, so a negative value is lower loss.

| Model | Change | Base validation loss | Variant validation loss | Change | Variant dev BLEU |
|---|---|---:|---:|---:|---:|
| Seq2Seq | Dropout 0.3 to 0.5 | 3.2393 | 3.3349 | +0.0956 | 0.78 |
| Transformer | Learning rate 5e-4 to 1e-3 | 3.3276 | 3.3218 | -0.0058 | 0.29 |
| mT5-small | Learning rate 3e-4 to 1e-4 | 2.3939 | 2.5768 | +0.1829 | 0.23 |

None of the three variants is worth its cost. Full rows are in `metrics/experiments.csv`.

## Qualitative examples

The same test conversations put through all three models, detokenised, with a fixed seed: `qualitative/qualitative_en.csv` and `qualitative/qualitative_it.csv`. This is where the failure modes are visible. Replies are short and generic across the board; Italian mT5 collapses to stock replies under greedy decoding and needs beam decoding to be read fairly.

## Live demo

[**huggingface.co/spaces/Mahmoud5Mansour/nlp-dialogue-demo**](https://huggingface.co/spaces/Mahmoud5Mansour/nlp-dialogue-demo)

Pick a language, tick the models, type a message, and read the replies side by side. The Space pulls the six saved models from [Mahmoud5Mansour/xdailydialog-dialogue-en-it](https://huggingface.co/Mahmoud5Mansour/xdailydialog-dialogue-en-it), which is the CPU bundle the notebook writes, and runs them on CPU. Nothing in the demo runs on Kaggle.

## Reproducing the run

The notebook is built for Kaggle and for being interrupted.

```bash
# 1. Clone the repository (code, metrics, figures, notebook)
git clone https://github.com/Mahmoud-Mansour5/xdailydialog-multilingual-dialogue-generation.git
cd xdailydialog-multilingual-dialogue-generation

# 2. The pinned environment (CPU set; on a GPU machine install the CUDA PyTorch build)
pip install -r requirements.txt
```

Then, in Kaggle:

1. Open `notebooks/nlp-dialogue-generation-en-it.ipynb`.
2. Add [the dataset](https://www.kaggle.com/datasets/mahmoud5mansour/nlp-xdailydialog-en-it) as an input, enable Internet, and select a GPU T4 runtime.
3. Run **Save & Run All (Commit)**. The notebook checks the alignment, trains the six runs, evaluates the three decoders and runs the hyperparameter experiments.
4. If a run stops, run it again. Finished runs are skipped, unfinished ones resume from their last checkpoint, and the run is complete when all six models are reported present.

The notebook ends by writing `nlp-en-it/` under `/kaggle/working`: the six models with their configs, vocabularies and mT5 tokenizer, the six `.py` modules, the metrics and figures, and a pinned `requirements.txt`. That folder is the bundle published as the demo's model repo.

## Environment

| Component | Version |
|---|---|
| Python | 3.13.16 (notebook metadata) |
| PyTorch | 2.11.0+cu130 (execution output) |
| Hardware | Kaggle, 2x Tesla T4 |
| Wall clock, full run | 10h 43m 41s |

`requirements.txt` is copied unchanged from the published `nlp-en-it/requirements.txt` bundle. It is the bundle's pinned CPU set, not a full freeze of the Kaggle GPU image; the file itself says to install the CPU or CUDA PyTorch build that matches the machine.

## Repository layout

```
.
├── README.md
├── requirements.txt
├── notebooks/
│   ├── nlp-dialogue-generation-en-it.ipynb   executed V3 notebook, outputs saved
│   └── README.md
├── metrics/
│   ├── evaluation_metrics.csv                every model, language and decoder
│   ├── results_best.csv                      best decoder per model
│   ├── results_bleu.csv
│   ├── results_cost.csv                      epochs, minutes, best validation loss
│   ├── results_cross_language.csv
│   ├── experiments.csv                       hyperparameter variants
│   ├── training_metrics.csv                  one row per epoch
│   └── data_quality.csv
├── qualitative/
│   ├── qualitative_en.csv
│   └── qualitative_it.csv
└── figures/
    ├── eda_lengths.png
    ├── eda_labels.png
    ├── training_curves_en.png
    ├── training_curves_it.png
    ├── comparison_en.png
    └── comparison_it.png
```

The notebook is the executed V3 run with its outputs saved: 37 cells, 20 of the 22 code cells carrying output, and the six figures embedded in the results and qualitative sections. The same results are published as the files above.

## AI-tool declaration

In line with the course rules on AI assistants, we declare the following. An AI assistant (Instinct) was used to write the notebook code, to prepare the tables and figures from the run outputs, to build the demo app, and to draft the written deliverables under the team's direction. Every experiment reported here was executed by team members on their own Kaggle account, and every number in this repository is read from that run's output files, which are published here. No result was generated or estimated by the assistant. Each member reviewed the parts covering their own models and experiments, checked the numbers against the metric files, and is responsible for and can explain and defend them.

## Team and contributions

| Team member | Model or experiment responsibility |
|---|---|
| Mahmoud Mansour | Seq2Seq GRU and Bahdanau attention runs in English and Italian. |
| Israa Hamdy | Scratch Transformer encoder-decoder runs in English and Italian. |
| Omnia Mahmoud | Fine-tuning mT5-small in English and Italian. |
| Lojain Hussien | English Seq2Seq dropout 0.5 and Transformer learning-rate 1e-3 experiments. |
| Mohamed Reda | English mT5 learning-rate 1e-4 experiment. |

## Limitations

**Two of four languages.** XDailyDialog ships English, German, Italian and Chinese. We used English and Italian: both are well represented, the Italian file is a complete human translation aligned line by line with the English one, and both fit the GPU budget of a 12-hour Kaggle session and a 30-hour weekly quota. A four-language, twelve-model study was costed first and did not fit.

**Data.** The Italian split is a human translation of English DailyDialog, so cross-language differences mix model quality with translation style and length. The corpus is everyday small talk; nothing here transfers to task-oriented or technical dialogue. About 10.5k training dialogues per language is small, which is why replies are generic.

**Metrics.** BLEU and ROUGE-L reward overlap with one reference reply, and dialogue is one-to-many: a good reply can score zero and a bland one can score well. That is why distinct-n and the qualitative examples sit beside them. No human evaluation was done, each configuration was trained once, and there is no non-neural baseline.

**Comparison.** Each architecture was trained at one reasonable configuration rather than tuned per language, and the three differ in size, so the comparison answers "which approach should we ship", not "which architecture is intrinsically better". The single hyperparameter experiment per model is a sanity check, not a search.

**Decoding.** Italian mT5 collapses under greedy decoding onto short stock replies and must be read with beam decoding. A demo should not default that model to greedy.

**Language identification** is a character-trigram classifier. It is good on sentence-length text (99.2% English, 99.2% Italian on dev) and weaker on very short messages, which matters for a live demo.
