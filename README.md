# tr-prompt-format-study

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24634954.svg)](https://doi.org/10.5281/zenodo.24634954)

Code, result files and analysis scripts for the paper

> E. Öztürk and E. Nurtekin, "Effect of Language-Specific Prompt Formats on Turkish Instruction Fine-Tuning with Small Base Models" (submitted to *Discover Computing*).

The study tests whether four Turkish prompt formats (TR1–TR4) give better results than the vendor chat template (default) when both are learned under the same conditions. Base models (not instruction-tuned) are fine-tuned with LoRA. In every format only the structure tokens of that format are trained, the loss is computed on answer tokens only, and the training and generation prompts are identical.

| | |
|---|---|
| Models | Gemma-3-270M, Qwen3-0.6B-Base, Gemma-3-1B-pt, Qwen3-1.7B-Base |
| Formats | default (chat template of the instruction-tuned model of the same family), TR1–TR4 |
| Data | Novus (`NovusResearch/turkish_instructions`), Yudum (`Yudum/turkish-instruct-dataset`); 80/10/10 split with seed 42, 500 validation and the first 1,000 test examples |
| Training | LoRA r = 8, α = 32, dropout 0.1; learning rate 5e-5 (cosine, 3% warm-up), structure-token rows 2e-4; effective batch 16; at most 3 epochs, early stopping with patience 3 (evaluation every 250 steps); bf16 |
| Seeds | 42, 1337 |
| Generation | greedy decoding, repetition penalty 1.1, at most 256 new tokens |
| Evaluation | BLEU, chrF, ROUGE-1/2/L, METEOR, BERTScore-F1 (xlm-roberta-large, layer 17), Distinct-2, answer length, empty-answer rate; LLM judge (gpt-oss-20b); paired bootstrap test with Holm correction |

## Repository layout

```
format_study.py          all experiments: pre-fine-tuning runs, training, generation, metrics, report, judge
requirements.txt         dependencies
requirements-lock.txt    exact versions used for the experiments
results/                 one folder per run (adapters not included) and the report tables
data/                    tables and judge exports used in the paper
analysis/                judge export and judge statistics
figures/                 Figure 1 (PowerPoint) and Figure 2 (script)
data_cache/              Turkish BERTScore baseline used for the rescaled BERTScore
```

Run folders are named `<phase>__<model>__<dataset>__<format>__s<seed>__n<size>`. Each folder contains `train_log.json`, `generations.jsonl` (instruction, reference and generated answer for every test example), `metrics.json`, `per_example.json` and `mmlu.json`. Folders scored by the judge also contain `judge.json` (summary) and `judge.partial.jsonl` (per-example scores).

The LoRA adapters of all runs (about 48 GB) are not included and are available from the corresponding author on request.

The code also produces two analyses that are not reported in the paper: MMLU-TR accuracy (`mmlu.json`) and a data-size ablation on Novus with 5,000 and 20,000 training examples (`ablation__*` folders, `results/summary_ablation.csv`).

## Setup

```bash
pip install -r requirements.txt        # or requirements-lock.txt for the exact versions
huggingface-cli login                  # the Gemma 3 models require accepting their licence on Hugging Face
```

The experiments were run on a single NVIDIA RTX 4090. The judge was run on Apple silicon with `mlx-lm`; on other hardware it falls back to `transformers` (`openai/gpt-oss-20b`).

## Reproducing the experiments

```bash
python format_study.py plan            # list of runs and their status
python format_study.py run             # all pending runs: pre -> main -> ablation
python format_study.py run --phase main --model qwen3_0.6b
python format_study.py report          # results/*.csv and the significance tests
python format_study.py judge           # gpt-oss-20b, seed-42 runs, 200 test examples per run
```

Runs can be interrupted and resumed with the same command; finished steps are skipped. All settings are in the `CONFIG` dictionary at the top of `format_study.py`. Comments in the script are in Turkish.

## Reproducing the paper's tables and figures

```bash
cp results/*.csv data/                 # tables written by `format_study.py report`
python analysis/export_judge.py        # data/judge_export.json from results/*/judge*
python analysis/judge_stats.py         # judge table and judge significance tests
python figures/make_figures.py         # Figure 2
python figures/make_arch_pptx.py       # Figure 1 (editable PowerPoint)
```

| Paper | Source |
|---|---|
| Table 3 (pre-fine-tuning) | `data/summary_pre.csv` |
| Table 4 (main results) | `data/summary_main.csv` |
| Fig. 2 (significance) | `data/significance_vs_default.csv` |
| Table 6 (judge) | `data/judge_summary.csv`, `data/judge_significance_vs_default.csv` |

## Licence

The code is released under the MIT licence. The datasets and models keep their own licences.

## Citation

The repository is archived on Zenodo. Version 1.0.0, which contains the code and results reported in the paper, is available at https://doi.org/10.5281/zenodo.24634955. The DOI https://doi.org/10.5281/zenodo.24634954 always resolves to the latest version. See also `CITATION.cff`.
