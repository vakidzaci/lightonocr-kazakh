# finetune-kazakh-ocr-light-on

Fine-tune [LightOnOCR](https://huggingface.co/lightonai/LightOnOCR-2-1B) (a 1B end-to-end OCR vision-language
model) so it **reads Kazakh Cyrillic letters instead of guessing them**.

## Why

LightOnOCR is not trained on Kazakh. Our tests showed:

* On ordinary Cyrillic it reads well, but the 9 Kazakh letters **Ә Ғ Қ Ң Ө Ұ Ү Һ І** are often swapped for Russian
  lookalikes (ғ→г, ұ→у/ү, қ→к, ң→н, ө→о).
* On made-up words (nothing to guess from) only 49–70 % of Kazakh letters were read correctly vs ~90–96 % of ordinary letters.
* LightOnOCR-3 partly hides this by *recognising words*: it "fixes" printed text toward words it knows
  (even `Казакстан` → Russian `Казахстан`), and fails on names and rare words.

So the training data deliberately contains text where guessing cannot work - made-up words, words with confusable
letters, deliberate misspellings, names, addresses and IDs - alongside real Kazakh documents.

## LightOnOCR-3-1B with Russian and English (current plan)

The first run (pilot on LightOnOCR-2-1B-base, `configs/train_lora_pilot.yaml`) improved Kazakh but on the
2026-12-11 digital test it lost Russian (words read 99.1% -> 96.2%, тенге written as теңге) and looped to the
token cap on 5 of 99 pages (base model: none). The loops came from two things in the data:

* signature blanks (`Руководитель ______`) written as an endless `\_\_\_`: DocAtlas targets escape underscores;
* bulleted lists and dot leaders written as an endless `· · ·`: TurkicOCR targets use `·` on 90% of pages.

What changed for the v3 run (`configs/train_lora_v3_pilot.yaml`, then `configs/train_lora_v3.yaml`):

* Base model `lightonai/LightOnOCR-3-1B` (no `-base` release exists; same architecture and processor as v2).
* Russian/English: ~20% of all samples and ~30% of pages (was ~3%). Sources: Russian/English Wikipedia text
  rendered by the generator (with Kazakh names written the Russian way, тенге, ИИН/БИН, IBAN), and all of
  DocAtlas (~2,600 pages per language) plus a scan-noise copy of each page.
* New synthetic page types: contents pages with dot leaders, long number tables followed by signature blanks,
  bulleted/numbered lists, running headers and page numbers (`- 6 -`, `Страница 3 из 12`).
* DocAtlas `\_` -> `_`.
* `max_length` 6144: at 4096 a quarter of DocAtlas Russian pages were cut off before their end.
* New test set `probe_russian` and a new metric `kz-added/1k` (Kazakh letters written where the page has none).

## Status

Every part of the pipeline has been tested end to end on small data on a 4 GB laptop GPU: all download scripts,
the generator, training on line crops and on full pages (LoRA), evaluation on every test set, merging and inference.
The v3 changes (LightOnOCR-3-1B, Russian/English data, new page types, `probe_russian`) were tested the same way
on 2026-12-18. One real run so far: the v2 pilot (see above). **The v3 pilot and the full v3 run have not been done.**
Measured memory for planning: image encoder ≈0.4 GB for 1 page, 1.1 GB for 2 (grows faster than linearly), so
`batch_size: 4` fits 24 GB and `batch_size: 8` fits 80 GB.

## Quick start on vast.ai

**1. Rent an instance** (template: *PyTorch*, CUDA ≥ 12.8 image)

| Run | GPU | Disk |
|---|---|---|
| LoRA v3 (`configs/train_lora_v3_pilot.yaml`, `train_lora_v3.yaml`) | 1× **RTX 4090 24 GB** (or RTX 5090 32 GB, A100) | 100 GB |
| LoRA v2 (`configs/train_lora.yaml`, `train_lora_pilot.yaml`) | same | 100 GB |
| Full fine-tune (`configs/train_full.yaml`) | 1× **A100 80 GB** or H100 80 GB | 150 GB |

Pick a host with fast internet (≥ 500 Mbps): ~46 GB of data is downloaded (mostly streamed). Use **one GPU** - the
model has only 1B parameters, and multi-GPU training is not supported. `run_all.sh` uses GPU 0 unless
`CUDA_VISIBLE_DEVICES` says otherwise, so on a 2-GPU box a second run can go on the other GPU (see below).

**2. Set up and run** (inside `tmux`, so it survives SSH disconnects)

```bash
git clone https://github.com/vakidzaci/lightonocr-kazakh.git finetune-kazakh-ocr-light-on && cd finetune-kazakh-ocr-light-on
bash scripts/setup_vastai.sh                 # fonts + python packages + GPU check
export HF_TOKEN=hf_...                       # optional: only needed to push models to the Hub

tmux new -s ocr
EVAL_LIMIT=100 bash scripts/run_all.sh configs/train_lora_v3_pilot.yaml 2>&1 | tee -a pilot.log   # is it working?
bash scripts/run_all.sh configs/train_lora_v3.yaml 2>&1 | tee -a run.log                          # the real run
```

On a 2-GPU box, the full run can go on the second GPU while the pilot trains (stop it if the pilot fails). Start it
once the pilot has reached training, so the two don't download and generate the same data at once:

```bash
tmux new -s full
CUDA_VISIBLE_DEVICES=1 bash scripts/run_all.sh configs/train_lora_v3.yaml 2>&1 | tee -a run.log
```

`run_all.sh` = download data → generate synthetic data → evaluate the base model → train → evaluate → merge LoRA →
print a before/after table. Every step is skipped if already done, and training resumes from its last checkpoint,
so you can simply re-run it after an interruption. The first run also downloads everything (30–90 min) and
evaluates the base model; the pilot's training itself is ~1–2 h on an RTX 4090. `EVAL_LIMIT` = samples per test
set (default 300; 14 test sets, so evaluation of a model takes roughly an hour at the default).

**3. Get the results** - `outputs/eval/*/results.json`, the merged model in `outputs/<run>/merged/`
(copy it off the instance or push it to a new private repo: `python merge_lora.py --adapter outputs/lora-v3/final --out outputs/lora-v3/merged --push your-name/LightOnOCR-3-1B-kazakh`).

Monitor training: `tensorboard --logdir outputs/ --port 6006` (open the port in the vast.ai UI), or watch the log.

## Step by step

```bash
bash scripts/download_all.sh                                   # all datasets (re-runnable)
python -m generator.generate --lines 40000 --pages 10000       # synthetic training data (kk/ru/en)
python -m generator.generate --probe                           # fixed "reading probe" test sets
python evaluate.py --model lightonai/LightOnOCR-2-1B-base --out outputs/eval/baseline
python train.py --config configs/train_lora.yaml               # add --resume to continue
python evaluate.py --model lightonai/LightOnOCR-2-1B-base --adapter outputs/lora-r32/final --out outputs/eval/lora-r32
python scripts/compare_results.py outputs/eval/baseline outputs/eval/lora-r32
python merge_lora.py --adapter outputs/lora-r32/final --out outputs/lora-r32/merged
python infer.py my_scan.jpg --model outputs/lora-r32/merged
```

## Data

| Source | What | Used for | Size kept | License |
|---|---|---|---|---|
| Synthetic (`generator/`) | Lines + pages in Kazakh, Russian, English and bilingual kk/ru: natural text, misspellings, made-up / mutated words, names, addresses, dates, IDs, IBANs; letters, contents pages, long number tables, lists, signature blanks, stamps; 20+ font families, scan/photo degradations | train | 50k (configurable) | yours |
| [Darmm/darmm-ocr-kazakh-v2](https://huggingface.co/datasets/Darmm/darmm-ocr-kazakh-v2) | Kazakh Wikipedia text rendered as word/line crops (clean + degraded) and pages | train / val / test | ~117k train | Apache-2.0 |
| [alenisaw/turkicocr-cyrillic](https://huggingface.co/datasets/alenisaw/turkicocr-cyrillic) | Synthetic official documents: certificates, letters, forms, tables, stamps (Kazakh pages only) | train / val / test | ~24k pages (`medium`) | CC-BY-4.0 |
| [ahmedheakl/docatlas_instruct](https://huggingface.co/datasets/ahmedheakl/docatlas_instruct) | Real Russian + English documents (exact labels) - keeps the model's old skills. All of them, plus a scan-noise copy of each | train / test | ~5.2k pages + 5.2k noisy | CC-BY-4.0 |
| [Wikipedia kk, ru, en](https://huggingface.co/datasets/wikimedia/wikipedia) | Text for the generator (ru/en: first dump shard only) | generator | 400k kk + 200k ru + 200k en sentences | CC-BY-SA-4.0 |
| **Your own pages** (`data_scripts/prepare_custom.py`) | e.g. scanned books with checked transcriptions | train / test | - | yours |

Evaluation only (never trained on):

| Test set | What |
|---|---|
| `probe_correct`, `probe_misspelled`, `probe_made_up`, `probe_russian` | Reading probes (see below) |
| `real_printed`, `real_handwritten` | [Omar-2002/kz_benchmark_data](https://huggingface.co/datasets/Omar-2002/kz_benchmark_data): 1,429 real printed + 150 handwritten Kazakh pages. Printed references were written by a VLM and not human-checked → approximate. |
| `ocrbench_printed`, `ocrbench_handwritten` | [issai/OCRBench-Kazakh](https://huggingface.co/datasets/issai/OCRBench-Kazakh) text recognition (scored lowercase) |
| `kazakhocr_cyrillic` | [henrygagnier/kazakh-ocr](https://huggingface.co/datasets/henrygagnier/kazakh-ocr) Cyrillic subset |
| `darmm_{clean,hard,page}`, `turkicocr_kk` | held-out splits of the training sources |
| `docatlas_ru`, `docatlas_en` | did Russian/English get worse? |
| `custom` | your held-out books |

**Reading the numbers:** `darmm_clean`, `darmm_hard` and `ocrbench_*` are tiny single-word/line images. The base
model often slips into LaTeX/Latin output on such crops (`$\mathcal{E}…$`, `KA3AXINHSTPAX`), so its scores there are
very poor and part of the fine-tuning gain is just learning that format. Judge *reading* on the page-level sets
(`real_printed`, `turkicocr_kk`, `darmm_page`, `kazakhocr_cyrillic`, `custom`) and the probes.

### Adding your own labeled pages (recommended)

Real, human-checked pages are the most valuable data. One folder per book, each image next to a `.txt` with the same
name; hold out whole books for testing:

```bash
python data_scripts/prepare_custom.py my_books/ --test-books abai_joldary
```

The configs already include `data/train/custom/manifest.jsonl` (repeated 3×) when it exists.

## The reading probes

`python -m generator.generate --probe` renders three fixed test sets (60 pages × 10 lines, fixed seed):

* **probe_correct** - real Kazakh text. Reading and guessing agree.
* **probe_misspelled** - Kazakh letters printed as Russian lookalikes (`Қазақстан` → `Казакстан`). A faithful OCR
  copies them: `copied_misspelling` should be high, `restored_correct_spelling` (silently "fixed") near 0.
* **probe_made_up** - made-up words: there is no word to guess, so `kazakh_letter_recall` here measures pure reading.
* **probe_russian** - Russian text and document details (тенге, ИИН, names without Kazakh letters). CER should not
  rise, and `kz-added/1k` (Kazakh letters written where the page has none) should stay near 0. Watch `docatlas_ru` too.

The goal of fine-tuning: Kazakh-letter recall on `probe_made_up` close to that of ordinary letters (~95 %).

## Training details

* **Model**: `lightonai/LightOnOCR-3-1B` in the v3 configs; `lightonai/LightOnOCR-2-1B-base` in the older ones. Same
  architecture, processor and chat template (checked 2026-12-17; v3's tokenizer sets `fix_mistral_regex`, which gave
  identical tokens on our text). LightOnOCR-3-0.8B/4B (Qwen3.5) are not supported.
* **What is trained**: the image encoder is frozen; LoRA (r=32) on all 28 text-decoder layers + the small
  image→text projector, or (full mode) the whole decoder + projector.
* **Loss**: only on the answer tokens, and logits are computed only there - not over the ~2-3k image tokens of a
  page (saves ~10 GB of GPU memory per batch of 4 pages).
* **Batching**: word/line crops and full pages go into separate batches (no padding crops to page size).
* **Targets** follow LightOnOCR's own output style: Markdown headings, HTML tables, blocks separated by blank lines.
  Stamps are not transcribed.
* **Sizes**: the v3 mix is ~145k samples ≈ 9k optimizer steps (effective batch 16); the v3 pilot ~28k ≈ 1.8k steps. Speed depends heavily on the
  page/crop ratio - the trainer prints an ETA after the first steps; run the pilot first to measure.

Out of memory? Lower `training.batch_size` (and raise `grad_accum` to keep the effective batch), or lower
`data.max_length`.

## Using the result

```bash
python infer.py scan.jpg book.pdf --pages 1-3 --model outputs/lora-r32/merged --out results/
```

The merged model is a normal LightOnOCR checkpoint, so it also works with vLLM
(`vllm serve outputs/lora-r32/merged --limit-mm-per-prompt '{"image": 1}'`) and the original model card examples.

## Repository layout

```
configs/            training configs (v3 pilot + LoRA; older v2 pilot, LoRA, full; local smoke test)
data_scripts/       dataset downloaders + prepare_custom.py for your own pages
generator/          synthetic Kazakh text + rendering (fonts.py, textgen.py, render.py, generate.py)
kzocr/              shared code: data pipeline, metrics, model loading/generation
scripts/            setup_vastai.sh, download_all.sh, run_all.sh, compare_results.py
train.py  evaluate.py  infer.py  merge_lora.py
data/  outputs/     created at run time (git-ignored)
```

Local smoke test (any GPU with ≥ 4 GB): `python data_scripts/download_wikipedia.py && python -m generator.generate --lines 300 --pages 0 && python train.py --config configs/smoke_test.yaml`.

## Licenses and attribution

Code in this repository: choose a license before publishing (Apache-2.0 matches LightOnOCR's).
The base model is Apache-2.0. Training sources are Apache-2.0 / CC-BY-4.0 / CC-BY-SA-4.0 - credit them
(Darmm, alenisaw/TurkicOCR, DocAtlas, Wikipedia) in your model card. `kz_benchmark_data` images are for
non-commercial research evaluation only, which is why it is used only as a test set.
