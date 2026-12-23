# Egyptian License Plate Reader

Reads Egyptian license plates from photos of cars, on a normal laptop CPU, with no
paid services and no cloud. Runtime dependencies: numpy, OpenCV, onnxruntime. PyTorch is
only needed if you want to retrain the models.

**This is a learning and portfolio project, not a system for real use.** It reads about
70% of cropped plates exactly right, and about 42% of whole car photos end to end, on a
benchmark that is itself small and partly overlapping with training. Do not put it in front
of a camera and trust it with a fine, a gate or a record. The point of the repository is the
measured work: what was tried, what worked, what did not, and how each number was obtained.

No photo from the dataset is included in this repository, so there is no sample image here
on purpose: the numbers below can be re-measured from the dataset itself (see *Dataset and
citation*).

**The trained weights are not in this repository either.** They were trained on the EALPR
dataset, so publishing them is not mine to decide while that dataset has no stated terms.
A fresh clone therefore **cannot read a plate**: `python -m egplate.cli photo.jpg` exits 2
with `cannot load the models from models: ...`, and 5 of the 22 tests fail or error because
they build a reader (the other 17 pass). You can train your own with the scripts in *Quick
start*; the code, the numbers and the measurements are all here, the weights are not.

Egyptian plates have a fixed layout: a coloured band with `EGYPT` / `مصر`, then a left
cell with Arabic-Indic digits and a right cell with Arabic letters.

```
+-----------------------------------+
| EGYPT                    مصر      |   <- coloured band (blue, yellow, red ...)
+------------------+----------------+
|  ١ ٢ ٣ ٤         |   س  ط  ن      |   <- digits left, letters right
+------------------+----------------+
```

Digits are read left to right like any number; the letters are read right to left like
Arabic text, so the rightmost letter comes first. The plate in the sketch is `١٢٣٤ س ط ن`,
a made-up example, not a real car.

## Results (measured, not estimated)

Everything below is measured on the **test split**: 297 plate crops and 294 car photos. The
split is pinned: `results/split_manifest.json` records the plate ids in every split, hashes
of the index files and the dataset commit (`668df5de5d44`), so every number here can be
re-measured.

One caveat, checked rather than assumed: the training split of the shipped model was built
by an earlier recipe, so 197 of the 297 test plates were in its training set. Measured per
subset there is no sign of a large inflation (the unseen plates score 74.0% on test and
63.4% on validation, pooled 68.7% against 70.5% for the ones it trained on), but the number
is still measured on a test set that overlaps training. Read it as "about 70%", not as a
clean held-out figure. The check and the per-subset numbers are in the section below
(`scripts/verify_training_split.py`, output in `results/training_split_check.json`).

| Stage | Metric | First version | This version |
|---|---|---|---|
| Character classifier (HOG + softmax) | per character, on given boxes | 98.5% | 98.5% |
| Recognition on cropped plates | whole plate exactly right | 24.6% | **72.1%** |
| | digits right | 51.2% | 90.9% |
| | letters right | 36.7% | 75.8% |
| | character error rate | 0.367 | **0.104** |
| Detection on car photos | plate found (IoU >= 0.5) | 75.8% | 75.2% |
| End to end on car photos | whole plate exactly right | 17.0% | **42.5%** |
| Speed | per car photo, one CPU core | ~83 ms | ~156 ms |

### Three models compared on validation (same code path)

The recogniser was retrained twice to test whether a larger input helps. All three were
measured with `scripts/compare_recognisers.py` on the same 297 validation plates, and the
counts are paired plate by plate, so a few lucky plates cannot pass as an improvement:

| model | val exact | plates it gets right and the shipped one does not | plates the shipped one gets right and it does not | McNemar p | ms/plate |
|---|---|---|---|---|---|
| **shipped 40x96** | **67.7%** | - | - | - | 3.1 |
| new 40x96, same recipe | 46.1% | 17 | 81 | < 0.001 | 3.3 |
| new 48x128 | 56.9% | 25 | 57 | 0.0005 | 3.7 |

Neither new model won, so the shipped one stays. The honest reason is training budget, not
architecture: the shipped model saw ~125k samples (60 epochs of 2,600), while the retrains
were capped at 1,000 samples per epoch for speed and saw about half that. A larger input is
still plausible - it was simply not tested at an equal budget. That is the next experiment,
not a conclusion.

### Was the shipped model trained on any test plate? (checked, not assumed)

The split recipe changed once during development: the first version cut the plates 70/15/15
after a seeded shuffle, and the current one first groups near-duplicate photos of the same
car and then cuts. That means the training list of the shipped model is **not** the same as
the current split, so this was reconstructed and compared directly
(`scripts/verify_training_split.py`):

* 196 of the current **validation** plates and 197 of the current **test** plates were in
  the set the shipped model trained on. So the test split is **not** fully held out from the
  shipped model, whatever the split recipe says.
* Measured on those two groups separately, with the shipped model:

| subset | plates | exact |
|---|---|---|
| test plates it never saw | 100 | **74.0%** |
| test plates it did train on | 197 | 71.1% |
| validation plates it never saw | 101 | 63.4% |
| validation plates it did train on | 196 | 69.9% |

The two splits disagree on direction: on test the unseen plates score higher (74.0% against
71.1%), on validation they score lower (63.4% against 69.9%). Pooled over both, 68.7% of the
plates the model never saw are read exactly right, against 70.5% of the plates it trained on.
That is a 1.8-point gap, well inside what 594 plates can resolve.

The honest sentence is therefore: **there is no evidence of large inflation, but 72.1% is
measured on a test set that overlaps the training set.** It is not a clean held-out number,
and it should not be quoted as one. The defensible statement is "about 70% of plates read
exactly right, measured on a benchmark whose test split partly overlaps training; the fully
unseen subsets score 74.0% (100 test plates) and 63.4% (101 validation plates), and the
difference between those two is itself sampling noise at this size."

Reproduce it with (needs the dataset prepared first, see *Quick start*):

```bash
python3 scripts/verify_training_split.py --measure models/crnn.onnx
```

### Confidence: what "0.8" actually means

The calibrator is fitted on validation, so the number returned is a probability, not a
model score. On validation:

| threshold | share of plates accepted | of those, share correct |
|---|---|---|
| 0.30 | 99% | 69% |
| 0.50 | 82% | 77% |
| **0.60 (default)** | **70%** | **83%** |
| 0.70 | 53% | 87% |
| 0.80 | 33% | 88% |

`results/confidence_thresholds.json`, from `scripts/confidence_table.py --split val`. This
table goes through the pipeline's crop path, which tightens the crop; the raw recogniser on
the same dataset crops scores 67.7% (the three-model table above), so the two differ by two
plates. The default threshold is 0.60: accept 70%, and 83% of what is accepted is right.

### What did not help

* **A larger CRNN input (48x128)**: 56.9% on validation against 67.7% for the shipped
  40x96 model, losing 57 plates to 25 in a paired comparison (p = 0.0005). See the
  three-model table above for why this is a training-budget result, not a verdict on
  resolution.
* **Training on rendered synthetic plates**: used only as an experiment, not shipped.
  The generator is in `scripts/make_synthetic_plates.py` if someone wants to push it
  further; on its own it did not beat real data.
* **Tilt correction before reading** (`egplate/deskew.py`): 60.3% -> 59.3% on validation.
  The CRNN is trained with tilt augmentation, so a separate deskew step only adds blur.
  Kept as an option (`--deskew`), off by default.
* **Trimming the crop edges**: better on the handful of hard photos I tested on by hand,
  worse on the test plates (71.4% -> 67.3%). Tuned to those photos, so not shipped.
* **Dynamic-programming character chain selection** and **MSER character segmentation**:
  both clearly worse than what is in the code now, removed.
* **Ensemble of the two readers**: exactly the same result as the CRNN alone on the test
  split (72.1% both), so the CRNN is the default and `--recognizer ensemble` is only an
  option.

### Four real photos I tested by hand (not in this repository)

I also ran the pipeline on four photos of real cars. They are **not included here**: they
show readable plate numbers, I have no clear license for them, and they were collected with
scraping tools, so naming the source would not be permission to republish. What each version
did on them is below, with the plates left out. All four are **hard cases, not a
representative sample**: small plates in low light, where a character is about 15 pixels
tall. Treat this as a caveat on the table above, not as the headline.

| photo | first version | this version | confidence |
|---|---|---|---|
| 1, small plate, low light | correct | correct | 0.60 |
| 2, small plate, low light | correct | one letter wrong | 0.33, rejected |
| 3, small plate, low light | correct | one extra letter | 0.53, rejected |
| 4, tilted and partly worn | one letter lost | last letter wrong | 0.46, rejected |

So on these four: **1 of 4 now against 3 of 4 in the first version** (2 of 4 when the
first-version code path is re-run today), while on the 297 test plates it is 72.1% against
24.6%. The two readers fail on different photos. Three of the four are now *rejected*
rather than silently returned: the confidence is low and the plate is not handed back as an
answer.

### What the errors actually are (validation split, 297 plates, 94 wrong)

| kind of error | count |
|---|---|
| substitution (a character read as a different one) | 82 |
| deletion (a character missing from the read) | 45 - of which 33 letters, 12 digits |
| insertion (an extra character) | 17 |

* Plates with only substitutions: 48. Only deletions: 25. Both: 21.
* **Deletions are not a "cut" problem and not a divider problem.** In the letter cell they
  are spread evenly (first letter 13, middle 9, last - the one printed next to the divider -
  11). Digit deletions do cluster: 8 of 12 are the *first* digit, at the plate's left edge.
* Most frequent substitutions: ٩ -> ١ (5), ٢ -> ١ (3), ٧ -> ١ (3), ف -> ط (3), ص -> س (2),
  س -> م (2), ھ -> ى (2). The model over-predicts ١, the thinnest glyph.
* Stepping through the CTC output of a failure shows the last characters emitted with low
  confidence (0.40-0.66), and sometimes the same letter emitted twice in a row.

### Where it still fails in general

1. **Small, blurry plates** - a character 15 pixels tall carries too little detail; the CRNN
   then substitutes or adds one character.
2. **Letters with dots** - ب, ج, ن, ف, ق carry separate dots that merge with the letter or a
   neighbour.
3. **The coloured band** - on dark, wide bands it can leak into the ink mask and glue the
   digits to it.
4. **Glare, night shots, motion blur** - the verifier sometimes prefers a bright bumper or a
   headlight over the plate.


## How it works

```
photo ──► 1. propose ──► 2. verify ──► 3. read ──► "١٢٣٤ س ط ن"
          candidates    plate or not    CRNN + CTC
```

**1. Propose plate candidates** (`egplate/detect.py`). Three cheap cues propose rectangles:
bright blobs (the plate body), rows of strong vertical edges (the characters) and rows of
character-sized ink blobs. Each cue runs at two or three settings, because no single
threshold works for a night shot, a white car and a small plate at the same time.

**2. Verify** (`PlateVerifier`). Each candidate is resized to 64x32, described with HOG and
scored by a linear classifier trained on labelled proposals: plate versus not a plate.
Recall of the proposals alone is 86%; after verification, detection is 75% at IoU 0.5.
The winning box is then tightened to the row of characters (`refine_box`), because the
proposer tends to return a rectangle wider than the plate.

**3. Read** (`egplate/crnn.py`, `egplate/crnn_runtime.py`). A CRNN (3 conv blocks, a
BiLSTM, a linear layer) reads the plate left to right and CTC aligns the characters with
the string. No character segmentation, so a bad cut cannot ruin the plate. The model is
trained with PyTorch and exported to ONNX; at run time it is executed by onnxruntime, so
PyTorch is not needed to use the project.

Labels are the characters in visual left-to-right order with `|` between the digit cell and
the letter cell (for example `١٢٣٤|نطس`); `egplate/crnn.py` turns that back into the
Egyptian reading order (digits, then letters from the right).

**Two readers, one answer.** The old segment-then-classify path is still in the code
(`--recognizer hog`), and `--recognizer ensemble` runs both and keeps the plausible read
with the higher *calibrated* confidence (`egplate/confidence.py`). The default is the CRNN
alone: on the test split the ensemble reached exactly the same score, so the second reader
only costs time. A logistic calibrator fitted on the validation split turns the
model score into a real probability: on validation, reads above 0.85 confidence are right
95% of the time, 0.6-0.85 is right 81%, below 0.3 is right 10%. Reads whose digit or
letter count is impossible for an Egyptian plate are refused outright.

## Quick start

```bash
pip install -r requirements.txt          # numpy, opencv-python-headless, onnxruntime
pip install -e .                         # optional: gives you a `plate-read` command

# read a plate (needs weights in models/ first, see scripts/train_crnn.py)
python3 -m egplate.cli photo.jpg --out /tmp/annotated.png
plate-read photo.jpg                      # same thing, from any folder
python3 -m egplate.cli photo.jpg --json
python3 -m egplate.cli photos/*.jpg --out-dir out/          # one annotated image per input

# tests
python3 -m pytest tests -q
```

Retraining (needs `pip install -r requirements-dev.txt`, which adds torch):

```bash
./scripts/download_data.sh              # EALPR dataset, ~560 MB
python3 scripts/prepare_data.py         # index + train/val/test split (grouped by car)
python3 scripts/train.py                # character classifier, ~30 s
python3 scripts/train_detector.py       # plate verifier, ~50 s
python3 scripts/build_crnn_crops.py     # detector-style crops for the CRNN, ~2 min
python3 scripts/train_crnn.py --epochs 12   # CRNN + CTC, exports models/crnn.onnx
python3 scripts/calibrate_confidence.py --recognizer crnn
python3 scripts/calibrate_confidence.py --recognizer hog
```

Measure it yourself, on the split the README uses:

```bash
python3 scripts/evaluate.py --mode plates   --split test --recognizer ensemble
python3 scripts/evaluate.py --mode vehicles --split test --recognizer ensemble
python3 scripts/evaluate.py --mode stages   --split test
python3 scripts/check_split_leakage.py --kind vehicles
python3 scripts/confidence_table.py --split val
python3 scripts/redact_results.py            # keep plate numbers out of results/*.json
```

## Where it fails

Real failure cases are in the `failures` array of `results/*.json`. The main causes, in
order of how much they cost:

1. **Small, blurry plates.** A character 15 pixels tall carries too little detail; the
   CRNN then substitutes or adds one character, usually one digit too many on a four-digit
   plate. This is what happened on three of the four hard photos listed under *Four real
   photos I tested by hand*.
2. **Letters with dots.** ب, ج, ن, ف, ق carry separate dots that merge with the letter or
   with the neighbour; the old segmenter loses them, the CRNN sometimes doubles them.
3. **The coloured band.** On plates where the band is dark and wide it can leak into the
   ink mask and glue the digits to it (affects the old path and the detector).
4. **Glare, night shots, motion blur.** The verifier sometimes prefers a bright bumper or a
   headlight over the plate.

What I would do next, in order:

1. **Retrain on the current split.** The shipped model's training list predates the grouped
   split, so 197 of the 297 test plates were not truly held out. Retraining from scratch on
   the current split would make the test number clean and quotable, which is worth more than
   a small accuracy gain. A larger input (48x128) was already tried at a smaller training
   budget and lost; it should be retried only at an equal budget.
2. **The first digit.** 8 of the 12 digit deletions are the first digit, at the plate's left
   edge. That points at the crop and the detector's proposal box, not at the recogniser.
3. **A learned verifier.** The HOG plate verifier is the weakest stage; the labels are
   already in YOLO format, so a small detector is the obvious replacement.
4. **Ask the dataset authors about the weights** before publishing them (see *License*).

## Project layout

```
egplate/
  detect.py       plate proposals, HOG verifier, crop tightening
  crnn.py         CRNN + CTC model definition, label encoding/decoding
  crnn_runtime.py onnxruntime wrapper (no torch at run time)
  segment.py      ink mask and character cutting (used by the 'hog' recogniser)
  features.py     HOG descriptors (character 32x32, plate 64x32)
  classifier.py   linear softmax and one-hidden-layer MLP, numpy only
  confidence.py   confidence calibration + plausibility checks
  deskew.py       tilt estimation (optional, off by default)
  pipeline.py     PlateReader: detect, read, calibrate, accept or reject
  redact.py       turn plate strings into shapes and edit counts for the results
  visualize.py    annotated output images
  cli.py          command line entry point
scripts/
  download_data.sh      fetch the EALPR dataset (sparse checkout)
  prepare_data.py       index + train/val/test split grouped by car
  check_split_leakage.py check the current split for one car in two splits
                         (not a check on the shipped model, see the overlap section)
  train.py              character classifier (hog recogniser)
  train_detector.py     plate verifier
  build_crnn_crops.py   detector-style crops for CRNN training
  train_crnn.py         train the CRNN and export ONNX
  calibrate_confidence.py fit the confidence calibrator
  evaluate.py           recognition / detection / stage metrics
  confidence_table.py   what the confidence threshold buys (coverage vs precision)
  redact_results.py     replace plate strings in results with descriptors
  compare_recognisers.py paired, plate-by-plate comparison of two models
  diagnose_errors.py    what the mistakes actually are (sub/del/ins)
  export_split_manifest.py write results/split_manifest.json
  verify_training_split.py check whether a model trained on the current test plates
  make_synthetic_plates.py render synthetic plates for extra training data
  mine_hard_examples.py find the plates the model gets wrong
tests/                  pytest suite (charset, CTC decode, CLI, calibration, pipeline)
models/                 where the trained weights go (not included, see above)
results/                measured metrics as JSON
LICENSE.md              PolyForm Noncommercial 1.0.0, plus what it does not cover
assets/fonts/           fonts for the synthetic renderer, with their own OFL license
```

## License

**PolyForm Noncommercial 1.0.0**, with a `Required Notice` line naming the author. You can
use, change and share the code for any noncommercial purpose, as long as you keep that
notice and the license text with it.

The license covers the code and documentation in this repository only. It does not cover the
EALPR dataset (not included here), the fonts in `assets/fonts/` (SIL Open Font License 1.1,
see `assets/fonts/LICENSE.md`), or the trained weights in `models/`. The weights are not included
in the public repository; any copy was trained on that dataset, so its use is bounded by
whatever its authors allow. Full text: `LICENSE.md`.

## Dataset and citation

Trained and evaluated on the **EALPR** benchmark:

> Ahmed Ramadan Youssef, Fawzya Ramadan Sayed, Abdelmgeid Ameen Ali,
> *A New Benchmark Dataset for Egyptian License Plate Detection and Recognition*,
> 2022 7th Asia-Pacific Conference on Intelligent Robot Systems (ACIRS), pp. 106-111.
> doi:10.1109/ACIRS55390.2022.9845514

The dataset is public on GitHub (`ahmedramadan96/EALPR`) and is **not** redistributed here,
and neither is any photo of a real plate: `scripts/download_data.sh` fetches the dataset
itself. The repository carries no dataset image at all, so the numbers can only be
re-measured by downloading the data, not by looking at pictures here.

## ملاحظة بالعربي

المشروع بيقرأ لوحات السيارات المصرية من صور العربيات، على لابتوب عادي بدون إنترنت ولا
خدمات مدفوعة (numpy و OpenCV و onnxruntime وقت التشغيل؛ PyTorch للتدريب بس).

الأرقام مقاسة على 297 لوحة اختبار. ملحوظة مهمة: 197 من اللوحات دي كانت ضمن بيانات تدريب
الموديل الحالي، لأن تقسيم التدريب اتغيّر مرة أثناء التطوير. سكربت verify_training_split.py
بيقيس كل مجموعة لوحدها: على الاختبار، اللي الموديل ماشافهوش ٧٤.٠٪ واللي شافه ٧١.١٪؛ وعلى
التحقق بالعكس، ٦٣.٤٪ مقابل ٦٩.٩٪؛ ومجموعين ٦٨.٧٪ مقابل ٧٠.٥٪، يعني فرق ١.٨ نقطة. الخلاصة:
مفيش دليل على تضخيم كبير، بس ٧٢.١٪ متقاس على مجموعة اختبار فيها تداخل مع التدريب، ومينفعش
يتقال عليه رقم نظيف. قراءة اللوحة كاملة صح ٧٢.١٪، الأرقام ٩٠.٩٪، الحروف ٧٥.٨٪، ومعدل خطأ
الحرف ٠.١٠٤. على صور العربيات الكاملة (كشف + قراءة) ٤٢.٥٪. أول نسخة كانت ٢٤.٦٪ و١٧٪،
والفرق كله جاي من إن القراءة بقت تتم بالـCRNN مرة واحدة بدل تقطيع اللوحة حروف.

الثقة معايرة على بيانات التحقق، مش رقم عشوائي: عند عتبة ٠.٦ بيقبل ٧٠٪ من اللوحات و٨٣٪ من
اللي بيقبله صح. أي قراءة عدد أرقامها أو حروفها مستحيل بيتم رفضها.

اللي بيلبّس على الموديل: الاستبدال بين أشكال متشابهة (خصوصًا ١ و٧ و٩ و٢، وو/ر، س/ص) أكتر
من الحذف بمرتين تقريبًا. الحذف مش عند الفاصل زي ما كان متوقع، لكن ٨ من ١٢ حذف أرقام على
الرقم الأول عند حافة اللوحة.

جربت المشروع كمان على أربع صور لعربيات حقيقية. الصور نفسها مش موجودة في الريبو: فيها أرقام
لوحات مقروءة، ومفيش رخصة واضحة ليها، ومتجمعة بأدوات سحب من الإنترنت، وذكر المصدر مش إذن
بإعادة النشر. النتايج بس هي اللي مكتوبة في القسم الإنجليزي اللي فوق، من غير أرقام:
النسخة الحالية قرأت ١ من ٤ والأولى ٣ من ٤. دي حالات صعبة (لوحات صغيرة ومهترية) ومش ممثلة للنتيجة العامة، وثلاثة منهم
الموديل بيرفضهم بثقة منخفضة بدل ما يرجّعهم كإجابة.

المشروع للتعلم والبورتفوليو، مش جاهز لاستخدام حقيقي في مخالفات أو أنظمة مرورية.
- Project guide: [PDF](docs/egyptian-plate-reader-project-guide.pdf)