# Trust-Aware Crop Condition Classifier: Leaf Disease Recognition with Calibrated Confidence and Abstention on Unfamiliar Images

Experiential Learning project - **CS355TBB Advanced Algorithms (V Sem, B.E. CSE), AY 2026-27, RV College of Engineering**
Assigned problem: **Problem 01** - an agricultural vision model that predicts a crop condition and identifies unfamiliar images for which it withholds a prediction.

## What it does
A leaf photo goes in. The system either answers (crop + condition + *calibrated* confidence) or **abstains** ("unfamiliar image") when the photo looks like nothing it was trained on - a non-leaf object, a crop it has never seen, or conditions very different from training.

* EfficientNet-B0 (ImageNet-pretrained) fine-tuned on 29 PlantVillage leaf-condition classes with a **leaf-aware split** (no leaf appears in two splits).
* Algorithms written from scratch in `03_Source_Code/algorithms.py` and unit-tested: temperature scaling (golden-section search), ECE, energy score, Mahalanobis distance (Cholesky whitening), z-score fusion, quantile threshold, risk-coverage / AURC, rank-based AUROC.
* Evaluated on familiar lab data, on **real field photographs (PlantDoc) never seen in training = unseen farms**, on unfamiliar crops and on non-leaf textures.

## Folder structure
```
03_Source_Code/      main.py  preprocessing.py  training.py  evaluation.py  algorithms.py
                     inference.py  app.py  download_data.py  config.py  test_algorithms.py  notebooks/
04_Dataset/          Dataset_Instructions.txt  Sample_Data/  metadata/   (raw images are downloaded by the script)
05_Model/            baseline.pt  strong.pt  abstention_*.npz  Model_Download_Instructions.txt
06_Results/          Evaluation_Results.csv  Graphs/  Screenshots/
requirements.txt     exact library versions
```

## Quick start - run the demo (no dataset download needed)
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd 03_Source_Code
streamlit run app.py          # opens http://localhost:8501  (sample images are in the drop-down)
python inference.py ../04_Dataset/Sample_Data/field_familiar_1_Corn.jpg     # command-line version
python test_algorithms.py     # 11 unit tests of the algorithms
```

## Reproduce everything from scratch
```bash
cd 03_Source_Code
python main.py download   # ~6,200 images (about 165 MB) into 04_Dataset/raw   (15-60 min)
python main.py index      # csv index + leaf-aware split (checks 0 leaks)
python main.py train      # baseline + strong-augmentation models (about 3.5 min each on an Apple M3 Pro)
python main.py eval       # metrics, graphs, 06_Results/Evaluation_Results.csv (about 6 min)
python main.py all        # all of the above
```
Random seed 42 everywhere; on the machine used, re-running the evaluation reproduced every metric exactly.

## Headline results (full numbers in `06_Results/Evaluation_Results.csv`)
| Metric | Baseline (light aug. + softmax) | Proposed (strong aug. + calibration + fused abstention) |
|---|---|---|
| Accuracy on familiar lab test (n=686) | 97.5 % | 96.8 % |
| ECE on lab test | 1.5 % | 0.9 % |
| Accuracy on unseen field photos (PlantDoc, n=526) | 19.8 % | 22.1 % |
| Non-leaf rejection AUROC | 0.986 | 1.000 |
| Unfamiliar-crop (lab) rejection AUROC | 0.964 | 0.966 |
| Error when answering, mixed field stream | 78.1 % (answers 17.1 %) | 35.3 % (answers 1.6 %) |

## Honest limitations
* Accuracy on field photos is only about 22 %; confidence is a weak error detector there. The abstention rule makes the system safe (it declines most field images) but not useful without adaptation.
* Inside field photos, unfamiliar crops are not separable from familiar crops (AUROC about 0.55-0.63); the very high AUROC against lab images mostly detects the lab-to-field shift.
* Temperature scaling changes almost nothing in-distribution (the network is already calibrated) and cannot fix calibration under domain shift.
* One training run per model; PlantDoc is a proxy for "unseen farms"; balanced dataset samples were used because of bandwidth limits.

## Acknowledgements and licences
* PlantVillage (Hughes & Salathe, CC BY-SA 3.0), PlantDoc (Singh et al., CC BY 4.0), DTD (Cimpoi et al.).
* Pretrained EfficientNet-B0 weights via `timm` (Ross Wightman); PyTorch; scikit-learn (reference metrics in tests only); Streamlit.
* The algorithms follow Guo et al. 2017 (temperature scaling), Liu et al. 2020 (energy), Lee et al. 2018 (Mahalanobis), Hendrycks & Gimpel 2017 (MSP).
