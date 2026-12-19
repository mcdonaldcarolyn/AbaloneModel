# Predicting Abalone Age to Protect and Restore Wild Populations

**Carolyn Whelpley · Flatiron School · Project 2 (MVP)**

Can we estimate an abalone's age without killing it? The standard method is to cut the shell, stain it and count the rings under a microscope. This project predicts age class from physical measurements instead, and tests how much accuracy is lost when only non-lethal measurements are used.

## Key findings

Results on 836 abalone held out from training:

| | Lab model (all measurements) | Field model (non-lethal only) |
|---|---|---|
| Accuracy ([published benchmark](https://www.cs.toronto.edu/~delve/data/abalone/abaloneDetail.html): 64%) | **67.3%** | 57.8% |
| Macro F1 | 0.674 | 0.576 |
| Juveniles correctly recognized | 73.0% | 69.8% |
| Juveniles mislabeled as older, per 100 | 6.0 | 8.9 |
| Average error predicting exact age | 1.49 years | 1.84 years |

- **Going non-lethal costs about 10 points of accuracy, but only about 3 points of juvenile recall.** The field model shows promise for screening juveniles, but it can't reliably separate prime from older adults.
- **Prime and older abalone are hard to tell apart** because growth slows with age.
- **A simple model was enough.** Logistic regression performed about as well as tuned random forests and gradient boosting.

![Confusion matrices for the lab and field models](figures/07_confusion_matrices.png)

## Data

The [UCI Abalone dataset](https://archive.ics.uci.edu/dataset/1/abalone) (Nash et al., 1994; CC BY 4.0) has 4,177 abalone from Tasmania, with sex, shell size, weights and ring count. Age in years is rings + 1.5. An unmodified copy is in `data/`.

| Age class | Rings |
|---|---|
| Juvenile | 1–8 |
| Prime | 9–10 |
| Older | 11+ |

"Juvenile" is an age class based on ring count. It is not the same as the dataset's "infant" label (`Sex = I`), which means the animal was too immature to sex.

## Approach

1. **Clean:** recode 9 physically impossible values as missing, then impute them inside the pipeline.
2. **Compare two feature sets:** *lab* (all measurements) and *field* (length, diameter, height and whole weight).
3. **Model:** compare logistic regression, random forest and gradient boosting with cross-validation, then tune them.
4. **Select:** among models within 0.015 macro F1 of the best, choose the one with the highest juvenile recall.
5. **Evaluate:** score the selected models on the 20% test set.

## To run it yourself

```bash
git clone https://github.com/mcdonaldcarolyn/AbaloneModel.git
cd AbaloneModel
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/eda.ipynb
```

The full notebook takes about 9 minutes to run, mostly for model tuning.

## Repository structure

```
AbaloneModel/
├── data/           UCI dataset and its source notes
├── figures/        Charts saved by the notebook
├── notebooks/
│   └── eda.ipynb   Full analysis, from data checks to conclusions
├── src/
│   └── abalone_pipeline.py   Data loading, cleaning, features and pipeline
└── requirements.txt
```

## Limitations

- The data covers one species from one region, so results may not transfer to other species, such as California's endangered white abalone.
- It has no habitat, temperature or food information, all of which affect growth.
- Juvenile recall was lower on the test set than in cross-validation (73% vs. 79% for the lab model).
- The 64% benchmark is the backpropagation result from Clark, Schreter & Adams (submitted to ACNN'96), listed in the [Delve abalone notes](https://www.cs.toronto.edu/~delve/data/abalone/abaloneDetail.html). It used the same three ring groups but a different split and model, so the comparison is approximate.

## Next steps

- Build a juvenile vs. not-juvenile field model, tuned to push juvenile recall above 90%.
- Model breeding status (immature vs. adult) directly.
- Explain individual predictions with SHAP.
- Find more Data sets 
- Reach out to research and goverment organizations for any data sets no matter how incomplete. 
