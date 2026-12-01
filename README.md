# Stroke Prediction: TabPFN vs. Classical ML

Can a 2025 tabular foundation model beat classical machine learning on a real, messy, imbalanced medical dataset, especially when data is scarce?

This project compares **TabPFN**, a pretrained transformer for tabular data ([Hollmann et al., *Nature*, 2025](https://doi.org/10.1038/s41586-024-08328-6)), against logistic regression, random forest, and XGBoost for predicting stroke.

## Key Findings

- **TabPFN wins on small data.** It was the best model at every training size up to 1,000 rows. With 500 rows it matched what logistic regression needed 1,000 rows to achieve.
- **The advantage fades with more data.** From about 2,000 rows, logistic regression matches TabPFN.
- **Best trade-off for screening.** At 80% recall, TabPFN had the highest precision (0.184 vs. 0.154), meaning roughly 40 fewer false alarms on the test set for the same number of strokes caught.
- **But it is slow on CPU.** TabPFN took about 7.5 minutes vs. 0.05 seconds for logistic regression.
- **Simple beats complex here.** Logistic regression outperformed random forest and XGBoost at almost every size.

## Dataset

[Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) (Kaggle): 5,110 patients, 11 features, with stroke as the target. The data is not included in this repo; download it from Kaggle.

### What exploration revealed

- **Severe imbalance:** only 4.9% of patients had a stroke, so a model predicting "no stroke" for everyone scores 95% accuracy. Accuracy is therefore not used.
- **Age is the strongest predictor:** stroke patients average 68 years vs. 42.
- **Hypertension and heart disease** raise stroke rates roughly 3 to 4 times.
- **Missing BMI is informative:** it is missing for 16% of stroke patients but only 3% of others.
- **Confounding:** married people appear 4 times more likely to have a stroke, but this is explained by age, not marriage.
- **Hidden missing data:** "Unknown" smoking status covers every child under 10, since smoking was not recorded for young children.

### Cleaning decisions

- Dropped the `id` column and the single `gender = Other` row.
- Set smoking status to "never smoked" for children under 10; kept "Unknown" for adults.
- Added a `bmi_missing` flag before imputation, to keep the missingness signal.
- Imputation, encoding, and scaling are done inside scikit-learn pipelines, fit on training data only, to avoid data leakage.

## Method

- Stratified 80/20 train/test split (`random_state=42`).
- **Classical models:** median imputation, scaling, one-hot encoding, and class weighting for imbalance.
- **TabPFN:** default settings. No imputation, scaling, class weighting, or tuning; categories are ordinal-encoded only.
- **Metrics:** ROC-AUC, PR-AUC, and precision at 80% recall. Recall is prioritized, since missing a stroke patient is worse than a false alarm.
- **Small-data experiment:** each model trained on 50 to 4,087 rows (3 random samples per size, averaged), evaluated on the same test set.

## Results

### Full training set (test set)

| Model | ROC-AUC | PR-AUC | Precision @ 80% Recall | Time (s) |
|---|---|---|---|---|
| Logistic Regression | **0.837** | **0.231** | 0.154 | 0.05 |
| Random Forest | 0.816 | 0.227 | 0.149 | 0.78 |
| XGBoost | 0.801 | 0.169 | 0.121 | 0.73 |
| TabPFN | 0.832 | 0.204 | **0.184** | 446 |

### ROC-AUC vs. training set size

| Training rows | Logistic Regression | Random Forest | XGBoost | TabPFN |
|---|---|---|---|---|
| 50 | 0.677 | 0.662 | 0.610 | **0.719** |
| 100 | 0.751 | 0.739 | 0.676 | **0.785** |
| 200 | 0.775 | 0.782 | 0.703 | **0.792** |
| 500 | 0.807 | 0.802 | 0.759 | **0.823** |
| 1,000 | 0.821 | 0.795 | 0.767 | **0.829** |
| 2,000 | **0.833** | 0.811 | 0.788 | 0.831 |
| 4,087 | **0.837** | 0.816 | 0.801 | 0.832 |

![Learning curve](results/learning_curve.png)

## Limitations

- The test set has only about 50 stroke cases, so small differences between models may be noise.
- Results come from a single train/test split.
- TabPFN was run on CPU; a GPU would make it much faster.

## How to Run

```bash
git clone https://github.com/YOUR-USERNAME/stroke-tabpfn.git
cd stroke-tabpfn
python -m venv venv
venv\Scripts\activate          # Windows (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

1. Download the dataset from Kaggle and place the CSV in `data/`.
2. TabPFN needs a one-time license acceptance: log in at [ux.priorlabs.ai](https://ux.priorlabs.ai), accept the license, copy your API key, and set it as the `TABPFN_TOKEN` environment variable before starting Jupyter.
3. Run the notebooks in order:
   - `01_exploration.ipynb`: data exploration
   - `02_cleaning.ipynb`: cleaning, creates `data/stroke_clean.csv`
   - `03_baselines.ipynb`: classical models with cross-validation
   - `04_tabpfn_experiments.ipynb`: TabPFN comparison and small-data experiment

## Project Structure

```
stroke-tabpfn/
├── data/            # dataset (not tracked)
├── notebooks/       # analysis notebooks
├── results/         # result tables and plots
├── requirements.txt
└── README.md
```

## License Note

TabPFN model weights are licensed by Prior Labs for research and evaluation use only, not commercial use. This project is for learning and research.