# Customer Churn Prediction App

A Streamlit app that predicts whether a bank customer is likely to churn, using an artificial neural network trained on the Kaggle **Churn Modelling** dataset (10,000 customers, ~20% churn).

Two implementations are included:

| Folder | Framework | Model file |
|---|---|---|
| project root | TensorFlow / Keras | `model.h5` |
| `Using Pytorch/` | PyTorch | `model.pth` |

## Inputs

Geography (France, Germany, Spain), Gender, Age (18-92), Tenure (0-10 years), Number of products (1-4), Credit score, Balance, Estimated salary, Has credit card, Is active member.

## Outputs

- Churn probability
- Likely to churn / likely to stay, based on an adjustable decision threshold (sidebar, default 0.5)

## Project structure

```
churn-prediction-app/
├── app.py                         Streamlit app (TensorFlow)
├── train_tensorflow.py            Trains the model and saves all artifacts
├── model.h5                       Trained Keras model
├── label_encoder_gender.pkl       Gender encoder
├── onehotencoder_geography.pkl    Geography one-hot encoder
├── standard_scaler.pkl            Feature scaler
├── experiments.py                 Reproduces every experiment in this README
├── experiment_results.json        Raw experiment output
├── Churn_Modelling.csv            Dataset
├── requirements.txt
└── Using Pytorch/
    ├── app.py                     Streamlit app (PyTorch)
    ├── model.py                   ChurnNet architecture
    ├── train_pytorch.py           Trains the model and saves all artifacts
    ├── Churn_Modelling.csv
    └── requirements.txt           (model.pth and the .pkl files are created by training)
```

## Pipeline

1. Drop `RowNumber`, `CustomerId`, `Surname`.
2. Label-encode `Gender`; one-hot encode `Geography`.
3. Stratified 80/20 train/test split; scaler fit on training data only.
4. Network: Dense(64) → Dropout(0.2) → Dense(32) → Dropout(0.2) → Dense(1, sigmoid), Adam, binary cross-entropy, early stopping on validation loss.

## How to run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The TensorFlow model and encoders are already trained and included. To retrain: `python train_tensorflow.py`.

For PyTorch, train first, since `model.pth` is not included:

```bash
cd "Using Pytorch"
pip install -r requirements.txt
python train_pytorch.py
streamlit run app.py
```

## Experiments and results

All experiments use the same stratified 80/20 split (random_state=42, 8,000 train / 2,000 test rows, 407 churners in test) and the same preprocessing. Metrics are on the held-out test set; precision, recall and F1 are for the churn class at a 0.5 threshold unless stated. Reproduce everything with `python experiments.py` (about 5 minutes; delete `experiment_results.json` first to force a fresh run).

### 1. Model comparison

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic regression | 0.775 | 0.808 | 0.59 | 0.19 | 0.28 |
| Random forest (300 trees) | 0.855 | 0.866 | 0.79 | 0.47 | 0.59 |
| Gradient boosting | 0.861 | 0.857 | 0.73 | 0.48 | 0.58 |
| **ANN 64-32 (shipped)** | **0.859** | 0.860 | 0.73 | 0.50 | 0.59 |

The linear model is clearly worse: churn depends non-linearly on features such as number of products and age (see section 5). The ANN, random forest and gradient boosting all land at about 0.86 AUC, which suggests the dataset itself limits performance more than the choice of model.

### 2. ANN variants

| Variant | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| 32 (single hidden layer) | 0.861 | 0.860 | 0.76 | 0.46 | 0.57 |
| 64-32, dropout 0.2 (shipped) | 0.859 | 0.860 | 0.73 | 0.50 | 0.59 |
| 64-32, no dropout | 0.855 | 0.857 | 0.70 | 0.52 | 0.59 |
| 128-64-32, dropout 0.2 | 0.860 | 0.863 | 0.77 | 0.46 | 0.58 |
| 64-32, class weights (balanced) | 0.859 | 0.777 | 0.47 | 0.79 | 0.59 |

Differences between architectures are at most 0.006 AUC, which is close to the seed-to-seed variation below, so none of them is clearly better. Class weighting does not improve ranking quality (AUC is unchanged); it only moves the operating point towards higher recall and lower precision, much like lowering the threshold.

### 3. Seed stability

The shipped architecture trained with 5 different seeds (0-4) gives test ROC-AUC of 0.861, 0.862, 0.859, 0.861 and 0.864: mean **0.861**, standard deviation **0.002**. The shipped model (0.859, seed 42) is within this range.

### 4. Decision threshold (shipped model)

| Threshold | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 0.20 | 0.763 | 0.45 | 0.79 | 0.58 |
| 0.25 | 0.802 | 0.51 | 0.74 | 0.60 |
| 0.30 | 0.832 | 0.57 | 0.70 | **0.63** |
| 0.35 | 0.844 | 0.61 | 0.63 | 0.62 |
| 0.40 | 0.856 | 0.67 | 0.58 | 0.62 |
| 0.50 (default) | 0.860 | 0.73 | 0.50 | 0.59 |

The default 0.5 maximises accuracy but misses half of the churners. F1 peaks around 0.30, where recall rises to 0.70 and precision falls to 0.57. The right threshold depends on the relative cost of losing a customer versus contacting one who would have stayed, which is why the app exposes it as a slider.

### 5. What drives the prediction

Permutation importance (drop in test ROC-AUC when a feature is shuffled, averaged over 10 repeats):

| Feature | AUC drop |
|---|---|
| NumOfProducts | 0.137 |
| Age | 0.117 |
| IsActiveMember | 0.033 |
| Balance | 0.033 |
| Geography | 0.026 |
| Gender | 0.010 |
| CreditScore, EstimatedSalary, Tenure, HasCrCard | about 0 (within noise) |

Churn rates in the full dataset behind this ranking:

| Segment | Churn rate |
|---|---|
| 1 product / 2 products / 3 products / 4 products | 27.7% / 7.6% / 82.7% / 100% |
| Age 18-30 / 31-40 / 41-50 / 51-60 / 61+ | 7.5% / 12.1% / 34.0% / 56.2% / 24.8% |
| Active / inactive member | 14.3% / 26.9% |
| France / Spain / Germany | 16.2% / 16.7% / 32.4% |
| Male / Female | 16.5% / 25.1% |

Two things stand out. Product count is not monotonic: customers with exactly two products are the safest, while 3-4 products is a strong churn signal (only 326 customers, so the model has limited data there). Tenure, credit score, salary and credit card ownership carry essentially no signal in this dataset.

### Limitations

- Everything is evaluated on a single 80/20 split with 407 churners in the test set, so small differences between models are not statistically reliable. Cross-validation would give tighter estimates.
- The dataset is a well-known synthetic-looking Kaggle benchmark. Patterns such as the 3-4 product effect are correlations in this data, not proven causes.
- No hyperparameter search was run beyond the variants above.

## Notes

- The `.pkl` files are tied to the scikit-learn version that created them. If you see version warnings, run the training script again in your environment.
- Educational project; do not use predictions as the sole basis for business decisions.
