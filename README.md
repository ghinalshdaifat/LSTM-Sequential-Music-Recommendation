# LSTM Sequential Music Recommendation
### Forecasting Track Skip Behavior on Spotify Streaming Data

A deep learning project that predicts whether a user will skip a song — and at what point — using LSTM networks trained on Spotify sequential listening data. Skip behavior serves as a proxy for user satisfaction, making it a powerful signal for improving Music Recommendation Systems (MRS).

**Authors:** Ghina Al Shdaifat, Ansh Jhaveri, Kendall Brogle

---

## Overview

Music skip behavior is inherently sequential and user-specific, making it a challenging but high-value prediction target. This project frames skip prediction as a binary classification problem across four target variables representing how far into a track a user listened before skipping:

| Target | Description |
|---|---|
| `skip_1` | Skipped almost immediately after playback began |
| `skip_2` | Skipped within the first 30 seconds |
| `skip_3` | Skipped near the end of the track (most engaged before skipping) |
| `not_skipped` | Track played to completion |

We compared traditional ML baselines (Random Forest, Gradient Boosting, Logistic Regression) against simple and complex LSTM models, with SHAP-based feature importance analysis to interpret model decisions.

---

## Repository Structure

```
├── Exploratory_Data_Analysis.ipynb                               # EDA: correlations, distributions, heatmaps
├── ML_(Gradient_Boosting_Decision_Tree_Random_Forest             # ML baselines + SHAP feature importance
    _and_Feature_Importance).ipynb
├── LSTM_Loss_Accuracy.ipynb                                      # Simple LSTM models for all 4 targets
├── HyperparameterTuning_skip1.ipynb                              # Tuned complex LSTM for skip_1
├── HyperparameterTuning_skip3.ipynb                              # Tuned complex LSTM for skip_3
├── Milestone_1.pdf                                               # EDA and initial methodology
├── Milestone_2.pdf                                               # ML baselines + simple LSTM results
└── Milestone_3.pdf                                               # Hyperparameter tuning + final analysis
```

---

## Dataset

Data sourced from the [Spotify Sequential Skip Prediction Challenge](https://www.aicrowd.com/challenges/spotify-sequential-skip-prediction-challenge/dataset_files) (AIcrowd).

Two files are required to run the notebooks:
- `tf_mini.csv` — track-level audio features (energy, danceability, acousticness, tempo, valence, etc.)
- `log_mini.csv` — user interaction logs (session-level behavioral data, skip labels, context type)

Download `training_set_track_features_mini.tar` from the link above and extract both files into the project root before running any notebooks.

**Key EDA findings:**
- Listening activity peaks in the afternoon and is lowest in the early morning
- Strong positive correlation between energy and loudness; negative correlation between acousticness and both
- Musical audio features alone show minimal correlation with skip behavior — user behavioral history is far more predictive
- Charts and user collections have the highest skip rates; catalog tracks have the lowest

---

## Methods

### Data Preprocessing
- Merged `log_mini.csv` and `tf_mini.csv` on track ID
- One-hot encoded categorical variables; applied `StandardScaler` to numerical features
- 70/30 train-evaluation split for LSTM models; 80/20 split for ML baselines

### Machine Learning Baselines
- **Random Forest:** 100 trees, max depth 5
- **Gradient Boosting:** 100 stages, learning rate 0.1, max depth 3
- **Logistic Regression:** max iterations 1,000

### LSTM Models
Simple LSTM models were trained for all four skip targets using:
- Batch size: 64, learning rate: 0.001, Adam optimizer, cross-entropy loss
- Early stopping (patience=10) and ModelCheckpoint on validation loss

### Hyperparameter Tuning (Keras Tuner — Hyperband)
Applied to `skip_1` and `skip_3` models. Tuned parameters:
- LSTM units: 32–256
- Dropout rates: 0.0–0.5
- Optimizers: Adam, SGD
- Batch normalization added to stabilize training

Final refined architecture used 128 LSTM units, dropout rate of 0.3, and batch normalization layers.

### Feature Importance
SHAP (SHapley Additive Explanations) values were computed for all ML models to interpret which features most strongly drive skip predictions.

---

## Results

### LSTM Model Performance

| Target | Train Accuracy | Test Accuracy | Val Accuracy | Test Loss |
|---|---|---|---|---|
| skip_1 | 84.91% – 88.44% | **88.35%** | ~88.69% | 28.62% |
| skip_2 | 84.07% – 87.54% | **87.61%** | ~87.42% | 26.94% |
| skip_3 | 95.75% – 98.15% | **98.18%** | ~98.32% | 7.50% |
| not_skipped | 95.89% – 98.82% | **98.96%** | ~98.77% | 4.24% |

### Complex LSTM with Hyperparameter Tuning

| Target | Val Accuracy | Test Accuracy | Test Loss | AUC-ROC |
|---|---|---|---|---|
| skip_1 | 88.73% | 88.20% | 31.55% | **0.94** |
| skip_3 | 98.17% | 98.17% | 7.46% | **0.99** |

### Random Forest

| Target | Accuracy | AUC-ROC |
|---|---|---|
| skip_1 | 87.80% | 93.88% |
| skip_2 | 87.33% | 94.46% |
| skip_3 | 98.10% | 98.88% |

### Gradient Boosting

| Target | Accuracy |
|---|---|
| skip_1 | 88.12% |
| skip_2 | 87.53% |
| skip_3 | 98.21% |

---

## Key Findings

**`hist_user_behavior_reason_end_endplay` is the single most influential feature across all models and both skip targets.** This feature captures whether the user let the previous track play to completion — a strong behavioral signal indicating that users who typically listen in full are far less likely to skip the next track, regardless of how deep into it they are.

**Simple vs. complex LSTMs:** Despite introducing Hyperband-based hyperparameter tuning, batch normalization, and dropout regularization, the complex LSTM models yielded only marginal accuracy improvements over their simpler counterparts. Given this tradeoff between performance and computational cost, simpler LSTMs are recommended for production use in a real-time streaming environment.

**`skip_3` is the most predictable target** (AUC-ROC 0.99), likely because users who skip near the end of a track have demonstrated more consistent, definite engagement patterns. `skip_1` is harder to predict because early skips tend to reflect more arbitrary, context-dependent behavior.

---

## How to Run

### EDA
```python
# Load datasets
import pandas as pd
tf_mini = pd.read_csv('tf_mini.csv')
log_mini = pd.read_csv('log_mini.csv')

# Then run: Exploratory_Data_Analysis.ipynb
```

### ML Baselines + Feature Importance
```python
# Ensure tf_mini.csv and log_mini.csv are loaded
# Run: ML_(Gradient_Boosting_Decision_Tree_Random_Forest_and_Feature_Importance).ipynb
```

### LSTM Models
```python
# Run: LSTM_Loss_Accuracy.ipynb
# Contains preprocessing, one-hot encoding, and all 4 simple LSTM models
```

### Hyperparameter Tuning
```python
# Run: HyperparameterTuning_skip1.ipynb  (for skip_1)
# Run: HyperparameterTuning_skip3.ipynb  (for skip_3)
# Both include AUC-ROC curves and SHAP feature importance
```

---

## Dependencies

```
tensorflow / keras
keras-tuner
scikit-learn
shap
pandas
numpy
matplotlib
seaborn
```

---

## References

1. Adapa, S. (2019). Sequential Modeling of Sessions using Recurrent Neural Networks for Skip Prediction. *arXiv:1904.10273*
2. Elbir, A. & Aydin, N. (2020). Music genre classification and music recommendation by using deep learning. *Electronics Letters, 56*, 627–629.
