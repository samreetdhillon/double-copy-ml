# DeepDoubleCopy

A machine learning framework for identifying BCJ identities and approximating the KLT momentum kernel in $n$-point gluon scattering amplitudes.

## Problem

- The Bern-Carrasco-Johansson (BCJ) relations impose a delicate linear dependence between kinematic invariants and amplitudes in scattering processes, yet standard classifiers fail to distinguish tiny violations from physically consistent configurations.
- This repository targets a clean binary decision: given a small set of Mandelstam invariants and candidate amplitudes for a 4- or 5-point scattering process, can a model decide whether the combination respects the BCJ constraints?

## Solution

- Build physics-aware synthetic datasets for both \(n=4\) and \(n=5\) external particles that pair true amplitudes with perturbed “fake” counterparts, establishing a balanced label set.
- Train lightweight PyTorch classifiers (`klt_regressor` for \(n=4\), `BCJClassifierN5` for \(n=5\)) on engineered features that capture invariant products, logarithmic amplitudes, interaction terms, and a residual designed to vanish under the BCJ hypothesis.

## Methodology

### Data generation pipeline

- `src/data_gen/klt_data.py` builds the 4-point dependencies while `src/data_gen/n5_generator.py` constructs 5 null momentum vectors, computes the independent \(s\_{ij}\), evaluates Parke–Taylor proxies for amplitudes, and perturbs the basis amplitude to produce negative examples.
- The generators bloom into `data/raw/*.csv` files that serve as the canonical training sources.

### Feature engineering and preprocessing

- Log-transform the amplitudes and add interaction terms such as \(s*{12} \cdot \log amp_1\) and \(s*{23} \cdot \log amp\_{\text{basis}}\) to capture scale-aware behavior.
- For \(n=5\) we add the ratio \(\text{bcj*residual} = \frac{s*{12} \cdot 10^{\mathrm{amp}_1}}{s_{23} \cdot 10^{\mathrm{amp}\_{\text{basis}}}}\) which is constant whenever the BCJ relation holds.
- StandardScaler ensures homogeneous input ranges before batching into `TensorDataset` instances.

### Model training

- `train_n5.py` and `train_klt.py` instantiate the classifiers, use `BCEWithLogitsLoss` with a tuned `pos_weight` to bias against false positives, and employ `ReduceLROnPlateau` schedules (lowering LR on plateaus) while logging every ten epochs.
- Models persist to `outputs/models` (e.g., `bcj_5point_v1.pth`) alongside scalers saved via `joblib` so evaluation uses the exact preprocessing.

### Evaluation and interpretability

- `test_n5.py` reloads the \(n=5\) classifier and scaler, sweeps a perturbation factor on the basis amplitude, and records the physics probability assigned by the sigmoid of the logits.
- The script plots the sensitivity curve, highlights the identity point \(p=1\), and stores the figure as `outputs/plots/test_n5_sensitivity.png` for visual inspection.

## Results

- **Training output**

```
Scaled sample: [-1.02017026 -1.07049905 -0.90971506  1.63704388  2.24019216  1.3678188
  1.13235319  0.85853158  0.86556018 -0.02480413]
Training n=5 BCJ Classifier...
Epoch 0 | Loss: 0.4845 | LR: 0.001
Epoch 10 | Loss: 0.4713 | LR: 0.001
Epoch 20 | Loss: 0.4695 | LR: 0.001
Epoch 30 | Loss: 0.4680 | LR: 0.001
Epoch 40 | Loss: 0.4681 | LR: 0.001
Epoch 50 | Loss: 0.4663 | LR: 0.001
Epoch 60 | Loss: 0.4645 | LR: 0.001
Epoch 70 | Loss: 0.4632 | LR: 0.001
Epoch 80 | Loss: 0.4608 | LR: 0.0005
Epoch 90 | Loss: 0.4585 | LR: 0.0005
n=5 Model saved.
```

- **Sensitivity visualization**  
  ![n5 sensitivity plot placeholder](outputs/plots/test_n5_sensitivity.png)

## Relevance

- Verifying BCJ-style relations with neural classifiers supports automated searches for counterexamples and provides rapid feedback when scanning large kinematic regions where analytic proofs are still scarce.
- The residual-based decision lets physicists sanity-check candidate amplitude calculators before feeding them into expensive symbolic simplification backends.

## Repository at a glance

- `src/` – data generators, models, and reusable utilities.
- `data/raw/` – raw CSVs produced by the generators.
- `outputs/models` and `outputs/plots` – checkpoints + diagnostic visuals created during scripts.
- Top-level scripts such as `train.py`, `train_klt.py`, `train_n5.py`, `test.py`, `test_klt.py`, `test_n5.py` orchestrate the major workflows.

## Getting started

### Prerequisites

1. Python 3.10+ (3.11 recommended for torch compatibility).
2. `pip` for installing dependencies.
3. Optional: a CUDA-enabled GPU if you train on larger batch sizes.

### Installation

```bash
python -m venv venv        # optional, but encouraged
venv\Scripts\activate     # Windows
pip install --upgrade pip
pip install -r requirements.txt
```

### Workflows

1. **Generate data:** `python src/data_gen/n5_generator.py` (and `src/data_gen/klt_data.py` for the 4-point analog) to populate `data/raw/*.csv`.
2. **Train models:** `python train_n5.py` for the 5-point classifier and `python train_klt.py`/`python train.py` for the 4-point regressor/classifier.
3. **Assess sensitivity:** `python test_n5.py` produces the probability curve and saves `outputs/plots/test_n5_sensitivity.png`.
4. **Run demos/tests:** `python test.py` and `python test_klt.py` execute the broader validation logic.

### Outputs to check

- `outputs/models/bcj_5point_v1.pth` and `outputs/models/klt_regressor_v1.pth` (respectively) for trained weights.
- `outputs/models/scaler_n5.pkl` for the preprocessing that must be reused during inference.
- `outputs/plots/*` for any generated figures.
