# BeanIQ: Dry Bean Classification Predictor

I built **BeanIQ** as a small machine learning app for predicting the variety of a dry bean from numerical measurements of its size and shape. The project explores a practical classification task: using camera-derived geometric features to support consistent identification of bean varieties.

## App preview

<img width="1351" height="835" alt="Screenshot 2026-12-22 202925" src="https://github.com/user-attachments/assets/44b98eb5-29cc-43ca-bafa-5fe83f30c327" />


## What the app does

BeanIQ is a Streamlit interface with Home, Predict, How It Works, and About views. On the prediction page, a user enters 16 geometric measurements in grouped numeric fields and submits the form. The app then prepares the values and asks the loaded scikit-learn model to predict one of seven bean classes: `BARBUNYA`, `BOMBAY`, `CALI`, `DERMASON`, `HOROZ`, `SEKER`, or `SIRA`. It displays the predicted variety and lets the user clear the displayed prediction.

The interface expects measurements in the same units and with the same feature definitions as the training data. It does not calculate measurements from a bean image; users must supply the measurements themselves. The app also does not show a confidence percentage, since the code notes that its SVC does not expose calibrated class probabilities.

## Tools and approach

The notebook uses Python libraries including pandas, NumPy, seaborn, Matplotlib, and scikit-learn. It reads the dataset from a Google Sheets CSV export. The app uses Streamlit for the interface, pandas to assemble prediction input, and joblib to load saved artifacts.

The notebook explores multiple supervised classifiers, including logistic regression, decision trees, random forests, K-nearest neighbors, SVM, Extra Trees, histogram gradient boosting, and Gaussian Naive Bayes. It uses stratified splitting and cross-validation, evaluates accuracy and macro F1, compares class-imbalance strategies, and tunes an RBF SVM and histogram gradient boosting model with grid search. The app code expects the selected fitted estimator to be an SVC pipeline with a `StandardScaler`.

## Project workflow

1. **Load and inspect the data.** The notebook reads a CSV export from Google Sheets, inspects its shape and summary statistics, checks for missing values and duplicates, and removes duplicate rows.
2. **Explore the data.** It plots numeric feature distributions, boxplots, class counts, correlations, and pairwise relationships among selected features. The notebook reports 13,543 rows after duplicate removal and notes class imbalance and strongly correlated features.
3. **Prepare the features.** Missing values are handled if present. The notebook calculates 1.5×IQR bounds and caps numeric values at those bounds, then creates a stratified 80/20 train/test split with `random_state=42`. It identifies training features with absolute skew greater than 1 and applies `log1p` to those features before scaling model inputs.
4. **Train and compare models.** It evaluates several classifiers with five-fold stratified cross-validation, using accuracy and macro F1, and compares class weighting and resampling strategies for imbalance.
5. **Tune and evaluate.** Grid search tunes an RBF SVM and histogram gradient boosting model. The notebook compares cross-validation scores and reports test-set metrics, including classification reports and a confusion matrix.
6. **Predict in the app.** The Streamlit app builds an input row in the model’s feature order, clips values to saved IQR bounds when available, applies saved `log1p` transforms, and calls the loaded model. The model pipeline is expected to apply its own `StandardScaler`.

## Feature inputs

The app groups its expected model features as follows. The feature names and order below come from `app.py`.

| Group | Features |
| --- | --- |
| Geometric measurements | `Area`, `Perimeter`, `MajorAxisLength`, `MinorAxisLength`, `ConvexArea`, `EquivDiameter` |
| Shape characteristics | `AspectRation`, `Eccentricity`, `Extent`, `Solidity`, `roundness`, `Compactness` |
| Shape factors | `ShapeFactor1`, `ShapeFactor2`, `ShapeFactor3`, `ShapeFactor4` |

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit application, page navigation, measurement form, preprocessing, and prediction display. |
| `dry_beans.ipynb` | Data inspection, exploratory analysis, preprocessing, model comparisons, tuning, evaluation, and artifact export. |
| `bean_preprocessing.pkl` | Saved feature order, log-transform feature list, and lower and upper IQR bounds read by the app. |
| `best_bean_classifier.pkl` | Intended fitted classifier artifact loaded by the app. See the artifact note below. |
| `bean_iq_hero.png` | Home page image displayed by the app when this asset is present. |
| `requirements.txt` | Python package names used by the project. |
| `README.md` | Project documentation. |

## Setup and run

The app is built with Streamlit. From the project directory, create and activate a Python environment, install the listed packages, and launch the app:

```bash
python -m venv .venv
```

Activate the environment using the command for your operating system, then run:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The requirements file lists package names without pinned versions. `statistics` is part of Python’s standard library; the file also lists `ipykernel`, `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `streamlit`, `seaborn`, `imbalanced-learn`, and `Pillow`.

## Reproduction notes and limitations

- **The supplied classifier artifact is not usable as provided.** `best_bean_classifier.pkl` is four bytes long. Also, the export cell in the supplied notebook calls `joblib.dump(best_tuned_name, "best_bean_classifier.pkl")`, which saves the selected model name rather than the fitted estimator. However, `app.py` loads this file and calls `.predict()` on the result. A fitted model pipeline needs to be exported for the prediction flow to work. As supplied, the app will report a model loading error; this README does not claim that prediction currently runs successfully.
- The notebook’s model selection and scoring steps refer to names such as `imbalance_models`, `minority_classes`, and `class_labels`; their definitions are not visible in the notebook cells reviewed here. Re-running the notebook may therefore require resolving missing definitions.
- The data is fetched from a Google Sheets CSV URL in a notebook cell. The spreadsheet itself is not included among the supplied project files, so reproducing the analysis depends on access to that source.
- The app’s fallback preprocessing metadata includes only `ShapeFactor4` for `log1p` and no IQR bounds. The notebook instead creates and exports a transformation list based on the training set’s skew threshold. For a reproducible app prediction, the saved metadata and fitted model must come from the same training run.
- The notebook contains analysis and training code, but no deployment configuration or hosted app URL was supplied. `streamlit run app.py` describes local launch only.
