# Credit Card Fraud Detection

An educational notebook exploring unsupervised anomaly detection for credit card transactions. It reconstructs transaction features after dimensionality reduction and uses reconstruction error as an anomaly score.

## Project structure

```text
.
|-- data/
|   `-- credit_card.csv       # Download separately; not tracked in Git
|-- notebooks/
|   `-- notebook.ipynb
|-- .gitignore
`-- README.md
```

## Dataset

The notebook expects the Kaggle Credit Card Fraud Detection dataset as `data/credit_card.csv`. Download it from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), then place the CSV in the `data` folder. The dataset is excluded from this repository because it is larger than GitHub's 100 MB per-file limit.

The data includes anonymized features (`V1`–`V28`), transaction time and amount, and a `Class` label (`1` indicates fraud).

## Setup

Use Python 3. Install the notebook dependencies:

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

## Run

Start Jupyter from the `notebooks` directory so the notebook can find the dataset at `../data/credit_card.csv`:

```bash
cd notebooks
jupyter notebook notebook.ipynb
```

Run the cells from top to bottom. Some dimensionality-reduction methods can take a while to fit; the Kernel PCA example limits its input to 2,000 training samples.

## Approach

The notebook:

1. Explores class balance and transaction features.
2. Splits the data into stratified training and test sets and scales the features.
3. Fits dimensionality-reduction methods, including PCA, SparsePCA, Kernel PCA, Gaussian Random Projection, MiniBatch Dictionary Learning, and FastICA.
4. Reconstructs the input features where possible and computes a normalized reconstruction-error anomaly score.
5. Visualizes reduced features and evaluates scores with precision-recall and ROC curves using the known labels.

This is an experimental learning project, not a production-ready fraud detection system. Results depend on the dataset, method, and score threshold; review the notebook's evaluation cells before drawing conclusions about generalization.

## Notes

- The notebook uses the `Class` labels for evaluation and visualizations; this is not a fully label-free evaluation.
- The test split is created, but the notebook's model demonstrations primarily fit and evaluate on training data. Treat the reported training evaluations as exploratory, not as estimates of performance on unseen transactions.
- Do not use this notebook alone to make real-world financial decisions.
