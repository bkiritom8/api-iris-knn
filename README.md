# FastAPI Lab — Iris Classifier with KNeighborsClassifier

A FastAPI application that trains a **K-Nearest Neighbors** classifier on the Iris dataset and exposes REST endpoints for prediction.

## What Changed from the Original

The original lab used a `DecisionTreeClassifier`. This version replaces it with a **KNeighborsClassifier (k=5)**, which is a non-parametric model that classifies based on proximity to training examples — no tree structure, no splitting criteria.

| | Original | This Lab |
|---|---|---|
| Model | DecisionTreeClassifier | KNeighborsClassifier |
| Parameters | max_depth=3, random_state=12 | n_neighbors=5 |

## Dataset

**Iris** from `sklearn.datasets.load_iris`

| Feature | Description |
|---|---|
| sepal_length | Sepal length in cm |
| sepal_width | Sepal width in cm |
| petal_length | Petal length in cm |
| petal_width | Petal width in cm |

**Classes:** 0 = Setosa, 1 = Versicolor, 2 = Virginica

## Project Structure

```
API_Lab/
├── src/
│   ├── __init__.py
│   ├── data.py        # load_iris + train_test_split
│   ├── train.py       # Trains KNN, saves model/iris_model.pkl
│   ├── predict.py     # Loads model and runs inference
│   └── main.py        # FastAPI app with /predict endpoint
├── model/             # Saved model goes here after training
├── requirements.txt
└── README.md
```

## How to Run

### Step 1 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2 — Train the model

```bash
cd src
python train.py
```

This saves `model/iris_model.pkl`.

### Step 3 — Start the API server

```bash
cd src
uvicorn main:app --reload --port 8000
```

### Step 4 — Make a prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

**Response:**
```json
{"prediction": 0}
```

Sample inputs for each class:

| Class | sepal_length | sepal_width | petal_length | petal_width |
|---|---|---|---|---|
| 0 — Setosa | 5.1 | 3.5 | 1.4 | 0.2 |
| 1 — Versicolor | 6.0 | 2.7 | 5.1 | 1.6 |
| 2 — Virginica | 6.3 | 3.3 | 6.0 | 2.5 |

### Interactive docs

FastAPI auto-generates docs at `http://localhost:8000/docs`.

## Dependencies

```
scikit-learn==1.5.1
fastapi[all]==0.111.1
```
