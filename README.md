# Bank customer churn predictor

Estimates the chance that a bank customer will leave, and shows which facts about them push that chance up or down.

![The demo page scoring a customer](docs/screenshot.png)

## Try the demo

Open `docs/index.html` in a browser. The model is inside the page, so nothing needs to be installed or running.

## Run the web service

```
pip install -r requirements.txt
python -m churn.app
```

The demo is then at http://localhost:8080, and the JSON API is at `/predict`:

```
curl -X POST http://localhost:8080/predict -H "Content-Type: application/json" \
  -d '{"age": 42, "balance": 121980.56, "numofproducts": 2, "isactivemember": 0, "geography": "Germany"}'
```

```json
{
  "churn": false,
  "churn_probability": 0.1891,
  "contributions": {
    "age": 0.1883,
    "balance": 0.3847,
    "geography": 0.4775,
    "isactivemember": 0.3427,
    "numofproducts": -0.9618
  },
  "threshold": 0.29
}
```

`churn` is true when the probability reaches the threshold. `contributions` are Shapley values in log-odds: positive ones raise the chance of leaving. A missing or impossible value gets a 400 response that names the field. Fields the model does not use are ignored.

With Docker:

```
docker build -t churn .
docker run -p 8080:8080 churn
```

## How good it is

Measured on 2,000 customers held back from training:

| Measure | Result |
| --- | --- |
| ROC AUC | 0.857 |
| Customers who left and were flagged | 61% (249 of 408) |
| Flagged customers who did leave | 58% (249 of 430) |

The probabilities are close to what happened: in the fifth of customers with the highest predicted risk, the model expected 61% to leave and 60% did. All figures are in `reports/metrics.json`.

The model is gradient boosting over five fields: age, balance, number of products, active membership and country. In cross-validation it reached a ROC AUC of 0.868, against 0.859 for a random forest and 0.754 for logistic regression.

## What the model does not use

- **Complaints.** The `complain` column equals the answer in 9,986 of 10,000 rows. With it, the score is about 0.999 and the model is useless for spotting customers before they go. The satisfaction score is left out too, because it may be recorded after a complaint and it adds nothing.
- **Gender.** It adds about 0.003 to ROC AUC, less than the variation between folds.
- **Credit score, tenure, salary, card type, card ownership and points.** They add nothing measurable.

`notebooks/analysis.ipynb` shows the evidence.

## Limits

The data is a public practice set from Kaggle covering France, Germany and Spain. It has no dates, so the model cannot say when someone will leave. Few customers are over 70 or hold three or more products, so scores there are less certain. The contributions describe patterns in the data and do not prove causes.

## Retrain and test

```
pip install -r requirements-train.txt
python -m churn.train
python -m pytest
```

Training rewrites the model, the metrics and the demo page.

| Path | What it holds |
| --- | --- |
| `churn/data.py` | Loads the data and lists the columns the model may use |
| `churn/train.py` | Compares models, trains, measures and exports |
| `churn/scorer.py` | Scores a customer in plain Python |
| `churn/app.py` | Web service |
| `churn/web/` | Demo page source and the browser scorer |
| `docs/index.html` | The built demo |
