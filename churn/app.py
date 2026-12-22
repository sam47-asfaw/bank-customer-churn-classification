"""Web service: the demo page at / and a JSON API at /predict."""

import os
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from churn.scorer import InvalidCustomer, Scorer

PAGE_DIR = Path(__file__).resolve().parent.parent / "docs"

app = Flask("churn")
scorer = Scorer.load()


@app.get("/")
def home():
    return send_from_directory(PAGE_DIR, "index.html")


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/predict")
def predict():
    try:
        return jsonify(scorer.score(request.get_json(silent=True)))
    except InvalidCustomer as error:
        return jsonify(errors=error.errors), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 8080)))
