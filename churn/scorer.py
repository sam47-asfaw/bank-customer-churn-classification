"""Score customers with the exported model, using only the standard library.

The model is a list of small decision trees stored as JSON, so serving it needs
neither scikit-learn nor a pickle that breaks when a library is upgraded.
churn/web/scorer.js is the same algorithm for the browser; the tests check that
the two agree.
"""

import json
import math
import struct
from itertools import combinations
from pathlib import Path

MODEL_FILE = Path(__file__).with_name("model.json")


class InvalidCustomer(ValueError):
    """The customer record is missing a field or has an impossible value."""

    def __init__(self, errors):
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))
        self.errors = errors


def _float32(value):
    # scikit-learn compares 32-bit inputs with its thresholds.
    return struct.unpack("f", struct.pack("f", value))[0]


def _sigmoid(x):
    return 1 / (1 + math.exp(-x))


class Scorer:
    def __init__(self, model):
        self.model = model
        self.features = model["features"]
        # "geography=Spain" and its siblings all belong to the field "geography".
        self.field_of = [name.split("=")[0] for name in self.features]

    @classmethod
    def load(cls, path=MODEL_FILE):
        return cls(json.loads(Path(path).read_text()))

    def validate(self, customer):
        """Return the model's fields from a record. Other fields are ignored."""
        if not isinstance(customer, dict):
            raise InvalidCustomer({"customer": "must be a JSON object"})
        clean, errors = {}, {}
        for name, rule in self.model["fields"].items():
            value = customer.get(name)
            if value is None:
                errors[name] = "is required"
            elif "choices" in rule:
                if value in rule["choices"]:
                    clean[name] = value
                else:
                    errors[name] = f"must be one of {', '.join(rule['choices'])}"
            else:
                number = isinstance(value, (int, float))
                in_range = number and rule["min"] <= value <= rule["max"]
                if not in_range:
                    errors[name] = f"must be a number from {rule['min']} to {rule['max']}"
                elif rule["integer"] and value != int(value):
                    errors[name] = "must be a whole number"
                else:
                    clean[name] = float(value)
        if errors:
            raise InvalidCustomer(errors)
        return clean

    def _row(self, customer):
        row = []
        for name in self.features:
            field, _, choice = name.partition("=")
            value = float(customer[field] == choice) if choice else customer[field]
            row.append(_float32(value))
        return row

    def _tree_value(self, tree, row, known=None, node=0):
        """Value of a tree. Splits on fields not in `known` are averaged over."""
        feature = tree["feature"][node]
        if feature < 0:
            return tree["value"][node]
        left, right = tree["left"][node], tree["right"][node]
        if known is None or self.field_of[feature] in known:
            child = left if row[feature] <= tree["threshold"][node] else right
            return self._tree_value(tree, row, known, child)
        a, b = tree["cover"][left], tree["cover"][right]
        return (
            a * self._tree_value(tree, row, known, left)
            + b * self._tree_value(tree, row, known, right)
        ) / (a + b)

    def probability(self, customer):
        row = self._row(self.validate(customer))
        trees = self.model["trees"]
        return _sigmoid(self.model["base"] + sum(self._tree_value(t, row) for t in trees))

    def contributions(self, customer):
        """Shapley value of each field, in log-odds.

        They add up to the customer's score minus the score of an average
        customer. Each tree uses at most three fields, so every subset can be
        tried and the result is exact.
        """
        row = self._row(self.validate(customer))
        totals = dict.fromkeys(self.model["fields"], 0.0)
        for tree in self.model["trees"]:
            used = sorted({self.field_of[f] for f in tree["feature"] if f >= 0})
            n = len(used)
            value = {
                subset: self._tree_value(tree, row, subset)
                for size in range(n + 1)
                for subset in combinations(used, size)
            }
            for field in used:
                for subset in value:
                    if field in subset:
                        continue
                    k = len(subset)
                    weight = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                    with_field = tuple(sorted((*subset, field)))
                    totals[field] += weight * (value[with_field] - value[subset])
        return totals

    def score(self, customer):
        probability = self.probability(customer)
        return {
            "churn_probability": round(probability, 4),
            "churn": probability >= self.model["threshold"],
            "threshold": self.model["threshold"],
            "contributions": {k: round(v, 4) for k, v in self.contributions(customer).items()},
        }
