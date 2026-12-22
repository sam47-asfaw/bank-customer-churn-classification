import json
import math
import shutil
import subprocess

import pytest

from churn.app import app
from churn.build_demo import OUTPUT, WEB
from churn.data import FEATURES, LEAKS, TARGET, load, to_matrix
from churn.scorer import MODEL_FILE, InvalidCustomer, Scorer

scorer = Scorer.load()

CUSTOMER = {
    "age": 42,
    "balance": 121980.56,
    "numofproducts": 2,
    "isactivemember": 0,
    "geography": "Germany",
}


@pytest.fixture(scope="module")
def df():
    return load()


def test_the_answer_and_its_leaks_are_not_features():
    assert not {TARGET, *LEAKS} & set(FEATURES)
    assert not {TARGET, *LEAKS} & set(scorer.model["fields"])


def test_exported_model_matches_scikit_learn(df):
    from sklearn.model_selection import train_test_split

    from churn.train import SEED, make_model

    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df[TARGET])
    model = make_model().fit(to_matrix(train), train[TARGET])
    expected = model.predict_proba(to_matrix(test))[:, 1]
    actual = [scorer.probability(c) for c in test.to_dict("records")]
    assert actual == pytest.approx(expected.tolist(), abs=1e-6)


def test_contributions_explain_the_whole_score(df):
    def log_odds(customer):
        p = scorer.probability(customer)
        return math.log(p / (1 - p))

    baselines = [
        log_odds(c) - sum(scorer.contributions(c).values())
        for c in df.head(25).to_dict("records")
    ]
    assert baselines == pytest.approx([baselines[0]] * 25)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_browser_scorer_matches_python(df, tmp_path):
    customers = df.sample(200, random_state=0)[list(scorer.model["fields"])].to_dict("records")
    script = tmp_path / "score.js"
    script.write_text(
        (WEB / "scorer.js").read_text()
        + f"const s = makeScorer({MODEL_FILE.read_text()});"
        + "const cs = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
        + "console.log(JSON.stringify(cs.map(c => [s.probability(c), s.contributions(c)])));"
    )
    done = subprocess.run(
        ["node", str(script)],
        input=json.dumps(customers), capture_output=True, text=True, check=True,
    )
    for customer, (probability, contributions) in zip(customers, json.loads(done.stdout)):
        assert probability == pytest.approx(scorer.probability(customer))
        assert contributions == pytest.approx(scorer.contributions(customer))


def test_demo_page_contains_the_current_model():
    assert MODEL_FILE.read_text().strip() in OUTPUT.read_text()


def test_predict_returns_a_real_probability():
    response = app.test_client().post("/predict", json=CUSTOMER)
    assert response.status_code == 200
    assert 0 < response.json["churn_probability"] < 1
    assert response.json["churn"] is (
        response.json["churn_probability"] >= response.json["threshold"]
    )


def test_predict_ignores_fields_the_model_does_not_use():
    client = app.test_client()
    extra = {**CUSTOMER, "complain": 1, "exited": 1, "customerid": 15691111}
    assert client.post("/predict", json=extra).json == client.post("/predict", json=CUSTOMER).json


@pytest.mark.parametrize(
    "field, value",
    [
        ("age", 7),
        ("age", "42"),
        ("age", 42.5),
        ("age", float("nan")),
        ("balance", -1),
        ("numofproducts", 9),
        ("geography", "Italy"),
        ("geography", None),
    ],
)
def test_bad_values_are_named(field, value):
    with pytest.raises(InvalidCustomer) as error:
        scorer.validate({**CUSTOMER, field: value})
    assert list(error.value.errors) == [field]


@pytest.mark.parametrize("body", ["", "not json", "[]", "{}"])
def test_bad_requests_get_a_400(body):
    response = app.test_client().post("/predict", data=body, content_type="application/json")
    assert response.status_code == 400
    assert response.json["errors"]


def test_home_page_is_the_demo():
    response = app.test_client().get("/")
    assert response.status_code == 200
    assert b"Will this customer leave the bank?" in response.data
