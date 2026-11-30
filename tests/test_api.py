"""API tests. Run inside the image by `docker build --target test` (needs the trained model in MODEL_DIR)."""

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from samples import SAMPLES

if not (Path(os.environ.get("MODEL_DIR", "/app/model")) / "model.tflite").exists():
    pytest.skip("no trained model - run these tests with `docker build --target test .`", allow_module_level=True)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # `with` runs the lifespan, which loads the model
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_version"]


def test_model_info_passed_the_quality_gate(client):
    info = client.get("/model-info").json()
    assert info["test_accuracy"] >= info["min_accuracy"]
    assert len(info["features"]) == 13 and len(info["classes"]) == 3


@pytest.mark.parametrize("cultivar", list(SAMPLES))
def test_known_wines_are_classified_correctly(client, cultivar):
    # Raw, unscaled measurements: correct answers prove the scaling is inside the model.
    response = client.post("/predict", json={"instances": [SAMPLES[cultivar]]})
    assert response.status_code == 200
    prediction = response.json()["predictions"][0]
    assert prediction["cultivar"] == cultivar
    assert sum(prediction["probabilities"].values()) == pytest.approx(1, abs=1e-3)


def test_batch_prediction_keeps_order(client):
    response = client.post("/predict", json={"instances": list(SAMPLES.values())})
    assert [p["cultivar"] for p in response.json()["predictions"]] == list(SAMPLES)


@pytest.mark.parametrize("change", [
    lambda s: s.update(alcohol=-1),            # negative measurement
    lambda s: s.pop("proline"),                # missing feature
    lambda s: s.update(grape="merlot"),        # unknown field
    lambda s: s.update(hue="high"),            # not a number
])
def test_invalid_samples_are_rejected(client, change):
    sample = dict(SAMPLES["cultivar_1"])
    change(sample)
    assert client.post("/predict", json={"instances": [sample]}).status_code == 422


def test_batch_size_limits(client):
    assert client.post("/predict", json={"instances": []}).status_code == 422
    too_many = [SAMPLES["cultivar_1"]] * 1001
    assert client.post("/predict", json={"instances": too_many}).status_code == 422


def test_index_page(client):
    page = client.get("/")
    assert page.status_code == 200 and "Wine Cultivar Classifier" in page.text and "proline" in page.text
