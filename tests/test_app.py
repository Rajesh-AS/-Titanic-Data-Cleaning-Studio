"""End-to-end route tests for the FastAPI web application."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TITANIC_CSV = PROJECT_ROOT / "Titanic-Dataset.csv"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    settings = Settings(
        app_env="testing",
        log_level="WARNING",
        max_upload_mb=1,
        session_ttl_seconds=600,
        default_dataset_path=TITANIC_CSV,
        upload_dir=tmp_path / "uploads",
    )
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["default_dataset_available"] is True
    assert payload["max_upload_mb"] == 1


def test_index_renders_titanic_workflow(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    html = response.text
    assert "Titanic Survival Prediction" in html
    assert "RangeIndex: 891 entries" in html
    assert "Sex_encoded" in html
    assert "Embarked_C" in html
    assert "data:image/png;base64," in html
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"


def test_index_with_mean_and_fill_unknown_options(client: TestClient) -> None:
    response = client.get("/?strategy=mean&cabin_strategy=fill_unknown&drop_originals=true")
    assert response.status_code == 200
    html = response.text
    assert "HasCabin" in html
    assert "29.70" in html


def test_download_cleaned_csv_endpoint(client: TestClient) -> None:
    response = client.get("/download?dataset_id=sample&strategy=median&cabin_strategy=drop")
    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]
    assert "Titanic-Dataset_cleaned.csv" in response.headers["content-disposition"]

    df = pd.read_csv(io.BytesIO(response.content))
    assert len(df) == 891
    assert {"Sex_encoded", "Embarked_C", "Embarked_Q", "Embarked_S"}.issubset(df.columns)
    assert int(df.isna().sum().sum()) == 0


def test_chart_endpoint_returns_png(client: TestClient) -> None:
    response = client.get("/chart?dataset_id=sample&strategy=median")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content.startswith(PNG_MAGIC)


def test_upload_valid_csv_end_to_end(client: TestClient) -> None:
    custom_csv = (
        "PassengerId,Survived,Sex,Age,Fare,Embarked\n"
        "1,0,male,20,10.5,S\n"
        "2,1,female,,20.0,C\n"
        "3,1,female,40,,\n"
        "4,0,male,30,30.0,S\n"
    ).encode("utf-8")

    upload_resp = client.post(
        "/process",
        files={"file": ("my_titanic.csv", custom_csv, "text/csv")},
        data={"strategy": "median", "cabin_strategy": "drop"},
        follow_redirects=True,
    )
    assert upload_resp.status_code == 200
    assert "my_titanic.csv" in upload_resp.text
    assert "30.00" in upload_resp.text  # Median of [20, 30, 40]

    # Extract redirected dataset_id and verify download endpoint works on uploaded CSV.
    dataset_id = upload_resp.url.params["dataset_id"]
    dl_resp = client.get(f"/download?dataset_id={dataset_id}&strategy=median&drop_originals=true")
    assert dl_resp.status_code == 200
    assert "my_titanic_cleaned.csv" in dl_resp.headers["content-disposition"]

    cleaned = pd.read_csv(io.BytesIO(dl_resp.content))
    assert len(cleaned) == 4
    assert "Sex" not in cleaned.columns
    assert "Embarked" not in cleaned.columns
    assert cleaned.loc[1, "Age"] == pytest.approx(30.0)
    assert cleaned.loc[2, "Fare"] == pytest.approx(20.0)
    assert int(cleaned.isna().sum().sum()) == 0


def test_upload_rejects_non_csv_extension(client: TestClient) -> None:
    resp = client.post(
        "/process",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
        data={"strategy": "median"},
    )
    assert resp.status_code == 400
    assert "Only .csv files are accepted" in resp.text


def test_upload_rejects_missing_required_columns(client: TestClient) -> None:
    bad_csv = b"Name,Ticket\nAlice,123\nBob,456\n"
    resp = client.post(
        "/process",
        files={"file": ("wrong.csv", bad_csv, "text/csv")},
        data={"strategy": "median"},
    )
    assert resp.status_code == 400
    assert "Missing required column" in resp.text
    assert "Age" in resp.text


def test_upload_rejects_oversized_file(client: TestClient) -> None:
    oversized = b"Age,Sex,Embarked\n" + (b"25,male,S\n" * 150_000)  # > 1 MB
    resp = client.post(
        "/process",
        files={"file": ("huge.csv", oversized, "text/csv")},
        data={"strategy": "median"},
    )
    assert resp.status_code == 413
    assert "exceeds the maximum allowed size" in resp.text


def test_upload_rejects_binary_file_named_csv(client: TestClient) -> None:
    resp = client.post(
        "/process",
        files={"file": ("fake.csv", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", "text/csv")},
        data={"strategy": "median"},
    )
    assert resp.status_code == 400
    assert "binary" in resp.text.lower()


def test_invalid_strategy_and_path_traversal_rejected(client: TestClient) -> None:
    bad_strategy = client.get("/?strategy=harmonic")
    assert bad_strategy.status_code == 400

    traversal = client.get("/?dataset_id=../../etc/passwd")
    assert traversal.status_code == 400
