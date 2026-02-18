import json
import pathlib

import pytest
from dotenv import load_dotenv

from rag_client import RAGClient

load_dotenv()

DATA_DIR = pathlib.Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def rag_client() -> RAGClient:
    return RAGClient()


@pytest.fixture(scope="session")
def golden_dataset() -> list[dict]:
    path = DATA_DIR / "golden_datasets" / "test_cases_v1.json"
    with open(path) as f:
        return json.load(f)["test_cases"]


@pytest.fixture(scope="session")
def high_risk_cases(golden_dataset) -> list[dict]:
    return [tc for tc in golden_dataset if tc["risk_tier"] == "high"]
