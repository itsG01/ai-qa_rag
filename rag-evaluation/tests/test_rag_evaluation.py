"""End-to-end RAG evaluation using LLM-as-Judge via DeepEval.

Loads the golden dataset and asserts all 4 quality metrics:
  - AnswerRelevancy  >= 0.70
  - Faithfulness     >= 0.80
  - ContextualRelevancy >= 0.70
  - Hallucination    <= 0.05
"""

import json
import pathlib
import sys

import pytest
from deepeval import assert_test
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    HallucinationMetric,
)
from deepeval.test_case import LLMTestCase

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from rag_client import RAGClient

DATA_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "golden_datasets" / "test_cases_v1.json"


@pytest.fixture(scope="module")
def rag():
    return RAGClient()


@pytest.fixture(scope="module")
def test_cases():
    with open(DATA_PATH) as f:
        return json.load(f)["test_cases"]


@pytest.fixture(scope="module")
def metrics():
    return [
        AnswerRelevancyMetric(threshold=0.7, model="gpt-4"),
        FaithfulnessMetric(threshold=0.8, model="gpt-4"),
        ContextualRelevancyMetric(threshold=0.7, model="gpt-4"),
        HallucinationMetric(threshold=0.05, model="gpt-4"),
    ]


def test_rag_golden_set(rag, test_cases, metrics):
    """Run every golden test case through the RAG pipeline and judge quality."""
    for tc in test_cases:
        response = rag.query(tc["query"])

        eval_case = LLMTestCase(
            input=tc["query"],
            actual_output=response,
            expected_output=tc["expected_output"],
            retrieval_context=tc["context"],
        )

        assert_test(eval_case, metrics)
