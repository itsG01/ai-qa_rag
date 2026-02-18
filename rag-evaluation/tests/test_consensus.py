"""Multi-judge consensus evaluation for high-risk queries.

Uses three LLM judges (GPT-4, Claude 3 Sonnet, GPT-3.5-turbo) and takes the
median score. High variance triggers a flag for human review.
"""

import json
import pathlib
import statistics
import sys

import pytest
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from rag_client import RAGClient

DATA_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "golden_datasets" / "test_cases_v1.json"


def evaluate_with_consensus(test_case: LLMTestCase) -> dict:
    """Score a test case with three independent judges and return consensus."""
    judges = [
        AnswerRelevancyMetric(model="gpt-4"),
        AnswerRelevancyMetric(model="claude-3-sonnet-20240229"),
        AnswerRelevancyMetric(model="gpt-3.5-turbo"),
    ]

    scores = []
    for judge in judges:
        judge.measure(test_case)
        scores.append(judge.score)

    consensus = statistics.median(scores)
    variance = statistics.variance(scores)

    if variance > 0.15:
        return {"score": consensus, "needs_review": True, "variance": variance}

    return {"score": consensus, "passed": consensus >= 0.7, "variance": variance}


@pytest.fixture(scope="module")
def rag():
    return RAGClient()


@pytest.fixture(scope="module")
def high_risk_cases():
    with open(DATA_PATH) as f:
        all_cases = json.load(f)["test_cases"]
    return [tc for tc in all_cases if tc["risk_tier"] == "high"]


def test_high_risk_consensus(rag, high_risk_cases):
    """Evaluate every high-risk test case using multi-judge consensus."""
    needs_review = []

    for tc in high_risk_cases:
        response = rag.query(tc["query"])

        eval_case = LLMTestCase(
            input=tc["query"],
            actual_output=response,
            expected_output=tc["expected_output"],
            retrieval_context=tc["context"],
        )

        result = evaluate_with_consensus(eval_case)

        if result.get("needs_review"):
            needs_review.append({"id": tc["id"], **result})
        else:
            assert result["passed"], (
                f"TC {tc['id']} consensus score {result['score']:.3f} below 0.7"
            )

    if needs_review:
        pytest.skip(
            f"{len(needs_review)} case(s) flagged for human review due to "
            f"high judge variance: {[c['id'] for c in needs_review]}"
        )
