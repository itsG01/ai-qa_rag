"""Component-level tests that isolate retrieval and generation.

- test_retrieval: checks Recall@5 against expected chunk IDs.
- test_generation_oracle: feeds perfect context and judges faithfulness.

If end-to-end tests fail, these help pinpoint whether the problem is in
retrieval, generation, or both.
"""

import pathlib
import sys

import pytest
from deepeval.metrics import FaithfulnessMetric
from deepeval.test_case import LLMTestCase

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from rag_client import RAGClient


@pytest.fixture(scope="module")
def rag():
    return RAGClient()


def test_retrieval(rag):
    """Verify retrieval recall at k=5 against known relevant chunks."""
    query = "What is speaker diarization?"
    expected_chunks = ["chunk_042", "chunk_087"]

    retrieved = rag.retrieve(query, k=5)
    chunk_ids = [c["id"] for c in retrieved]

    recall = len(set(chunk_ids) & set(expected_chunks)) / len(expected_chunks)
    assert recall >= 0.8, f"Recall@5 too low: {recall}"


def test_generation_oracle(rag):
    """Test generation with perfect (oracle) context to isolate the generator."""
    query = "What is speaker diarization?"
    oracle_context = [
        "Speaker diarization is the process of partitioning an audio stream "
        "into homogeneous segments according to speaker identity. It answers "
        "the question 'who spoke when' in a multi-speaker environment."
    ]

    response = rag.generate(query, oracle_context)

    test_case = LLMTestCase(
        input=query,
        actual_output=response,
        retrieval_context=oracle_context,
    )

    metric = FaithfulnessMetric(threshold=0.85, model="gpt-4")
    metric.measure(test_case)
    assert metric.is_successful(), (
        f"Faithfulness score {metric.score} below threshold 0.85"
    )
