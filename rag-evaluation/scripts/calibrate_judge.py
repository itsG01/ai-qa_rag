"""Judge calibration: compare LLM judge scores against human labels.

Loads a set of human-labeled cases, runs the GPT-4 judge on each, and
computes Pearson correlation. If correlation drops below 0.85 the judge
is considered drifted and should be investigated.
"""

import json
import logging
import pathlib
import sys

from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from scipy.stats import pearsonr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

DATA_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "human_labeled_50.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("judge_calibration")


def calibrate_judge() -> None:
    with open(DATA_PATH) as f:
        calibration_set = json.load(f)

    judge = AnswerRelevancyMetric(model="gpt-4")

    human_scores: list[float] = []
    judge_scores: list[float] = []

    for case in calibration_set["cases"]:
        test_case = LLMTestCase(
            input=case["query"],
            actual_output=case["response"],
        )

        judge.measure(test_case)

        human_scores.append(case["human_score"])
        judge_scores.append(judge.score)
        logger.info(
            f"[{case['id']}] human={case['human_score']:.2f}  "
            f"judge={judge.score:.2f}"
        )

    if len(human_scores) < 3:
        logger.warning(
            "Too few calibration cases (%d). Add more to data/human_labeled_50.json "
            "for reliable correlation.", len(human_scores)
        )

    correlation, p_value = pearsonr(human_scores, judge_scores)

    logger.info(f"Correlation: {correlation:.3f}  (p={p_value:.4f})")

    if correlation < 0.85:
        logger.warning("Judge drift detected - correlation below 0.85")
    else:
        logger.info("Judge well-calibrated (correlation >= 0.85)")


if __name__ == "__main__":
    calibrate_judge()
