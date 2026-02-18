"""Production monitoring: scheduled probe queries evaluated by LLM-as-Judge.

Runs a set of known queries every 5 minutes and checks that the RAG system
still returns high-quality answers. Failures are logged to console and
to reports/alerts.log.
"""

import logging
import pathlib
import sys
import time

import schedule
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from rag_client import RAGClient

REPORTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "reports"
LOG_PATH = REPORTS_DIR / "alerts.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_PATH),
    ],
)
logger = logging.getLogger("rag_monitor")

PROBE_QUERIES = [
    "What is speaker diarization?",
    "How do I export a transcript?",
    "What languages are supported?",
]

rag_system = RAGClient()


def alert_team(message: str) -> None:
    """Log alert. Extend this to Slack/email when ready."""
    logger.warning(f"ALERT: {message}")


def run_probes() -> None:
    judge = AnswerRelevancyMetric(threshold=0.8, model="gpt-4")

    for query in PROBE_QUERIES:
        try:
            response = rag_system.query(query)

            test_case = LLMTestCase(
                input=query,
                actual_output=response,
            )

            judge.measure(test_case)

            if not judge.is_successful():
                alert_team(f"Probe failed: {query}, score: {judge.score}")
            else:
                logger.info(f"Probe passed: {query}, score: {judge.score}")
        except Exception as e:
            alert_team(f"Probe error for '{query}': {e}")


if __name__ == "__main__":
    logger.info("Starting production monitor (probes every 5 minutes)...")
    run_probes()

    schedule.every(5).minutes.do(run_probes)

    while True:
        schedule.run_pending()
        time.sleep(60)
