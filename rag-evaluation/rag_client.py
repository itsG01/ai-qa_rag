import os
import requests
from dotenv import load_dotenv

load_dotenv()


class RAGClient:
    """Thin HTTP wrapper for an existing RAG API."""

    def __init__(self, base_url: str | None = None, api_key: str | None = None):
        self.base_url = (base_url or os.getenv("RAG_API_URL", "")).rstrip("/")
        self.api_key = api_key or os.getenv("RAG_API_KEY", "")
        self._session = requests.Session()
        if self.api_key:
            self._session.headers["Authorization"] = f"Bearer {self.api_key}"

    def _post(self, endpoint: str, payload: dict, timeout: int = 30) -> dict:
        url = f"{self.base_url}{endpoint}"
        response = self._session.post(url, json=payload, timeout=timeout)
        response.raise_for_status()
        return response.json()

    def query(self, question: str) -> str:
        """End-to-end RAG query: retrieval + generation in one call."""
        data = self._post("/query", {"question": question})
        return data.get("answer", data.get("response", ""))

    def retrieve(self, question: str, k: int = 5) -> list[dict]:
        """Retrieve relevant chunks without generating an answer."""
        data = self._post("/retrieve", {"question": question, "k": k})
        return data.get("chunks", data.get("results", []))

    def generate(self, question: str, context: list[str]) -> str:
        """Generate an answer given explicit context (oracle mode)."""
        data = self._post("/generate", {"question": question, "context": context})
        return data.get("answer", data.get("response", ""))
