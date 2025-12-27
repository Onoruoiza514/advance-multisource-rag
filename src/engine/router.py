from utils.logger import get_logger
from utils.exceptions import CustomException
from src.engine.retreivers import (
    get_vector_retriever,
    get_structured_retriever
)

logger = get_logger(__name__)

class QueryRouter:
    def __init__(self, structured_csv_path: str | None = None):
        self.structured_csv_path = structured_csv_path

        self.vector_engine = get_vector_retriever()

        self.structured_engine = None
        if structured_csv_path:
            self.structured_engine = get_structured_retriever(
                structured_csv_path
            )

    def route(self, query: str):
        """
        Decide which engine should handle the query.
        """

        query_lower = query.lower()

        # Heuristic routing (simple + reliable)
        structured_keywords = [
            "count", "sum", "average", "mean", "total",
            "maximum", "minimum", "group", "by", "how many"
        ]

        if any(k in query_lower for k in structured_keywords):
            if not self.structured_engine:
                raise CustomException(
                    "Structured data not available"
                )
            logger.info("🧭 Routing to structured retriever")
            return self.structured_engine

        logger.info("🧭 Routing to vector retriever")
        return self.vector_engine
