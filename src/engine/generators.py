import sys
from typing import Any

from llama_index.core.response import Response

from utils.logger import get_logger
from utils.exceptions import CustomException

logger = get_logger(__name__)

class AnswerGenerator:
    """
    Responsible for generating final answers using a query engine
    (vector or structured) and an LLM.
    """

    def __init__(self, query_engine: Any):
        if query_engine is None:
            raise CustomException("Query engine cannot be None")

        self.query_engine = query_engine
        logger.info("Initialization of AnswerGenerator")

    def generate(self, query: str) -> str:
        """
        Generate an answer for a user query using the provided query engine.
        """

        try:
            if not query or not query.strip():
                raise CustomException("Query cannot be empty")

            logger.info(f"Generating answer for query: {query}")

            response = self.query_engine.query(query)

            if isinstance(response, Response):
                answer = str(response.response)
            else:
                answer = str(response)

            if not answer.strip():
                raise CustomException("LLM returned an empty response")

            logger.info("Answer generated successfully")
            return answer

        except CustomException:
            raise

        except Exception as e:
            logger.exception("❌ Answer generation failed")
            raise CustomException(
                f"Generation error: {str(e)}",
                sys
            )