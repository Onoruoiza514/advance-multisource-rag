import os
import pandas as pd
from llama_index.core import (
    StorageContext,
    load_index_from_storage
)
from llama_index.experimental.query_engine import PandasQueryEngine
from utils.logger import get_logger
from utils.exceptions import CustomException

logger = get_logger(__name__)


VECTOR_DB_PATH = "./storage/vector_db"


def get_vector_retriever(persist_dir: str = VECTOR_DB_PATH):
    """
    Load an existing vector index from disk and return a query engine.
    """

    try:
        if not os.path.exists(persist_dir):
            raise CustomException(
                f"Vector DB path not found: {persist_dir}"
            )

        logger.info("🔎 Loading vector index from storage")

        storage_context = StorageContext.from_defaults(
            persist_dir=persist_dir
        )

        index = load_index_from_storage(storage_context)

        logger.info("✅ Vector retriever ready")

        return index.as_query_engine()

    except CustomException:
        raise

    except Exception as e:
        logger.exception("❌ Failed to load vector retriever")
        raise CustomException(
            f"Vector retriever error: {str(e)}"
        )


def get_structured_retriever(
    csv_path: str,
    verbose: bool = True
):
    """
    Creating a Pandas-based query engine for structured CSV data.
    """

    try:
        if not os.path.exists(csv_path):
            raise CustomException(
                f"CSV file not found: {csv_path}"
            )

        logger.info(f"📊 Loading structured data from: {csv_path}")

        df = pd.read_csv(csv_path)

        if df.empty:
            raise CustomException(
                "CSV file is empty"
            )

        query_engine = PandasQueryEngine(
            df=df,
            verbose=verbose
        )

        logger.info("✅ Structured retriever ready")

        return query_engine

    except CustomException:
        raise

    except Exception as e:
        logger.exception("❌ Failed to load structured retriever")
        raise CustomException(
            f"Structured retriever error: {str(e)}"
        )
