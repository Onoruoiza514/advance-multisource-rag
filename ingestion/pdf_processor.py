import os
import chromadb
from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    SimpleDirectoryReader
)
from llama_index.vector_stores.chroma import ChromaVectorStore
from utils.logger import get_logger
from utils.exceptions import CustomException

logger = get_logger(__name__)


def ingest_pdfs(
    directory_path: str = "./data/unstructured",
    persist_path: str = "./Storage/vector_db",
    collection_name: str = "pdf_collection"
):
    """
    Ingest PDF and DOCX documents into ChromaDB and create a vector index.
    """

    try:
        if not os.path.exists(directory_path):
            raise CustomException(
                f"Directory does not exist: {directory_path}"
            )

        logger.info(f"📂 Ingesting documents from: {directory_path}")

        reader = SimpleDirectoryReader(
            input_dir=directory_path,
            recursive=True,
            required_exts=[".pdf", ".docx"]
        )

        documents = reader.load_data()

        if not documents:
             raise CustomException(
                "No valid PDF or DOCX files found in the directory"
            )

        logger.info(f"📄 Loaded {len(documents)} documents")

        # Initialize ChromaDB (persistent)
        chroma_client = chromadb.PersistentClient(
            path=persist_path
        )

        chroma_collection = chroma_client.get_or_create_collection(
            name=collection_name
        )

        vector_store = ChromaVectorStore(
            chroma_collection=chroma_collection
        )

        storage_context = StorageContext.from_defaults(
            vector_store=vector_store
        )

        index = VectorStoreIndex.from_documents(
            documents=documents,
            storage_context=storage_context,
            show_progress=True
        )

        logger.info("✅ Successfully indexed documents into ChromaDB")

        return index

    except CustomException:
        raise

    except Exception as e:
        logger.exception("❌ PDF ingestion failed")
        raise CustomException(
            f"PDF ingestion error: {str(e)}"
        )


if __name__ == "__main__":
    ingest_pdfs()
