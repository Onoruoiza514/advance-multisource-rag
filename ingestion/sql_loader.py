import os
import sys
import pandas as pd
from sqlalchemy import create_engine, text
from utils.exceptions import CustomException
from utils.logger import get_logger
import chromadb
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore

logger = get_logger(__name__)

class SQLLOADER:
    def __init__(self, database_url: str, persist_path: str = "./Storage/vector_db"):
        try:
            self.database_url = database_url
            self.persist_path = persist_path
            self.engine = create_engine(database_url)
            logger.info("SQL engine initialized successfully")
        except Exception as e:
            raise CustomException(e, sys)

    def _normalize_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize DataFrame for vectorization"""
        df = df.fillna("")  # Replace NaNs with empty string
        df.columns = [col.lower() for col in df.columns]
        return df

    def _df_to_documents(self, df: pd.DataFrame) -> list:
        """Convert each row to a document for LLM/vector indexing"""
        documents = []
        for _, row in df.iterrows():
            content = " | ".join([f"{col}: {row[col]}" for col in df.columns])
            documents.append({"text": content})
        return documents

    def load_table(self, table_name: str, collection_name: str = None) -> VectorStoreIndex:
        """Load SQL table and index into vector store"""
        try:
            logger.info(f"Ingesting table: {table_name}")
            df = pd.read_sql_table(table_name, self.engine)
            if df.empty:
                raise CustomException(f"Table '{table_name}' is empty")

            df = self._normalize_df(df)
            documents = self._df_to_documents(df)

            # Setup ChromaDB
            chroma_client = chromadb.PersistentClient(path=self.persist_path)
            coll_name = collection_name or f"{table_name}_collection"
            chroma_collection = chroma_client.get_or_create_collection(name=coll_name)
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            storage_context = StorageContext.from_defaults(vector_store=vector_store)

            index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
            logger.info(f"✅ Successfully indexed table '{table_name}' into ChromaDB")
            return index

        except Exception as e:
            raise CustomException(e, sys)

    def load_query(self, query: str, name: str, collection_name: str = None) -> VectorStoreIndex:
        """Execute SQL query and index result into vector store"""
        try:
            logger.info(f"Executing query: {name}")
            df = pd.read_sql(text(query), self.engine)
            if df.empty:
                raise CustomException("Query returned no rows")

            df = self._normalize_df(df)
            documents = self._df_to_documents(df)

            # Setup ChromaDB
            chroma_client = chromadb.PersistentClient(path=self.persist_path)
            coll_name = collection_name or f"{name}_collection"
            chroma_collection = chroma_client.get_or_create_collection(name=coll_name)
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            storage_context = StorageContext.from_defaults(vector_store=vector_store)

            index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
            logger.info(f"✅ Successfully indexed query '{name}' into ChromaDB")
            return index

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    # Example usage
    db_url = "sqlite:///example.db"  # Replace with your DB
    loader = SQLLOADER(db_url)
    table_index = loader.load_table("users")  # Index the "users" table
    query_index = loader.load_query("SELECT * FROM orders WHERE total > 100", "high_orders")
    print("✅ Indexing complete")
