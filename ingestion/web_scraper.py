import os
import sys
import json
import requests
from bs4 import BeautifulSoup
from datetime import datetime
from utils.exceptions import CustomException
from utils.logger import get_logger
import chromadb
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore

logger = get_logger(__name__)

WEB_CACHE_DIR = "./data/web_cache"
VECTOR_STORE_DIR = "./Storage/vector_db"

def scrape_page(url: str) -> dict:
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")
        title = soup.title.string.strip() if soup.title else ""
        text = " ".join(p.get_text(strip=True) for p in soup.find_all("p"))

        return {
            "url": url,
            "title": title,
            "text": text,
            "fetched_at": datetime.utcnow().isoformat()
        }

    except Exception as e:
        logger.error(f"Failed to scrape {url}: {e}")
        raise CustomException(f"Web scraping failed: {e}")


def save_to_cache(data: dict):
    os.makedirs(WEB_CACHE_DIR, exist_ok=True)
    filename = data["url"].replace("https://", "").replace("http://", "").replace("/", "_")
    path = os.path.join(WEB_CACHE_DIR, f"{filename}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info(f"Cached web page: {path}")


def load_cached_pages() -> list[dict]:
    """Load all cached web pages as documents"""
    documents = []
    if not os.path.exists(WEB_CACHE_DIR):
        return documents

    for file in os.listdir(WEB_CACHE_DIR):
        if file.endswith(".json"):
            with open(os.path.join(WEB_CACHE_DIR, file), "r", encoding="utf-8") as f:
                data = json.load(f)
                content = f"URL: {data['url']} | Title: {data['title']} | Text: {data['text']}"
                documents.append({"text": content})
    return documents


def index_web_cache(collection_name: str = "web_cache_collection") -> VectorStoreIndex:
    """Vectorize cached web pages into Chroma + LlamaIndex"""
    try:
        documents = load_cached_pages()
        if not documents:
            raise CustomException("No cached web pages to index")

        # Setup ChromaDB
        chroma_client = chromadb.PersistentClient(path=VECTOR_STORE_DIR)
        chroma_collection = chroma_client.get_or_create_collection(name=collection_name)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
        logger.info(f"✅ Successfully indexed {len(documents)} web pages")
        return index

    except Exception as e:
        raise CustomException(f"Failed to index web cache: {e}")


def scrape_and_cache(urls: list[str]):
    for url in urls:
        page_data = scrape_page(url)
        save_to_cache(page_data)


if __name__ == "__main__":
    urls = ["https://example.com"]  # Replace with your URLs
    scrape_and_cache(urls)
    index_web_cache()
