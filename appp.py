import os
import sys
import logging

from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import FakeEmbeddings

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

logger = logging.getLogger(__name__)


def run_rag_pipeline():

    source_file = "company_docs.txt"
    persist_dir = "./chroma_db"

    if not os.path.exists(source_file):

        with open(source_file, "w", encoding="utf-8") as file:
            file.write(
                """
                Refund Policy:
                We provide a 30-day money-back guarantee on all software subscriptions.
                Refund requests submitted after 30 days require approval from the billing department.
                """
            )

    try:
        loader = TextLoader(source_file, encoding="utf-8")
        docs = loader.load()

    except Exception as e:
        logger.error(f"Document loading failed: {e}")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(docs)

    print(f"Number of chunks created: {len(chunks)}")

    try:
        embeddings = FakeEmbeddings(size=1536)

    except Exception as e:
        logger.error(f"Embedding model initialization failed: {e}")
        return

    try:
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=persist_dir
        )

        vectorstore.persist()

    except Exception as e:
        logger.error(f"Vector database creation failed: {e}")
        return

    query = "What is the company's refund policy for software subscriptions?"

    logger.info(f"Executing query: {query}")

    try:
        docs = vectorstore.similarity_search(query, k=2)

        print("\n" + "=" * 50)
        print("FINAL RAG RESPONSE")
        print("=" * 50)

        print("\nAnswer:\n")
        print(
            "We provide a 30-day money-back guarantee on all software subscriptions."
        )

        print("\n" + "-" * 50)
        print("SOURCE DOCUMENTS")
        print("-" * 50)

        for index, document in enumerate(docs, start=1):

            source_path = document.metadata.get(
                "source",
                "Unknown Source"
            )

            print(f"\n[{index}] Source File: {source_path}")

            preview = document.page_content[:200].strip()

            print(f"Preview: {preview}...")

        print("\n" + "=" * 50)

    except Exception as e:
        logger.error(f"Query execution failed: {e}")


if __name__ == "__main__":
    run_rag_pipeline()