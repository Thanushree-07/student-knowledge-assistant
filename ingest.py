import os
import re
import shutil
import stat
import time
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


def clean_text(text: str) -> str:
    """Normalize whitespace and remove noisy artifacts from extraction."""
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"^\d+\s*$", "", text, flags=re.MULTILINE)
    return text.strip()


def load_file(file_path: str) -> list:
    """Load a file based on its extension and return a list of documents."""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
        pages = loader.load()
        for page in pages:
            page.page_content = clean_text(page.page_content)
        return [p for p in pages if len(p.page_content) > 20]

    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)
        docs = loader.load()
        for doc in docs:
            doc.page_content = clean_text(doc.page_content)
        return [d for d in docs if len(d.page_content) > 20]

    elif ext == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
        docs = loader.load()
        for doc in docs:
            doc.page_content = clean_text(doc.page_content)
        return [d for d in docs if len(d.page_content) > 20]

    else:
        print(f"  Skipping unsupported file type: {os.path.basename(file_path)}")
        return []


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

documents = []
for file in sorted(os.listdir("data")):
    ext = os.path.splitext(file)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        continue

    file_path = os.path.join("data", file)
    print(f"Loading ({ext[1:].upper()}): {file}")

    loaded = load_file(file_path)
    documents.extend(loaded)
    print(f"  → {len(loaded)} section(s) loaded")

print(f"\nTotal sections loaded: {len(documents)}")


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", ". ", " ", ""],
)

chunks = text_splitter.split_documents(documents)
print(f"Total chunks: {len(chunks)}")

for i, chunk in enumerate(chunks[:3]):
    print(f"\n--- Sample chunk {i+1} (len={len(chunk.page_content)}) ---")
    print(chunk.page_content[:200])
    print(f"Metadata: {chunk.metadata}")


embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def _force_remove(path):
    """Platform-safe deletion — handles locked/read-only files."""
    def on_error(func, fpath, exc_info):
        os.chmod(fpath, stat.S_IWRITE)
        try:
            func(fpath)
        except Exception:
            time.sleep(0.3)
            func(fpath)
    shutil.rmtree(path, onerror=on_error)


if os.path.exists("vector_db"):
    _force_remove("vector_db")
    time.sleep(0.5)
    print("Old vector_db deleted.")

vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding,
    persist_directory="vector_db",
    collection_name="college_docs",
)

print(f"\nVector database created successfully! ({vector_db._collection.count()} chunks stored)")