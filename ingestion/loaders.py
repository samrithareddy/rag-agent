from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    BSHTMLLoader,
    CSVLoader,
    TextLoader,
)


def load_documents(source_path: str, doc_type: str = "general", department: str = "support") -> List[Document]:
    path = Path(source_path)
    docs = []

    if path.is_file():
        files = [path]
    else:
        files = list(path.rglob("*.*"))

    for file in files:
        suffix = file.suffix.lower()
        try:
            if suffix == ".pdf":
                loader = PyPDFLoader(str(file))
            elif suffix in (".docx", ".doc"):
                loader = Docx2txtLoader(str(file))
            elif suffix in (".html", ".htm"):
                loader = BSHTMLLoader(str(file))
            elif suffix == ".csv":
                loader = CSVLoader(str(file))
            else:
                loader = TextLoader(str(file), encoding="utf-8")

            file_docs = loader.load()
            for doc in file_docs:
                doc.metadata.update({
                    "source": str(file),
                    "doc_type": doc_type,
                    "department": department,
                    "file_name": file.name,
                })
            docs.extend(file_docs)
        except Exception as e:
            print(f"Warning: Could not load {file}: {e}")

    return docs
