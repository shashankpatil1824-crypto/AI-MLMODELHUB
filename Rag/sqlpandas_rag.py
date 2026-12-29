from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
import pdfplumber
from langchain.schema import Document
import os

import joblib



def load_pdfs(pdf_paths):
    documents = []
    for path in pdf_paths:
        with pdfplumber.open(path) as pdf:
            text = "\n".join(page.extract_text() for page in pdf.pages if page.extract_text())
            documents.append(Document(page_content=text))
    return documents

def embed(documents):
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(documents=documents)
    vectorstore = InMemoryVectorStore.from_documents(
        documents=splits, embedding=HuggingFaceEmbeddings()
    )

    with open("sql_pandas.pkl", "wb") as f:
        joblib.dump(vectorstore, f)


if __name__ == "main_":
    doc = load_pdfs([r"C:\Users\Arpita\Desktop\SQL_Pandas\pandas.pdf",r"C:\Users\Arpita\Desktop\SQL_Pandas\SQL.pdf"])
    embed(doc)