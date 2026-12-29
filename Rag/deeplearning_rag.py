from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
import os
from dotenv import load_dotenv
import joblib


def load_pdfs(pdf_paths):
    loaders = [PyPDFLoader(path) for path in pdf_paths]
    documents = []
    for loader in loaders:
        documents.extend(loader.load())
    return documents

def embed(documents):
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(documents=documents)
    vectorstore = InMemoryVectorStore.from_documents(
        documents=splits, embedding=HuggingFaceEmbeddings()
    )

    with open("deeplearning.pkl", "wb") as f:
        joblib.dump(vectorstore, f)


if __name__ == "_main_":
    doc = load_pdfs([r"C:\Users\Priyanka Patil\Desktop\project\Deep Learning with Python.pdf"])
    embed(doc)