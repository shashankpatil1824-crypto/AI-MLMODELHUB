from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
import os
from dotenv import load_dotenv
import joblib

load_dotenv()

api_key = os.getenv('MISTRAL_API_KEY')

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

    with open("vectorstore.pkl", "wb") as f:
        joblib.dump(vectorstore, f)


if __name__ == "__main__":
    doc = load_pdfs([r"C:\Users\Dell\ALL PROJECTS\HUB\data\external\Ajinkya_Temgire.pdf"])
    embed(doc)
    