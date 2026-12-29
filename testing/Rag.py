from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_mistralai import ChatMistralAI
import os
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import joblib

# Load environment variables from the .env file
load_dotenv()

api_key = os.getenv('MISTRAL_API_KEY')

def load_pdfs(pdf_paths):
    loaders = [PyPDFLoader(path) for path in pdf_paths]
    documents = []
    for loader in loaders:
        documents.extend(loader.load())
    return documents

def embed(documents):
    # Check if embeddings are already stored
    if os.path.exists("vectorstore.pkl"):
        with open("vectorstore.pkl", "rb") as f:
            vectorstore = joblib.load(f)
    else:
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(documents=documents)
        vectorstore = InMemoryVectorStore.from_documents(
            documents=splits, embedding=HuggingFaceEmbeddings()
        )
        # Save the vectorstore for future use
        with open("vectorstore.pkl", "wb") as f:
            joblib.dump(vectorstore, f)
    
    retriever = vectorstore.as_retriever()
    return retriever

def model():
    llm = ChatMistralAI(model="mistral-large-latest", api_key=api_key)
    return llm

def retrieve(retriever, llm):
    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer "
        "the question. Just use the knowledge of the retrieved context to give the answer. "
        "If the answer cannot be derived from the retrieved context you have to say 'Sorry'. "
        "Use five sentences maximum and keep the answer concise."
        "\n\n"
        "{context}"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    return rag_chain

if __name__ == "__main__":
    doc = load_pdfs([r"C:\Users\Dell\ALL PROJECTS\HUB\data\external\Ajinkya_Temgire.pdf"])
    em = embed(doc)
    r = retrieve(em, model())
    try:
        results = r.invoke({"input": "list down the skills."})
        print(results["answer"])
    except Exception as e:
        print(f"An error occurred: {e}")
