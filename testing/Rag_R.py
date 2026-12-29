import pickle
from transformers import pipeline

# Load the stored FAISS vector store
with open(r"..\Vectorstore\baseline.pkl", "rb") as f:
    vectorstore = pickle.load(f)

retriever = vectorstore.as_retriever()

# Load an open-source LLM from Hugging Face
llm_pipeline = pipeline("text-generation", model="mistralai/Mistral-7B-v0.1", device="cpu")  # Change model as needed

def retrieve_and_answer(query):
    retrieved_docs = retriever.get_relevant_documents(query)
    context = "\n".join([doc.page_content for doc in retrieved_docs])

    if not context:
        return "Sorry, I couldn't find an answer."

    prompt = f"Context: {context}\nQuestion: {query}\nAnswer:"
    response = llm_pipeline(prompt, max_length=200, truncation=True)[0]['generated_text']
    
    return response

if __name__ == "__main__":
    query = "What is machine learning?"
    answer = retrieve_and_answer(query)
    print(answer)
