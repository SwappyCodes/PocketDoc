import os
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

from langchain_pinecone import PineconeVectorStore
from langchain_community.llms import CTransformers
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from src.helper import download_hugging_face_embeddings
from src.prompt import system_prompt

load_dotenv()

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
if not PINECONE_API_KEY:
    raise RuntimeError("PINECONE_API_KEY is not set. Add it to your .env file.")

INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "pocketdoc")
MODEL_PATH = os.environ.get("LLAMA_MODEL_PATH", "model/llama-2-7b-chat.ggmlv3.q4_0.bin")

app = Flask(__name__)

embeddings = download_hugging_face_embeddings()

docsearch = PineconeVectorStore.from_existing_index(
    index_name=INDEX_NAME,
    embedding=embeddings,
)
retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": 3})

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Llama 2 model not found at '{MODEL_PATH}'. Download "
        "llama-2-7b-chat.ggmlv3.q4_0.bin from "
        "https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGML/tree/main "
        "and place it in the model/ directory (or set LLAMA_MODEL_PATH)."
    )

llm = CTransformers(
    model=MODEL_PATH,
    model_type="llama",
    config={"max_new_tokens": 512, "temperature": 0.4},
)

prompt = PromptTemplate(
    template=system_prompt + "\n\nQuestion: {question}\nHelpful Answer:",
    input_variables=["context", "question"],
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True,
    chain_type_kwargs={"prompt": prompt},
)


@app.route("/")
def index():
    return render_template("chat.html")


@app.route("/get", methods=["POST"])
def chat():
    msg = request.form.get("msg", "").strip()
    if not msg:
        return jsonify({"answer": "Please ask a question."})

    response = qa_chain.invoke({"query": msg})
    answer = response.get("result", "Sorry, I couldn't find an answer.")
    return jsonify({"answer": answer})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
