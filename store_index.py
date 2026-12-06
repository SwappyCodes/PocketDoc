import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore

from src.helper import load_pdf_file, text_split, download_hugging_face_embeddings

load_dotenv()

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
if not PINECONE_API_KEY:
    raise RuntimeError("PINECONE_API_KEY is not set. Add it to your .env file.")

INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "pocketdoc")

print("Loading PDF documents from Data/ ...")
extracted_data = load_pdf_file(data="Data/")

print("Splitting documents into chunks ...")
text_chunks = text_split(extracted_data)
print(f"Created {len(text_chunks)} chunks.")

print("Loading embedding model ...")
embeddings = download_hugging_face_embeddings()

pc = Pinecone(api_key=PINECONE_API_KEY)

existing_indexes = [index.name for index in pc.list_indexes()]
if INDEX_NAME not in existing_indexes:
    print(f"Creating Pinecone index '{INDEX_NAME}' ...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=384,  # all-MiniLM-L6-v2 embedding size
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
else:
    print(f"Pinecone index '{INDEX_NAME}' already exists, reusing it.")

print("Embedding chunks and upserting into Pinecone ...")
PineconeVectorStore.from_documents(
    documents=text_chunks,
    index_name=INDEX_NAME,
    embedding=embeddings,
)

print("Done. Index is ready for retrieval.")
