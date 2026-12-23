import json
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# Load environment variables
load_dotenv()

# 1. Load previously saved transcripts
with open("data/transcripts.json", "r", encoding="utf-8") as f:
    saved_data = json.load(f)

documents = [
    Document(
        page_content=item["page_content"],
        metadata=item["metadata"]
    )
    for item in saved_data
]

print("Documents loaded:", len(documents))

# 2. Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print("Total chunks:", len(chunks))

# 3. Initialize embedding model
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# 4. Create FAISS vector database
vector_store = FAISS.from_documents(
    documents=chunks,
    embedding=embeddings
)

# 5. Save FAISS database locally
vector_store.save_local("data/faiss_index")

print("FAISS database created and saved successfully!")
