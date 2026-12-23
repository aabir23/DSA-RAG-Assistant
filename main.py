from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS

load_dotenv()

# 1. Initialize embedding model
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# 2. Load existing FAISS database
vector_store = FAISS.load_local(
    "data/faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

print("FAISS database loaded successfully!")

# 3. Initialize GPT model
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# 4. Take user question
question = input("\nAsk your DSA question: ")

# 5. Retrieve relevant chunks
retrieved_docs = vector_store.similarity_search(
    question,
    k=3
)

# 6. Prepare context
context = ""

for doc in retrieved_docs:
    context += doc.page_content + "\n\n"

# 7. Create prompt
prompt = f"""
You are a helpful DSA revision assistant.

Answer the question using ONLY the following context
retrieved from the user's DSA playlist.

If the context does not contain enough information,
clearly say that the playlist does not provide enough information.

Context:
{context}

Question:
{question}

Give a clear and beginner-friendly explanation.
"""

# 8. Generate answer
response = llm.invoke(prompt)

print("\n===== ANSWER =====\n")
print(response.content)

# 9. Display source videos
print("\n===== SOURCE VIDEOS =====\n")

seen_videos = set()

for doc in retrieved_docs:
    title = doc.metadata["title"]
    source = doc.metadata["source"]

    if source not in seen_videos:
        print("Title:", title)
        print("Video:", source)
        print()

        seen_videos.add(source)