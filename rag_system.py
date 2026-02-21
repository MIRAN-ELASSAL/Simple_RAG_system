
import os
from dotenv import load_dotenv

load_dotenv() #to load the api key

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

loader = TextLoader("me.txt", encoding="utf-8")
docs= loader.load()
print("File Loaded Successfully")

# Split Into Chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,  # chunk size (characters)
    chunk_overlap=100,  # chunk overlap (characters)
    add_start_index=True,  # track index in original document
)
all_splits = text_splitter.split_documents(docs)
print(f"Split into {len(all_splits)} chunks.")

#Create Embeddings
# embeddings = GoogleGenerativeAIEmbeddings(
#     model="text-embedding-004"
# )
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)
print("Embeddings Model loaded")

#Store in FAISS Vector Database
vectorstore = FAISS.from_documents(all_splits, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
print("Vector Database built")

#Initialize Gemini LLM
# llm = ChatGoogleGenerativeAI(
#     model="gemini-1.5-flash",
#     temperature=0
# )
# llm = ChatGoogleGenerativeAI(
#     model="gemini-1.0-pro",   # changed here
#     temperature=0
# )
llm = ChatOpenAI(
    model="deepseek/deepseek-r1-0528:free",
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0
)

print("Gemini Chat Model initialized successfully!")

#Strict Grounding Prompt
prompt = ChatPromptTemplate.from_template(
    """
You are an assistant that MUST answer the question using ONLY the provided context.
If the answer cannot be found in the context, reply: "I don't have information about that in your file"

<context>
{context}
</context>

Question:
{question}

Answer:
"""
)
#RAG Chain

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {
        "context": retriever | format_docs, #query → retriever → docs → format_docs → context string
        "question": RunnablePassthrough(), #just pass the original query unchanged.
    }
    | prompt
    | llm
    | StrOutputParser() #LLMs return structured message objects, this converts it into a clean string
)

#Ask questions loop
print(" RAG System Ready! Type 'exit' to stop.\n")
while True:
    query = input("Your Question: ")

    if query.lower() == "exit":
        print("Exiting...")
        break

    answer = rag_chain.invoke(query)
    print("\nAnswer:")
    print(answer)
    print("\n" + "=" * 50 + "\n")
