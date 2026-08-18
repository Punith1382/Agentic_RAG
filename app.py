# 🏦 Finance & Banking — Agentic RAG (PDF + Web Fallback)
# Use case: Analysts ask questions about earnings reports, contracts,
# or filings.
# The agent searches internal PDFs (10-Ks, prospectuses) first.
# If the document doesn't have current market data or competitor info,
# it falls back to web search or a financial data API
# (Bloomberg, Yahoo Finance).

# "What is our revenue growth?" -> PDF.
# "How does that compare to the industry average this quarter?" -> Web.

import os
import streamlit as st
import fitz
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain.agents import AgentExecutor, create_tool_calling_agent
import requests

# ── Config / secrets ─────────────────────────────────────────────────────────
# Never hardcode API keys in source code. Load them from environment
# variables instead (populated locally via a .env file, or via your
# hosting platform's secrets manager in production).
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TINYFISH_API_KEY = os.getenv("TINYFISH_API_KEY")

if not GROQ_API_KEY:
    st.error("Missing GROQ_API_KEY. Add it to your .env file before running.")
    st.stop()

# ── PDF helpers ───────────────────────────────────────────────────────────────

def extract_text(uploaded_file):
    """Read raw text out of every page of the uploaded PDF."""
    data = uploaded_file.read()
    doc = fitz.open(stream=data, filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text


def split_chunks(text):
    """Break the extracted text into overlapping chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_text(text)


def store_chunks(chunks):
    """Embed the chunks and store them in a local Chroma vector database."""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L12-v2",
        model_kwargs={"device": "cpu"},  # "cpu" runs everywhere; switch to
                                          # "cuda" or "mps" if you have a GPU.
    )
    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        persist_directory="pdf_Agentic_db",
    )
    return vectorstore


def build_agent(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    @tool
    def search_pdf(query: str) -> str:
        """Search the uploaded PDF for relevant information. Always try this first."""
        docs = retriever.invoke(query)
        if not docs:
            return "NO_CONTEXT_FOUND"
        return "\n\n".join([doc.page_content for doc in docs])

    @tool
    def web_search(query: str) -> str:
        """Search the web using Tinyfish. Use this if it's necessary."""
        if not TINYFISH_API_KEY:
            return "Web search is not configured (missing TINYFISH_API_KEY)."

        url = "https://api.search.tinyfish.ai"
        headers = {"X-API-Key": TINYFISH_API_KEY}
        params = {"query": query}

        try:
            response = requests.get(url, headers=headers, params=params, timeout=15)
            response.raise_for_status()
            results = response.json()
        except requests.RequestException as e:
            return f"Web search failed: {e}"

        output = ""
        for r in results.get("results", []):
            output += f"Title: {r.get('title', '')}\nSummary: {r.get('snippet', '')}\nURL: {r.get('url', '')}\n\n"

        return output if output else "No results found."

    tools = [search_pdf, web_search]

    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        model="openai/gpt-oss-120b",
        temperature=0,
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful assistant. Always search the PDF first using search_pdf. "
            "If it returns NO_CONTEXT_FOUND, then use web_search to find the answer. "
            "Decorate the answer with tables, lines, and bullet points. "
            "The current year is 2026",
        ),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])

    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True)


# ── Streamlit UI ──────────────────────────────────────────────────────────────

st.title("Smart PDF Q&A with Web Fallback")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    with st.spinner("Indexing your PDF..."):
        text = extract_text(uploaded_file)
        chunks = split_chunks(text)
        vectorstore = store_chunks(chunks)
        st.session_state["agent"] = build_agent(vectorstore)

    st.success(f"Ready! Indexed {len(chunks)} chunks.")

question = st.text_input("Ask a question about your PDF")

if question:
    if "agent" not in st.session_state:
        st.warning("Please upload a PDF first.")
    else:
        with st.spinner("Searching..."):
            result = st.session_state["agent"].invoke({"input": question})
        st.write(result["output"])


# Run once when PDF is uploaded -> saved into memory
# st.session_state["agent"] = build_agent(vectorstore)

# Every rerun, just grab it from memory -> no rebuilding
# result = st.session_state["agent"].invoke({"input": question})
