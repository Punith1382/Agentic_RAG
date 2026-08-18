# Agentic_RAG

# Smart PDF Q&A — Agentic RAG with Web Fallback

A Streamlit app that answers questions about an uploaded PDF using **Retrieval-Augmented Generation (RAG)**, and automatically **falls back to a live web search** when the answer isn't in the document.

Built for use cases like finance and banking analysis — e.g. asking "What was our revenue growth?" (answered from the uploaded 10-K/annual report) followed by "How does that compare to the industry average this quarter?" (answered from the web, since that data isn't in the filing).

## How it works

1. **Upload a PDF** — the app extracts its text, splits it into overlapping chunks, and embeds those chunks into a local **Chroma** vector database.
2. **Ask a question** — an **agent** (powered by a Groq-hosted LLM) receives the question and decides which tool to use:
   - `search_pdf` — semantic search over the embedded PDF chunks. The agent tries this **first**, always.
   - `web_search` — a live web search (via the TinyFish API), used **only if** the PDF search returns no relevant context.
3. **Get an answer** — the agent synthesizes a response, formatted with tables, bullet points, and headers, and displays it in the Streamlit UI.

This "try local knowledge first, fall back to the web" pattern is what makes this an **agentic** RAG system rather than a plain RAG pipeline — the LLM itself decides which tool to call, rather than following a fixed script.

## Tech stack

| Component | Purpose |
|---|---|
| [Streamlit](https://streamlit.io/) | Web UI |
| [PyMuPDF (`fitz`)](https://pymupdf.readthedocs.io/) | PDF text extraction |
| [LangChain](https://python.langchain.com/) | Text splitting, tool-calling agent orchestration |
| [Chroma](https://www.trychroma.com/) | Local vector database |
| [Sentence-Transformers](https://www.sbert.net/) (`all-MiniLM-L12-v2`) | Text embeddings |
| [Groq](https://groq.com/) (`openai/gpt-oss-120b`) | LLM inference |
| [TinyFish API](https://tinyfish.ai/) | Web search fallback |

## Project structure

```
.
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── .env.example        # Template for required API keys
├── .gitignore
└── README.md
```

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your API keys

Copy the example env file and fill in your own keys:

```bash
cp .env.example .env
```

Then edit `.env`:

```
GROQ_API_KEY=your_groq_api_key_here
TINYFISH_API_KEY=your_tinyfish_api_key_here
```

Get a free Groq API key at [console.groq.com](https://console.groq.com/).

> **Never commit your `.env` file.** It's already excluded via `.gitignore`.

### 5. Run the app

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

## Usage

1. Upload a PDF (e.g. an earnings report or a filing).
2. Wait for it to be indexed (chunked + embedded into Chroma).
3. Type a question in the text box.
4. The agent will search the PDF first, and only reach for the web if the PDF doesn't have the answer.

## Notes & limitations

- The vector database is persisted locally to `pdf_Agentic_db/` — delete that folder if you want to re-index from scratch.
- Embeddings run on CPU by default for portability. If you have a CUDA GPU or Apple Silicon, you can change `"device": "cpu"` to `"cuda"` or `"mps"` in `app.py` for faster indexing.
- This is a single-PDF, single-session prototype — it doesn't yet support multi-document collections or persistent chat history across reruns.
