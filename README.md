# RoleLens — Internship Evidence Navigator

RoleLens is a distinct RAG application inspired by [the linked LangGraph notebook](https://github.com/krishnaik06/RAG-Tutorials/blob/main/agenticrag/1-agenticrag.ipynb). Instead of answering generic questions about RAG, it compares an internship description with a candidate's project notes, cites the supporting text, points out evidence gaps, and suggests role-specific portfolio work.

The linked notebook uses LangGraph, LangChain, FAISS, a text splitter, and dotenv. Its retrieval gate is a small keyword list, its vector store is made from four hard-coded sample paragraphs, and its answer step falls back to an uncited general LLM response. RoleLens retains the graph and retrieval foundation but adds Groq chat, local Sentence Transformers embeddings, file ingestion, source metadata, intent routing, evidence-only answers, citation validation, evidence gaps, and a practical UI.

## Run locally

Requires Python 3.11+.

```powershell
cd E:\project2\internship-rag-navigator
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Create a Groq API key in the [Groq Console](https://console.groq.com/keys), then add it to `.env`:

```powershell
notepad .env
```

Set `GROQ_API_KEY` to your key. Never commit `.env` or paste the key into source code, chat, or screenshots. Groq handles chat only; this project creates embeddings locally with Sentence Transformers. The embedding model downloads on first use and requires internet access.

The default chat model is `openai/gpt-oss-20b`; change `GROQ_CHAT_MODEL` in `.env` to another model enabled for your Groq account. The embedding model can be changed with `HUGGINGFACE_EMBEDDING_MODEL`.

Start the app:

```powershell
streamlit run app.py
```

The sample files are synthetic. Upload a role description plus a portfolio/project note to get useful comparisons. PDFs must contain selectable text; scan-only PDFs need OCR first.

## What to upload

- A job/internship description saved as PDF, Word (.docx), TXT, or Markdown.
- A project README, portfolio summary, or resume text you are comfortable sending to Groq as retrieved excerpts when asking questions.
- Optionally, add a second role to compare requirements across opportunities.

Ask questions such as:

- Which requirements are supported by my project evidence, and which are missing?
- What two-week portfolio project would demonstrate the biggest gap in this role?
- What claims can I safely make in an application based on these sources?
- Which interview topics should I prepare, based only on this job description?

## Where to build and where to train

**You do not need to train a model to build this RAG application.** RAG retrieves relevant passages from your documents and supplies them to a model at answer time. This project creates embeddings for uploaded files; it does not fine-tune model weights.

- **Build the app:** VS Code on your computer, in this folder. Start with the included fictional sample documents.
- **Learn/experiment:** Google Colab is a good place to reproduce notebook cells, inspect chunking and retrieval, and compare embedding models. It is optional for this application.
- **Demo hosting:** deploy on Streamlit Community Cloud from this GitHub repository and set `GROQ_API_KEY` under the app's Settings > Secrets:
  ```toml
  GROQ_API_KEY = "your_groq_api_key"
  ```
  Keep `.env` out of GitHub. Do not upload private resumes or company documents to a public demo.
- **Later evaluation:** prepare 20–50 realistic questions with expected source passages and expected abstentions. Measure whether retrieval finds the right evidence, whether claims are cited, and whether missing information is handled honestly before considering any fine-tuning.

## Current limits

- The FAISS index is in memory and lasts only for the current Streamlit server session; rebuilding after refresh/restart is expected.
- The app is a local learning prototype. It has no login, multi-user data isolation, persistent database, or production deployment controls.
- Embeddings are generated locally, but each answer request sends the question and relevant document excerpts to Groq. The local embedding model downloads from Hugging Face on first use.
- This app is not a job board and does not scrape websites. Use role descriptions you are permitted to use.
- Similarity results and model-generated comparisons require human review. The app is decision support, not an employment recommendation system.
