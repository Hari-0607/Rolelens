# RoleLens — Internship Evidence Navigator

RoleLens is a distinct RAG application inspired by [the linked LangGraph notebook](https://github.com/krishnaik06/RAG-Tutorials/blob/main/agenticrag/1-agenticrag.ipynb). Instead of answering generic questions about RAG, it compares an internship description with a candidate's project notes, cites the supporting text, points out evidence gaps, and suggests role-specific portfolio work.

The linked notebook uses LangGraph, LangChain's OpenAI chat and embedding integrations, FAISS, a text splitter, and dotenv. Its retrieval gate is a small keyword list, its vector store is made from four hard-coded sample paragraphs, and its answer step falls back to an uncited general LLM response. RoleLens retains the graph and retrieval foundation but adds file ingestion, source metadata, intent routing, evidence-only answers, citation validation, evidence gaps, and a practical UI.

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

Put your OpenAI key in `.env`, then start the app:

```powershell
streamlit run app.py
```

The sample files are synthetic. Upload a role description plus a portfolio/project note to get useful comparisons. PDFs must contain selectable text; scan-only PDFs need OCR first.

## What to upload

- A job/internship description saved as PDF, TXT, or Markdown.
- A project README, portfolio summary, or resume text you are comfortable sending to the configured model provider.
- Optionally, add a second role to compare requirements across opportunities.

Ask questions such as:

- Which requirements are supported by my project evidence, and which are missing?
- What two-week portfolio project would demonstrate the biggest gap in this role?
- What claims can I safely make in an application based on these sources?
- Which interview topics should I prepare, based only on this job description?

## Where to build and where to train

**You do not need to train a model to build this RAG application.** RAG retrieves relevant passages from your documents and supplies them to a model at answer time. This project creates embeddings for uploaded files; it does not fine-tune model weights.

- **Build the app:** VS Code on your computer, in this folder. Start with the included fictional sample documents.
- **Learn/experiment:** Google Colab is a good place to reproduce notebook cells, inspect chunking and retrieval, and compare embedding models. It is optional for this application and does not require a GPU when using hosted OpenAI APIs.
- **Demo hosting:** first run locally. For a public portfolio demo, deploy the Streamlit app only with synthetic/public documents and a server-side secret. Do not publish private resumes or company documents. Keep the API key in the hosting provider's secret manager.
- **Later evaluation:** prepare 20–50 realistic questions with expected source passages and expected abstentions. Measure whether retrieval finds the right evidence, whether claims are cited, and whether missing information is handled honestly before considering any fine-tuning.

## Current limits

- The FAISS index is in memory and lasts only for the current Streamlit server session; rebuilding after refresh/restart is expected.
- The app is a local learning prototype. It has no login, multi-user data isolation, persistent database, or production deployment controls.
- Uploaded chunks are sent to OpenAI for embeddings and may be included in answer requests. Do not upload confidential or sensitive information.
- This app is not a job board and does not scrape websites. Use role descriptions you are permitted to use.
- Similarity results and model-generated comparisons require human review. The app is decision support, not an employment recommendation system.
