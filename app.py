from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import APIConnectionError, APIStatusError
from huggingface_hub.utils import HfHubHTTPError
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from docx import Document as WordDocument
from streamlit.errors import StreamlitSecretNotFoundError

from rag_engine import build_graph


ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")


def get_setting(name: str, default: str = "") -> str:
    value = os.getenv(name, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(name, default)).strip()
    except StreamlitSecretNotFoundError:
        return default


st.set_page_config(page_title="RoleLens | Internship Evidence Navigator", page_icon="🧭", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background: #f5f7fb; }
    [data-testid="stSidebar"] { background: #101a2c; }
    [data-testid="stSidebar"] * { color: #eef3fc; }
    .hero { padding: 1.5rem 1.8rem; border-radius: 18px; color: white;
        background: linear-gradient(120deg,#14243d,#245c6a); margin-bottom: 1rem; }
    .hero h1 { margin: 0; font-size: 2.2rem; }
    .hero p { margin: .45rem 0 0; color: #d3e6eb; }
    .note { padding: .8rem 1rem; background: #fff7df; border-left: 4px solid #d89b18;
        border-radius: 8px; margin: .8rem 0; }
    </style>
    <div class="hero"><h1>RoleLens</h1><p>Turn internship requirements and your project evidence into a focused, source-backed plan.</p></div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("Your evidence library")
    st.caption("Upload role descriptions and notes about your own projects.")
    uploaded = st.file_uploader(
        "Add PDF, Word (.docx), TXT, or Markdown files",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )
    use_sample = st.toggle("Include fictional demo files", value=True)
    if st.button("Build / refresh evidence index", type="primary", use_container_width=True):
        st.session_state.pop("rolelens_vectorstore", None)
        st.session_state.pop("rolelens_graph", None)
        st.session_state["rolelens_index_requested"] = True

    st.divider()
    st.caption("Private-by-default prototype: files are held in this browser session's server memory and are not saved to disk by this app.")


def parse_upload(name: str, payload: bytes) -> list[Document]:
    suffix = Path(name).suffix.lower()
    digest = hashlib.sha256(payload).hexdigest()[:12]
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(payload))
        return [
            Document(
                page_content=page.extract_text() or "",
                metadata={"source": name, "page": index + 1, "digest": digest},
            )
            for index, page in enumerate(reader.pages)
        ]
    if suffix == ".docx":
        word_document = WordDocument(io.BytesIO(payload))
        paragraphs = [paragraph.text for paragraph in word_document.paragraphs]
        tables = [
            "\n".join("\t".join(cell.text for cell in row.cells) for row in table.rows)
            for table in word_document.tables
        ]
        text = "\n".join(part for part in [*paragraphs, *tables] if part.strip())
        return [Document(page_content=text, metadata={"source": name, "digest": digest})]
    text = payload.decode("utf-8", errors="replace")
    return [Document(page_content=text, metadata={"source": name, "digest": digest})]


def create_index() -> tuple[FAISS | None, str | None]:
    docs: list[Document] = []
    seen: set[str] = set()
    if use_sample:
        for filename in ("sample_internship_role.txt", "sample_portfolio.txt"):
            payload = (ROOT / "sample_data" / filename).read_bytes()
            for doc in parse_upload(filename, payload):
                if doc.page_content.strip():
                    docs.append(doc)
                    seen.add(str(doc.metadata["digest"]))
    for item in uploaded or []:
        payload = item.getvalue()
        digest = hashlib.sha256(payload).hexdigest()[:12]
        if digest in seen:
            continue
        seen.add(digest)
        docs.extend(doc for doc in parse_upload(item.name, payload) if doc.page_content.strip())
    if not docs:
        return None, "Upload at least one role or portfolio document, or enable the fictional demo files."
    splitter = RecursiveCharacterTextSplitter(chunk_size=850, chunk_overlap=130, add_start_index=True)
    chunks = splitter.split_documents(docs)
    if not chunks:
        return None, "No readable text was found. For scanned PDFs, OCR them to searchable text and upload again."
    embedding_model = get_setting(
        "HUGGINGFACE_EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    try:
        vectorstore = FAISS.from_documents(chunks, embeddings)
    except (OSError, HfHubHTTPError) as exc:
        return None, (
            f"Could not load the local embedding model '{embedding_model}'. "
            f"Check your internet connection and model name, then retry. Details: {exc}"
        )
    return vectorstore, None


if st.session_state.get("rolelens_index_requested") and "rolelens_vectorstore" not in st.session_state:
    with st.spinner("Reading files and creating the searchable evidence index…"):
        vectorstore, error = create_index()
    if error:
        st.error(error)
    else:
        st.session_state["rolelens_vectorstore"] = vectorstore
        st.session_state["rolelens_index_requested"] = False
        st.success("Evidence index ready for this session.")


vectorstore = st.session_state.get("rolelens_vectorstore")
if vectorstore is None:
    st.markdown(
        '<div class="note"><b>Start here:</b> add an internship description and project notes, then build the evidence index. The included demo files are fictional and can be used to explore the workflow.</div>',
        unsafe_allow_html=True,
    )
else:
    st.caption("Ask about role fit, evidence gaps, project ideas, or how to prepare for this specific opportunity.")
    if "rolelens_messages" not in st.session_state:
        st.session_state["rolelens_messages"] = []
    for message in st.session_state["rolelens_messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("citations"):
                with st.expander("Evidence used"):
                    for citation in message["citations"]:
                        location = f", page {citation['page']}" if citation.get("page") else ""
                        st.markdown(f"**[{citation['id']}]** {citation['source']}{location}")
            if message.get("gaps"):
                with st.expander("Evidence still missing"):
                    for gap in message["gaps"]:
                        st.markdown(f"- {gap}")

    question = st.chat_input("Example: Which role requirements are not demonstrated by my project notes?")
    if question:
        st.session_state["rolelens_messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            api_key = get_setting("GROQ_API_KEY")
            if not api_key:
                st.error("Set GROQ_API_KEY in your local .env file or Streamlit Cloud secrets.")
                st.stop()
            model_name = get_setting("GROQ_CHAT_MODEL", "openai/gpt-oss-20b")
            model = ChatGroq(
                model=model_name,
                temperature=0,
                api_key=api_key,
            )
            if st.session_state.get("rolelens_graph") is None:
                st.session_state["rolelens_graph"] = build_graph(vectorstore, model)
            try:
                with st.spinner("Comparing your question with the uploaded evidence…"):
                    result = st.session_state["rolelens_graph"].invoke({"question": question})
            except APIConnectionError:
                st.error("Could not connect to Groq. Check your internet connection and retry.")
                st.stop()
            except APIStatusError as exc:
                st.error(
                    f"Groq rejected the request (HTTP {exc.status_code}). "
                    "Check GROQ_API_KEY, GROQ_CHAT_MODEL, and your API usage limits."
                )
                st.stop()
            st.markdown(result["answer"])
            if result.get("citations"):
                with st.expander("Evidence used", expanded=True):
                    for citation in result["citations"]:
                        location = f", page {citation['page']}" if citation.get("page") else ""
                        st.markdown(f"**[{citation['id']}]** {citation['source']}{location}")
            if result.get("evidence_gaps"):
                with st.expander("Evidence still missing"):
                    for gap in result["evidence_gaps"]:
                        st.markdown(f"- {gap}")
        st.session_state["rolelens_messages"].append(
            {
                "role": "assistant",
                "content": result["answer"],
                "citations": result.get("citations", []),
                "gaps": result.get("evidence_gaps", []),
            }
        )

st.divider()
st.caption("Do not upload confidential company files or sensitive personal data. Documents are embedded locally, but relevant excerpts and questions are sent to Groq for answers. Verify every answer against the cited source before using it in an application.")
