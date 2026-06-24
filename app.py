import asyncio

try:
    asyncio.get_event_loop()
except RuntimeError:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI

from config import (
    GOOGLE_API_KEY,
    CHAT_MODEL,
)

from prompts import SYSTEM_PROMPT
from rag import PDFRAG


# ----------------------------
# Load CSS
# ----------------------------
def load_css():
    try:
        with open("style.css", "r", encoding="utf-8") as f:
            st.markdown(
                f"<style>{f.read()}</style>",
                unsafe_allow_html=True
            )
    except FileNotFoundError:
        pass


# ----------------------------
# Page Config
# ----------------------------
st.set_page_config(
    page_title="AI PDF Assistant",
    page_icon="📚",
    layout="wide"
)

load_css()

st.title("📚 AI PDF Assistant")
st.caption("Chat with your PDF using Gemini + FAISS")


# ----------------------------
# Session State
# ----------------------------
if "rag" not in st.session_state:
    st.session_state.rag = PDFRAG()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False


# ----------------------------
# Sidebar
# ----------------------------
with st.sidebar:

    st.header("📄 Upload PDF")

    uploaded_pdf = st.file_uploader(
        "Choose a PDF",
        type=["pdf"]
    )

    if uploaded_pdf and not st.session_state.pdf_processed:

        with st.spinner("Processing PDF..."):

            chunks = st.session_state.rag.process_pdf(
                uploaded_pdf
            )

        st.success(
            f"✅ PDF Loaded Successfully ({chunks} chunks)"
        )

        st.session_state.pdf_processed = True


# ----------------------------
# Chat History
# ----------------------------
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ----------------------------
# Chat Input
# ----------------------------
question = st.chat_input(
    "Ask anything about your PDF..."
)


if question:

    if not st.session_state.pdf_processed:

        st.warning(
            "Please upload a PDF first."
        )

        st.stop()

    # User Message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):

        st.markdown(question)

    # Retrieve Documents
    docs = st.session_state.rag.search(
        question
    )

    context = st.session_state.rag.get_context(
        docs
    )

    # Gemini Model
    llm = ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=0.2
    )

    prompt = f"""
{SYSTEM_PROMPT}

Context:
{context}

Question:
{question}
"""

    with st.spinner("Thinking..."):

        response = llm.invoke(
            prompt
        )

        answer = response.content

    # Save Assistant Response
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

    # Display Response
    with st.chat_message("assistant"):

        st.markdown(answer)

        with st.expander(
            "📄 Retrieved Chunks"
        ):

            for i, doc in enumerate(
                docs,
                start=1
            ):

                st.markdown(
                    f"### Chunk {i}"
                )

                st.write(
                    doc.page_content
                )

                st.divider()