import os
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

from config import (
    GOOGLE_API_KEY,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
)


class PDFRAG:

    def __init__(self):

        self.embedding = GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL,
            google_api_key=GOOGLE_API_KEY
        )

        self.vector_db = None

    def process_pdf(self, uploaded_file):

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as tmp:

            tmp.write(uploaded_file.read())

            pdf_path = tmp.name

        loader = PyPDFLoader(pdf_path)

        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(

            chunk_size=CHUNK_SIZE,

            chunk_overlap=CHUNK_OVERLAP

        )

        chunks = splitter.split_documents(documents)

        self.vector_db = FAISS.from_documents(

            chunks,

            self.embedding

        )

        os.remove(pdf_path)

        return len(chunks)

    def search(self, question):

        if self.vector_db is None:

            return []

        return self.vector_db.similarity_search(

            question,

            k=TOP_K

        )

    def get_context(self, docs):

        context = ""

        for doc in docs:

            context += doc.page_content

            context += "\n\n"

        return context