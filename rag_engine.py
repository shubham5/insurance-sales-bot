import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

class RAGEngine:
    def __init__(self, persist_directory="./chroma_db"):
        self.persist_directory = persist_directory
        # Use a local embedding model that is free and has no rate limits
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vector_store = None
        
        if os.path.exists(persist_directory):
            self.vector_store = Chroma(
                persist_directory=persist_directory,
                embedding_function=self.embeddings
            )

    def process_pdf(self, file_path, source_type="Product", source_name=None):
        """Load and index a PDF file with metadata."""
        if source_name is None:
            source_name = os.path.basename(file_path)
            
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        
        for doc in documents:
            doc.metadata["source_type"] = source_type
            doc.metadata["source_name"] = source_name
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100
        )
        chunks = text_splitter.split_documents(documents)
        
        if self.vector_store is None:
            self.vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                persist_directory=self.persist_directory
            )
        else:
            self.vector_store.add_documents(chunks)
        
        return len(chunks)

    def query(self, text, k=10):
        """Retrieve relevant document chunks with metadata context."""
        if self.vector_store is None:
            return []
        
        results = self.vector_store.similarity_search(text, k=k)
        
        context_list = []
        for doc in results:
            source_info = f"[Source: {doc.metadata.get('source_type')} - {doc.metadata.get('source_name')}]"
            context_list.append(f"{source_info}\n{doc.page_content}")
            
        return context_list

    def clear_database(self):
        """Clear the existing vector database."""
        if os.path.exists(self.persist_directory):
            import shutil
            shutil.rmtree(self.persist_directory)
            self.vector_store = None
