# 🛡️ Insurance Sales Portfolio Expert

A high-performance, **100% private**, and voice-enabled AI agent designed for insurance sales teams. This bot uses a local RAG (Retrieval-Augmented Generation) pipeline to pitch products and answer complex regulatory questions using an LLM-agnostic architecture.

---

## 🚀 Features

- **Local Multi-Source RAG**: Processes multiple insurance policies and regulatory annual reports simultaneously.
- **Voice-to-Voice Interaction**: Real-time speech-to-text (Whisper) and natural voice synthesis (Edge-TTS).
- **Intelligent Citations**: Automatically cites specific policies or reports in every response.
- **Privacy-First Architecture**: All processing (Indexing, Transcription, LLM) happens locally or via private API calls.
- **Optimized for 2026**: Uses a modular design compatible with Llama 3, Claude 4.6, or Gemini.

---

## 🛠️ Tech Stack

- **Frontend**: [Streamlit](https://streamlit.io/)
- **Orchestration**: [LangChain](https://python.langchain.com/)
- **Brain (LLM)**: [Ollama](https://ollama.com/) (Llama 3) - *Configurable to any LLM*
- **Database**: [ChromaDB](https://www.trychroma.com/) (Local Vector Store)
- **Embeddings**: [HuggingFace](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (all-MiniLM-L6-v2)
- **Speech-to-Text**: [OpenAI Whisper](https://github.com/openai/whisper) (Running Locally)
- **Text-to-Speech**: [Edge-TTS](https://github.com/rany2/edge-tts) (High-fidelity, free)

---

## 📁 Project Structure

```text
.
├── app.py                # Streamlit UI & Orchestration
├── rag_engine.py         # Local Indexing & Metadata Search
├── llm_handler.py        # Model-agnostic LLM interface
├── voice_handler.py      # Local Whisper & Edge-TTS Pipeline
├── requirements.txt      # Python dependencies
├── .env                  # Environment Variables (API Keys)
├── .gitignore            # Excludes data, keys, and environments
└── chroma_db/            # Local vector database (Git-ignored)
```

---

## ⚙️ Setup Instructions

### 1. Prerequisites
- Python 3.9+
- [Ollama](https://ollama.com/) installed and running.
- `ffmpeg` installed (required for audio processing).

### 2. Install Local Models
```bash
# Pull the LLM
ollama pull llama3

# Install system dependencies (macOS example)
brew install ffmpeg
```

### 3. Installation
```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

### 4. Configuration
Create a `.env` file in the root:
```env
# Optional: Only if using cloud models
GOOGLE_API_KEY=your_key
ANTHROPIC_API_KEY=your_key
```

### 5. Run the Application
```bash
streamlit run app.py
```

---

## 📖 How to Use
1.  **Ingest Documents**: Use the sidebar to upload insurance policy PDFs and a regulatory annual report.
2.  **Voice Interaction**: Click and hold the microphone icon to ask a question (e.g., *"Which policy has the best maternity cover?"*).
3.  **Analyze Trends**: Ask about industry reliability (e.g., *"What is the claim settlement ratio for this company according to the report?"*).
4.  **Listen**: The bot will respond with text and synchronized voice playback.

---

## 🔒 Privacy & Security
- **No Cloud Uploads**: Your insurance PDFs are indexed locally into an encrypted vector database.
- **Local STT**: Voice recordings are transcribed on your machine using Whisper.
- **No Data Training**: Your proprietary policy information is never used to train external models.
