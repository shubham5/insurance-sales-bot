import streamlit as st
import os
import tempfile
import hashlib
import time
from rag_engine import RAGEngine
from llm_handler import OllamaHandler
from voice_handler import VoiceHandler
from streamlit_mic_recorder import mic_recorder

# Page Configuration
st.set_page_config(page_title="Insurance Sales Bot (Local Llama 3)", page_icon="🛡️", layout="wide")
st.title("🛡️ Insurance Sales Portfolio Expert (Powered by Llama 3)")

# --- Resource Caching for Models ---
@st.cache_resource
def get_rag():
    return RAGEngine()

@st.cache_resource
def get_llm():
    return OllamaHandler()

@st.cache_resource
def get_voice():
    return VoiceHandler(whisper_model="tiny")

# --- Initialize Resources ---
with st.spinner("Initializing AI Engines (First run might take a minute)..."):
    rag = get_rag()
    llm = get_llm()
    voice_handler = get_voice()

# --- Session State ---
if 'history' not in st.session_state:
    st.session_state.history = []
if 'indexed_files' not in st.session_state:
    st.session_state.indexed_files = []
if 'last_processed_audio' not in st.session_state:
    st.session_state.last_processed_audio = None
if 'latest_audio_path' not in st.session_state:
    st.session_state.latest_audio_path = None
if 'is_processing' not in st.session_state:
    st.session_state.is_processing = False

# Sidebar for Uploads
with st.sidebar:
    st.header("📋 Document Management")
    
    policy_files = st.file_uploader("Upload Policy PDFs", type="pdf", accept_multiple_files=True, key="policy_uploader")
    if policy_files:
        for uploaded_file in policy_files:
            if uploaded_file.name not in st.session_state.indexed_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                
                with st.spinner(f"Indexing {uploaded_file.name}..."):
                    rag.process_pdf(tmp_path, source_type="Product", source_name=uploaded_file.name)
                    st.session_state.indexed_files.append(uploaded_file.name)
                os.unlink(tmp_path)
        st.success(f"Indexed policy documents.")

    st.write("---")
    
    reg_file = st.file_uploader("Upload Annual Regulatory Report", type="pdf", key="reg_uploader")
    if reg_file and reg_file.name not in st.session_state.indexed_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(reg_file.getvalue())
            tmp_path = tmp.name
        
        with st.spinner("Indexing Regulatory Data..."):
            rag.process_pdf(tmp_path, source_type="Regulatory", source_name=reg_file.name)
            st.session_state.indexed_files.append(reg_file.name)
        os.unlink(tmp_path)
        st.success("Regulatory report indexed!")

    if st.button("Clear All Data & History"):
        rag.clear_database()
        st.session_state.history = []
        st.session_state.indexed_files = []
        st.session_state.latest_audio_path = None
        st.session_state.last_processed_audio = None
        llm.reset_history()
        st.rerun()

# --- Main Chat Interface ---
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Chat")
    
    # Audio response playback
    if st.session_state.latest_audio_path and os.path.exists(st.session_state.latest_audio_path):
        st.audio(st.session_state.latest_audio_path, format="audio/mp3", autoplay=True)
        # Clear the path so it doesn't replay on next script run
        st.session_state.latest_audio_path = None

    chat_container = st.container(height=500)
    with chat_container:
        for message in st.session_state.history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    # Voice Input Section
    st.write("---")
    audio = mic_recorder(
        start_prompt="🎤 Hold to Talk",
        stop_prompt="🛑 Release to Send",
        key="recorder"
    )

    # Audio Processing Logic
    if audio and not st.session_state.is_processing:
        audio_id = hashlib.md5(audio['bytes']).hexdigest()
        if audio_id != st.session_state.last_processed_audio:
            st.session_state.is_processing = True
            st.session_state.last_processed_audio = audio_id
            
            with st.status("Processing Voice Command...") as status:
                st.write("👂 Transcribing (Whisper)...")
                user_text = voice_handler.transcribe_audio(audio['bytes'])
                
                if user_text:
                    st.write(f"💬 You said: {user_text}")
                    st.session_state.history.append({"role": "user", "content": user_text})
                    
                    st.write("🔍 Searching Knowledge Base...")
                    context = rag.query(user_text)
                    
                    st.write("🧠 Llama 3 generating response...")
                    response = llm.generate_response(user_text, context)
                    st.session_state.history.append({"role": "assistant", "content": response})
                    
                    st.write("🎙️ Synthesizing Voice...")
                    audio_path = voice_handler.text_to_speech(response)
                    st.session_state.latest_audio_path = audio_path
                    
                    status.update(label="Response Ready!", state="complete", expanded=False)
                else:
                    status.update(label="Could not hear you. Please try again.", state="error")
            
            st.session_state.is_processing = False
            st.rerun()

    # Text Input Section
    if prompt := st.chat_input("Ask a question...", disabled=st.session_state.is_processing):
        st.session_state.history.append({"role": "user", "content": prompt})
        with st.status("Thinking...") as status:
            context = rag.query(prompt)
            response = llm.generate_response(prompt, context)
            st.session_state.history.append({"role": "assistant", "content": response})
            
            audio_path = voice_handler.text_to_speech(response)
            st.session_state.latest_audio_path = audio_path
            status.update(label="Complete!", state="complete")
        st.rerun()

with col2:
    st.subheader("📚 Knowledge Base")
    if st.session_state.indexed_files:
        for f in st.session_state.indexed_files:
            st.info(f"📄 {f}")
    else:
        st.write("No documents uploaded yet.")
