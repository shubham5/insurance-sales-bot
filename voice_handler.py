import os
import whisper
import asyncio
import edge_tts
import tempfile
import librosa
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

class VoiceHandler:
    def __init__(self, whisper_model="tiny"): # Switched to 'tiny' for maximum speed
        print(f"Loading Whisper model '{whisper_model}'...")
        # Use st.cache_resource style loading internally if possible
        self.model = whisper.load_model(whisper_model)

    def transcribe_audio(self, audio_bytes):
        """Transcribe audio bytes using local Whisper."""
        if not audio_bytes:
            return ""
            
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_audio:
            tmp_audio.write(audio_bytes)
            tmp_path = tmp_audio.name
        
        try:
            # Load and preprocess audio (Whisper expects 16kHz)
            # Use lower sr or faster loader if needed
            audio, _ = librosa.load(tmp_path, sr=16000)
            result = self.model.transcribe(audio, fp16=False) # fp16=False is safer for CPU
            transcript = result.get("text", "").strip()
        except Exception as e:
            print(f"Transcription error: {e}")
            transcript = ""
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        
        return transcript

    async def _generate_tts(self, text, output_path, voice="en-US-GuyNeural"):
        """Async helper for edge-tts."""
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(output_path)

    def text_to_speech(self, text, output_path="output.mp3", voice="en-US-GuyNeural"):
        """Convert text to speech using edge-tts (free)."""
        try:
            asyncio.run(self._generate_tts(text, output_path, voice))
            return output_path
        except Exception as e:
            print(f"TTS Error: {e}")
            return None
