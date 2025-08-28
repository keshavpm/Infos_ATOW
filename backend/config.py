# -*- coding: utf-8 -*-
"""
Centralized configuration for the audio/video analysis pipeline.
"""

# --- Model Configurations ---
WHISPER_MODEL = "base"  # Options: tiny, base, small, medium, large
LLM_ANALYSIS_MODEL = "gemma3:1b" #Used llama3.2:3b with google colab
EMBEDDING_MODEL = "nomic-embed-text"
OLLAMA_BASE_URL = "http://localhost:11434"

# --- File and Path Configurations ---
EXTRACTED_AUDIO_PATH = "extracted_audio.wav"

# --- Database Configurations ---
SQLITE_DB_PATH = "transcriptions.db"
CHROMA_DB_PATH = "./chroma_storage"
CHROMA_COLLECTION_NAME = "media_transcripts"

# --- Audio Processing Configurations ---
AUDIO_SAMPLE_RATE = 16000

# --- File Type Configurations ---
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
SUPPORTED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg"}