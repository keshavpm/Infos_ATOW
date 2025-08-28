# -*- coding: utf-8 -*-
"""
Handles speech-to-text conversion using OpenAI's Whisper model.
"""
import os
import whisper
import logging

class Transcriber:
    """A class to handle audio transcription using a pre-loaded Whisper model."""

    def __init__(self, model_name: str):
        """
        Initializes the Transcriber and loads the specified Whisper model.

        Args:
            model_name (str): The name of the Whisper model to load.
        """
        logging.info(f"Loading Whisper model: '{model_name}'...")
        self.model = whisper.load_model(model_name)
        logging.info("Whisper model loaded successfully.")

    def transcribe_audio(self, audio_path: str) -> str:
        """Transcribes the given audio file."""
        logging.info(f"Transcribing audio file: '{audio_path}'...")
        if not os.path.isfile(audio_path):
            cwd = os.getcwd()
            error_msg = f"Audio file not found at path: {audio_path}. Current working directory: {cwd}"
            logging.error(error_msg)
            raise FileNotFoundError(error_msg)
        result = self.model.transcribe(audio_path)
        logging.info("Transcription complete.")
        return result.get("text", "")