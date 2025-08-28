# -*- coding: utf-8 -*-
"""
Handles audio extraction from video files using moviepy.
"""
import os
from moviepy import *
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def extract_audio(video_path: str, output_audio_path: str, sample_rate: int) -> str:
    """
    Extracts audio from a video file, resamples it, and saves it as a WAV file.

    Args:
        video_path (str): Path to the input video file.
        output_audio_path (str): Path to save the extracted WAV audio file.
        sample_rate (int): The sample rate for the output audio (e.g., 16000 for Whisper).

    Returns:
        str: The path to the created audio file.
    """
    logging.info(f"Extracting audio from '{video_path}'...")
    with VideoFileClip(video_path) as video:
        audio = video.audio
        audio.write_audiofile(output_audio_path, fps=sample_rate, nbytes=2, codec='pcm_s16le')
    logging.info(f"Audio extracted and saved to '{output_audio_path}'")
    return output_audio_path

def convert_audio(audio_path: str, output_audio_path: str, sample_rate: int) -> str:
    """
    Converts an audio file to a specific sample rate and WAV format.

    This is useful for standardizing various audio formats (mp3, m4a, etc.)
    into the format required by the transcription model.

    Args:
        audio_path (str): Path to the input audio file.
        output_audio_path (str): Path to save the converted WAV audio file.
        sample_rate (int): The target sample rate.

    Returns:
        str: The path to the created audio file.
    """
    logging.info(f"Converting audio file '{audio_path}' to standardized WAV format...")
    audio_clip = AudioFileClip(audio_path)
    audio_clip.write_audiofile(output_audio_path, fps=sample_rate, nbytes=2, codec='pcm_s16le')
    logging.info(f"Audio converted and saved to '{output_audio_path}'")
    return output_audio_path