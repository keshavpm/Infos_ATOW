# -*- coding: utf-8 -*-
"""
Orchestrator for the audio/video analysis pipeline.

This script coordinates the process of extracting audio, transcribing,
analyzing with an LLM, and storing the results.

It also provides functionality to search through stored transcripts.
Usage:
    python orchestrator.py --process /path/to/your/media.mp4
    python orchestrator.py --search "query about content"
"""
import argparse
import logging
import json
import os

import config
from audio_processor import extract_audio, convert_audio
from services import transcriber_service, analyzer_service, db_manager_service

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def process_media_pipeline(media_path: str) -> dict | None:
    """
    Runs the full analysis pipeline for a given video or audio file.
    Returns a dictionary with the analysis results, ready for an API response.
    """
    if not os.path.exists(media_path):
        logging.error(f"Media file not found: {media_path}")
        return {"error": f"Media file not found: {media_path}"}

    logging.info(f"Starting processing for media file: {media_path}")
    
    file_ext = os.path.splitext(media_path)[1].lower()
    audio_path_for_transcription = None

    try:
        if file_ext in config.SUPPORTED_VIDEO_EXTENSIONS:
            logging.info("Video file detected. Extracting audio...")
            audio_path_for_transcription = extract_audio(media_path, config.EXTRACTED_AUDIO_PATH, config.AUDIO_SAMPLE_RATE)
        elif file_ext in config.SUPPORTED_AUDIO_EXTENSIONS:
            logging.info("Audio file detected. Ensuring correct format for transcription...")
            audio_path_for_transcription = convert_audio(media_path, config.EXTRACTED_AUDIO_PATH, config.AUDIO_SAMPLE_RATE)
        else:
            error_msg = f"Unsupported file type: '{file_ext}'. Please provide a supported video or audio file."
            logging.error(error_msg)
            return {"error": error_msg}

        if not audio_path_for_transcription:
            error_msg = "Failed to prepare audio for transcription."
            logging.error(error_msg)
            return {"error": error_msg}

        transcript = transcriber_service.transcribe_audio(audio_path_for_transcription)
        if not transcript:
            return {"error": "Transcription failed, resulting in empty text."}
            
        analysis_json = analyzer_service.analyze_transcript(transcript)
        if "error" in analysis_json:
            return {"error": "LLM analysis failed.", "details": analysis_json}

        text_to_embed = f"Theme: {analysis_json.get('conversation_theme', '')}. Summary: {analysis_json.get('summary', '')}"
        embedding = analyzer_service.generate_embedding(text_to_embed)

        source_filename = os.path.basename(media_path)
        transcript_id = db_manager_service.store_analysis(source_filename, transcript, analysis_json, embedding)
        logging.info(f"Pipeline complete. Analysis stored with ID: {transcript_id}")
        
        return {
            "message": "Processing successful",
            "transcript_id": transcript_id,
            "source_filename": source_filename,
            "analysis": analysis_json
        }
    except Exception as e:
        logging.error(f"An unexpected error occurred during media processing: {e}", exc_info=True)
        return {"error": "An unexpected server error occurred."}


def search_pipeline(query_text: str) -> list[dict]:
    """
    Performs a semantic search and returns a list of matching transcript analyses.
    """
    logging.info(f"Starting search for query: '{query_text}'")
    query_embedding = analyzer_service.generate_embedding(query_text)
    search_results = db_manager_service.retrieve_vectors(query_embedding)

    results_for_api = []
    if search_results and search_results.get("ids") and search_results["ids"][0]:
        logging.info("Search results found:")
        for doc_id in search_results["ids"][0]:
            transcript_record = db_manager_service.get_transcript_by_id(int(doc_id))
            if transcript_record:
                results_for_api.append(transcript_record)
            else:
                logging.warning(f"  Transcript with ID {doc_id} not found in SQLite.")
    else:
        logging.info("No relevant transcripts found for the query.")
    
    return results_for_api

def main():
    parser = argparse.ArgumentParser(description="Process and analyze media files or search existing transcripts.")
    parser.add_argument("--process", type=str, help="Path to the video or audio file to process.")
    parser.add_argument("--search", type=str, help="Text query to search for in existing transcripts.")
    parser.add_argument("--list-all", action="store_true", help="List all processed transcripts.")
    args = parser.parse_args()

    if not all([transcriber_service, analyzer_service, db_manager_service]):
        logging.critical("One or more services failed to initialize. Exiting.")
        return

    if args.process:
        result = process_media_pipeline(args.process)
        print(json.dumps(result, indent=2))
    elif args.search:
        results = search_pipeline(args.search)
        print(json.dumps(results, indent=2))
    elif args.list_all:
        all_items = db_manager_service.get_all_transcripts_with_analysis()
        print(json.dumps(all_items, indent=2))
    else:
        parser.print_help()
        logging.warning("Please specify an action: --process, --search, or --list-all.")

if __name__ == "__main__":
    main()