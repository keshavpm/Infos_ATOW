# -*- coding: utf-8 -*-
"""
FastAPI application to expose the meeting analysis pipeline.

This API provides endpoints for uploading media files for processing,
listing all processed analyses, retrieving specific details, and searching.
"""
import os
import shutil
import logging
from fastapi import FastAPI, File, UploadFile, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware

# Import the API-ready functions and services
from orchestrator import process_media_pipeline, search_pipeline
from services import db_manager_service, analyzer_service, transcriber_service

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

app = FastAPI(
    title="Meeting Insights API",
    description="API for processing and analyzing audio/video meeting recordings.",
    version="1.0.0",
)

# Configure CORS to allow the React frontend to communicate with the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # The default address for React dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

TEMP_UPLOAD_DIR = "temp_uploads"
os.makedirs(TEMP_UPLOAD_DIR, exist_ok=True)

@app.on_event("startup")
async def startup_event():
    """Check if services are available on startup."""
    if not all([transcriber_service, analyzer_service, db_manager_service]):
        logging.critical("One or more services failed to initialize. API cannot start.")
        # In a real-world scenario, you might want the app to exit.
        # For now, we'll log a critical error.
        raise RuntimeError("Core services could not be initialized.")

@app.post("/process/", summary="Upload and process a media file", status_code=status.HTTP_202_ACCEPTED)
async def process_file_endpoint(file: UploadFile = File(...)):
    """
    Accepts an audio or video file, processes it through the full pipeline,
    and returns the analysis. This is a long-running task.
    """
    temp_file_path = os.path.join(TEMP_UPLOAD_DIR, file.filename)
    try:
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        logging.info(f"File '{file.filename}' uploaded. Starting processing.")
        result = process_media_pipeline(temp_file_path)

        if result and "error" in result:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=result)

        return result
    except Exception as e:
        logging.error(f"An error occurred during file processing: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="An internal server error occurred during processing.")
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

@app.get("/transcripts/", summary="Get all processed transcripts")
async def get_all_transcripts_endpoint():
    """Retrieves a list of all processed media files with their high-level analysis."""
    try:
        return db_manager_service.get_all_transcripts_with_analysis()
    except Exception as e:
        logging.error(f"Error retrieving all transcripts: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to retrieve transcripts.")

@app.get("/transcripts/{transcript_id}", summary="Get details of a single transcript")
async def get_transcript_details_endpoint(transcript_id: int):
    """Retrieves the full details for a single processed file."""
    transcript = db_manager_service.get_transcript_by_id(transcript_id)
    if transcript is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Transcript not found.")
    return transcript

@app.get("/search/", summary="Search transcripts")
async def search_transcripts_endpoint(q: str = Query(..., min_length=3, description="Search query text")):
    """Performs a semantic search across all transcripts."""
    return search_pipeline(q)