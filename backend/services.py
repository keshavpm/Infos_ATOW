# -*- coding: utf-8 -*-
"""
Initializes and provides singleton instances of all application services.
This ensures that expensive resources like ML models are loaded only once.
"""
import logging
import config
from transcriber import Transcriber
from llm_analyzer import LLMAnalyzer
from database_manager import DatabaseManager

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

logging.info("Initializing application services...")

try:
    transcriber_service = Transcriber(model_name=config.WHISPER_MODEL)
    analyzer_service = LLMAnalyzer(
        llm_model=config.LLM_ANALYSIS_MODEL,
        embedding_model=config.EMBEDDING_MODEL,
        base_url=config.OLLAMA_BASE_URL
    )
    db_manager_service = DatabaseManager(
        sqlite_path=config.SQLITE_DB_PATH,
        chroma_path=config.CHROMA_DB_PATH,
        collection_name=config.CHROMA_COLLECTION_NAME
    )
    logging.info("All services initialized successfully.")
except Exception as e:
    logging.critical(f"Failed to initialize services: {e}", exc_info=True)
    # In a production app, you might want to exit or handle this more gracefully.
    transcriber_service = analyzer_service = db_manager_service = None