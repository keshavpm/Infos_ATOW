# -*- coding: utf-8 -*-
"""
Manages data persistence with SQLite for metadata and ChromaDB for vectors.
"""
import sqlite3
import chromadb
import logging
import json
from datetime import datetime

class DatabaseManager:
    """Handles all database interactions."""

    def __init__(self, sqlite_path: str, chroma_path: str, collection_name: str):
        """Initializes database connections."""
        self.sqlite_path = sqlite_path
        self.chroma_client = chromadb.PersistentClient(path=chroma_path)
        self.collection = self.chroma_client.get_or_create_collection(name=collection_name)
        self._init_sqlite()

    def _init_sqlite(self):
        """Initializes the SQLite database and table if they don't exist."""
        conn = sqlite3.connect(self.sqlite_path)
        cursor = conn.cursor()
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS transcripts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_filename TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            transcript TEXT,
            analysis JSON
        )
        """)
        conn.commit()
        conn.close()

    def store_analysis(self, source_filename: str, transcript: str, analysis: dict, embedding: list[float]) -> int:
        """
        Stores the transcript, analysis, and vector embedding in the databases.
        """
        conn = sqlite3.connect(self.sqlite_path)
        cursor = conn.cursor()
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        analysis_json_string = json.dumps(analysis)

        cursor.execute(
            "INSERT INTO transcripts (source_filename, timestamp, transcript, analysis) VALUES (?, ?, ?, ?)",
            (source_filename, timestamp, transcript, analysis_json_string)
        )
        transcript_id = cursor.lastrowid
        conn.commit()
        conn.close()
        logging.info(f"Stored transcript metadata in SQLite with ID: {transcript_id}")

        document_for_chroma = analysis.get("summary", transcript)
        self.collection.add(
            ids=[str(transcript_id)],
            embeddings=[embedding],
            documents=[document_for_chroma],
            metadatas=[{"source": source_filename, "timestamp": timestamp}]
        )
        logging.info(f"Stored vector in ChromaDB with ID: {transcript_id}")
        return transcript_id

    def get_transcript_by_id(self, transcript_id: int) -> dict | None:
        """
        Retrieves a full transcript record from SQLite by its ID.
        """
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM transcripts WHERE id = ?", (transcript_id,))
        row = cursor.fetchone()
        conn.close()

        if not row:
            return None

        result = dict(row)
        if result.get('analysis'):
            result['analysis'] = json.loads(result['analysis'])
        return result

    def get_all_transcripts_with_analysis(self) -> list[dict]:
        """
        Retrieves a list of all processed transcripts with their analysis.
        """
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT id, source_filename, timestamp, analysis FROM transcripts ORDER BY timestamp DESC")
        rows = cursor.fetchall()
        conn.close()

        results = []
        for row in rows:
            record = dict(row)
            if record.get('analysis'):
                record['analysis'] = json.loads(record['analysis'])
            results.append(record)
        return results

    def retrieve_vectors(self, query_embedding: list[float], top_k: int = 5) -> dict:
        """
        Performs a similarity search in ChromaDB using a query embedding.
        """
        logging.info(f"Retrieving top {top_k} vectors from ChromaDB...")
        results = self.collection.query(query_embeddings=[query_embedding], n_results=top_k)
        logging.info(f"ChromaDB search complete. Found {len(results.get('ids', [])[0]) if results.get('ids') else 0} results.")
        return results