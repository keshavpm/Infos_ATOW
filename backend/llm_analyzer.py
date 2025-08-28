# -*- coding: utf-8 -*-
"""
Handles interaction with the LLM via Ollama for analysis and embedding.
"""
import json
import logging
from langchain_ollama import OllamaLLM, OllamaEmbeddings

class LLMAnalyzer:
    """A class to analyze text and generate embeddings using Ollama."""

    def __init__(self, llm_model: str, embedding_model: str, base_url: str):
        """Initializes the LLM and embedding clients."""
        self.llm = OllamaLLM(model=llm_model, temperature=0.2, base_url=base_url)
        self.embedder = OllamaEmbeddings(model=embedding_model, base_url=base_url)

    def analyze_transcript(self, transcript: str) -> dict:
        """
        Analyzes a transcript to extract structured information.

        Args:
            transcript (str): The raw text transcript.

        Returns:
            dict: A dictionary containing the analysis.
        """
        logging.info("Analyzing transcript with LLM...")
        prompt = f"""You are an expert meeting analyst. Given the raw transcript below, analyze it and return a structured JSON object with the following fields:

1.  **summary**: A comprehensive summary of the conversation, highlighting key takeaways.
2.  **conversation_theme**: The main theme or topic discussed (e.g., "Quarterly Sales Review", "Project Phoenix Kick-off").
3.  **sentiment**: The overall sentiment of the conversation (e.g., Positive, Negative, Neutral).
4.  **action_items**: A list of clear, actionable tasks or follow-ups mentioned during the conversation. Each item should be a concise string.
5.  **questions_list**: A list of key questions asked during the conversation.
6.  **conversation_entities**: A list of named entities (people, organizations, places, etc.).
7.  **audio_language**: The language spoken in the audio.

Transcript:
{transcript}

Strictly return only the JSON object, without any explanations or markdown code fences. If a field has no value, return an empty list or string.
"""
        response_text = self.llm.invoke(prompt)
        try:
            # Clean up potential markdown fences just in case
            cleaned_response = response_text.strip().replace("```json", "").replace("```", "")
            analysis = json.loads(cleaned_response)
            logging.info("LLM analysis parsed successfully.")
            return analysis
        except json.JSONDecodeError as e:
            logging.error(f"Failed to parse LLM response as JSON: {e}")
            logging.error(f"Raw LLM response: {response_text}")
            return {"error": "Failed to parse JSON", "raw_response": response_text}

    def generate_embedding(self, text: str) -> list[float]:
        """
        Generates a vector embedding for the given text.

        Args:
            text (str): The text to embed.

        Returns:
            list[float]: The vector embedding.
        """
        logging.info("Generating embedding for text...")
        embedding = self.embedder.embed_query(text)
        logging.info("Embedding generated successfully.")
        return embedding