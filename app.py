# app.py

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import pipeline
import nltk
import re
from typing import List, Dict

# --- 1. Initialization ---

app = FastAPI(title="Depth-Dial Summarizer API")

# Configure CORS (Cross-Origin Resource Sharing)
# This is CRITICAL. It allows your Chrome Extension (which runs from file:/// or chrome://) 
# to make requests to your external server domain.
origins = [
    "*",  # Allows all origins, safest for development/testing
    # In production, you might restrict this to your specific extension ID
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],  # Allows POST, GET, etc.
    allow_headers=["*"],
)

# Initialize NLP Model (Run once when the server starts)
# Using 'sshleifer/distilbart-cnn-12-6' for a lighter, faster model.
try:
    summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
except Exception as e:
    print(f"Error loading summarizer model: {e}")
    summarizer = None


# --- 2. Request Data Structure ---

class SummaryRequest(BaseModel):
    """Defines the expected input structure from the Chrome Extension."""
    text: str
    depth: int


# --- 3. Placeholder for Keyword Extraction (Requires full NLP libraries like spaCy/YAKE!) ---
# This is a simplified function. A real implementation would use advanced NLP.
def extract_keywords(text: str) -> List[Dict[str, str]]:
    """A placeholder to extract and define technical terms."""
    # Split text, find capitalized multi-word phrases as potential jargon
    phrases = re.findall(r'([A-Z][a-z]+(?: [A-Z][a-z]+)+)', text)
    
    keywords = []
    # Use a set to keep terms unique
    unique_phrases = set(phrases)
    
    for phrase in list(unique_phrases)[:5]: # Limit to 5 keywords
        keywords.append({
            "term": phrase.strip(),
            "definition": f"Definition placeholder for {phrase.strip()}."
            # In a real app, this would query Wikipedia or a dedicated dictionary.
        })
        
    return keywords


# --- 4. The Main API Endpoint ---

@app.post("/api/summarize")
def generate_summary(request: SummaryRequest):
    """Handles the summarization request based on depth level."""
    
    if not summarizer:
        return {"error": "NLP Model failed to load."}, 500

    # Define summary length based on the depth dial (1-3)
    if request.depth == 1:
        # Quick Abstract
        min_len, max_len = 20, 50
    elif request.depth == 2:
        # Key Points
        min_len, max_len = 50, 120
    else: # depth 3
        # Contextual Depth
        min_len, max_len = 100, 200

    try:
        # Generate the summary
        summary_result = summarizer(
            request.text, 
            max_length=max_len, 
            min_length=min_len, 
            do_sample=False  # Deterministic output
        )
        
        # Extract keywords from the original text
        keywords = extract_keywords(request.text)

        return {
            "summary": summary_result[0]['summary_text'],
            "keywords": keywords
        }

    except Exception as e:
        print(f"Summarization error: {e}")
        return {"error": f"Processing failed: {str(e)}"}, 500