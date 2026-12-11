"""Tests never call Gemini: the AI layer runs System 1 only (a fake Gemini client is used where needed)."""
import os

os.environ["GEMINI_API_KEY"] = "off"
