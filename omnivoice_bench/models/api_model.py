"""API-based model wrappers (Gemini, GPT-4o, etc.)."""

import base64
import json
import logging
import os
import time
from typing import Optional, Dict, Any

import requests

from omnivoice_bench.core.dataset import AudioSample
from omnivoice_bench.core.registry import MODEL_REGISTRY
from omnivoice_bench.models.base import BaseModel
from omnivoice_bench.utils.prompt_templates import build_prompt

logger = logging.getLogger(__name__)


def _encode_audio_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


@MODEL_REGISTRY.register("gemini_audio")
class GeminiAudioModel(BaseModel):
    """Google Gemini API wrapper with audio support."""

    API_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        model_name: str = "gemini-1.5-pro",
        api_key: Optional[str] = None,
        max_retries: int = 3,
        **kwargs,
    ):
        super().__init__(f"gemini_{model_name}", **kwargs)
        self.model_id = model_name
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY not set")
        self.max_retries = max_retries

    def generate(self, sample: AudioSample, audio_mode: str = "audio", **kwargs) -> str:
        prompt = build_prompt(
            question=sample.question,
            choices=sample.choices if sample.is_multichoice else None,
            mode=audio_mode,
        )

        parts = []
        if audio_mode != "none":
            audio_b64 = _encode_audio_base64(sample.audio_path)
            parts.append({
                "inline_data": {
                    "mime_type": "audio/wav",
                    "data": audio_b64,
                }
            })
        parts.append({"text": prompt})

        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 256,
            },
        }

        url = f"{self.API_URL}/{self.model_id}:generateContent?key={self.api_key}"

        for attempt in range(self.max_retries):
            try:
                resp = requests.post(url, json=payload, timeout=60)
                resp.raise_for_status()
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                return text.strip()
            except (requests.HTTPError, KeyError) as e:
                logger.warning(f"Gemini API error (attempt {attempt+1}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)

        return ""


@MODEL_REGISTRY.register("openai_audio")
class OpenAIAudioModel(BaseModel):
    """OpenAI GPT-4o API wrapper with audio."""

    def __init__(
        self,
        model_name: str = "gpt-4o-audio-preview",
        api_key: Optional[str] = None,
        max_retries: int = 3,
        **kwargs,
    ):
        super().__init__(f"openai_{model_name}", **kwargs)
        self.model_id = model_name
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not set")
        self.max_retries = max_retries

    def generate(self, sample: AudioSample, audio_mode: str = "audio", **kwargs) -> str:
        prompt = build_prompt(
            question=sample.question,
            choices=sample.choices if sample.is_multichoice else None,
            mode=audio_mode,
        )

        messages = []
        content = []

        if audio_mode != "none":
            audio_b64 = _encode_audio_base64(sample.audio_path)
            content.append({
                "type": "input_audio",
                "input_audio": {
                    "data": audio_b64,
                    "format": "wav",
                },
            })

        content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": content})

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_id,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 256,
        }

        for attempt in range(self.max_retries):
            try:
                resp = requests.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=60,
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()
            except Exception as e:
                logger.warning(f"OpenAI API error (attempt {attempt+1}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)

        return ""
