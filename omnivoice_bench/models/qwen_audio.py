"""Qwen-Audio model wrapper for evaluation."""

import logging
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor

from omnivoice_bench.core.dataset import AudioSample
from omnivoice_bench.core.registry import MODEL_REGISTRY
from omnivoice_bench.models.base import BaseModel
from omnivoice_bench.utils.prompt_templates import build_prompt, get_system_prompt

logger = logging.getLogger(__name__)


@MODEL_REGISTRY.register("qwen_audio")
class QwenAudioModel(BaseModel):
    """Wrapper for Qwen-Audio / Qwen2-Audio models."""

    def __init__(
        self,
        model_path: str = "Qwen/Qwen2-Audio-7B-Instruct",
        device: str = "auto",
        torch_dtype: str = "auto",
        max_new_tokens: int = 256,
        **kwargs,
    ):
        super().__init__("qwen_audio", **kwargs)
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens

        logger.info(f"Loading Qwen-Audio from {model_path}")
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map=device,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
        )
        self.model.eval()
        logger.info("Qwen-Audio loaded")

    @torch.no_grad()
    def generate(self, sample: AudioSample, audio_mode: str = "audio", **kwargs) -> str:
        prompt = build_prompt(
            question=sample.question,
            choices=sample.choices if sample.is_multichoice else None,
            mode=audio_mode,
        )

        if audio_mode == "none":
            # text only - no audio input
            messages = [
                {"role": "system", "content": get_system_prompt("qwen_audio")},
                {"role": "user", "content": [{"type": "text", "text": prompt}]},
            ]
        else:
            messages = [
                {"role": "system", "content": get_system_prompt("qwen_audio")},
                {"role": "user", "content": [
                    {"type": "audio", "audio_url": sample.audio_path},
                    {"type": "text", "text": prompt},
                ]},
            ]

        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

        if audio_mode != "none":
            audios = [sample.audio_path]
            inputs = self.processor(text=text, audios=audios, return_tensors="pt", padding=True)
        else:
            inputs = self.processor(text=text, return_tensors="pt", padding=True)

        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )

        # decode only newly generated tokens
        gen_ids = output_ids[:, inputs["input_ids"].shape[1]:]
        response = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        return response.strip()
