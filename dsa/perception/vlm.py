"""Vision-language models for real video frames (optional extra).

Design: the VLM's only job is to turn pixels into *text*. That text then
goes through exactly the same analyzer used for simulated frames, so the
tracker, alert rules, index and agent are identical for simulated and real
video. Two complementary models are supported:

* **BLIP** (`Salesforce/blip-image-captioning-base`) - generative captioner.
  Produces open-ended sentences ("a blue pickup truck parked in front of a
  garage"), which is what the frame log and the search index need.
* **CLIP** (`openai/clip-vit-base-patch32`) - zero-shot classifier. It cannot
  write captions, but it scores a frame against a fixed list of
  security-relevant prompts ("a person climbing a fence") and is good at
  confirming whether a specific class is present. Its top tags are appended
  to the BLIP caption so rare-but-important classes are not missed.

Heavy imports (torch, transformers, PIL) happen lazily inside the classes so
the rest of the project works without them.
"""

from __future__ import annotations

import logging
from typing import Optional, Protocol

from ..models import Detection, Frame
from .base import FrameAnalyzer

log = logging.getLogger(__name__)

SECURITY_PROMPTS = [
    "a person standing near a gate",
    "a person climbing a fence",
    "a person walking",
    "a pickup truck",
    "a car",
    "a van",
    "a motorcycle",
    "smoke or fire",
    "a dog",
    "an empty driveway",
]


class Captioner(Protocol):
    def caption(self, image) -> str:  # image: numpy BGR array (OpenCV)
        ...


class BlipCaptioner:
    """Image captioning with BLIP via Hugging Face transformers."""

    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-base", device: Optional[str] = None,
                 prompt: str = "a drone security camera photo of", max_new_tokens: int = 30):
        try:
            import torch
            from transformers import BlipForConditionalGeneration, BlipProcessor
        except ImportError as exc:  # pragma: no cover - depends on optional extras
            raise RuntimeError("BLIP needs extra packages: pip install -r requirements-vlm.txt") from exc
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name).to(self.device).eval()
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens

    def caption(self, image) -> str:
        pil = _to_pil(image)
        inputs = self.processor(images=pil, text=self.prompt, return_tensors="pt").to(self.device)
        with self._torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        text = self.processor.decode(out[0], skip_special_tokens=True).strip()
        # BLIP echoes the conditioning prompt; strip it for a clean caption.
        if text.lower().startswith(self.prompt.lower()):
            text = text[len(self.prompt):].strip()
        return text


class ClipTagger:
    """Zero-shot scoring of a frame against security-relevant prompts with CLIP."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", prompts: Optional[list[str]] = None,
                 device: Optional[str] = None):
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("CLIP needs extra packages: pip install -r requirements-vlm.txt") from exc
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.prompts = prompts or SECURITY_PROMPTS

    def tags(self, image, top_k: int = 2, min_prob: float = 0.25) -> list[tuple[str, float]]:
        inputs = self.processor(text=self.prompts, images=_to_pil(image), return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self._torch.no_grad():
            probs = self.model(**inputs).logits_per_image.softmax(dim=-1)[0].tolist()
        ranked = sorted(zip(self.prompts, probs), key=lambda p: -p[1])[:top_k]
        return [(p, round(s, 3)) for p, s in ranked if s >= min_prob]


class VLMFrameAnalyzer(FrameAnalyzer):
    """Caption the frame image with a VLM, then parse the caption into detections."""

    name = "vlm"

    def __init__(self, captioner: Captioner, text_analyzer: FrameAnalyzer, tagger: Optional[ClipTagger] = None,
                 image_loader=None):
        self.captioner = captioner
        self.text_analyzer = text_analyzer
        self.tagger = tagger
        self._load = image_loader or _load_image

    def describe(self, image) -> str:
        caption = self.captioner.caption(image)
        if self.tagger is not None:
            tags = [t for t, _ in self.tagger.tags(image)]
            extra = [t for t in tags if t not in caption]
            if extra:
                caption = f"{caption}; {'; '.join(extra)}"
        return caption

    def analyze(self, frame: Frame, telemetry_zone: Optional[str] = None) -> list[Detection]:
        if frame.image_path:
            frame = frame.model_copy(update={"description": self.describe(self._load(frame.image_path))})
        return self.text_analyzer.analyze(frame, telemetry_zone)


def _load_image(path: str):
    import cv2

    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def _to_pil(image):
    from PIL import Image

    if isinstance(image, Image.Image):
        return image.convert("RGB")
    import cv2

    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
