"""Offline smoke test of the BLIP / CLIP adapter code (no internet needed).

Downloading the real BLIP/CLIP weights needs access to huggingface.co. This
script instead builds *tiny, randomly initialised* BLIP and CLIP models plus
minimal tokenizers, saves them locally, and runs them through the exact
`BlipCaptioner`, `ClipTagger` and `VLMFrameAnalyzer` code used by
`dsa video`. Captions from random weights are gibberish. The point is to prove
that the transformers API calls (processor -> generate -> decode, CLIP
logits) and the integration with the pipeline work end-to-end.

Usage:  python scripts/vlm_offline_smoke.py          (needs requirements-vlm.txt)
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def build_tiny_blip(path: Path) -> None:
    from transformers import BertTokenizer, BlipConfig, BlipForConditionalGeneration, BlipImageProcessor, BlipProcessor

    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "drone", "security", "camera", "photo", "of",
             "truck", "person", "gate", "blue", "car", "near", "the", "fence", "[DEC]"]
    (path / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    tok = BertTokenizer(str(path / "vocab.txt"), bos_token="[DEC]")
    small = dict(hidden_size=32, intermediate_size=64, num_attention_heads=2, num_hidden_layers=1)
    cfg = BlipConfig(text_config=dict(vocab_size=len(words), max_position_embeddings=64, bos_token_id=19,
                                      pad_token_id=0, sep_token_id=3, **small),
                     vision_config=dict(image_size=64, patch_size=16, **small), projection_dim=32)
    BlipForConditionalGeneration(cfg).save_pretrained(path)
    BlipProcessor(BlipImageProcessor(size={"height": 64, "width": 64}), tok).save_pretrained(path)


def build_tiny_clip(path: Path) -> None:
    from transformers import CLIPConfig, CLIPImageProcessor, CLIPModel, CLIPProcessor, CLIPTokenizer

    chars = list("abcdefghijklmnopqrstuvwxyz")
    vocab = {"<|startoftext|>": 0, "<|endoftext|>": 1}
    for ch in chars:
        vocab[ch] = len(vocab)
        vocab[ch + "</w>"] = len(vocab)
    (path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    tok = CLIPTokenizer(str(path / "vocab.json"), str(path / "merges.txt"))
    small = dict(hidden_size=32, intermediate_size=64, num_attention_heads=2, num_hidden_layers=1)
    cfg = CLIPConfig(text_config=dict(vocab_size=len(vocab), max_position_embeddings=77, **small),
                     vision_config=dict(image_size=64, patch_size=16, **small), projection_dim=32)
    CLIPModel(cfg).save_pretrained(path)
    CLIPProcessor(CLIPImageProcessor(size={"shortest_edge": 64}, crop_size={"height": 64, "width": 64}),
                  tok).save_pretrained(path)


def main() -> int:
    from dsa.perception.text_parser import TextFrameAnalyzer
    from dsa.perception.vlm import BlipCaptioner, ClipTagger, VLMFrameAnalyzer
    from dsa.property import PropertyMap

    with tempfile.TemporaryDirectory() as tmp:
        blip_dir, clip_dir = Path(tmp) / "blip", Path(tmp) / "clip"
        blip_dir.mkdir()
        clip_dir.mkdir()
        build_tiny_blip(blip_dir)
        build_tiny_clip(clip_dir)

        image = (np.random.default_rng(0).random((120, 160, 3)) * 255).astype(np.uint8)
        captioner = BlipCaptioner(str(blip_dir), device="cpu", max_new_tokens=8)
        caption = captioner.caption(image)
        print(f"BLIP caption (random weights): {caption!r}")
        assert isinstance(caption, str)

        tagger = ClipTagger(str(clip_dir), device="cpu")
        tags = tagger.tags(image, top_k=3, min_prob=0.0)
        print(f"CLIP tags (random weights): {tags}")
        assert len(tags) == 3 and all(0.0 <= p <= 1.0 for _, p in tags)

        analyzer = VLMFrameAnalyzer(captioner, TextFrameAnalyzer(PropertyMap.load(ROOT / "config/property.yaml")),
                                    tagger)
        described = analyzer.describe(image)
        print(f"Combined description: {described!r}")
        assert isinstance(described, str)
    print("VLM adapter smoke test: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
