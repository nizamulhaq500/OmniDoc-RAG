"""Dataset and dynamic collate utilities for document image-query pairs."""

import hashlib
import io
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset

from .pdf_processor import PDFProcessor

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


def _deterministic_token_id(word: str, vocab_start: int = 1000, vocab_end: int = 30000) -> int:
    """Map a word deterministically to an integer token ID across Python runs."""
    digest = hashlib.blake2b(word.encode("utf-8"), digest_size=4).digest()
    value = int.from_bytes(digest, byteorder="big")
    return vocab_start + (value % (vocab_end - vocab_start))


class DocVQADataset(Dataset):
    """PyTorch Dataset wrapping document images/PDFs paired with query strings."""

    def __init__(
        self,
        samples: List[Dict[str, Any]],
        processor: Optional[PDFProcessor] = None,
        target_size: Tuple[int, int] = (1024, 1024),
        dpi: int = 150,
    ):
        """
        Args:
            samples: List of dicts with keys 'image', and optional 'question'/'query',
                'answers'/'answer', 'doc_id'/'id', and 'page_idx'.
            processor: Optional PDFProcessor instance.
            target_size: Target canvas size as (width, height).
            dpi: Rendering DPI when image source is a PDF.
        """
        self.samples = samples
        self.processor = processor or PDFProcessor(default_dpi=dpi, target_size=target_size)
        self.target_size = target_size
        self.dpi = dpi

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.samples[idx]
        image_source = item["image"]

        raw_query = item.get("question", item.get("query", "What is shown in this document?"))
        if isinstance(raw_query, dict):
            question = str(raw_query.get("en", next(iter(raw_query.values()), "")))
        elif isinstance(raw_query, (list, tuple)):
            question = str(raw_query[0]) if len(raw_query) > 0 else ""
        else:
            question = str(raw_query)

        answers = item.get("answers", item.get("answer", []))
        doc_id = str(item.get("doc_id", item.get("docId", item.get("id", str(idx)))))

        if isinstance(image_source, Image.Image):
            padded_img, _ = self.processor.preprocess_image(image_source, target_size=self.target_size)
            image_tensor = self.processor.image_to_tensor(padded_img)
        elif isinstance(image_source, str):
            if image_source.lower().endswith(IMAGE_EXTENSIONS):
                with Image.open(image_source) as raw_img:
                    padded_img, _ = self.processor.preprocess_image(
                        raw_img.convert("RGB"), target_size=self.target_size
                    )
                image_tensor = self.processor.image_to_tensor(padded_img)
            else:
                page_idx = item.get("page_idx", 0)
                image_tensor, _ = self.processor.process_pdf(
                    image_source, page_idx=page_idx, dpi=self.dpi, target_size=self.target_size
                )
        elif isinstance(image_source, bytes):
            if image_source.startswith(b"%PDF-"):
                page_idx = item.get("page_idx", 0)
                image_tensor, _ = self.processor.process_pdf(
                    image_source, page_idx=page_idx, dpi=self.dpi, target_size=self.target_size
                )
            else:
                with Image.open(io.BytesIO(image_source)) as raw_img:
                    padded_img, _ = self.processor.preprocess_image(
                        raw_img.convert("RGB"), target_size=self.target_size
                    )
                image_tensor = self.processor.image_to_tensor(padded_img)
        elif isinstance(image_source, torch.Tensor):
            image_tensor = image_source
        else:
            raise ValueError(f"Unsupported image source type: {type(image_source)}")

        return {
            "image": image_tensor,
            "question": question,
            "answers": answers,
            "doc_id": doc_id,
        }


class OmniDocCollate:
    """Collate function that stacks images and pads/tokenizes query strings."""

    def __init__(
        self,
        tokenizer: Optional[Any] = None,
        max_query_len: int = 64,
    ):
        if max_query_len < 2:
            raise ValueError(f"max_query_len must be >= 2, got {max_query_len}")
        self.tokenizer = tokenizer
        self.max_query_len = max_query_len

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        images = torch.stack([item["image"] for item in batch], dim=0)
        questions = [item["question"] for item in batch]
        answers = [item["answers"] for item in batch]
        doc_ids = [item["doc_id"] for item in batch]

        if self.tokenizer is not None:
            encoded = self.tokenizer(
                questions,
                padding=True,
                truncation=True,
                max_length=self.max_query_len,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"]
            attention_mask = encoded["attention_mask"]
        else:
            # Deterministic word-hash fallback for unit tests without a HF tokenizer
            max_words = max((len(q.split()) for q in questions), default=0)
            max_len = min(self.max_query_len, max_words + 2)
            b_size = len(questions)
            input_ids = torch.zeros((b_size, max_len), dtype=torch.long)
            attention_mask = torch.zeros((b_size, max_len), dtype=torch.float32)

            for i, q in enumerate(questions):
                tokens = [_deterministic_token_id(w.lower()) for w in q.split()][: max_len - 1]
                input_ids[i, 0] = 101  # [CLS]
                if tokens:
                    input_ids[i, 1 : len(tokens) + 1] = torch.tensor(tokens, dtype=torch.long)
                attention_mask[i, : len(tokens) + 1] = 1.0

        return {
            "images": images,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "questions": questions,
            "answers": answers,
            "doc_ids": doc_ids,
        }
