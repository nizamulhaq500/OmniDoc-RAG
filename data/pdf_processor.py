"""PDF rasterization and image preprocessing for OmniDoc-RAG.

Renders PDF pages to RGB images using PyMuPDF, resizes isotropically onto a
white canvas of size (width, height), and converts images to normalized PyTorch
float tensors of shape (3, H, W).
"""

import io
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pymupdf
import torch
from PIL import Image


class PDFProcessor:
    """Renders PDF pages and preprocesses document images into model tensors."""

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        default_dpi: int = 150,
        target_size: Tuple[int, int] = (1024, 1024),
        normalize: bool = True,
    ):
        """
        Args:
            default_dpi: Default rendering DPI for PDF pages.
            target_size: Output canvas size as (width, height), matching PIL.
            normalize: Whether to apply ImageNet channel normalization.
        """
        self.default_dpi = default_dpi
        self.target_size = target_size
        self.normalize = normalize

        self._mean_tensor = torch.tensor(self.IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        self._std_tensor = torch.tensor(self.IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)

    def render_pdf_page(
        self,
        pdf_source: Union[str, bytes, io.BytesIO],
        page_idx: int = 0,
        dpi: Optional[int] = None,
    ) -> Image.Image:
        """Render a 0-indexed PDF page to an RGB PIL Image."""
        target_dpi = dpi if dpi is not None else self.default_dpi
        zoom = target_dpi / 72.0

        if isinstance(pdf_source, (bytes, io.BytesIO)):
            raw_bytes = pdf_source.getvalue() if isinstance(pdf_source, io.BytesIO) else pdf_source
            doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
        else:
            doc = pymupdf.open(pdf_source)

        try:
            if page_idx < 0 or page_idx >= len(doc):
                raise IndexError(
                    f"Page index {page_idx} out of range for PDF with {len(doc)} pages."
                )
            page = doc[page_idx]
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
            return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        finally:
            doc.close()

    def preprocess_image(
        self,
        image: Image.Image,
        target_size: Optional[Tuple[int, int]] = None,
        pad_value: int = 255,
        center: bool = False,
    ) -> Tuple[Image.Image, Dict[str, Any]]:
        """Isotropically resize an image and pad onto a (width, height) canvas."""
        if image.mode != "RGB":
            image = image.convert("RGB")

        target_w, target_h = target_size or self.target_size
        orig_w, orig_h = image.size
        if orig_w <= 0 or orig_h <= 0:
            raise ValueError(f"Invalid image dimensions: ({orig_w}, {orig_h})")

        scale = min(target_w / orig_w, target_h / orig_h)
        new_w = max(1, int(orig_w * scale))
        new_h = max(1, int(orig_h * scale))

        resized_img = image.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (target_w, target_h), (pad_value, pad_value, pad_value))

        if center:
            offset_x = (target_w - new_w) // 2
            offset_y = (target_h - new_h) // 2
        else:
            offset_x = 0
            offset_y = 0

        canvas.paste(resized_img, (offset_x, offset_y))

        meta = {
            "orig_size": (orig_w, orig_h),
            "scaled_size": (new_w, new_h),
            "scale": scale,
            "offset": (offset_x, offset_y),
            "target_size": (target_w, target_h),
        }
        return canvas, meta

    def image_to_tensor(
        self,
        image: Image.Image,
        normalize: Optional[bool] = None,
    ) -> torch.Tensor:
        """Convert an RGB PIL Image to a float32 tensor of shape (3, H, W)."""
        if image.mode != "RGB":
            image = image.convert("RGB")

        should_norm = self.normalize if normalize is None else normalize
        arr = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr.copy()).permute(2, 0, 1)

        if should_norm:
            tensor = (tensor - self._mean_tensor) / self._std_tensor

        return tensor

    def process_pdf(
        self,
        pdf_source: Union[str, bytes, io.BytesIO],
        page_idx: int = 0,
        dpi: Optional[int] = None,
        target_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Render a PDF page, pad onto target_size, and return (tensor, metadata)."""
        rendered_img = self.render_pdf_page(pdf_source, page_idx=page_idx, dpi=dpi)
        padded_img, meta = self.preprocess_image(rendered_img, target_size=target_size)
        tensor = self.image_to_tensor(padded_img)
        return tensor, meta
