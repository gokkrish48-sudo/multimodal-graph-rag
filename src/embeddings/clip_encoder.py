"""
CLIP-based image encoder for multimodal retrieval.
Encodes images and text into a shared embedding space for cross-modal similarity.
"""

import torch
import numpy as np
from pathlib import Path
from typing import List, Union
from PIL import Image
import open_clip
import logging

logger = logging.getLogger(__name__)


class CLIPEncoder:
    """
    Encodes images and text using CLIP ViT-L/14.
    Supports batch encoding with GPU acceleration.
    """

    def __init__(
        self,
        model_name: str = "ViT-L-14",
        pretrained: str = "openai",
        device: str = None,
        batch_size: int = 32,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size

        logger.info(f"Loading CLIP model {model_name} on {self.device}")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model = self.model.to(self.device).eval()
        self.embedding_dim = 768  # ViT-L/14 output dim

    @torch.no_grad()
    def encode_images(self, images: List[Union[str, Path, Image.Image]]) -> np.ndarray:
        """
        Encode a list of images into CLIP embeddings.

        Args:
            images: List of image paths or PIL Images

        Returns:
            np.ndarray of shape (N, 768), L2-normalized
        """
        embeddings = []

        for i in range(0, len(images), self.batch_size):
            batch = images[i : i + self.batch_size]
            pil_images = []

            for img in batch:
                if isinstance(img, (str, Path)):
                    pil_images.append(Image.open(img).convert("RGB"))
                else:
                    pil_images.append(img.convert("RGB"))

            tensors = torch.stack([self.preprocess(img) for img in pil_images])
            tensors = tensors.to(self.device)

            feats = self.model.encode_image(tensors)
            feats = feats / feats.norm(dim=-1, keepdim=True)  # L2 normalize
            embeddings.append(feats.cpu().numpy())

        return np.vstack(embeddings)

    @torch.no_grad()
    def encode_texts(self, texts: List[str]) -> np.ndarray:
        """
        Encode a list of text strings into CLIP embeddings.

        Args:
            texts: List of strings

        Returns:
            np.ndarray of shape (N, 768), L2-normalized
        """
        embeddings = []

        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            tokens = self.tokenizer(batch).to(self.device)

            feats = self.model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            embeddings.append(feats.cpu().numpy())

        return np.vstack(embeddings)

    def cross_modal_similarity(
        self, query_text: str, image_embeddings: np.ndarray
    ) -> np.ndarray:
        """
        Compute cosine similarity between a text query and image embeddings.

        Args:
            query_text: Text query string
            image_embeddings: np.ndarray of shape (N, 768)

        Returns:
            np.ndarray of shape (N,) with similarity scores in [-1, 1]
        """
        text_emb = self.encode_texts([query_text])  # (1, 768)
        scores = image_embeddings @ text_emb.T  # (N, 1)
        return scores.squeeze()
