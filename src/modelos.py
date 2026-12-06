"""Contrato y cargadores perezosos de los checkpoints compartidos por la ingesta y el RAG."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from threading import Lock
from typing import Any

MODELO_EMBEDDING_TEXTO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIM_EMBEDDING_TEXTO = 384
REVISION_TEXTO = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
SHA256_TEXTO = "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b"

MODELO_CLIP_ARCH = "ViT-B-32"
MODELO_CLIP_PRETRAINED = "openai"
CLIP_QUICK_GELU = True
DIM_EMBEDDING_CLIP = 512
CONTEXTO_CLIP = 77
MODELO_CLIP_NOMBRE = f"open_clip:{MODELO_CLIP_ARCH}:{MODELO_CLIP_PRETRAINED}:quickgelu"
REVISION_CLIP = "a6f597a30f7b82c51704746581f9a4e41421e878"
SHA256_CLIP = "e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31"
REPO_CLIP = "timm/vit_base_patch32_clip_224.openai"
ARCHIVO_CLIP = "open_clip_model.safetensors"

VECTOR_RTOL = 1e-4
VECTOR_ATOL = 1e-5
NORMA_RTOL = 1e-4
NORMA_ATOL = 1e-6

_bloqueo_texto = Lock()
_bloqueo_clip = Lock()


class ErrorModelo(ValueError):
    """El checkpoint o la configuración local no satisface el contrato."""


@dataclass(frozen=True)
class ModeloCargado:
    modelo: Any
    revision: str
    sha256: str
    preprocesador: Any = None


def identificar_modelo_clip(revision: str) -> str:
    """Identifica la configuración visual con un commit completo o un SHA-256."""
    if not re.fullmatch(r"[0-9a-f]{40}|sha256:[0-9a-f]{64}", revision):
        raise ValueError("Se requiere un commit completo de Hugging Face o el SHA-256 del checkpoint.")
    return f"{MODELO_CLIP_NOMBRE}@{revision}"


IDENTIDAD_CLIP = identificar_modelo_clip(REVISION_CLIP)


def resolver_dispositivo(dispositivo: Any = None) -> Any:
    import torch

    if dispositivo is None:
        dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    destino = torch.device(dispositivo)
    if destino.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("Se solicitó CUDA, pero PyTorch no la tiene disponible.")
        if destino.index is None:
            destino = torch.device("cuda", torch.cuda.current_device())
    elif destino.type == "cpu":
        destino = torch.device("cpu")
    else:
        raise ValueError("El dispositivo debe ser CPU o CUDA.")
    return destino


def _sha256_archivo(ruta: Path) -> str:
    digest = hashlib.sha256()
    with ruta.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            digest.update(bloque)
    return digest.hexdigest()


def _verificar_checkpoint(
    archivo: Path, revision: str, sha256: str, nombre: str,
) -> None:
    # La ruta original conserva snapshots/<commit> aunque los pesos sean un enlace.
    if archivo.parent.name != revision or archivo.parent.parent.name != "snapshots":
        raise ErrorModelo(f"{nombre}: el snapshot local difiere de la revisión fijada.")
    if _sha256_archivo(archivo) != sha256:
        raise ErrorModelo(f"{nombre}: el SHA-256 del checkpoint difiere del contrato.")


def cargar_minilm(dispositivo: Any = None) -> ModeloCargado:
    destino = str(resolver_dispositivo(dispositivo))
    with _bloqueo_texto:
        return _cargar_minilm(MODELO_EMBEDDING_TEXTO, REVISION_TEXTO, SHA256_TEXTO, destino)


@cache
def _cargar_minilm(repo: str, revision: str, sha256: str, dispositivo: str) -> ModeloCargado:
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    snapshot = Path(snapshot_download(
        repo, revision=revision,
        allow_patterns=[
            "1_Pooling/config.json", "config.json", "config_sentence_transformers.json",
            "model.safetensors", "modules.json", "sentence_bert_config.json",
            "sentencepiece.bpe.model", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
        ],
    ))
    checkpoint = snapshot / "model.safetensors"
    _verificar_checkpoint(checkpoint, revision, sha256, "MiniLM")
    modelo = SentenceTransformer(
        str(snapshot), device=dispositivo, local_files_only=True,
        model_kwargs={"use_safetensors": True},
    )
    if modelo.get_sentence_embedding_dimension() != DIM_EMBEDDING_TEXTO:
        raise ErrorModelo("La dimensión de MiniLM difiere del contrato.")
    return ModeloCargado(modelo, checkpoint.parent.name, sha256)


def cargar_modelo_texto(modelo: str = MODELO_EMBEDDING_TEXTO, *, dispositivo: Any = None) -> Any:
    """Conserva la API de MiniLM para el único modelo del contrato compartido."""
    if modelo != MODELO_EMBEDDING_TEXTO:
        raise ErrorModelo(f"El modelo textual del contrato es {MODELO_EMBEDDING_TEXTO}.")
    return cargar_minilm(dispositivo).modelo


def cargar_openclip(dispositivo: Any = None) -> ModeloCargado:
    destino = str(resolver_dispositivo(dispositivo))
    with _bloqueo_clip:
        return _cargar_openclip(
            MODELO_CLIP_ARCH, MODELO_CLIP_PRETRAINED, REVISION_CLIP, SHA256_CLIP,
            CLIP_QUICK_GELU, destino,
        )


@cache
def _cargar_openclip(
    arch: str, pretrained: str, revision: str, sha256: str, quick_gelu: bool, dispositivo: str,
) -> ModeloCargado:
    import open_clip
    from huggingface_hub import hf_hub_download

    cfg = open_clip.get_pretrained_cfg(arch, pretrained)
    if not cfg or cfg.get("hf_hub", "").rstrip("/") != REPO_CLIP:
        raise ErrorModelo("El registro de OpenCLIP no identifica el checkpoint openai esperado.")
    checkpoint = Path(hf_hub_download(REPO_CLIP, ARCHIVO_CLIP, revision=revision))
    _verificar_checkpoint(checkpoint, revision, sha256, "OpenCLIP")
    modelo, _, preprocesador = open_clip.create_model_and_transforms(
        arch, pretrained=str(checkpoint), force_quick_gelu=quick_gelu,
        device=dispositivo, precision="fp32", image_mean=cfg.get("mean"),
        image_std=cfg.get("std"), image_interpolation=cfg.get("interpolation"),
        image_resize_mode=cfg.get("resize_mode"),
    )
    modelo.eval()
    if int(modelo.context_length) != CONTEXTO_CLIP:
        raise ErrorModelo("El contexto de OpenCLIP difiere del contrato de 77 tokens.")
    return ModeloCargado(modelo, checkpoint.parent.name, sha256, preprocesador)


@cache
def tokenizador_clip() -> Any:
    import open_clip

    return open_clip.get_tokenizer(MODELO_CLIP_ARCH)


def inspeccionar_longitud_tokens_texto(st_model: Any, texto: str) -> tuple[int, int]:
    """Devuelve la longitud con tokens especiales y el límite efectivo de MiniLM."""
    limite = int(st_model.max_seq_length)
    if limite <= 0:
        raise ErrorModelo("max_seq_length de MiniLM debe ser positivo.")
    codificado = st_model.tokenizer(texto, add_special_tokens=True, truncation=False, verbose=False)
    return len(codificado["input_ids"]), limite


def inspeccionar_longitud_tokens_clip(clip_model: Any, tokenizer: Any, texto: str) -> tuple[int, int]:
    """Cuenta todos los tokens BPE, incluyendo SOT y EOT."""
    return len(tokenizer.encode(texto)) + 2, int(clip_model.context_length)
