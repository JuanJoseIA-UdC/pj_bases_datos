"""Embeddings MiniLM y OpenCLIP según el contrato del Bloque B.

Los modelos se cargan en el primer uso y se reutilizan por dispositivo. El
dispositivo predeterminado es CUDA cuando está disponible y CPU en otro caso.
El cargador del Bloque B no fija la revisión de MiniLM. Para reproducir sus
vectores históricos hace falta confirmar el commit del checkpoint que usó.
"""

from __future__ import annotations

import re
import stat
from collections.abc import Callable, Iterable
from numbers import Integral
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image, ImageOps

from src.ingesta.chunking import MAX_TOKENS_CONTENIDO, contar_tokens
from src.rag.db import (
    DIM_EMBEDDING_CLIP,
    DIM_EMBEDDING_TEXTO,
    MODELO_CLIP_ARCH,
    MODELO_CLIP_PRETRAINED,
    MODELO_EMBEDDING_TEXTO,
    normalizar_l2,
)
from src.rag.db import MODELO_CLIP_NOMBRE as _MODELO_CLIP_NOMBRE_BLOQUE_B
from src.rag.vectorizar_preguntas import (
    cargar_modelo_texto,
    inspeccionar_longitud_tokens_clip,
    inspeccionar_longitud_tokens_texto,
)

if TYPE_CHECKING:
    import torch

__all__ = [
    "MODELO_CLIP_NOMBRE",
    "MODELO_EMBEDDING_TEXTO",
    "generar_embedding_texto",
    "generar_embeddings_texto",
    "generar_embedding_imagen",
    "generar_embeddings_imagen",
    "generar_embedding_clip_texto",
    "identificar_modelo_clip",
]

# Configuración local. El identificador definitivo incluye la revisión verificada.
MODELO_CLIP_NOMBRE = f"{_MODELO_CLIP_NOMBRE_BLOQUE_B}:quickgelu"
_CLIP_QUICK_GELU = True
_MODELOS_TEXTO: dict[torch.device, Any] = {}
_MODELOS_CLIP: dict[
    tuple[str, str, bool, torch.device], tuple[Any, Callable[[Image.Image], torch.Tensor]]
] = {}
_TOKENIZADOR_CLIP: Any = None
_BLOQUEO_TEXTO = Lock()
_BLOQUEO_CLIP = Lock()


def identificar_modelo_clip(revision: str) -> str:
    """Identifica el CLIP estándar con la revisión verificada del archivo cargado.

    Acepta un commit completo de Hugging Face o ``sha256:<digest>`` del checkpoint.
    """
    if not re.fullmatch(r"[0-9a-f]{40}|sha256:[0-9a-f]{64}", revision):
        raise ValueError("Se requiere un commit completo de Hugging Face o el SHA-256 del checkpoint.")
    return f"{MODELO_CLIP_NOMBRE}@{revision}"


def _resolver_dispositivo(dispositivo: str | torch.device | None) -> torch.device:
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
    return destino


def _obtener_modelo_texto(dispositivo: torch.device) -> Any:
    with _BLOQUEO_TEXTO:
        if dispositivo not in _MODELOS_TEXTO:
            compartido = cargar_modelo_texto() if dispositivo == _resolver_dispositivo(None) else None
            if compartido is not None and compartido.device == dispositivo:
                _MODELOS_TEXTO[dispositivo] = compartido
            else:
                from sentence_transformers import SentenceTransformer

                _MODELOS_TEXTO[dispositivo] = SentenceTransformer(
                    MODELO_EMBEDDING_TEXTO, device=str(dispositivo)
                )
        return _MODELOS_TEXTO[dispositivo]


def _obtener_modelo_clip(
    dispositivo: torch.device,
) -> tuple[Any, Callable[[Image.Image], torch.Tensor]]:
    clave = (MODELO_CLIP_ARCH, MODELO_CLIP_PRETRAINED, _CLIP_QUICK_GELU, dispositivo)
    with _BLOQUEO_CLIP:
        if clave not in _MODELOS_CLIP:
            import open_clip

            modelo, _, preprocesador = open_clip.create_model_and_transforms(
                MODELO_CLIP_ARCH,
                pretrained=MODELO_CLIP_PRETRAINED,
                force_quick_gelu=_CLIP_QUICK_GELU,
                device=dispositivo,
            )
            modelo.eval()
            _MODELOS_CLIP[clave] = modelo, preprocesador
        return _MODELOS_CLIP[clave]


def _obtener_tokenizador_clip() -> Any:
    global _TOKENIZADOR_CLIP
    with _BLOQUEO_CLIP:
        if _TOKENIZADOR_CLIP is None:
            import open_clip

            _TOKENIZADOR_CLIP = open_clip.get_tokenizer(MODELO_CLIP_ARCH)
        return _TOKENIZADOR_CLIP


def _validar_batch_size(batch_size: int) -> None:
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size <= 0:
        raise ValueError("batch_size debe ser un entero positivo.")


def _validar_texto(texto: str, origen: str) -> None:
    if not isinstance(texto, str):
        raise TypeError(f"{origen} debe ser una cadena de texto.")
    if not texto.strip():
        raise ValueError(f"{origen} está vacío o contiene solo espacios.")


def _validar_vectores(
    salida: Any, cantidad: int, dimension: int, origen: str, *, normalizar: bool = False
) -> np.ndarray:
    vectores = np.asarray(salida, dtype=np.float32)
    if vectores.shape != (cantidad, dimension):
        raise ValueError(f"{origen} devolvió la forma {vectores.shape}; se esperaba {(cantidad, dimension)}.")
    if not np.isfinite(vectores).all():
        raise ValueError(f"{origen} devolvió valores NaN o infinitos.")
    if normalizar:
        vectores = np.stack([normalizar_l2(vector) for vector in vectores])
    normas = np.linalg.norm(vectores, axis=1)
    if np.any(normas == 0):
        raise ValueError(f"{origen} devolvió un vector de norma cero.")
    if not np.allclose(normas, 1.0, rtol=1e-4, atol=1e-6):
        raise ValueError(f"{origen} devolvió vectores con norma L2 distinta de 1.")
    return vectores


def generar_embeddings_texto(
    textos: Iterable[str],
    batch_size: int = 32,
    *,
    modelo: Any = None,
    tokenizador: Any = None,
    dispositivo: str | torch.device | None = None,
) -> np.ndarray:
    """Devuelve una matriz float32 (N, 384) normalizada y en orden de entrada.

    Se puede inyectar un SentenceTransformer y su propio tokenizador. Un lote
    vacío devuelve (0, 384) sin cargar el modelo.
    """
    _validar_batch_size(batch_size)
    if isinstance(textos, str):
        raise TypeError("textos debe ser una colección de cadenas.")
    entradas = list(textos)
    if not entradas:
        return np.empty((0, DIM_EMBEDDING_TEXTO), dtype=np.float32)
    for indice, texto in enumerate(entradas):
        _validar_texto(texto, f"El texto en el índice {indice}")

    destino = _resolver_dispositivo(dispositivo)
    if modelo is None:
        modelo = _obtener_modelo_texto(destino)
    if tokenizador is not None and tokenizador is not modelo.tokenizer:
        raise ValueError("Se requiere el tokenizador que MiniLM utiliza en encode().")
    if getattr(modelo, "max_seq_length", None) is None:
        raise ValueError("El modelo MiniLM debe indicar su max_seq_length.")
    tokenizador = modelo.tokenizer
    for indice, texto in enumerate(entradas):
        # Algunas versiones de SentenceTransformer recortan espacios exteriores.
        for forma in dict.fromkeys((texto, texto.strip())):
            contenido = contar_tokens(forma, tokenizador)
            total, maximo = inspeccionar_longitud_tokens_texto(modelo, forma)
            if maximo <= 0:
                raise ValueError("max_seq_length de MiniLM debe ser positivo.")
            if contenido > MAX_TOKENS_CONTENIDO:
                raise ValueError(
                    f"El texto en el índice {indice} tiene {contenido} tokens de contenido; "
                    f"el máximo es {MAX_TOKENS_CONTENIDO}."
                )
            if total > maximo:
                raise ValueError(
                    f"El texto en el índice {indice} tiene {total} tokens con especiales; "
                    f"max_seq_length de MiniLM es {maximo}."
                )

    salida = modelo.encode(
        entradas,
        batch_size=int(batch_size),
        device=str(destino),
        prompt="",
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return _validar_vectores(salida, len(entradas), DIM_EMBEDDING_TEXTO, "MiniLM")


def generar_embedding_texto(
    texto: str,
    *,
    modelo: Any = None,
    tokenizador: Any = None,
    dispositivo: str | torch.device | None = None,
) -> np.ndarray:
    """Devuelve el embedding MiniLM de un texto, con forma (384,)."""
    return generar_embeddings_texto(
        [texto], modelo=modelo, tokenizador=tokenizador, dispositivo=dispositivo
    )[0]


def _preprocesar_imagen(ruta: Path, preprocesador: Callable[[Image.Image], torch.Tensor]) -> torch.Tensor:
    try:
        with Image.open(ruta) as imagen:
            imagen.load()
            ImageOps.exif_transpose(imagen, in_place=True)
            if imagen.mode == "RGB":
                return preprocesador(imagen)
            with imagen.convert("RGB") as rgb:
                return preprocesador(rgb)
    except FileNotFoundError:
        raise
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"No se pudo decodificar la imagen {ruta}: {exc}") from exc


def generar_embeddings_imagen(
    rutas_imagenes: Iterable[str | Path],
    batch_size: int = 8,
    *,
    modelo: Any = None,
    preprocesador: Callable[[Image.Image], torch.Tensor] | None = None,
    dispositivo: str | torch.device | None = None,
) -> np.ndarray:
    """Devuelve una matriz CLIP float32 (N, 512) de los píxeles en orden de entrada.

    Un modelo inyectado requiere su preprocesador de evaluación. Un lote vacío
    devuelve (0, 512) sin cargar el modelo.
    """
    _validar_batch_size(batch_size)
    if isinstance(rutas_imagenes, (str, Path)):
        raise TypeError("rutas_imagenes debe ser una colección de rutas.")
    rutas = [Path(ruta) for ruta in rutas_imagenes]
    if not rutas:
        return np.empty((0, DIM_EMBEDDING_CLIP), dtype=np.float32)
    for ruta in rutas:
        if not stat.S_ISREG(ruta.stat().st_mode):
            raise ValueError(f"La ruta de imagen no corresponde a un archivo: {ruta}.")

    import torch

    destino = _resolver_dispositivo(dispositivo)
    if modelo is None:
        modelo, preprocesador_oficial = _obtener_modelo_clip(destino)
        if preprocesador is None:
            preprocesador = preprocesador_oficial
    else:
        if preprocesador is None:
            raise ValueError("Un modelo CLIP inyectado requiere su preprocesador de evaluación.")
        modelo.to(destino).eval()

    vectores = np.empty((len(rutas), DIM_EMBEDDING_CLIP), dtype=np.float32)
    for inicio in range(0, len(rutas), batch_size):
        lote = rutas[inicio:inicio + batch_size]
        imagenes = torch.stack([_preprocesar_imagen(ruta, preprocesador) for ruta in lote])
        with torch.inference_mode():
            salida = modelo.encode_image(imagenes.to(destino))
        vectores[inicio:inicio + len(lote)] = _validar_vectores(
            salida.detach().float().cpu().numpy(), len(lote), DIM_EMBEDDING_CLIP,
            "CLIP visual", normalizar=True,
        )
    return vectores


def generar_embedding_imagen(
    ruta_imagen: str | Path,
    *,
    modelo: Any = None,
    preprocesador: Callable[[Image.Image], torch.Tensor] | None = None,
    dispositivo: str | torch.device | None = None,
) -> np.ndarray:
    """Devuelve el embedding CLIP de una imagen, con forma (512,)."""
    return generar_embeddings_imagen(
        [ruta_imagen], modelo=modelo, preprocesador=preprocesador, dispositivo=dispositivo
    )[0]


def generar_embedding_clip_texto(
    texto: str,
    *,
    modelo: Any = None,
    tokenizador: Any = None,
    dispositivo: str | torch.device | None = None,
) -> np.ndarray:
    """Codifica texto en el espacio visual CLIP y devuelve un vector (512,).

    El tokenizador inyectado debe seguir el contrato de SimpleTokenizer de
    OpenCLIP. Su método encode() debe devolver el BPE completo sin SOT ni EOT.
    """
    _validar_texto(texto, "El texto CLIP")

    import torch

    destino = _resolver_dispositivo(dispositivo)
    if tokenizador is None:
        tokenizador = _obtener_tokenizador_clip()
    if not callable(getattr(tokenizador, "encode", None)):
        raise TypeError("El tokenizador CLIP debe exponer encode() sin truncamiento.")

    modelo_inyectado = modelo is not None
    if modelo is None:
        modelo, _ = _obtener_modelo_clip(destino)
    total, contexto_modelo = inspeccionar_longitud_tokens_clip(modelo, tokenizador, texto)
    contexto_tokenizador = getattr(tokenizador, "context_length", None)
    maximo = contexto_modelo if contexto_tokenizador is None else min(contexto_modelo, contexto_tokenizador)
    if maximo <= 0:
        raise ValueError("El contexto del modelo y del tokenizador CLIP debe ser positivo.")
    if total > maximo:
        raise ValueError(f"El texto CLIP tiene {total} tokens con especiales; el máximo es {maximo}.")

    tokens = tokenizador([texto], context_length=contexto_modelo)
    if tokens.shape != (1, contexto_modelo):
        raise ValueError(f"El tokenizador CLIP debe devolver un tensor de forma (1, {contexto_modelo}).")
    if modelo_inyectado:
        modelo.to(destino).eval()
    with torch.inference_mode():
        salida = modelo.encode_text(tokens.to(destino))
    return _validar_vectores(
        salida.detach().float().cpu().numpy(), 1, DIM_EMBEDDING_CLIP,
        "CLIP textual", normalizar=True,
    )[0]
