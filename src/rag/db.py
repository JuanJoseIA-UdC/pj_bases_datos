"""Utilidades de conexion a Neon Serverless (PostgreSQL + pgvector) y contrato del Bloque B.

Fuente de verdad del esquema: ``sql/schema.sql``.
Fuente de verdad del protocolo experimental: ``docs/protocolo.md``.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"

# Valores exactos permitidos por los CHECK de sql/schema.sql
# (embeddings_texto.chk_chunking_texto y consultas.chk_estrategia_consulta).
ESTRATEGIAS_VALIDAS: tuple[str, ...] = (
    "fixed_size",
    "sentence_aware",
    "semantic",
)

# Modelos fijados en docs/protocolo.md
MODELO_EMBEDDING_TEXTO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DIM_EMBEDDING_TEXTO = 384

MODELO_CLIP_ARCH = "ViT-B-32"
MODELO_CLIP_PRETRAINED = "openai"
MODELO_CLIP_NOMBRE = f"open_clip:{MODELO_CLIP_ARCH}:{MODELO_CLIP_PRETRAINED}"
DIM_EMBEDDING_CLIP = 512

# Groq retiro llama-3.1-8b-instant el 16/08/2026; protocolo.md define openai/gpt-oss-20b.
MODELO_LLM_DEFAULT = "openai/gpt-oss-20b"
MODELO_EVAL_DEFAULT = "openai/gpt-oss-20b"

# System prompt literal definido en docs/protocolo.md (seccion 5).
SYSTEM_PROMPT = (
    "Eres un asistente técnico forense. Responde la pregunta únicamente con base "
    "en el contexto recuperado de los documentos del expediente. No inventes datos, "
    "códigos, fechas ni nombres. Si el contexto no contiene información suficiente "
    "para responder, indícalo explícitamente. Cita el código o título del documento "
    "fuente en tu respuesta."
)

_ENV_LOADED = False


def cargar_entorno(env_path: Path | None = None) -> None:
    """Carga variables desde .env sin sobrescribir variables ya definidas en el sistema."""
    global _ENV_LOADED
    ruta = env_path or ENV_PATH
    if ruta.exists():
        load_dotenv(dotenv_path=ruta, override=False)
        _ENV_LOADED = True
    elif not _ENV_LOADED:
        load_dotenv(override=False)
        _ENV_LOADED = True


def _validar_env_no_placeholder(nombre: str, valor: str | None) -> str:
    if not valor or not valor.strip():
        raise RuntimeError(
            f"Falta la variable de entorno '{nombre}'. "
            f"Configurala en {ENV_PATH} (ver .env.example)."
        )
    limpio = valor.strip()
    if "reemplazar" in limpio.lower() or "usuario:password" in limpio.lower():
        raise RuntimeError(
            f"La variable de entorno '{nombre}' todavia tiene un valor de ejemplo. "
            f"Actualizala en {ENV_PATH}."
        )
    return limpio


def get_database_url() -> str:
    """Retorna DATABASE_URL validada desde .env / entorno."""
    cargar_entorno()
    return _validar_env_no_placeholder("DATABASE_URL", os.getenv("DATABASE_URL"))


def get_groq_api_key() -> str:
    """Retorna GROQ_API_KEY validada desde .env / entorno."""
    cargar_entorno()
    return _validar_env_no_placeholder("GROQ_API_KEY", os.getenv("GROQ_API_KEY"))


def get_connection(*, autocommit: bool = False) -> psycopg.Connection:
    """Abre una conexion psycopg v3 hacia Neon con el adaptador de pgvector registrado."""
    conn = psycopg.connect(get_database_url(), autocommit=autocommit)
    register_vector(conn)
    return conn


def validar_estrategia(estrategia: str) -> str:
    """Verifica que la estrategia coincida exactamente con el CHECK de sql/schema.sql."""
    if estrategia not in ESTRATEGIAS_VALIDAS:
        validas = ", ".join(repr(e) for e in ESTRATEGIAS_VALIDAS)
        raise ValueError(
            f"Estrategia de chunking invalida: {estrategia!r}. "
            f"Valores permitidos por sql/schema.sql: {validas}."
        )
    return estrategia


def _como_array_float32(valor: Any) -> np.ndarray:
    """Normaliza distintos tipos de vector (pgvector.Vector, str, lista, ndarray) a float32."""
    if hasattr(valor, "to_numpy"):
        return np.asarray(valor.to_numpy(), dtype=np.float32)
    if hasattr(valor, "to_list"):
        return np.asarray(valor.to_list(), dtype=np.float32)
    if isinstance(valor, str):
        texto = valor.strip()
        if texto.startswith("[") and texto.endswith("]"):
            texto = texto[1:-1].strip()
        if not texto:
            raise ValueError("El literal del vector esta vacio.")
        return np.fromstring(texto, sep=",", dtype=np.float32)
    return np.asarray(valor, dtype=np.float32)


def normalizar_l2(vector: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convierte a vector float32 1-D y aplica normalizacion L2."""
    arr = _como_array_float32(vector)
    if arr.ndim != 1:
        raise ValueError(f"Se esperaba un vector 1-D, se recibio forma {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("El vector contiene valores NaN o infinitos.")
    norma = float(np.linalg.norm(arr))
    if norma == 0.0 or not math.isfinite(norma):
        raise ValueError("No se puede normalizar L2 un vector de norma cero.")
    return (arr / norma).astype(np.float32)


def formatear_vector_pg(
    vector: Sequence[float] | np.ndarray,
    dim_esperada: int | None = None,
) -> str:
    """Formatea un vector numerico al literal de pgvector: ``'[v1,v2,...]'``."""
    arr = _como_array_float32(vector)
    if arr.ndim != 1:
        raise ValueError(f"Se esperaba un vector 1-D, se recibio forma {arr.shape}.")
    if dim_esperada is not None and arr.shape[0] != dim_esperada:
        raise ValueError(
            f"Dimension de vector invalida: se esperaban {dim_esperada}, "
            f"se recibieron {arr.shape[0]}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("El vector contiene valores NaN o infinitos.")
    return "[" + ",".join(f"{float(x):.8f}" for x in arr) + "]"


def parsear_vector_pg(
    valor: Any,
    dim_esperada: int | None = None,
) -> np.ndarray:
    """Convierte un vector leido desde PostgreSQL/pgvector a ``np.ndarray`` float32."""
    if valor is None:
        raise ValueError("El valor del vector es NULL.")
    arr = _como_array_float32(valor)

    if arr.ndim != 1:
        raise ValueError(f"Vector invalido con forma {arr.shape}.")
    if dim_esperada is not None and arr.shape[0] != dim_esperada:
        raise ValueError(
            f"Dimension de vector leida invalida: se esperaban {dim_esperada}, "
            f"se recibieron {arr.shape[0]}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("El vector leido contiene valores NaN o infinitos.")
    return arr


def clamp_score(valor: float, minimo: float = -1.0, maximo: float = 1.0) -> float:
    """Acota pequenas imprecisiones de punto flotante dentro del rango CHECK de SQL."""
    f = float(valor)
    if not math.isfinite(f):
        raise ValueError(f"Score no finito: {valor!r}")
    return max(minimo, min(maximo, f))


def obtener_funcionario_default(
    conn: psycopg.Connection,
    rol_preferido: str = "investigador",
) -> UUID:
    """Obtiene de forma deterministica un funcionario existente para registrar consultas."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id
            FROM funcionarios
            ORDER BY CASE WHEN rol = %s THEN 0 ELSE 1 END,
                     documento_identidad ASC
            LIMIT 1
            """,
            (rol_preferido,),
        )
        row = cur.fetchone()
    if row is None:
        raise RuntimeError(
            "No hay registros en la tabla 'funcionarios'. Ejecuta primero la carga relacional."
        )
    return row[0] if isinstance(row[0], UUID) else UUID(str(row[0]))
