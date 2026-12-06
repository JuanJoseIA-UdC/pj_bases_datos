"""Modulo de recuperacion hibrida (SQL + pgvector) sobre Neon.

Recupera fragmentos textuales desde ``embeddings_texto`` (384 dims, MiniLM)
filtrando estrictamente por ``estrategia_chunking`` y opcionalmente por
``preguntas.expediente_id`` (resolviendo el XOR de ``documentos_forenses``),
asi como fotografias relacionadas desde ``embeddings_imagen`` (512 dims, CLIP).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.modelos import IDENTIDAD_CLIP, MODELO_EMBEDDING_TEXTO, REVISION_TEXTO, SHA256_CLIP, SHA256_TEXTO
from src.rag.db import (
    DIM_EMBEDDING_CLIP,
    DIM_EMBEDDING_TEXTO,
    ESTRATEGIAS_VALIDAS,
    clamp_score,
    formatear_vector_pg,
    get_connection,
    parsear_vector_pg,
    validar_estrategia,
)
from src.rag.vectorizar_preguntas import verificar_vector_pregunta


def recuperar_contexto(
    conn: psycopg.Connection,
    pregunta_id: str | UUID,
    estrategia: str,
    top_k: int = 5,
    top_k_img: int = 2,
    *,
    filtrar_expediente: bool = True,
    filtrar_expediente_imagenes: bool | None = None,
) -> dict[str, Any]:
    """Recupera contextos textuales e imagenes mas cercanos a una pregunta en Neon.

    Args:
        conn: Conexion abierta de psycopg v3 hacia Neon.
        pregunta_id: UUID de la fila en ``preguntas``.
        estrategia: Una de ``'fixed_size'``, ``'sentence_aware'``, ``'semantic'``.
        top_k: Cantidad maxima de fragmentos textuales a recuperar.
        top_k_img: Cantidad maxima de fotografias a recuperar (0 desactiva busqueda visual).
        filtrar_expediente: Si es True y la pregunta tiene ``expediente_id``, restringe
            los documentos al expediente (directos o via ``peritajes``, segun XOR).
        filtrar_expediente_imagenes: Controla el filtro de expediente para fotografias.
            Si es None, hereda ``filtrar_expediente``.

    Returns:
        Diccionario con metadatos de la pregunta, lista ``contextos_texto``,
        lista ``contexts`` (strings planos para RAGAS), lista ``imagenes`` y
        ``tiempo_recuperacion_ms``.
    """
    estrategia = validar_estrategia(estrategia)
    if top_k < 0:
        raise ValueError(f"top_k debe ser >= 0, se recibio {top_k}.")
    if top_k_img < 0:
        raise ValueError(f"top_k_img debe ser >= 0, se recibio {top_k_img}.")

    pid = pregunta_id if isinstance(pregunta_id, UUID) else UUID(str(pregunta_id))
    filtrar_img = filtrar_expediente if filtrar_expediente_imagenes is None else filtrar_expediente_imagenes

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT p.id,
                   p.texto_pregunta,
                   p.ground_truth,
                   p.expediente_id,
                   e.codigo_radicado,
                   p.embedding_texto,
                   p.embedding_clip
            FROM preguntas p
            LEFT JOIN expedientes_judiciales e ON e.id = p.expediente_id
            WHERE p.id = %s
            """,
            (pid,),
        )
        fila = cur.fetchone()

    if fila is None:
        raise ValueError(f"No existe la pregunta con id={pid} en la tabla 'preguntas'.")

    (
        row_id,
        texto_pregunta,
        ground_truth,
        expediente_id,
        codigo_radicado,
        raw_emb_texto,
        raw_emb_clip,
    ) = fila

    if top_k > 0 and raw_emb_texto is None:
        raise RuntimeError(
            f"La pregunta {row_id} no tiene embedding_texto. "
            "Ejecuta primero: python -m src.rag.vectorizar_preguntas --auditar"
        )

    if top_k > 0:
        verificar_vector_pregunta("minilm", row_id, texto_pregunta, raw_emb_texto)
    if top_k_img > 0 and raw_emb_clip is not None:
        verificar_vector_pregunta("clip", row_id, texto_pregunta, raw_emb_clip)

    vec_texto_pg = (
        formatear_vector_pg(
            parsear_vector_pg(raw_emb_texto, DIM_EMBEDDING_TEXTO),
            DIM_EMBEDDING_TEXTO,
        )
        if top_k > 0
        else None
    )
    vec_clip_pg = (
        formatear_vector_pg(
            parsear_vector_pg(raw_emb_clip, DIM_EMBEDDING_CLIP),
            DIM_EMBEDDING_CLIP,
        )
        if (top_k_img > 0 and raw_emb_clip is not None)
        else None
    )

    expediente_aplicado = expediente_id if (filtrar_expediente and expediente_id is not None) else None

    t0 = time.perf_counter()

    contextos_texto: list[dict[str, Any]] = []
    if top_k > 0 and vec_texto_pg is not None:
        with conn.cursor() as cur:
            if expediente_aplicado is not None:
                cur.execute(
                    """
                    SELECT et.id AS embedding_texto_id,
                           et.documento_id,
                           d.titulo,
                           d.tipo_documento,
                           d.ruta_archivo,
                           et.estrategia_chunking,
                           et.chunk_index,
                           et.chunk_texto,
                           et.metadata,
                           (et.embedding <=> %s::vector) AS distancia
                    FROM embeddings_texto et
                    JOIN documentos_forenses d ON d.id = et.documento_id
                    LEFT JOIN peritajes per ON per.id = d.peritaje_id
                    WHERE et.estrategia_chunking = %s
                      AND et.modelo_vectorizador = %s
                      AND et.metadata->>'revision' = %s
                      AND et.metadata->>'checkpoint_sha256' = %s
                      AND (d.expediente_id = %s OR per.expediente_id = %s)
                    ORDER BY et.embedding <=> %s::vector ASC, et.id ASC
                    LIMIT %s
                    """,
                    (
                        vec_texto_pg,
                        estrategia,
                        MODELO_EMBEDDING_TEXTO,
                        REVISION_TEXTO,
                        SHA256_TEXTO,
                        expediente_aplicado,
                        expediente_aplicado,
                        vec_texto_pg,
                        top_k,
                    ),
                )
            else:
                cur.execute(
                    """
                    SELECT et.id AS embedding_texto_id,
                           et.documento_id,
                           d.titulo,
                           d.tipo_documento,
                           d.ruta_archivo,
                           et.estrategia_chunking,
                           et.chunk_index,
                           et.chunk_texto,
                           et.metadata,
                           (et.embedding <=> %s::vector) AS distancia
                    FROM embeddings_texto et
                    JOIN documentos_forenses d ON d.id = et.documento_id
                    WHERE et.estrategia_chunking = %s
                      AND et.modelo_vectorizador = %s
                      AND et.metadata->>'revision' = %s
                      AND et.metadata->>'checkpoint_sha256' = %s
                    ORDER BY et.embedding <=> %s::vector ASC, et.id ASC
                    LIMIT %s
                    """,
                    (vec_texto_pg, estrategia, MODELO_EMBEDDING_TEXTO, REVISION_TEXTO, SHA256_TEXTO, vec_texto_pg, top_k),
                )
            filas_texto = cur.fetchall()

        for row in filas_texto:
            distancia = float(row[9])
            similitud = clamp_score(1.0 - distancia, -1.0, 1.0)
            contextos_texto.append(
                {
                    "embedding_texto_id": str(row[0]),
                    "documento_id": str(row[1]),
                    "titulo": row[2],
                    "tipo_documento": row[3],
                    "ruta_archivo": row[4],
                    "estrategia_chunking": row[5],
                    "chunk_index": int(row[6]),
                    "chunk_texto": row[7],
                    "metadata": row[8] if isinstance(row[8], dict) else {},
                    "distancia": distancia,
                    "score_similitud": similitud,
                }
            )

    imagenes: list[dict[str, Any]] = []
    if top_k_img > 0 and vec_clip_pg is not None:
        with conn.cursor() as cur:
            if filtrar_img and expediente_id is not None:
                cur.execute(
                    """
                    SELECT ei.id AS embedding_imagen_id,
                           ei.fotografia_id,
                           f.codigo_foto,
                           f.tipo_encuadre,
                           f.descripcion_tecnica,
                           f.url_almacenamiento,
                           ei.metadata,
                           (ei.embedding <=> %s::vector) AS distancia
                    FROM embeddings_imagen ei
                    JOIN fotografias_evidencia f ON f.id = ei.fotografia_id
                    JOIN evidencias ev ON ev.id = f.evidencia_id
                    WHERE ei.modelo_vectorizador = %s
                      AND ei.metadata->>'checkpoint_sha256' = %s
                      AND ev.expediente_id = %s
                    ORDER BY ei.embedding <=> %s::vector ASC, ei.id ASC
                    LIMIT %s
                    """,
                    (vec_clip_pg, IDENTIDAD_CLIP, SHA256_CLIP, expediente_id, vec_clip_pg, top_k_img),
                )
            else:
                cur.execute(
                    """
                    SELECT ei.id AS embedding_imagen_id,
                           ei.fotografia_id,
                           f.codigo_foto,
                           f.tipo_encuadre,
                           f.descripcion_tecnica,
                           f.url_almacenamiento,
                           ei.metadata,
                           (ei.embedding <=> %s::vector) AS distancia
                    FROM embeddings_imagen ei
                    JOIN fotografias_evidencia f ON f.id = ei.fotografia_id
                    WHERE ei.modelo_vectorizador = %s
                      AND ei.metadata->>'checkpoint_sha256' = %s
                    ORDER BY ei.embedding <=> %s::vector ASC, ei.id ASC
                    LIMIT %s
                    """,
                    (vec_clip_pg, IDENTIDAD_CLIP, SHA256_CLIP, vec_clip_pg, top_k_img),
                )
            filas_img = cur.fetchall()

        for row in filas_img:
            distancia = float(row[7])
            similitud = clamp_score(1.0 - distancia, -1.0, 1.0)
            imagenes.append(
                {
                    "embedding_imagen_id": str(row[0]),
                    "fotografia_id": str(row[1]),
                    "codigo_foto": row[2],
                    "tipo_encuadre": row[3],
                    "descripcion_tecnica": row[4],
                    "url_almacenamiento": row[5],
                    "metadata": row[6] if isinstance(row[6], dict) else {},
                    "distancia": distancia,
                    "score_similitud": similitud,
                }
            )

    tiempo_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "pregunta_id": str(row_id),
        "texto_pregunta": texto_pregunta,
        "ground_truth": ground_truth,
        "expediente_id": str(expediente_id) if expediente_id is not None else None,
        "expediente_filtrado_id": str(expediente_aplicado) if expediente_aplicado is not None else None,
        "codigo_radicado": codigo_radicado,
        "estrategia_chunking": estrategia,
        "contextos_texto": contextos_texto,
        "contexts": [c["chunk_texto"] for c in contextos_texto],
        "imagenes": imagenes,
        "tiempo_recuperacion_ms": tiempo_ms,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prueba de recuperacion hibrida sobre Neon para una pregunta."
    )
    parser.add_argument("--pregunta-id", required=True, help="UUID de la pregunta en Neon.")
    parser.add_argument(
        "--estrategia",
        default=ESTRATEGIAS_VALIDAS[0],
        choices=ESTRATEGIAS_VALIDAS,
        help="Estrategia de chunking a consultar.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--top-k-img", type=int, default=2)
    parser.add_argument(
        "--sin-filtro-expediente",
        action="store_true",
        help="Desactiva el filtro SQL por preguntas.expediente_id.",
    )
    args = parser.parse_args()

    with get_connection() as conn:
        res = recuperar_contexto(
            conn,
            args.pregunta_id,
            args.estrategia,
            top_k=args.top_k,
            top_k_img=args.top_k_img,
            filtrar_expediente=not args.sin_filtro_expediente,
        )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
