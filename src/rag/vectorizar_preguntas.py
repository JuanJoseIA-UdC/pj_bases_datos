"""Vectorizacion idempotente de la tabla ``preguntas`` en Neon.

Genera:
- ``preguntas.embedding_texto`` (VECTOR(384)) con ``paraphrase-multilingual-MiniLM-L12-v2``
- ``preguntas.embedding_clip``  (VECTOR(512)) con OpenCLIP ``ViT-B-32`` (pesos ``openai``)

Uso desde ``pj_bases_datos/``:
    python -m src.rag.vectorizar_preguntas
    python -m src.rag.vectorizar_preguntas --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import psycopg

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.rag.db import (
    DIM_EMBEDDING_CLIP,
    DIM_EMBEDDING_TEXTO,
    MODELO_CLIP_ARCH,
    MODELO_CLIP_PRETRAINED,
    MODELO_EMBEDDING_TEXTO,
    formatear_vector_pg,
    get_connection,
    normalizar_l2,
)

_TEXT_MODEL_CACHE: Any = None
_CLIP_CACHE: tuple[Any, Any] | None = None


def cargar_modelo_texto(modelo: str = MODELO_EMBEDDING_TEXTO) -> Any:
    """Carga (y cachea en memoria) el modelo SentenceTransformers multilingue."""
    global _TEXT_MODEL_CACHE
    if _TEXT_MODEL_CACHE is None or getattr(_TEXT_MODEL_CACHE, "_nombre_modelo", None) != modelo:
        from sentence_transformers import SentenceTransformer

        st_model = SentenceTransformer(modelo)
        st_model._nombre_modelo = modelo  # type: ignore[attr-defined]
        _TEXT_MODEL_CACHE = st_model
    return _TEXT_MODEL_CACHE


def cargar_modelo_clip(
    arch: str = MODELO_CLIP_ARCH,
    pretrained: str = MODELO_CLIP_PRETRAINED,
) -> tuple[Any, Any]:
    """Carga (y cachea en memoria) OpenCLIP ViT-B-32 en modo evaluacion y su tokenizador."""
    global _CLIP_CACHE
    if _CLIP_CACHE is None:
        import open_clip

        model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        model.eval()
        tokenizer = open_clip.get_tokenizer(arch)
        _CLIP_CACHE = (model, tokenizer)
    return _CLIP_CACHE


def inspeccionar_longitud_tokens_texto(st_model: Any, texto: str) -> tuple[int, int]:
    """Devuelve (tokens_totales_con_especiales, max_seq_length) sin truncar silenciosamente."""
    max_seq = int(getattr(st_model, "max_seq_length", 128))
    encoded = st_model.tokenizer(
        texto,
        add_special_tokens=True,
        truncation=False,
        verbose=False,
    )
    return len(encoded["input_ids"]), max_seq


def inspeccionar_longitud_tokens_clip(clip_model: Any, clip_tokenizer: Any, texto: str) -> tuple[int, int]:
    """Devuelve (tokens_bpe_con_sot_eot, context_length) para detectar truncamientos en CLIP."""
    context_length = int(getattr(clip_model, "context_length", 77))
    if hasattr(clip_tokenizer, "encode"):
        # OpenCLIP SimpleTokenizer.encode omite SOT/EOT -> sumar 2 tokens especiales.
        raw_len = len(clip_tokenizer.encode(texto)) + 2
        return raw_len, context_length
    tokens = clip_tokenizer([texto])
    non_zero = int((tokens[0] != 0).sum().item())
    return non_zero, context_length


def codificar_texto_minilm(
    texto: str,
    *,
    st_model: Any | None = None,
    estricto_tokens: bool = False,
) -> tuple[np.ndarray, int, int]:
    """Codifica un texto en un vector L2-normalizado de 384 dimensiones (sin prefijos)."""
    modelo = st_model or cargar_modelo_texto()
    n_tokens, max_seq = inspeccionar_longitud_tokens_texto(modelo, texto)
    if n_tokens > max_seq and estricto_tokens:
        raise ValueError(
            f"La pregunta excede max_seq_length de MiniLM ({n_tokens} > {max_seq} tokens)."
        )
    emb = modelo.encode(
        texto,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vec = normalizar_l2(emb)
    if vec.shape[0] != DIM_EMBEDDING_TEXTO:
        raise ValueError(
            f"MiniLM devolvio {vec.shape[0]} dims; se esperaban {DIM_EMBEDDING_TEXTO}."
        )
    return vec, n_tokens, max_seq


def codificar_texto_clip(
    texto: str,
    *,
    clip_bundle: tuple[Any, Any] | None = None,
    estricto_tokens: bool = False,
) -> tuple[np.ndarray, int, int]:
    """Codifica un texto con el codificador textual de OpenCLIP ViT-B-32 (512 dims, L2)."""
    import torch

    clip_model, clip_tokenizer = clip_bundle or cargar_modelo_clip()
    n_tokens, ctx_len = inspeccionar_longitud_tokens_clip(clip_model, clip_tokenizer, texto)
    if n_tokens > ctx_len and estricto_tokens:
        raise ValueError(
            f"La pregunta excede context_length de CLIP ({n_tokens} > {ctx_len} tokens)."
        )
    device = next(clip_model.parameters()).device
    tokens = clip_tokenizer([texto]).to(device)
    with torch.no_grad():
        features = clip_model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True)
    vec = normalizar_l2(features[0].detach().cpu().numpy())
    if vec.shape[0] != DIM_EMBEDDING_CLIP:
        raise ValueError(
            f"CLIP devolvio {vec.shape[0]} dims; se esperaban {DIM_EMBEDDING_CLIP}."
        )
    return vec, n_tokens, ctx_len


def vectorizar_preguntas(
    conn: psycopg.Connection | None = None,
    *,
    force: bool = False,
    estricto_tokens: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Vectoriza las preguntas pendientes en Neon de forma idempotente.

    Solo carga en memoria los modelos que realmente se necesiten para las filas pendientes.
    """
    cerrar_conn = conn is None
    if conn is None:
        conn = get_connection()

    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM preguntas;")
            total_preguntas = int(cur.fetchone()[0])

            if force:
                cur.execute(
                    """
                    SELECT p.id, p.texto_pregunta,
                           TRUE AS falta_texto,
                           TRUE AS falta_clip,
                           e.codigo_radicado
                    FROM preguntas p
                    LEFT JOIN expedientes_judiciales e ON e.id = p.expediente_id
                    ORDER BY e.codigo_radicado NULLS LAST, p.id ASC
                    """
                )
            else:
                cur.execute(
                    """
                    SELECT p.id, p.texto_pregunta,
                           (p.embedding_texto IS NULL) AS falta_texto,
                           (p.embedding_clip IS NULL) AS falta_clip,
                           e.codigo_radicado
                    FROM preguntas p
                    LEFT JOIN expedientes_judiciales e ON e.id = p.expediente_id
                    WHERE p.embedding_texto IS NULL OR p.embedding_clip IS NULL
                    ORDER BY e.codigo_radicado NULLS LAST, p.id ASC
                    """
                )
            pendientes = cur.fetchall()

        necesita_texto = any(row[2] for row in pendientes)
        necesita_clip = any(row[3] for row in pendientes)

        st_model = cargar_modelo_texto() if necesita_texto else None
        clip_bundle = cargar_modelo_clip() if necesita_clip else None

        actualizadas_texto = 0
        actualizadas_clip = 0
        advertencias_tokens: list[dict[str, Any]] = []

        if pendientes:
            with conn.cursor() as cur:
                for pid, texto, falta_texto, falta_clip, radicado in pendientes:
                    vec_texto_pg: str | None = None
                    vec_clip_pg: str | None = None

                    if falta_texto:
                        vec_texto, n_tok, max_tok = codificar_texto_minilm(
                            texto,
                            st_model=st_model,
                            estricto_tokens=estricto_tokens,
                        )
                        vec_texto_pg = formatear_vector_pg(vec_texto, DIM_EMBEDDING_TEXTO)
                        actualizadas_texto += 1
                        if n_tok > max_tok:
                            advertencias_tokens.append(
                                {
                                    "pregunta_id": str(pid),
                                    "radicado": radicado,
                                    "modelo": "MiniLM",
                                    "tokens": n_tok,
                                    "limite": max_tok,
                                }
                            )

                    if falta_clip:
                        vec_clip, n_clip_tok, max_clip_tok = codificar_texto_clip(
                            texto,
                            clip_bundle=clip_bundle,
                            estricto_tokens=estricto_tokens,
                        )
                        vec_clip_pg = formatear_vector_pg(vec_clip, DIM_EMBEDDING_CLIP)
                        actualizadas_clip += 1
                        if n_clip_tok > max_clip_tok:
                            advertencias_tokens.append(
                                {
                                    "pregunta_id": str(pid),
                                    "radicado": radicado,
                                    "modelo": "CLIP",
                                    "tokens": n_clip_tok,
                                    "limite": max_clip_tok,
                                }
                            )

                    cur.execute(
                        """
                        UPDATE preguntas
                        SET embedding_texto = COALESCE(%s::vector, embedding_texto),
                            embedding_clip  = COALESCE(%s::vector, embedding_clip)
                        WHERE id = %s
                        """,
                        (vec_texto_pg, vec_clip_pg, pid),
                    )
            conn.commit()

        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*),
                       COUNT(*) FILTER (WHERE embedding_texto IS NOT NULL),
                       COUNT(*) FILTER (WHERE embedding_clip IS NOT NULL),
                       COUNT(*) FILTER (WHERE embedding_texto IS NOT NULL AND embedding_clip IS NOT NULL)
                FROM preguntas
                """
            )
            total_final, con_texto, con_clip, completas = cur.fetchone()

        resumen = {
            "total_preguntas": int(total_preguntas),
            "pendientes_encontradas": len(pendientes),
            "actualizadas_texto": actualizadas_texto,
            "actualizadas_clip": actualizadas_clip,
            "con_embedding_texto": int(con_texto),
            "con_embedding_clip": int(con_clip),
            "completas": int(completas),
            "total_final": int(total_final),
            "advertencias_tokens": advertencias_tokens,
        }

        if verbose:
            print("=== Vectorizacion de preguntas en Neon ===")
            print(f"Total preguntas en tabla      : {resumen['total_final']}")
            print(f"Pendientes procesadas         : {resumen['pendientes_encontradas']}")
            print(f"Actualizadas embedding_texto  : {resumen['actualizadas_texto']} (384 dims)")
            print(f"Actualizadas embedding_clip   : {resumen['actualizadas_clip']} (512 dims)")
            print(
                f"Estado final en Neon          : "
                f"texto={resumen['con_embedding_texto']}/{resumen['total_final']}, "
                f"clip={resumen['con_embedding_clip']}/{resumen['total_final']}, "
                f"completas={resumen['completas']}/{resumen['total_final']}"
            )
            if advertencias_tokens:
                print(f"Advertencias de limite de tokens ({len(advertencias_tokens)}):")
                for adv in advertencias_tokens:
                    print(
                        f"  - [{adv['modelo']}] pregunta={adv['pregunta_id']} "
                        f"({adv['radicado']}): {adv['tokens']} > {adv['limite']} tokens"
                    )
            else:
                print("Sin truncamientos de tokens en las preguntas procesadas.")

        return resumen
    finally:
        if cerrar_conn:
            conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Vectoriza preguntas pendientes en Neon (MiniLM 384d + CLIP 512d)."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recalcula ambos embeddings para todas las preguntas aunque ya existan.",
    )
    parser.add_argument(
        "--strict-tokens",
        action="store_true",
        help="Falla con error si alguna pregunta excede el limite de tokens de MiniLM o CLIP.",
    )
    args = parser.parse_args()
    vectorizar_preguntas(force=args.force, estricto_tokens=args.strict_tokens, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
