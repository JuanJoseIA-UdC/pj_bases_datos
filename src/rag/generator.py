"""Modulo de generacion RAG con Groq API y persistencia en Neon.

Construye el prompt numerado con los fragmentos recuperados (citando el titulo
del documento), invoca Groq con ``temperature=0.0`` y backoff exponencial ante
limites de tasa (HTTP 429), y persiste atomicamente la ejecucion en ``consultas``
y ``resultados_recuperacion`` respetando el ``CHECK XOR`` de ``sql/schema.sql``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any
from uuid import UUID

import groq
import psycopg
from groq import Groq

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.rag.db import (
    ESTRATEGIAS_VALIDAS,
    MODELO_LLM_DEFAULT,
    SYSTEM_PROMPT,
    clamp_score,
    get_connection,
    get_groq_api_key,
    obtener_funcionario_default,
    validar_estrategia,
)
from src.rag.retriever import recuperar_contexto


def construir_prompt_usuario(
    texto_pregunta: str,
    contextos_texto: list[dict[str, Any]],
    imagenes: list[dict[str, Any]] | None = None,
    *,
    incluir_imagenes_en_prompt: bool = False,
) -> str:
    """Construye el mensaje de usuario fijo definido en docs/protocolo.md (seccion 5).

    Nunca incluye ``ground_truth`` ni pixeles de imagenes.
    """
    bloques: list[str] = ["Contexto recuperado de los documentos del expediente:"]
    for idx, chunk in enumerate(contextos_texto, start=1):
        titulo = chunk.get("titulo") or "Documento sin titulo"
        chunk_index = chunk.get("chunk_index", 0)
        texto = (chunk.get("chunk_texto") or "").strip()
        bloques.append(f"[{idx}] Documento: {titulo} (fragmento {chunk_index})\n{texto}")

    if incluir_imagenes_en_prompt and imagenes:
        bloques.append("Referencias fotograficas recuperadas (metadatos):")
        for idx, img in enumerate(imagenes, start=1):
            codigo = img.get("codigo_foto") or f"IMG-{idx}"
            desc = (img.get("descripcion_tecnica") or "Sin descripcion tecnica").strip()
            ruta = img.get("url_almacenamiento") or ""
            bloques.append(f"[IMG-{idx}] Codigo: {codigo} | Descripcion: {desc} | Archivo: {ruta}")

    bloques.append(f"Pregunta:\n{texto_pregunta.strip()}")
    return "\n\n".join(bloques)


def _extraer_retry_after_segundos(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    if response is None:
        return None
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    retry_after = headers.get("retry-after") or headers.get("Retry-After")
    if not retry_after:
        return None
    try:
        return max(0.0, float(retry_after))
    except ValueError:
        return None


def generar_respuesta_groq(
    prompt_usuario: str,
    *,
    modelo_llm: str = MODELO_LLM_DEFAULT,
    temperature: float = 0.0,
    max_completion_tokens: int = 1024,
    reasoning_effort: str | None = "low",
    max_reintentos: int = 6,
    backoff_inicial: float = 2.0,
    groq_client: Groq | None = None,
) -> dict[str, Any]:
    """Invoca Groq Chat Completions con reintentos y backoff exponencial ante 429/5xx."""
    client = groq_client or Groq(api_key=get_groq_api_key())
    ultimo_error: Exception | None = None
    tokens_actuales = int(max_completion_tokens)
    usar_reasoning_effort = reasoning_effort is not None and "gpt-oss" in modelo_llm.lower()

    for intento in range(max_reintentos + 1):
        t0 = time.perf_counter()
        try:
            kwargs: dict[str, Any] = {
                "model": modelo_llm,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt_usuario},
                ],
                "temperature": temperature,
                "max_completion_tokens": tokens_actuales,
            }
            if usar_reasoning_effort and reasoning_effort is not None:
                kwargs["reasoning_effort"] = reasoning_effort

            try:
                completion = client.chat.completions.create(**kwargs)
            except groq.BadRequestError as bad_req:
                # Si el modelo no acepta reasoning_effort, reintentar sin ese parametro.
                if "reasoning_effort" in kwargs and "reasoning_effort" in str(bad_req).lower():
                    usar_reasoning_effort = False
                    kwargs.pop("reasoning_effort", None)
                    completion = client.chat.completions.create(**kwargs)
                else:
                    raise

            tiempo_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            choice = completion.choices[0]
            content = (choice.message.content or "").strip()
            finish_reason = getattr(choice, "finish_reason", None)

            # En modelos con razonamiento (ej. openai/gpt-oss-20b), si el limite se agoto
            # antes de emitir la respuesta final, ampliar el presupuesto y reintentar una vez.
            if not content and finish_reason == "length" and tokens_actuales < 2048:
                tokens_actuales = 2048
                continue

            if not content:
                raise RuntimeError(
                    f"El modelo {modelo_llm} devolvio una respuesta vacia "
                    f"(finish_reason={finish_reason!r})."
                )

            usage_obj = getattr(completion, "usage", None)
            usage = {
                "prompt_tokens": getattr(usage_obj, "prompt_tokens", None),
                "completion_tokens": getattr(usage_obj, "completion_tokens", None),
                "total_tokens": getattr(usage_obj, "total_tokens", None),
            }
            return {
                "respuesta": content,
                "modelo_llm": modelo_llm,
                "finish_reason": finish_reason,
                "tiempo_generacion_ms": tiempo_ms,
                "max_completion_tokens_usado": tokens_actuales,
                "usage": usage,
            }

        except (groq.RateLimitError, groq.APIConnectionError, groq.APITimeoutError) as exc:
            ultimo_error = exc
            if intento >= max_reintentos:
                break
            retry_after = _extraer_retry_after_segundos(exc)
            espera = (
                retry_after
                if retry_after is not None
                else backoff_inicial * (2**intento)
            ) + random.uniform(0.25, 1.0)
            print(
                f"[Groq retry {intento + 1}/{max_reintentos}] {type(exc).__name__}: "
                f"esperando {espera:.1f}s...",
                file=sys.stderr,
            )
            time.sleep(espera)

        except groq.APIStatusError as exc:
            ultimo_error = exc
            status_code = getattr(exc, "status_code", 0)
            if status_code not in (429, 500, 502, 503, 504) or intento >= max_reintentos:
                raise
            retry_after = _extraer_retry_after_segundos(exc)
            espera = (
                retry_after
                if retry_after is not None
                else backoff_inicial * (2**intento)
            ) + random.uniform(0.25, 1.0)
            print(
                f"[Groq HTTP {status_code} retry {intento + 1}/{max_reintentos}] "
                f"esperando {espera:.1f}s...",
                file=sys.stderr,
            )
            time.sleep(espera)

    raise RuntimeError(
        f"Fallo la llamada a Groq tras {max_reintentos + 1} intentos: {ultimo_error}"
    ) from ultimo_error


def ejecutar_consulta_rag(
    conn: psycopg.Connection,
    pregunta_id: str | UUID,
    funcionario_id: str | UUID,
    estrategia: str,
    top_k: int = 5,
    *,
    top_k_img: int = 2,
    filtrar_expediente: bool = True,
    incluir_imagenes_en_prompt: bool = False,
    modelo_llm: str = MODELO_LLM_DEFAULT,
    temperature: float = 0.0,
    max_completion_tokens: int = 1024,
    reasoning_effort: str | None = "low",
    groq_client: Groq | None = None,
) -> dict[str, Any]:
    """Ejecuta el pipeline RAG completo y persiste consulta + resultados en Neon.

    Returns:
        Diccionario con ``consulta_id``, ``respuesta_generada``, ``contexts``
        (lista de strings para RAGAS), ``imagenes`` y tiempos de ejecucion.
    """
    estrategia = validar_estrategia(estrategia)
    pid = pregunta_id if isinstance(pregunta_id, UUID) else UUID(str(pregunta_id))
    fid = funcionario_id if isinstance(funcionario_id, UUID) else UUID(str(funcionario_id))

    recuperado = recuperar_contexto(
        conn,
        pid,
        estrategia,
        top_k=top_k,
        top_k_img=top_k_img,
        filtrar_expediente=filtrar_expediente,
    )
    contextos_texto = recuperado["contextos_texto"]
    imagenes = recuperado["imagenes"]

    if not contextos_texto:
        raise RuntimeError(
            f"No se recuperaron fragmentos en 'embeddings_texto' para "
            f"pregunta_id={pid}, estrategia={estrategia!r}, "
            f"expediente_id={recuperado['expediente_filtrado_id']}. "
            "Verifica que la ingesta de embeddings del Integrante 1 ya este cargada en Neon."
        )

    prompt_usuario = construir_prompt_usuario(
        recuperado["texto_pregunta"],
        contextos_texto,
        imagenes,
        incluir_imagenes_en_prompt=incluir_imagenes_en_prompt,
    )

    gen = generar_respuesta_groq(
        prompt_usuario,
        modelo_llm=modelo_llm,
        temperature=temperature,
        max_completion_tokens=max_completion_tokens,
        reasoning_effort=reasoning_effort,
        groq_client=groq_client,
    )

    exp_aplicado = (
        UUID(recuperado["expediente_filtrado_id"])
        if recuperado["expediente_filtrado_id"] is not None
        else None
    )

    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO consultas (
                    funcionario_id,
                    expediente_id,
                    pregunta_id,
                    estrategia_chunking,
                    respuesta_generada,
                    modelo_llm
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING id, fecha_hora
                """,
                (
                    fid,
                    exp_aplicado,
                    pid,
                    estrategia,
                    gen["respuesta"],
                    modelo_llm,
                ),
            )
            consulta_id, fecha_hora = cur.fetchone()

            posicion = 1
            for chunk in contextos_texto:
                cur.execute(
                    """
                    INSERT INTO resultados_recuperacion (
                        consulta_id,
                        embedding_texto_id,
                        embedding_imagen_id,
                        score_similitud,
                        posicion
                    )
                    VALUES (%s, %s, NULL, %s, %s)
                    """,
                    (
                        consulta_id,
                        UUID(chunk["embedding_texto_id"]),
                        clamp_score(chunk["score_similitud"], -1.0, 1.0),
                        posicion,
                    ),
                )
                posicion += 1

            for img in imagenes:
                cur.execute(
                    """
                    INSERT INTO resultados_recuperacion (
                        consulta_id,
                        embedding_texto_id,
                        embedding_imagen_id,
                        score_similitud,
                        posicion
                    )
                    VALUES (%s, NULL, %s, %s, %s)
                    """,
                    (
                        consulta_id,
                        UUID(img["embedding_imagen_id"]),
                        clamp_score(img["score_similitud"], -1.0, 1.0),
                        posicion,
                    ),
                )
                posicion += 1

        conn.commit()
    except Exception:
        conn.rollback()
        raise

    return {
        "consulta_id": str(consulta_id),
        "fecha_hora": fecha_hora.isoformat() if fecha_hora is not None else None,
        "pregunta_id": str(pid),
        "funcionario_id": str(fid),
        "expediente_id": recuperado["expediente_filtrado_id"],
        "codigo_radicado": recuperado["codigo_radicado"],
        "estrategia_chunking": estrategia,
        "modelo_llm": modelo_llm,
        "texto_pregunta": recuperado["texto_pregunta"],
        "ground_truth": recuperado["ground_truth"],
        "respuesta_generada": gen["respuesta"],
        "contexts": recuperado["contexts"],
        "contextos_texto": contextos_texto,
        "imagenes": imagenes,
        "tiempo_recuperacion_ms": recuperado["tiempo_recuperacion_ms"],
        "tiempo_generacion_ms": gen["tiempo_generacion_ms"],
        "finish_reason": gen["finish_reason"],
        "usage": gen["usage"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ejecuta una consulta RAG completa y registra los resultados en Neon."
    )
    parser.add_argument("--pregunta-id", required=True, help="UUID de la pregunta en Neon.")
    parser.add_argument(
        "--funcionario-id",
        default=None,
        help="UUID del funcionario (si se omite, usa un investigador por defecto).",
    )
    parser.add_argument(
        "--estrategia",
        default=ESTRATEGIAS_VALIDAS[0],
        choices=ESTRATEGIAS_VALIDAS,
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--top-k-img", type=int, default=2)
    parser.add_argument("--modelo-llm", default=MODELO_LLM_DEFAULT)
    parser.add_argument("--sin-filtro-expediente", action="store_true")
    parser.add_argument("--incluir-imagenes-prompt", action="store_true")
    args = parser.parse_args()

    with get_connection() as conn:
        fid = (
            UUID(args.funcionario_id)
            if args.funcionario_id
            else obtener_funcionario_default(conn)
        )
        res = ejecutar_consulta_rag(
            conn,
            args.pregunta_id,
            fid,
            args.estrategia,
            top_k=args.top_k,
            top_k_img=args.top_k_img,
            filtrar_expediente=not args.sin_filtro_expediente,
            incluir_imagenes_en_prompt=args.incluir_imagenes_prompt,
            modelo_llm=args.modelo_llm,
        )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
