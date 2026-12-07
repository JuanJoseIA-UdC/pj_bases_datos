"""Modulo de evaluacion automatica con RAGAS sin requerir OpenAI.

Configura RAGAS usando:
- LLM evaluador: Groq API via ``langchain-groq`` + ``LangchainLLMWrapper``
- Embeddings evaluadores: MiniLM verificado por ``src.modelos`` en CPU,
  mediante ``Embeddings`` de LangChain y ``LangchainEmbeddingsWrapper`` de RAGAS.

Persiste las metricas obligatorias (``faithfulness``, ``answer_relevancy``,
``context_recall``) en la tabla ``evaluaciones`` de Neon.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.modelos import ErrorModelo, MODELO_EMBEDDING_TEXTO
from src.rag.db import (
    MODELO_EVAL_DEFAULT,
    get_connection,
    get_groq_api_key,
)

METRICAS_OBLIGATORIAS: tuple[str, ...] = (
    "faithfulness",
    "answer_relevancy",
    "context_recall",
)
METRICAS_OPCIONALES: tuple[str, ...] = (
    "context_precision",
    "answer_correctness",
)


def sanitizar_score_ragas(valor: Any) -> float | None:
    """Normaliza un puntaje RAGAS a [0.0, 1.0] o None si es NaN/Inf/faltante.

    Segun docs/protocolo.md (seccion 6), no se sustituyen fallos por ceros:
    un valor NaN se almacena como NULL en PostgreSQL para poder auditarlo y reintentarlo.
    """
    if valor is None:
        return None
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        return None
    if math.isnan(numero) or math.isinf(numero):
        return None
    return round(max(0.0, min(1.0, numero)), 6)


def _resolver_metricas_ragas(incluir_opcionales: bool = False) -> list[Any]:
    """Construye las instancias de metricas de RAGAS compatibles con versiones 0.2+."""
    import ragas.metrics as rm

    metricas: list[Any] = []

    # 1. Faithfulness
    if hasattr(rm, "Faithfulness"):
        metricas.append(rm.Faithfulness())
    else:
        metricas.append(rm.faithfulness)

    # 2. Answer Relevancy (strictness=1 evita n>1 que Groq rechaza en Chat Completions)
    if hasattr(rm, "ResponseRelevancy"):
        metricas.append(rm.ResponseRelevancy(strictness=1))
    elif hasattr(rm, "AnswerRelevancy"):
        metricas.append(rm.AnswerRelevancy(strictness=1))
    else:
        metricas.append(rm.answer_relevancy)

    # 3. Context Recall (usa ground_truth / reference)
    if hasattr(rm, "LLMContextRecall"):
        metricas.append(rm.LLMContextRecall())
    elif hasattr(rm, "ContextRecall"):
        metricas.append(rm.ContextRecall())
    else:
        metricas.append(rm.context_recall)

    if incluir_opcionales:
        # 4. Context Precision (opcional)
        if hasattr(rm, "LLMContextPrecisionWithReference"):
            metricas.append(rm.LLMContextPrecisionWithReference())
        elif hasattr(rm, "ContextPrecision"):
            metricas.append(rm.ContextPrecision())
        elif hasattr(rm, "context_precision"):
            metricas.append(rm.context_precision)

        # 5. Answer Correctness (opcional)
        if hasattr(rm, "AnswerCorrectness"):
            metricas.append(rm.AnswerCorrectness())
        elif hasattr(rm, "answer_correctness"):
            metricas.append(rm.answer_correctness)

    return metricas


def crear_evaluador_ragas(
    *,
    modelo_eval: str = MODELO_EVAL_DEFAULT,
    modelo_embeddings: str = MODELO_EMBEDDING_TEXTO,
    temperature: float = 0.0,
    max_tokens: int = 2048,
) -> tuple[Any, Any]:
    """Inicializa el LLM de Groq y el único modelo de embeddings del contrato."""
    if modelo_embeddings != MODELO_EMBEDDING_TEXTO:
        raise ErrorModelo(f"RAGAS requiere el modelo verificado {MODELO_EMBEDDING_TEXTO}.")

    from langchain_groq import ChatGroq
    from ragas.embeddings.base import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    from src.evaluacion._embeddings_minilm import EmbeddingsMiniLM

    chat_kwargs: dict[str, Any] = {
        "model": modelo_eval,
        "api_key": get_groq_api_key(),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "max_retries": 6,
    }
    if "gpt-oss" in modelo_eval.lower():
        chat_kwargs["reasoning_effort"] = "low"

    try:
        groq_llm = ChatGroq(**chat_kwargs)
    except TypeError:
        chat_kwargs.pop("reasoning_effort", None)
        groq_llm = ChatGroq(**chat_kwargs)

    evaluator_llm = LangchainLLMWrapper(groq_llm)
    evaluator_embeddings = LangchainEmbeddingsWrapper(EmbeddingsMiniLM())
    return evaluator_llm, evaluator_embeddings


def _embeddings_verificados(evaluator_embeddings: Any) -> Any:
    from ragas.embeddings.base import LangchainEmbeddingsWrapper

    from src.evaluacion._embeddings_minilm import EmbeddingsMiniLM

    if (
        type(evaluator_embeddings) is not LangchainEmbeddingsWrapper
        or type(evaluator_embeddings.embeddings) is not EmbeddingsMiniLM
    ):
        raise ErrorModelo("evaluator_bundle debe usar los embeddings de crear_evaluador_ragas.")
    return evaluator_embeddings.embeddings


def configuracion_embeddings_ragas(evaluator_bundle: tuple[Any, Any]) -> dict[str, str | int]:
    """Obtiene la configuración de la instancia que RAGAS usa para codificar."""
    _, evaluator_embeddings = evaluator_bundle
    return _embeddings_verificados(evaluator_embeddings).configuracion()


def _extraer_puntaje_columna(fila_dict: dict[str, Any], aliases: tuple[str, ...]) -> float | None:
    for clave in aliases:
        if clave in fila_dict:
            return sanitizar_score_ragas(fila_dict[clave])
    return None


def evaluar_muestras_ragas(
    muestras: list[dict[str, Any]],
    *,
    modelo_eval: str = MODELO_EVAL_DEFAULT,
    incluir_opcionales: bool = False,
    evaluator_bundle: tuple[Any, Any] | None = None,
    max_workers: int = 1,
    timeout: int = 180,
) -> list[dict[str, float | None]]:
    """Evalua una o varias muestras con RAGAS.

    Cada elemento de ``muestras`` debe incluir:
    ``question`` (str), ``answer`` (str), ``contexts`` (list[str]), ``ground_truth`` (str).
    ``evaluator_bundle`` permite reutilizar la tupla de ``crear_evaluador_ragas``.
    """
    if not muestras:
        return []

    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.run_config import RunConfig

    if evaluator_bundle is None:
        evaluator_bundle = crear_evaluador_ragas(modelo_eval=modelo_eval)
    evaluator_llm, evaluator_embeddings = evaluator_bundle
    _embeddings_verificados(evaluator_embeddings)
    metricas = _resolver_metricas_ragas(incluir_opcionales=incluir_opcionales)

    samples = [
        SingleTurnSample(
            user_input=str(m["question"]),
            response=str(m["answer"]),
            retrieved_contexts=[str(c) for c in m["contexts"]],
            reference=str(m["ground_truth"]),
        )
        for m in muestras
    ]
    eval_dataset = EvaluationDataset(samples=samples)
    run_config = RunConfig(
        timeout=timeout,
        max_retries=5,
        max_wait=60,
        max_workers=max_workers,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        resultado = evaluate(
            dataset=eval_dataset,
            metrics=metricas,
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
            run_config=run_config,
            raise_exceptions=False,
            show_progress=False,
        )

    df = resultado.to_pandas()
    filas_salida: list[dict[str, float | None]] = []
    for _, row in df.iterrows():
        row_dict = row.to_dict()
        scores: dict[str, float | None] = {
            "faithfulness": _extraer_puntaje_columna(row_dict, ("faithfulness",)),
            "answer_relevancy": _extraer_puntaje_columna(
                row_dict, ("answer_relevancy", "response_relevancy")
            ),
            "context_recall": _extraer_puntaje_columna(
                row_dict, ("context_recall", "llm_context_recall")
            ),
        }
        if incluir_opcionales:
            scores["context_precision"] = _extraer_puntaje_columna(
                row_dict,
                ("context_precision", "llm_context_precision_with_reference"),
            )
            scores["answer_correctness"] = _extraer_puntaje_columna(
                row_dict, ("answer_correctness",)
            )
        filas_salida.append(scores)

    return filas_salida


def guardar_evaluacion(
    conn: psycopg.Connection,
    consulta_id: str | UUID,
    *,
    faithfulness: float | None,
    answer_relevancy: float | None,
    context_recall: float | None,
    modelo_evaluador: str,
) -> dict[str, Any]:
    """Inserta o actualiza (UPSERT por consulta_id) una fila en ``evaluaciones``."""
    cid = consulta_id if isinstance(consulta_id, UUID) else UUID(str(consulta_id))
    f_val = sanitizar_score_ragas(faithfulness)
    ar_val = sanitizar_score_ragas(answer_relevancy)
    cr_val = sanitizar_score_ragas(context_recall)

    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO evaluaciones (
                    consulta_id,
                    faithfulness,
                    answer_relevancy,
                    context_recall,
                    modelo_evaluador
                )
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (consulta_id) DO UPDATE
                SET faithfulness     = EXCLUDED.faithfulness,
                    answer_relevancy = EXCLUDED.answer_relevancy,
                    context_recall   = EXCLUDED.context_recall,
                    modelo_evaluador = EXCLUDED.modelo_evaluador,
                    fecha_evaluacion = clock_timestamp()
                RETURNING id, fecha_evaluacion
                """,
                (cid, f_val, ar_val, cr_val, modelo_evaluador),
            )
            eval_id, fecha_eval = cur.fetchone()
        conn.commit()
    except Exception:
        conn.rollback()
        raise

    return {
        "evaluacion_id": str(eval_id),
        "consulta_id": str(cid),
        "faithfulness": f_val,
        "answer_relevancy": ar_val,
        "context_recall": cr_val,
        "modelo_evaluador": modelo_evaluador,
        "fecha_evaluacion": fecha_eval.isoformat() if fecha_eval is not None else None,
    }


def evaluar_y_guardar_consulta(
    conn: psycopg.Connection,
    consulta_id: str | UUID,
    *,
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str,
    modelo_eval: str = MODELO_EVAL_DEFAULT,
    incluir_opcionales: bool = False,
    evaluator_bundle: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Evalua una consulta con RAGAS y guarda las metricas principales en Neon."""
    resultados = evaluar_muestras_ragas(
        [
            {
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": ground_truth,
            }
        ],
        modelo_eval=modelo_eval,
        incluir_opcionales=incluir_opcionales,
        evaluator_bundle=evaluator_bundle,
    )
    scores = resultados[0]
    guardado = guardar_evaluacion(
        conn,
        consulta_id,
        faithfulness=scores["faithfulness"],
        answer_relevancy=scores["answer_relevancy"],
        context_recall=scores["context_recall"],
        modelo_evaluador=modelo_eval,
    )
    if incluir_opcionales:
        guardado["context_precision"] = scores.get("context_precision")
        guardado["answer_correctness"] = scores.get("answer_correctness")
    return guardado


def cargar_datos_consulta_para_evaluar(
    conn: psycopg.Connection,
    consulta_id: str | UUID,
) -> dict[str, Any]:
    """Reconstruye pregunta, respuesta, contextos y ground_truth desde Neon."""
    cid = consulta_id if isinstance(consulta_id, UUID) else UUID(str(consulta_id))
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id,
                   c.pregunta_id,
                   c.estrategia_chunking,
                   c.respuesta_generada,
                   p.texto_pregunta,
                   p.ground_truth
            FROM consultas c
            JOIN preguntas p ON p.id = c.pregunta_id
            WHERE c.id = %s
            """,
            (cid,),
        )
        fila = cur.fetchone()
        if fila is None:
            raise ValueError(f"No existe la consulta con id={cid}.")

        cur.execute(
            """
            SELECT et.chunk_texto
            FROM resultados_recuperacion rr
            JOIN embeddings_texto et ON et.id = rr.embedding_texto_id
            WHERE rr.consulta_id = %s
              AND rr.embedding_texto_id IS NOT NULL
            ORDER BY rr.posicion ASC
            """,
            (cid,),
        )
        contexts = [r[0] for r in cur.fetchall()]

    if not fila[3]:
        raise RuntimeError(f"La consulta {cid} no tiene respuesta_generada.")
    if not contexts:
        raise RuntimeError(f"La consulta {cid} no tiene fragmentos textuales en resultados_recuperacion.")

    return {
        "consulta_id": str(fila[0]),
        "pregunta_id": str(fila[1]),
        "estrategia_chunking": fila[2],
        "answer": fila[3],
        "question": fila[4],
        "ground_truth": fila[5],
        "contexts": contexts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evalua con RAGAS una consulta existente en Neon y guarda en 'evaluaciones'."
    )
    parser.add_argument("--consulta-id", required=True, help="UUID de la fila en 'consultas'.")
    parser.add_argument("--modelo-eval", default=MODELO_EVAL_DEFAULT)
    parser.add_argument(
        "--extra-metrics",
        action="store_true",
        help="Calcula tambien context_precision y answer_correctness (solo salida/archivo).",
    )
    args = parser.parse_args()

    with get_connection() as conn:
        datos = cargar_datos_consulta_para_evaluar(conn, args.consulta_id)
        res = evaluar_y_guardar_consulta(
            conn,
            datos["consulta_id"],
            question=datos["question"],
            answer=datos["answer"],
            contexts=datos["contexts"],
            ground_truth=datos["ground_truth"],
            modelo_eval=args.modelo_eval,
            incluir_opcionales=args.extra_metrics,
        )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
