"""Orquestador idempotente y reanudable del experimento comparativo de chunking.

Recorre las 20 preguntas de ``preguntas`` sobre las 3 estrategias de chunking
(``fixed_size``, ``sentence_aware``, ``semantic``) para completar 60 ejecuciones
(20 x 3), aislando el efecto de fragmentacion textual (``top_k_img=0`` y filtro
por ``preguntas.expediente_id`` segun ``docs/protocolo.md``).

Reanudacion inteligente:
- Si ya existe una consulta evaluada con las 3 metricas obligatorias para
  ``(pregunta_id, estrategia_chunking)``, la omite.
- Si existe una consulta generada sin evaluacion completa, reutiliza esa misma
  ``consulta_id`` y ejecuta solo la evaluacion RAGAS sin duplicar filas.

Uso desde ``pj_bases_datos/``:
    python -m src.evaluacion.correr_experimento --limit 1 --delay 5
    python -m src.evaluacion.correr_experimento --delay 8
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
from groq import Groq

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.evaluacion.evaluar_ragas import (
    cargar_datos_consulta_para_evaluar,
    configuracion_embeddings_ragas,
    crear_evaluador_ragas,
    evaluar_y_guardar_consulta,
)
from src.rag.db import (
    ESTRATEGIAS_VALIDAS,
    MODELO_EVAL_DEFAULT,
    MODELO_LLM_DEFAULT,
    PROJECT_ROOT,
    get_connection,
    get_groq_api_key,
    obtener_funcionario_default,
)
from src.rag.generator import ejecutar_consulta_rag

REPORTS_DIR = PROJECT_ROOT / "reports"
TELEMETRIA_PATH = REPORTS_DIR / "telemetria_experimento.jsonl"
METRICAS_OPCIONALES_PATH = REPORTS_DIR / "metricas_opcionales.csv"


def _verificar_prerequisitos(
    conn: psycopg.Connection,
    estrategias: tuple[str, ...],
) -> tuple[list[tuple[UUID, str | None, str]], dict[str, int]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT p.id, e.codigo_radicado, p.texto_pregunta,
                   (p.embedding_texto IS NOT NULL) AS tiene_emb
            FROM preguntas p
            LEFT JOIN expedientes_judiciales e ON e.id = p.expediente_id
            ORDER BY e.codigo_radicado NULLS LAST, p.id ASC
            """
        )
        filas = cur.fetchall()

        if not filas:
            raise RuntimeError("La tabla 'preguntas' esta vacia en Neon.")
        sin_vector = [str(r[0]) for r in filas if not r[3]]
        if sin_vector:
            raise RuntimeError(
                f"Hay {len(sin_vector)} preguntas sin embedding_texto en Neon. "
                "Audita primero: python -m src.rag.vectorizar_preguntas --auditar. "
                "Para completar MiniLM usa --actualizar minilm y confirma con --apply."
            )

        cur.execute(
            """
            SELECT estrategia_chunking, COUNT(*)
            FROM embeddings_texto
            GROUP BY estrategia_chunking
            """
        )
        conteos_chunks = {str(r[0]): int(r[1]) for r in cur.fetchall()}

    faltantes = [e for e in estrategias if conteos_chunks.get(e, 0) == 0]
    if faltantes:
        raise RuntimeError(
            f"No existen fragmentos en 'embeddings_texto' para las estrategias: {faltantes}. "
            f"Conteos actuales en Neon: {conteos_chunks}. "
            "Espera a que el Integrante 1 cargue los embeddings textuales antes de correr el experimento."
        )

    preguntas = [(r[0], r[1], r[2]) for r in filas]
    return preguntas, conteos_chunks


def _estado_pares_existentes(
    conn: psycopg.Connection,
    *,
    reintentar_nulos: bool = False,
) -> dict[tuple[UUID, str], dict[str, Any]]:
    """Mapa (pregunta_id, estrategia) -> estado de consulta/evaluacion mas reciente."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT ON (c.pregunta_id, c.estrategia_chunking)
                   c.pregunta_id,
                   c.estrategia_chunking,
                   c.id AS consulta_id,
                   (ev.id IS NOT NULL) AS tiene_eval,
                   (ev.faithfulness IS NOT NULL
                    AND ev.answer_relevancy IS NOT NULL
                    AND ev.context_recall IS NOT NULL) AS eval_completa
            FROM consultas c
            LEFT JOIN evaluaciones ev ON ev.consulta_id = c.id
            ORDER BY c.pregunta_id,
                     c.estrategia_chunking,
                     (ev.id IS NOT NULL) DESC,
                     c.fecha_hora DESC
            """
        )
        filas = cur.fetchall()

    estado: dict[tuple[UUID, str], dict[str, Any]] = {}
    for pid, est, cid, tiene_eval, eval_completa in filas:
        esta_lista = bool(eval_completa) if reintentar_nulos else bool(tiene_eval)
        estado[(pid, str(est))] = {
            "consulta_id": cid,
            "tiene_eval": bool(tiene_eval),
            "eval_completa": bool(eval_completa),
            "omitir": esta_lista,
        }
    return estado


def _registrar_telemetria(registro: dict[str, Any]) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with TELEMETRIA_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(registro, ensure_ascii=False) + "\n")


def _registrar_metricas_opcionales(fila: dict[str, Any]) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    columnas = [
        "fecha_utc",
        "consulta_id",
        "pregunta_id",
        "codigo_radicado",
        "estrategia_chunking",
        "modelo_evaluador",
        "context_precision",
        "answer_correctness",
    ]
    existe = METRICAS_OPCIONALES_PATH.exists()
    with METRICAS_OPCIONALES_PATH.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columnas)
        if not existe:
            writer.writeheader()
        writer.writerow({k: fila.get(k) for k in columnas})


def correr_experimento(
    *,
    estrategias: tuple[str, ...] = ESTRATEGIAS_VALIDAS,
    top_k: int = 5,
    top_k_img: int = 0,
    delay: float = 5.0,
    limit: int | None = None,
    modelo_llm: str = MODELO_LLM_DEFAULT,
    modelo_eval: str = MODELO_EVAL_DEFAULT,
    funcionario_id: UUID | None = None,
    filtrar_expediente: bool = True,
    incluir_opcionales: bool = False,
    reintentar_nulos: bool = False,
    continuar_si_falla: bool = False,
) -> dict[str, Any]:
    """Ejecuta el experimento comparativo sobre Neon de forma reanudable."""
    with get_connection() as conn:
        preguntas, conteos_chunks = _verificar_prerequisitos(conn, estrategias)
        fid = funcionario_id or obtener_funcionario_default(conn)
        existentes = _estado_pares_existentes(conn, reintentar_nulos=reintentar_nulos)

        pares_objetivo = [
            (pid, radicado, texto, est)
            for est in estrategias
            for pid, radicado, texto in preguntas
        ]
        total_objetivo = len(pares_objetivo)
        omitidas = 0
        pendientes: list[tuple[UUID, str | None, str, str, UUID | None]] = []
        for pid, radicado, texto, est in pares_objetivo:
            info = existentes.get((pid, est))
            if info and info["omitir"]:
                omitidas += 1
            else:
                consulta_previa = info["consulta_id"] if info else None
                pendientes.append((pid, radicado, texto, est, consulta_previa))

        if limit is not None:
            pendientes = pendientes[: max(0, limit)]

        print("=== Experimento Comparativo de Chunking (RAG + RAGAS) ===")
        print(f"Chunks en Neon por estrategia : {conteos_chunks}")
        print(f"Modelo LLM generador          : {modelo_llm} (temperature=0.0)")
        print(f"Modelo LLM evaluador (RAGAS)  : {modelo_eval}")
        print(f"Configuracion recuperacion    : top_k={top_k}, top_k_img={top_k_img}, filtro_expediente={filtrar_expediente}")
        print(f"Pares totales / omitidos      : {total_objetivo} / {omitidas}")
        print(f"Pares a ejecutar en esta corrida: {len(pendientes)}")

        if not pendientes:
            print("No hay ejecuciones pendientes. El experimento ya esta completo.")
            return {
                "total_objetivo": total_objetivo,
                "omitidas": omitidas,
                "ejecutadas": 0,
                "errores": 0,
            }

        groq_client = Groq(api_key=get_groq_api_key())
        evaluator_bundle = crear_evaluador_ragas(modelo_eval=modelo_eval)
        embeddings_evaluador = configuracion_embeddings_ragas(evaluator_bundle)

        ejecutadas = 0
        errores = 0
        nulos_detectados = 0

        for idx, (pid, radicado, texto_pregunta, est, consulta_previa) in enumerate(pendientes, start=1):
            etiqueta = f"[{idx}/{len(pendientes)}] {est:14s} | {radicado or 'SIN-EXP'} | {str(pid)[:8]}"
            print(f"\n--> {etiqueta}")
            try:
                if consulta_previa is not None:
                    print(f"    Reutilizando consulta existente {consulta_previa} (solo faltaba evaluacion)...")
                    datos = cargar_datos_consulta_para_evaluar(conn, consulta_previa)
                    consulta_id = datos["consulta_id"]
                    question = datos["question"]
                    answer = datos["answer"]
                    contexts = datos["contexts"]
                    ground_truth = datos["ground_truth"]
                    t_rec_ms = None
                    t_gen_ms = None
                    usage = None
                else:
                    rag_res = ejecutar_consulta_rag(
                        conn,
                        pid,
                        fid,
                        est,
                        top_k=top_k,
                        top_k_img=top_k_img,
                        filtrar_expediente=filtrar_expediente,
                        incluir_imagenes_en_prompt=False,
                        modelo_llm=modelo_llm,
                        temperature=0.0,
                        groq_client=groq_client,
                    )
                    consulta_id = rag_res["consulta_id"]
                    question = rag_res["texto_pregunta"]
                    answer = rag_res["respuesta_generada"]
                    contexts = rag_res["contexts"]
                    ground_truth = rag_res["ground_truth"]
                    t_rec_ms = rag_res["tiempo_recuperacion_ms"]
                    t_gen_ms = rag_res["tiempo_generacion_ms"]
                    usage = rag_res["usage"]
                    print(
                        f"    RAG OK: consulta={consulta_id} | chunks={len(contexts)} | "
                        f"rec={t_rec_ms}ms | gen={t_gen_ms}ms"
                    )

                eval_res = evaluar_y_guardar_consulta(
                    conn,
                    consulta_id,
                    question=question,
                    answer=answer,
                    contexts=contexts,
                    ground_truth=ground_truth,
                    modelo_eval=modelo_eval,
                    incluir_opcionales=incluir_opcionales,
                    evaluator_bundle=evaluator_bundle,
                )
                ejecutadas += 1

                if any(
                    eval_res[m] is None
                    for m in ("faithfulness", "answer_relevancy", "context_recall")
                ):
                    nulos_detectados += 1

                print(
                    f"    RAGAS OK: faithfulness={eval_res['faithfulness']} | "
                    f"answer_relevancy={eval_res['answer_relevancy']} | "
                    f"context_recall={eval_res['context_recall']}"
                )

                _registrar_telemetria(
                    {
                        "fecha_utc": datetime.now(timezone.utc).isoformat(),
                        "consulta_id": consulta_id,
                        "pregunta_id": str(pid),
                        "codigo_radicado": radicado,
                        "estrategia_chunking": est,
                        "modelo_llm": modelo_llm,
                        "modelo_evaluador": modelo_eval,
                        "embeddings_evaluador": embeddings_evaluador,
                        "top_k": top_k,
                        "chunks_recuperados": len(contexts),
                        "tiempo_recuperacion_ms": t_rec_ms,
                        "tiempo_generacion_ms": t_gen_ms,
                        "usage": usage,
                        "faithfulness": eval_res["faithfulness"],
                        "answer_relevancy": eval_res["answer_relevancy"],
                        "context_recall": eval_res["context_recall"],
                    }
                )

                if incluir_opcionales:
                    _registrar_metricas_opcionales(
                        {
                            "fecha_utc": datetime.now(timezone.utc).isoformat(),
                            "consulta_id": consulta_id,
                            "pregunta_id": str(pid),
                            "codigo_radicado": radicado,
                            "estrategia_chunking": est,
                            "modelo_evaluador": modelo_eval,
                            "context_precision": eval_res.get("context_precision"),
                            "answer_correctness": eval_res.get("answer_correctness"),
                        }
                    )

            except Exception as exc:
                errores += 1
                print(f"    [ERROR] {etiqueta}: {exc}", file=sys.stderr)
                if not continuar_si_falla:
                    raise

            if delay > 0 and idx < len(pendientes):
                time.sleep(delay)

        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT c.estrategia_chunking,
                       COUNT(*) AS total_eval,
                       COUNT(*) FILTER (
                           WHERE ev.faithfulness IS NOT NULL
                             AND ev.answer_relevancy IS NOT NULL
                             AND ev.context_recall IS NOT NULL
                       ) AS completas
                FROM evaluaciones ev
                JOIN consultas c ON c.id = ev.consulta_id
                GROUP BY c.estrategia_chunking
                ORDER BY c.estrategia_chunking
                """
            )
            progreso_bd = cur.fetchall()

        print("\n=== Resumen de progreso en Neon ===")
        for est, total_ev, comp in progreso_bd:
            print(f"  {est:16s}: {total_ev} evaluaciones ({comp} sin NULL)")

        return {
            "total_objetivo": total_objetivo,
            "omitidas": omitidas,
            "ejecutadas": ejecutadas,
            "errores": errores,
            "nulos_detectados": nulos_detectados,
            "progreso_bd": [
                {"estrategia": r[0], "evaluaciones": int(r[1]), "completas": int(r[2])}
                for r in progreso_bd
            ],
        }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ejecuta el experimento comparativo de chunking (20 preguntas x 3 estrategias = 60)."
    )
    parser.add_argument(
        "--estrategia",
        action="append",
        choices=ESTRATEGIAS_VALIDAS,
        default=None,
        help="Limita la corrida a una o mas estrategias especificas (repetible).",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--top-k-img",
        type=int,
        default=0,
        help="Por defecto 0 para aislar chunking textual segun docs/protocolo.md.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=5.0,
        help="Pausa en segundos entre ejecuciones para respetar la cuota gratuita de Groq.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Ejecuta como maximo N corridas pendientes (ej. --limit 1 para piloto).",
    )
    parser.add_argument("--modelo-llm", default=MODELO_LLM_DEFAULT)
    parser.add_argument("--modelo-eval", default=MODELO_EVAL_DEFAULT)
    parser.add_argument("--funcionario-id", default=None)
    parser.add_argument("--sin-filtro-expediente", action="store_true")
    parser.add_argument(
        "--extra-metrics",
        action="store_true",
        help="Calcula tambien context_precision y answer_correctness en reports/metricas_opcionales.csv.",
    )
    parser.add_argument(
        "--reintentar-nulos",
        action="store_true",
        help="Reevalua consultas existentes cuya fila en evaluaciones tenga algun NULL.",
    )
    parser.add_argument(
        "--continuar-si-falla",
        action="store_true",
        help="Continua con el siguiente par si una ejecucion falla.",
    )
    args = parser.parse_args()

    estrategias = tuple(args.estrategia) if args.estrategia else ESTRATEGIAS_VALIDAS
    fid = UUID(args.funcionario_id) if args.funcionario_id else None

    correr_experimento(
        estrategias=estrategias,
        top_k=args.top_k,
        top_k_img=args.top_k_img,
        delay=args.delay,
        limit=args.limit,
        modelo_llm=args.modelo_llm,
        modelo_eval=args.modelo_eval,
        funcionario_id=fid,
        filtrar_expediente=not args.sin_filtro_expediente,
        incluir_opcionales=args.extra_metrics,
        reintentar_nulos=args.reintentar_nulos,
        continuar_si_falla=args.continuar_si_falla,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
