"""Ejecuta y reanuda el experimento de 20 preguntas y tres estrategias."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from typing import Any
from uuid import UUID

from groq import Groq
from psycopg import Connection
from psycopg.rows import dict_row

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import modelos
from src.evaluacion.evaluar_ragas import (
    METRICAS_OBLIGATORIAS,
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
MANIFIESTO = "manifiesto_experimento.json"
TELEMETRIA = "telemetria_experimento.jsonl"
ERRORES = "errores_experimento.jsonl"
METRICAS_OPCIONALES = "metricas_opcionales.csv"
TOTAL_PREGUNTAS = 20
TEMPERATURA = 0.0
LIMITE_GENERACION = 1024
LIMITE_EVALUADOR = 2048  # Presupuesto existente del juez de RAGAS.
RAZONAMIENTO = "low"
CLAVE_BLOQUEO = int.from_bytes(hashlib.sha256(b"experimento_ragas_chunking").digest()[:8], "big", signed=True)


class ErrorExperimento(RuntimeError):
    """Error con un mensaje apto para mostrar en la consola."""


class GeneracionTruncada(ErrorExperimento):
    """El proveedor agotó el presupuesto sin devolver una respuesta almacenable."""


def _cliente_generador(modelo: str) -> Any:
    cliente = Groq(api_key=get_groq_api_key())
    razonamiento = RAZONAMIENTO if "gpt-oss" in modelo.lower() else None

    def crear(**opciones):
        # El generador genérico admite fallbacks que cambiarían la configuración fijada.
        if opciones.get("max_completion_tokens") != LIMITE_GENERACION or opciones.get("reasoning_effort") != razonamiento:
            raise ErrorExperimento("El generador intentó cambiar el límite o el razonamiento del manifiesto.")
        respuesta = cliente.chat.completions.create(**opciones)
        opcion = respuesta.choices[0]
        if opcion.finish_reason == "length" and not (opcion.message.content or "").strip():
            raise GeneracionTruncada("Groq alcanzó el límite de completado sin devolver texto.")
        return respuesta

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=crear)))


@contextmanager
def _bloquear_experimento(conn: Connection):
    if "-pooler" in conn.info.host.split(".", 1)[0].lower():
        raise ErrorExperimento("El bloqueo de sesión requiere el endpoint directo de Neon.")
    with conn.cursor() as cur:
        cur.execute("SELECT pg_try_advisory_lock(%s)", (CLAVE_BLOQUEO,))
        adquirido, = cur.fetchone()
    if not adquirido:
        raise ErrorExperimento("Ya hay un experimento de chunking en ejecución en esta base.")
    try:
        conn.commit()
        yield
    finally:
        if not conn.closed:
            # El bloqueo pertenece a la sesión y sobrevive a los commits internos.
            conn.rollback()
            with conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_unlock(%s)", (CLAVE_BLOQUEO,))
            conn.commit()


def _verificar_prerequisitos(conn: Connection, filtrar_expediente: bool):
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("""
            SELECT p.id AS pregunta_id, e.codigo_radicado, p.expediente_id, p.texto_pregunta,
                   p.ground_truth, p.embedding_texto::text AS embedding_texto
            FROM preguntas AS p
            LEFT JOIN expedientes_judiciales AS e ON e.id = p.expediente_id
            ORDER BY e.codigo_radicado NULLS LAST, p.id
        """)
        preguntas = cur.fetchall()
        if len(preguntas) != TOTAL_PREGUNTAS:
            raise ErrorExperimento(f"Se esperaban {TOTAL_PREGUNTAS} preguntas y se encontraron {len(preguntas)}.")
        if any(p["embedding_texto"] is None for p in preguntas):
            raise ErrorExperimento("Hay preguntas sin embedding_texto. Consulta la auditoría de preguntas.")
        if filtrar_expediente and any(p["expediente_id"] is None for p in preguntas):
            raise ErrorExperimento("Hay preguntas sin expediente para aplicar el filtro.")

        cur.execute("""
            SELECT estrategia_chunking, metadata -> 'chunking' AS configuracion, COUNT(*) AS cantidad
            FROM embeddings_texto
            GROUP BY estrategia_chunking, metadata -> 'chunking'
            ORDER BY estrategia_chunking, configuracion
        """)
        estrategias: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for fila in cur.fetchall():
            estrategias[fila["estrategia_chunking"]].append({
                "configuracion": fila["configuracion"], "cantidad_fragmentos": fila["cantidad"],
            })
        for estrategia in ESTRATEGIAS_VALIDAS:
            grupos = estrategias[estrategia]
            if (len(grupos) != 1 or not isinstance(grupos[0]["configuracion"], dict)
                    or grupos[0]["configuracion"].get("estrategia") != estrategia):
                raise ErrorExperimento(f"Inventario de fragmentos ausente o configuración ambigua para {estrategia}.")

        cur.execute("""
            SELECT current_database() AS nombre, current_schema() AS esquema,
                   current_setting('server_version_num') AS postgresql,
                   (SELECT extversion FROM pg_extension WHERE extname = 'vector') AS pgvector
        """)
        base = {**cur.fetchone(), "host": conn.info.host, "puerto": conn.info.port}

    preguntas_huella = [
        [str(p["pregunta_id"]), str(p["expediente_id"]) if p["expediente_id"] else None,
         p["texto_pregunta"], p["ground_truth"], p["embedding_texto"]]
        for p in sorted(preguntas, key=lambda fila: fila["pregunta_id"])
    ]
    inventario = {
        "base_datos": base,
        "preguntas": {"cantidad": len(preguntas), "ids": [p[0] for p in preguntas_huella],
                      "sha256": _huella(preguntas_huella)},
        "estrategias": {est: estrategias[est][0] for est in ESTRATEGIAS_VALIDAS},
    }
    return preguntas, inventario


def _estado_pares_existentes(conn: Connection) -> list[dict[str, Any]]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("""
            SELECT c.id AS consulta_id, c.pregunta_id, c.estrategia_chunking, c.expediente_id,
                   c.funcionario_id, c.modelo_llm, c.fecha_hora,
                   COALESCE(btrim(c.respuesta_generada) <> '', FALSE) AS tiene_respuesta,
                   rr.chunks_recuperados, rr.imagenes_recuperadas,
                   ev.id AS evaluacion_id, ev.fecha_evaluacion, ev.modelo_evaluador,
                   ev.faithfulness, ev.answer_relevancy, ev.context_recall
            FROM consultas AS c
            CROSS JOIN LATERAL (
                SELECT COUNT(embedding_texto_id) AS chunks_recuperados,
                       COUNT(embedding_imagen_id) AS imagenes_recuperadas
                FROM resultados_recuperacion
                WHERE consulta_id = c.id
            ) AS rr
            LEFT JOIN evaluaciones AS ev ON ev.consulta_id = c.id
            ORDER BY c.pregunta_id, c.estrategia_chunking, c.id
        """)
        return cur.fetchall()


def _pares(filas):
    grupos = defaultdict(list)
    for fila in filas:
        grupos[fila["pregunta_id"], fila["estrategia_chunking"]].append(fila)
    duplicados = [
        {"pregunta_id": str(pid), "estrategia_chunking": est,
         "consultas": [str(fila["consulta_id"]) for fila in grupo]}
        for (pid, est), grupo in grupos.items() if len(grupo) > 1
    ]
    return {par: grupo[0] for par, grupo in grupos.items()}, duplicados


def _verificar_consultas(filas, preguntas, configuracion):
    for fila in filas:
        pregunta = preguntas[fila["pregunta_id"]]
        expediente = pregunta["expediente_id"] if configuracion["filtrar_expediente"] else None
        if (fila["modelo_llm"] != configuracion["modelo_llm"]
                or fila["expediente_id"] != expediente
                or str(fila["funcionario_id"]) != configuracion["funcionario_id"]
                or not 0 < fila["chunks_recuperados"] <= configuracion["top_k"]
                or fila["imagenes_recuperadas"] > configuracion["top_k_img"]
                or not fila["tiene_respuesta"]):
            raise ErrorExperimento(f"Los datos de la consulta {fila['consulta_id']} son incompatibles con el manifiesto.")
        if fila["evaluacion_id"] and fila["modelo_evaluador"] != configuracion["modelo_evaluador"]:
            raise ErrorExperimento(f"Modelo evaluador incompatible en la consulta {fila['consulta_id']}.")


def _huella(datos):
    return hashlib.sha256(json.dumps(datos, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _versiones():
    paquetes = (
        "psycopg", "psycopg-binary", "pgvector", "groq", "ragas", "datasets", "langchain", "langchain-core",
        "langchain-groq", "sentence-transformers", "transformers", "torch", "numpy", "pandas", "huggingface-hub",
    )
    versiones = {"python": sys.version.split()[0]}
    for paquete in paquetes:
        try:
            versiones[paquete] = version(paquete)
        except PackageNotFoundError:
            versiones[paquete] = None
    return versiones


def _codigo():
    rutas = (
        "src/evaluacion/correr_experimento.py", "src/evaluacion/evaluar_ragas.py", "src/evaluacion/_embeddings_minilm.py",
        "src/rag/generator.py", "src/rag/retriever.py", "src/rag/db.py", "src/rag/vectorizar_preguntas.py", "src/modelos.py",
    )
    return _huella({ruta: (PROJECT_ROOT / ruta).read_text(encoding="utf-8") for ruta in rutas})


def _commit_git():
    try:
        git = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, check=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return git.stdout.strip()


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _escribir_atomico(ruta: Path, contenido: str):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=ruta.parent, delete=False) as archivo:
        temporal = Path(archivo.name)
        try:
            archivo.write(contenido)
            archivo.flush()
            os.fsync(archivo.fileno())
            archivo.close()
            temporal.replace(ruta)
        finally:
            archivo.close()
            temporal.unlink(missing_ok=True)


def _manifiesto(ruta, configuracion, hay_consultas):
    if ruta.exists():
        try:
            previo = json.loads(ruta.read_text(encoding="utf-8"))
            registrada = previo["configuracion"]
            if not isinstance(registrada, dict) or previo["version"] != 1 or _huella(registrada) != previo["sha256"]:
                raise ValueError("Huella o versión inválida")
        except (ValueError, KeyError, TypeError):
            raise ErrorExperimento("El manifiesto experimental no se puede verificar.") from None
        diferencias = sorted(k for k in configuracion if k not in registrada or registrada[k] != configuracion[k])
        if registrada.keys() - configuracion.keys():
            diferencias.append("campos adicionales")
        if diferencias:
            raise ErrorExperimento("Configuración incompatible con el manifiesto. Campos: " + ", ".join(diferencias))
        return previo["sha256"]
    if hay_consultas:
        raise ErrorExperimento("Hay consultas almacenadas. Restaura el manifiesto original para comprobar la reanudación.")
    huella = _huella(configuracion)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    _escribir_atomico(ruta, json.dumps({
        "version": 1, "fecha_utc": _utc(), "git_commit": _commit_git(), "sha256": huella, "configuracion": configuracion,
    }, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return huella


def _fusionar_telemetria(anterior, nuevo):
    fila = {**anterior, **nuevo}
    for clave in ("tiempo_recuperacion_ms", "tiempo_generacion_ms", "finish_reason"):
        if anterior.get(clave) is not None:
            fila[clave] = anterior[clave]
    uso_anterior = anterior.get("usage") or {}
    usage = uso_anterior | (nuevo.get("usage") or {})
    usage.update({clave: valor for clave, valor in uso_anterior.items() if valor is not None})
    fila["usage"] = usage or None
    return fila


def _leer_telemetria(ruta, huella):
    filas = {}
    if ruta.exists():
        for linea in ruta.read_text(encoding="utf-8").splitlines():
            if not linea.strip():
                continue
            try:
                fila = json.loads(linea)
                cid = str(UUID(fila["consulta_id"]))
                origen = fila.get("manifiesto_sha256")
            except (ValueError, KeyError, TypeError, AttributeError):
                raise ErrorExperimento("La telemetría local contiene una fila ilegible.") from None
            if origen is not None and origen != huella:
                raise ErrorExperimento("La telemetría local pertenece a otro manifiesto experimental.")
            filas[cid] = _fusionar_telemetria(filas.get(cid, {}), fila)
    return filas


def _registrar_telemetria(ruta, filas):
    _escribir_atomico(ruta, "".join(json.dumps(f, ensure_ascii=False, allow_nan=False) + "\n" for f in filas.values()))


def _truncada(fila):
    razon = fila.get("finish_reason")
    tokens = (fila.get("usage") or {}).get("completion_tokens")
    if razon == "length" or (type(tokens) is int and tokens >= LIMITE_GENERACION):
        return True
    return False if razon is not None else None


def _telemetria_base(cid, pregunta, estrategia, configuracion, huella):
    return {
        "consulta_id": str(cid), "pregunta_id": str(pregunta["pregunta_id"]),
        "codigo_radicado": pregunta["codigo_radicado"], "estrategia_chunking": estrategia,
        "manifiesto_sha256": huella, "modelo_llm": configuracion["modelo_llm"],
        "modelo_evaluador": configuracion["modelo_evaluador"], "top_k": configuracion["top_k"],
        "top_k_img": configuracion["top_k_img"], "filtrar_expediente": configuracion["filtrar_expediente"],
        "temperatura": configuracion["temperatura"], "max_completion_tokens": LIMITE_GENERACION,
        "reasoning_effort": configuracion["reasoning_effort_generador"],
    }


def _reconciliar_telemetria(ruta, telemetria, existentes, preguntas, configuracion, huella, *, normalizar=False):
    reconciliada = {}
    for (pid, est), consulta in existentes.items():
        cid = str(consulta["consulta_id"])
        anterior = telemetria.get(cid, {})
        datos = _telemetria_base(cid, preguntas[pid], est, configuracion, huella)
        datos.update(
            fecha_utc=anterior.get("fecha_utc") or consulta["fecha_hora"].isoformat(),
            chunks_recuperados=consulta["chunks_recuperados"], imagenes_recuperadas=consulta["imagenes_recuperadas"],
            tiempo_recuperacion_ms=None, tiempo_generacion_ms=None, finish_reason=None, usage=None,
            evaluacion_id=str(consulta["evaluacion_id"]) if consulta["evaluacion_id"] else None,
            fecha_evaluacion=consulta["fecha_evaluacion"].isoformat() if consulta["fecha_evaluacion"] else None,
            **{m: consulta[m] if _puntaje_valido(consulta[m]) else None for m in METRICAS_OBLIGATORIAS},
        )
        fila = _fusionar_telemetria(anterior, datos)
        fila["truncada"] = _truncada(fila)
        reconciliada[cid] = fila
    # Los UUID ausentes en la base indican un directorio ajeno o restaurado incorrectamente.
    if telemetria.keys() - reconciliada.keys():
        raise ErrorExperimento("La telemetría contiene consultas que no existen en esta base.")
    if reconciliada != telemetria or normalizar:
        _registrar_telemetria(ruta, reconciliada)
    return reconciliada


def _registrar_error(ruta, exc, etapa, pregunta_id, estrategia, consulta_id):
    datos = {
        "fecha_utc": _utc(), "etapa": etapa, "tipo": type(exc).__name__, "pregunta_id": str(pregunta_id),
        "estrategia_chunking": estrategia, "consulta_id": str(consulta_id) if consulta_id else None,
    }
    if isinstance(exc, ErrorExperimento):
        datos["detalle"] = str(exc)
    if isinstance(exc, GeneracionTruncada):
        datos["finish_reason"] = "length"
    codigo_http = getattr(exc, "status_code", None)
    if type(codigo_http) is int:
        datos["status_code"] = codigo_http
    previo = ruta.read_text(encoding="utf-8") if ruta.exists() else ""
    _escribir_atomico(ruta, previo + json.dumps(datos, ensure_ascii=False) + "\n")
    print(json.dumps(datos, ensure_ascii=False), file=sys.stderr)
    return datos


def _registrar_metricas_opcionales(ruta, fila):
    columnas = ["fecha_utc", "consulta_id", "pregunta_id", "codigo_radicado", "estrategia_chunking",
                "modelo_evaluador", "context_precision", "answer_correctness"]
    existe = ruta.exists()
    with ruta.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columnas)
        if not existe:
            writer.writeheader()
        writer.writerow({k: fila.get(k) for k in columnas})


def _puntaje_valido(valor):
    return type(valor) in (int, float) and 0 <= valor <= 1


def _evaluada_completa(fila):
    return fila["evaluacion_id"] is not None and all(_puntaje_valido(fila[m]) for m in METRICAS_OBLIGATORIAS)


def _resumen(preguntas, filas, duplicados, telemetria, omitidas, ejecutadas, errores, interrumpido):
    progreso = []
    for estrategia in ESTRATEGIAS_VALIDAS:
        consultas = [f for f in filas if f["estrategia_chunking"] == estrategia]
        evaluaciones = [f for f in consultas if f["evaluacion_id"] is not None]
        completas = sum(_evaluada_completa(f) for f in evaluaciones)
        progreso.append({
            "estrategia": estrategia, "consultas": len(consultas), "evaluaciones": len(evaluaciones),
            "completas": completas, "pendientes_evaluacion": len(consultas) - completas,
            "pendientes_generacion": len(preguntas) - len({f["pregunta_id"] for f in consultas}),
            "metricas_nulas": {m: sum(f[m] is None for f in evaluaciones) for m in METRICAS_OBLIGATORIAS},
            "metricas_invalidas": {m: sum(f[m] is not None and not _puntaje_valido(f[m]) for f in evaluaciones)
                                   for m in METRICAS_OBLIGATORIAS},
            "truncadas": sum(telemetria.get(str(f["consulta_id"]), {}).get("truncada") is True for f in consultas),
            "truncamiento_desconocido": sum(
                telemetria.get(str(f["consulta_id"]), {}).get("truncada") is None for f in consultas
            ),
        })
    objetivo = len(preguntas) * len(ESTRATEGIAS_VALIDAS)
    completas = sum(p["completas"] for p in progreso)
    completo = not duplicados and completas == objetivo
    estado = "completo" if completo else "parcial"
    if duplicados:
        estado = "bloqueado"
    elif interrumpido:
        estado = "interrumpido"
    elif errores:
        estado = "con_errores"
    resumen = {
        "estado": estado, "completo": completo, "total_objetivo": objetivo, "completas": completas,
        "omitidas": omitidas, "ejecutadas": ejecutadas, "errores": len(errores), "errores_registrados": errores,
        "nulos_detectados": sum(f["evaluacion_id"] is not None and any(f[m] is None for m in METRICAS_OBLIGATORIAS)
                               for f in filas),
        "pares_duplicados": duplicados, "progreso_bd": progreso,
        "truncadas_sin_consulta": sum(e.get("finish_reason") == "length" for e in errores),
    }
    print(json.dumps(resumen, ensure_ascii=False, indent=2))
    return resumen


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
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Mantiene una consulta por par y usa la última evaluación persistida por su UUID."""
    # La opción histórica se acepta para que los comandos anteriores sigan funcionando.
    if not estrategias or set(estrategias) - set(ESTRATEGIAS_VALIDAS) or len(set(estrategias)) != len(estrategias):
        raise ErrorExperimento("Selecciona estrategias válidas y sin repetir.")
    if top_k < 1 or top_k_img < 0 or (limit is not None and limit < 0) or not math.isfinite(delay) or delay < 0:
        raise ErrorExperimento("Top K textual debe ser positivo y Top K visual, limit y delay deben ser no negativos.")

    with get_connection() as conn, _bloquear_experimento(conn):
        filas_preguntas, inventario = _verificar_prerequisitos(conn, filtrar_expediente)
        preguntas = {p["pregunta_id"]: p for p in filas_preguntas}
        filas = _estado_pares_existentes(conn)
        existentes, duplicados = _pares(filas)
        if duplicados:
            return _resumen(preguntas, filas, duplicados, {}, 0, 0, [], False)

        fid = funcionario_id or obtener_funcionario_default(conn)
        conn.commit()
        embeddings_esperados = {
            "modelo": modelos.MODELO_EMBEDDING_TEXTO, "revision": modelos.REVISION_TEXTO,
            "sha256": modelos.SHA256_TEXTO, "dimension": modelos.DIM_EMBEDDING_TEXTO,
        }
        configuracion = {
            **inventario, "funcionario_id": str(fid), "modelo_llm": modelo_llm, "modelo_evaluador": modelo_eval,
            "embeddings_evaluador": embeddings_esperados, "temperatura": TEMPERATURA,
            "max_completion_tokens": LIMITE_GENERACION, "limite_evaluador": LIMITE_EVALUADOR,
            "reasoning_effort_generador": RAZONAMIENTO if "gpt-oss" in modelo_llm.lower() else None,
            "reasoning_effort_evaluador": RAZONAMIENTO if "gpt-oss" in modelo_eval.lower() else None,
            "top_k": top_k, "top_k_img": top_k_img, "filtrar_expediente": filtrar_expediente,
            "metricas_obligatorias": list(METRICAS_OBLIGATORIAS), "incluir_opcionales": incluir_opcionales,
            "dependencias": _versiones(), "codigo_sha256": _codigo(),
        }
        huella = _manifiesto(reports_dir / MANIFIESTO, configuracion, bool(existentes))
        _verificar_consultas(filas, preguntas, configuracion)
        ruta_telemetria = reports_dir / TELEMETRIA
        telemetria = _reconciliar_telemetria(
            ruta_telemetria, _leer_telemetria(ruta_telemetria, huella), existentes, preguntas, configuracion, huella,
            normalizar=ruta_telemetria.exists(),
        )
        completas = {par for par, fila in existentes.items() if _evaluada_completa(fila)}
        pendientes = [(pid, est) for est in estrategias for pid in preguntas if (pid, est) not in completas][:limit]

        errores = []
        ejecutadas = 0
        interrumpido = False
        cliente = bundle = None
        for indice, (pid, est) in enumerate(pendientes, 1):
            previa = existentes.get((pid, est))
            cid = str(previa["consulta_id"]) if previa else None
            etapa = "cargar_consulta" if previa else "generacion"
            print(f"[{indice}/{len(pendientes)}] {est} | {pid} | {etapa}")
            try:
                if previa:
                    datos = cargar_datos_consulta_para_evaluar(conn, cid)
                    conn.commit()
                else:
                    if cliente is None:
                        cliente = _cliente_generador(modelo_llm)
                    rag = ejecutar_consulta_rag(
                        conn, pid, fid, est, top_k=top_k, top_k_img=top_k_img, filtrar_expediente=filtrar_expediente,
                        incluir_imagenes_en_prompt=False, modelo_llm=modelo_llm, temperature=TEMPERATURA,
                        max_completion_tokens=LIMITE_GENERACION, reasoning_effort=RAZONAMIENTO, groq_client=cliente,
                    )
                    cid = str(rag["consulta_id"])
                    etapa = "telemetria_generacion"
                    fila = _telemetria_base(cid, preguntas[pid], est, configuracion, huella)
                    fila.update(fecha_utc=_utc(), chunks_recuperados=len(rag["contexts"]),
                                imagenes_recuperadas=len(rag["imagenes"]), **{
                                    k: rag.get(k) for k in ("tiempo_recuperacion_ms", "tiempo_generacion_ms",
                                                           "usage", "finish_reason")
                                })
                    fila["truncada"] = _truncada(fila)
                    telemetria[cid] = fila
                    _registrar_telemetria(ruta_telemetria, telemetria)
                    if fila["truncada"]:
                        print(f"    Respuesta alcanzó el límite de completado: {cid}")
                    datos = {"question": rag["texto_pregunta"], "answer": rag["respuesta_generada"],
                             "contexts": rag["contexts"], "ground_truth": rag["ground_truth"]}

                if bundle is None:
                    etapa = "inicializar_evaluador"
                    nuevo_bundle = crear_evaluador_ragas(modelo_eval=modelo_eval, temperature=TEMPERATURA,
                                                        max_tokens=LIMITE_EVALUADOR)
                    embeddings = configuracion_embeddings_ragas(nuevo_bundle)
                    if any(embeddings.get(k) != v for k, v in embeddings_esperados.items()):
                        raise ErrorExperimento("Los embeddings cargados por RAGAS difieren del manifiesto.")
                    razonamiento = configuracion["reasoning_effort_evaluador"]
                    llm_evaluador = nuevo_bundle[0].langchain_llm
                    if getattr(llm_evaluador, "reasoning_effort", None) != razonamiento:
                        raise ErrorExperimento("El razonamiento efectivo del evaluador difiere del manifiesto.")
                    bundle = nuevo_bundle
                etapa = "evaluacion"
                resultado = evaluar_y_guardar_consulta(
                    conn, cid, question=datos["question"], answer=datos["answer"], contexts=datos["contexts"],
                    ground_truth=datos["ground_truth"], modelo_eval=modelo_eval,
                    incluir_opcionales=incluir_opcionales, evaluator_bundle=bundle,
                )
                ejecutadas += 1
                etapa = "telemetria_evaluacion"
                telemetria[cid].update(
                    embeddings_evaluador=embeddings, evaluacion_id=resultado["evaluacion_id"],
                    fecha_evaluacion=resultado["fecha_evaluacion"],
                    **{m: resultado[m] if _puntaje_valido(resultado[m]) else None for m in METRICAS_OBLIGATORIAS},
                )
                _registrar_telemetria(ruta_telemetria, telemetria)
                if incluir_opcionales:
                    _registrar_metricas_opcionales(reports_dir / METRICAS_OPCIONALES, {
                        **telemetria[cid], "fecha_utc": _utc(), "context_precision": resultado.get("context_precision"),
                        "answer_correctness": resultado.get("answer_correctness"),
                    })
            except (Exception, KeyboardInterrupt) as exc:
                interrumpido = isinstance(exc, KeyboardInterrupt)
                errores.append(_registrar_error(reports_dir / ERRORES, exc, etapa, pid, est, cid))
                if not conn.closed:
                    conn.rollback()
                etapa_critica = etapa == "inicializar_evaluador" or etapa.startswith("telemetria_")
                if interrumpido or conn.closed or etapa_critica or not continuar_si_falla:
                    break

            if delay > 0 and indice < len(pendientes):
                try:
                    time.sleep(delay)
                except KeyboardInterrupt as exc:
                    interrumpido = True
                    errores.append(_registrar_error(reports_dir / ERRORES, exc, "pausa", pid, est, cid))
                    break

        filas = _estado_pares_existentes(conn)
        existentes, duplicados = _pares(filas)
        if not duplicados:
            _verificar_consultas(filas, preguntas, configuracion)
            telemetria = _reconciliar_telemetria(ruta_telemetria, telemetria, existentes, preguntas, configuracion, huella)
        return _resumen(preguntas, filas, duplicados, telemetria, len(completas), ejecutadas, errores, interrumpido)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ejecuta el experimento de chunking (20 preguntas × 3 estrategias).")
    parser.add_argument("--estrategia", action="append", choices=ESTRATEGIAS_VALIDAS,
                        help="Ejecuta solo las estrategias seleccionadas en esta corrida (repetible).")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--top-k-img", type=int, default=0)
    parser.add_argument("--delay", type=float, default=5.0, help="Pausa en segundos entre pares.")
    parser.add_argument("--limit", type=int, help="Máximo de pares pendientes por corrida.")
    parser.add_argument("--modelo-llm", default=MODELO_LLM_DEFAULT)
    parser.add_argument("--modelo-eval", default=MODELO_EVAL_DEFAULT)
    parser.add_argument("--funcionario-id", type=UUID)
    parser.add_argument("--sin-filtro-expediente", action="store_true")
    parser.add_argument("--extra-metrics", action="store_true", help="Guarda las métricas opcionales en un CSV.")
    parser.add_argument("--reintentar-nulos", action="store_true", help="Opción compatible. Los nulos siempre se reintentan.")
    parser.add_argument("--continuar-si-falla", action="store_true", help="Continúa con el siguiente par si hay un error.")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR, help="Directorio del manifiesto y la telemetría.")
    args = parser.parse_args(argv)

    try:
        resumen = correr_experimento(
            estrategias=tuple(args.estrategia) if args.estrategia else ESTRATEGIAS_VALIDAS,
            top_k=args.top_k, top_k_img=args.top_k_img, delay=args.delay, limit=args.limit,
            modelo_llm=args.modelo_llm, modelo_eval=args.modelo_eval, funcionario_id=args.funcionario_id,
            filtrar_expediente=not args.sin_filtro_expediente, incluir_opcionales=args.extra_metrics,
            reintentar_nulos=args.reintentar_nulos, continuar_si_falla=args.continuar_si_falla, reports_dir=args.reports_dir,
        )
    except KeyboardInterrupt:
        print("Corrida interrumpida.", file=sys.stderr)
        return 130
    except ErrorExperimento as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"No se pudo verificar el estado del experimento ({type(exc).__name__}).", file=sys.stderr)
        return 1
    if resumen["estado"] == "interrumpido":
        return 130
    return int(bool(resumen["pares_duplicados"] or resumen["errores"]))


if __name__ == "__main__":
    raise SystemExit(main())
