"""Audita y actualiza de forma selectiva los embeddings de preguntas."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from contextlib import nullcontext, closing
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import psycopg
from psycopg.pq import TransactionStatus

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.modelos import (
    CLIP_QUICK_GELU,
    CONTEXTO_CLIP,
    DIM_EMBEDDING_CLIP,
    DIM_EMBEDDING_TEXTO,
    IDENTIDAD_CLIP,
    MODELO_CLIP_ARCH,
    MODELO_CLIP_PRETRAINED,
    MODELO_EMBEDDING_TEXTO,
    NORMA_ATOL,
    NORMA_RTOL,
    REVISION_CLIP,
    REVISION_TEXTO,
    SHA256_CLIP,
    SHA256_TEXTO,
    VECTOR_ATOL,
    VECTOR_RTOL,
    ErrorModelo,
    ModeloCargado,
    cargar_minilm,
    cargar_modelo_texto,
    cargar_openclip,
    inspeccionar_longitud_tokens_clip,
    inspeccionar_longitud_tokens_texto,
    resolver_dispositivo,
    tokenizador_clip,
)
from src.rag.db import PROJECT_ROOT, _como_array_float32, get_connection, normalizar_l2, parsear_vector_pg

COLUMNAS = {"minilm": "embedding_texto", "clip": "embedding_clip"}
CONTRATOS = {
    "minilm": {
        "modelo": MODELO_EMBEDDING_TEXTO, "revision": REVISION_TEXTO,
        "checkpoint_sha256": SHA256_TEXTO, "dimension": DIM_EMBEDDING_TEXTO,
        "normalizacion": "L2", "politica": "texto_original_sin_prefijo_max_seq_length",
    },
    "clip": {
        "modelo": IDENTIDAD_CLIP, "revision": REVISION_CLIP,
        "checkpoint_sha256": SHA256_CLIP, "dimension": DIM_EMBEDDING_CLIP,
        "normalizacion": "L2", "arquitectura": MODELO_CLIP_ARCH,
        "pretrained": MODELO_CLIP_PRETRAINED, "force_quick_gelu": CLIP_QUICK_GELU,
        "precision": "fp32",
        "context_length": CONTEXTO_CLIP, "max_tokens_bpe_contenido": CONTEXTO_CLIP - 2,
        "politica": "prefijo_bpe_sot_eot_padding",
    },
}
COSENO_MINIMO = 0.99999
TOLERANCIAS = {
    "coseno_minimo": COSENO_MINIMO, "vector_rtol": VECTOR_RTOL, "vector_atol": VECTOR_ATOL,
    "norma_rtol": NORMA_RTOL, "norma_atol": NORMA_ATOL,
}
VERSION_INFORME = 1
INDICES_VECTOR = {"minilm": 4, "clip": 5}


class ErrorPreguntas(ValueError):
    """Inconsistencia del conjunto de preguntas o del informe de compatibilidad."""


class PreguntaDemasiadoLarga(ErrorModelo):
    """La entrada original excede la ventana efectiva de un codificador."""

    def __init__(self, modelo: str, total: int, limite: int):
        super().__init__(f"La pregunta excede el límite de {modelo} ({total} > {limite} tokens).")
        self.total = total
        self.limite = limite


class OperacionFallida(RuntimeError):
    def __init__(self, resumen: dict[str, Any]):
        super().__init__(resumen["error"])
        self.resumen = resumen


def cargar_modelo_clip(
    arch: str = MODELO_CLIP_ARCH,
    pretrained: str = MODELO_CLIP_PRETRAINED,
    *,
    dispositivo: Any = None,
) -> tuple[Any, Any]:
    """Conserva el retorno (modelo, tokenizador) para el CLIP del contrato."""
    if (arch, pretrained) != (MODELO_CLIP_ARCH, MODELO_CLIP_PRETRAINED):
        raise ErrorModelo(f"El modelo visual del contrato es {IDENTIDAD_CLIP}.")
    return cargar_openclip(dispositivo).modelo, tokenizador_clip()


def codificar_texto_minilm(
    texto: str,
    *,
    st_model: Any | None = None,
    estricto_tokens: bool = True,
) -> tuple[np.ndarray, int, int]:
    """Codifica el original completo. El límite estricto se aplica siempre."""
    modelo = st_model if st_model is not None else cargar_modelo_texto()
    total, limite = inspeccionar_longitud_tokens_texto(modelo, texto)
    # Según la versión, SentenceTransformer quita espacios antes de tokenizar.
    limpio = texto.strip()
    efectivo = total if limpio == texto else max(total, inspeccionar_longitud_tokens_texto(modelo, limpio)[0])
    if efectivo > limite:
        raise PreguntaDemasiadoLarga("max_seq_length de MiniLM", efectivo, limite)
    emb = modelo.encode(
        texto, prompt="", convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=False,
    )
    return parsear_vector_pg(normalizar_l2(emb), DIM_EMBEDDING_TEXTO), total, limite


def codificar_texto_clip(
    texto: str,
    *,
    clip_bundle: tuple[Any, Any] | None = None,
    estricto_tokens: bool = False,
) -> tuple[np.ndarray, int, int]:
    """Codifica un prefijo BPE explícito y retorna la longitud original con SOT/EOT."""
    import torch

    modelo, tokenizador = clip_bundle if clip_bundle is not None else cargar_modelo_clip()
    contexto = int(modelo.context_length)
    if contexto != CONTEXTO_CLIP or int(tokenizador.context_length) != contexto:
        raise ErrorModelo("El modelo y el tokenizador OpenCLIP deben tener un contexto de 77 tokens.")
    contenido = tokenizador.encode(texto)
    total = len(contenido) + 2
    if estricto_tokens and total > contexto:
        raise PreguntaDemasiadoLarga("context_length de CLIP", total, contexto)
    ids = [tokenizador.sot_token_id, *contenido[:contexto - 2], tokenizador.eot_token_id]
    padding = getattr(tokenizador, "pad_token_id", None)
    ids.extend([0 if padding is None else padding] * (contexto - len(ids)))
    dispositivo = next(modelo.parameters()).device
    tokens = torch.tensor([ids], dtype=torch.long, device=dispositivo)
    with torch.inference_mode():
        salida = modelo.encode_text(tokens)
    vec = normalizar_l2(salida[0].detach().float().cpu().numpy())
    return parsear_vector_pg(vec, DIM_EMBEDDING_CLIP), total, contexto


def _huella_vector(vector: np.ndarray) -> str:
    return hashlib.sha256(vector.astype("<f4", copy=False).tobytes()).hexdigest()


def comparar_embeddings(historico: Any, nuevo: np.ndarray, dimension: int) -> dict[str, Any]:
    """Evalúa tanto la norma de los vectores como el coseno y sus coordenadas."""
    nuevo = parsear_vector_pg(nuevo, dimension)
    norma_nueva = float(np.linalg.norm(nuevo.astype(np.float64)))
    if not np.isclose(norma_nueva, 1.0, rtol=NORMA_RTOL, atol=NORMA_ATOL):
        raise ErrorPreguntas("El embedding recalculado no tiene norma L2 unitaria.")
    resultado = {
        "estado": "faltante" if historico is None else "incompatible",
        "norma_historica": None, "norma_recalculada": norma_nueva,
        "similitud_coseno": None, "max_diferencia_absoluta": None,
        "huella_historica": None, "huella_recalculada": _huella_vector(nuevo),
    }
    if historico is None:
        return {**resultado, "motivo": "embedding NULL"}
    try:
        anterior = parsear_vector_pg(historico, dimension)
    except (ValueError, TypeError, OverflowError) as exc:
        return {**resultado, "motivo": str(exc)}

    anterior64, nuevo64 = anterior.astype(np.float64), nuevo.astype(np.float64)
    norma = float(np.linalg.norm(anterior64))
    coseno = float(np.clip(np.dot(anterior64, nuevo64) / (norma * norma_nueva), -1, 1)) if norma else None
    resultado.update(
        norma_historica=norma, similitud_coseno=coseno, huella_historica=_huella_vector(anterior),
        max_diferencia_absoluta=float(np.max(np.abs(anterior64 - nuevo64))),
    )
    if not np.isclose(norma, 1.0, rtol=NORMA_RTOL, atol=NORMA_ATOL):
        return {**resultado, "motivo": "norma histórica fuera de tolerancia"}
    if coseno is None or coseno < COSENO_MINIMO or not np.allclose(anterior, nuevo, rtol=VECTOR_RTOL, atol=VECTOR_ATOL):
        return {**resultado, "motivo": "coseno o coordenadas fuera de tolerancia"}
    return {**resultado, "estado": "compatible", "motivo": None}


def _evaluar(
    modalidad: str, texto: str, historico: Any, modelo: Any, estricto_tokens: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    if modalidad == "minilm":
        nuevo, total, limite = codificar_texto_minilm(texto, st_model=modelo)
    else:
        nuevo, total, limite = codificar_texto_clip(texto, clip_bundle=modelo, estricto_tokens=estricto_tokens)
    resultado = comparar_embeddings(historico, nuevo, CONTRATOS[modalidad]["dimension"])
    resultado["tokens"] = {
        "original_con_especiales": total, "usado_con_especiales": min(total, limite),
        "descartados_contenido": max(total - limite, 0), "limite_total": limite,
    }
    if modalidad == "clip":
        resultado["tokens"].update(contenido_original=total - 2, contenido_usado=min(total, limite) - 2)
    return resultado, nuevo


def verificar_vector_pregunta(modalidad: str, pregunta_id: Any, texto: str, vector: Any) -> None:
    """Impide recuperar con un vector histórico incompatible pese a su dimensión."""
    modelo = cargar_modelo_texto() if modalidad == "minilm" else cargar_modelo_clip()
    comparacion, _ = _evaluar(modalidad, texto, vector, modelo)
    if comparacion["estado"] != "compatible":
        raise ErrorPreguntas(
            f"Pregunta {pregunta_id}, {modalidad}: {comparacion['estado']}. "
            "Ejecuta python -m src.rag.vectorizar_preguntas --auditar."
        )


def _leer_preguntas(cur: Any) -> list[tuple]:
    cur.execute("""
        SELECT id, texto_pregunta, ground_truth, expediente_id, embedding_texto, embedding_clip
        FROM preguntas ORDER BY id
    """)
    return cur.fetchall()


def _identidad(fila: tuple) -> dict[str, Any]:
    return {
        "pregunta_id": str(fila[0]), "expediente_id": str(fila[3]) if fila[3] is not None else None,
        "texto_sha256": hashlib.sha256(fila[1].encode("utf-8")).hexdigest(),
    }


def _mismas_preguntas(antes: list[tuple], despues: list[tuple]) -> bool:
    if len(antes) != len(despues):
        return False
    for original, actual in zip(antes, despues, strict=True):
        if original[:4] != actual[:4]:
            return False
        for previo, vigente in zip(original[4:], actual[4:], strict=True):
            if previo is None or vigente is None:
                if previo is not vigente:
                    return False
            elif not np.array_equal(_como_array_float32(previo), _como_array_float32(vigente), equal_nan=True):
                return False
    return True


def _verificar_dependencias(cur: Any, ids: list, resumen: dict[str, Any]) -> None:
    if not ids:
        return
    # La ausencia de resultados visuales no acredita que la búsqueda CLIP se
    # desactivó. El historial no registra top_k_img, por lo que se protege todo.
    cur.execute("""
        SELECT c.pregunta_id, c.id, ev.id
        FROM consultas c LEFT JOIN evaluaciones ev ON ev.consulta_id = c.id
        WHERE c.pregunta_id = ANY(%s::uuid[])
        ORDER BY c.pregunta_id, c.id
    """, (ids,))
    dependencias = cur.fetchall()
    if dependencias:
        resumen["dependencias"] = [
            {"pregunta_id": str(pid), "consulta_id": str(cid), "evaluacion_id": str(eid) if eid else None}
            for pid, cid, eid in dependencias
        ]
        raise ErrorPreguntas("Hay consultas o evaluaciones previas para preguntas que cambiarían.")


def _calcular(
    filas: list[tuple], modalidades: tuple[str, ...], dispositivo: str,
    actualizar: str | None, estricto_tokens: bool, resumen: dict[str, Any],
) -> dict:
    modelos = {}
    for modalidad in modalidades:
        cargado = cargar_minilm(dispositivo) if modalidad == "minilm" else cargar_openclip(dispositivo)
        contrato = CONTRATOS[modalidad]
        if (cargado.revision, cargado.sha256) != (contrato["revision"], contrato["checkpoint_sha256"]):
            raise ErrorModelo(f"{modalidad}: revisión efectiva o SHA-256 fuera del contrato.")
        resumen["modelos"][modalidad] = contrato.copy()
        modelos[modalidad] = cargado.modelo if modalidad == "minilm" else (cargado.modelo, tokenizador_clip())

    cambios = {}
    for fila in filas:
        pid, texto = fila[:2]
        registro = {**_identidad(fila), "modalidades": {}}
        resumen["preguntas"].append(registro)
        for modalidad, modelo in modelos.items():
            indice = INDICES_VECTOR[modalidad]
            try:
                detalle, nuevo = _evaluar(modalidad, texto, fila[indice], modelo, estricto_tokens)
            except PreguntaDemasiadoLarga as exc:
                if actualizar is not None:
                    raise ErrorPreguntas(f"Pregunta {pid}, {modalidad}: {exc}") from exc
                registro["modalidades"][modalidad] = {
                    "estado": "incompatible", "motivo": str(exc), "accion": "ninguna",
                    "similitud_coseno": None, "max_diferencia_absoluta": None,
                    "huella_vector_verificado": None,
                    "tokens": {"original_con_especiales": exc.total, "limite_total": exc.limite,
                               "usado_con_especiales": None, "descartados_contenido": None},
                }
                continue
            except ValueError as exc:
                raise ErrorPreguntas(f"Pregunta {pid}, {modalidad}: {exc}") from exc
            detalle["accion"] = "ninguna"
            detalle["huella_vector_verificado"] = (
                detalle["huella_historica"] if detalle["estado"] == "compatible" else None
            )
            cambiar = actualizar is not None and (modalidad == "clip" or detalle["estado"] != "compatible")
            if cambiar:
                cambios[pid, modalidad] = nuevo
                detalle.update(accion="regenerar", huella_vector_verificado=detalle["huella_recalculada"])
            elif actualizar is not None:
                detalle["accion"] = "conservar"
            registro["modalidades"][modalidad] = detalle
    return cambios


def _versiones_inferencia() -> dict[str, str | None]:
    dependencias = {}
    for paquete in ("numpy", "torch", "sentence-transformers", "transformers", "open-clip-torch"):
        try:
            dependencias[paquete] = version(paquete)
        except PackageNotFoundError:
            dependencias[paquete] = None
    return dependencias


def vectorizar_preguntas(
    conn: psycopg.Connection | None = None,
    *,
    force: bool = False,
    estricto_tokens: bool = False,
    verbose: bool = True,
    actualizar: str | None = None,
    apply: bool = False,
    dispositivo: str = "cpu",
) -> dict[str, Any]:
    """Audita ambas modalidades o prueba una actualización selectiva en una transacción."""
    if force:
        raise ErrorPreguntas("Selecciona --actualizar minilm, clip o ambos.")
    if actualizar not in (None, "minilm", "clip", "ambos") or (apply and actualizar is None):
        raise ErrorPreguntas("--apply requiere --actualizar minilm, clip o ambos.")
    modalidades = tuple(COLUMNAS) if actualizar in (None, "ambos") else (actualizar,)
    resumen: dict[str, Any] = {
        "version_informe": VERSION_INFORME, "inicio_utc": datetime.now(timezone.utc).isoformat(),
        "modo": "auditoria" if actualizar is None else "actualizacion",
        "resultado": "SIN_ESCRITURAS" if actualizar is None else "ROLLBACK",
        "dispositivo": dispositivo, "dependencias_inferencia": _versiones_inferencia(),
        "tolerancias": TOLERANCIAS.copy(), "modelos": {},
        "preguntas": [], "total_preguntas": None,
        "actualizaciones": dict.fromkeys(modalidades, 0),
        "actualizaciones_persistentes": dict.fromkeys(modalidades, 0),
        "dependencias": [],
    }
    commit_en_curso = False
    fase = "lectura de preguntas"
    try:
        contexto = closing(get_connection(autocommit=True)) if conn is None else nullcontext(conn)
        with contexto as db:
            if db.info.transaction_status != TransactionStatus.IDLE:
                raise ErrorPreguntas("La conexión debe estar fuera de una transacción.")
            with db.transaction(force_rollback=True), db.cursor() as cur:
                cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                filas = _leer_preguntas(cur)
            resumen["total_preguntas"] = len(filas)
            if not filas:
                raise ErrorPreguntas("La tabla preguntas est? vacía.")

            fase = "comparación de embeddings"
            resumen["dispositivo"] = str(resolver_dispositivo(dispositivo))
            cambios = _calcular(filas, modalidades, resumen["dispositivo"], actualizar, estricto_tokens, resumen)
            resumen["comparaciones"] = {
                modalidad: {
                    estado: sum(p["modalidades"][modalidad]["estado"] == estado for p in resumen["preguntas"])
                    for estado in ("compatible", "incompatible", "faltante")
                }
                for modalidad in modalidades
            }
            for _, modalidad in cambios:
                resumen["actualizaciones"][modalidad] += 1

            if actualizar is not None:
                fase = "actualización selectiva"
                esperadas = [
                    (*fila[:4], *(cambios.get((fila[0], m), fila[i]) for m, i in INDICES_VECTOR.items()))
                    for fila in filas
                ]
                with db.transaction(force_rollback=not apply), db.cursor() as cur:
                    cur.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
                    if cambios:
                        # También espera a las consultas que ya leyeron preguntas en su transacción.
                        cur.execute("LOCK TABLE preguntas IN ACCESS EXCLUSIVE MODE")
                        cur.execute("LOCK TABLE consultas IN SHARE MODE")
                    else:
                        cur.execute("LOCK TABLE preguntas IN SHARE MODE")
                    if not _mismas_preguntas(filas, _leer_preguntas(cur)):
                        raise ErrorPreguntas("Las preguntas cambiaron durante la auditoría. Repite la operación.")
                    _verificar_dependencias(cur, sorted({pid for pid, _ in cambios}), resumen)
                    for (pid, modalidad), vector in cambios.items():
                        cur.execute(f"UPDATE preguntas SET {COLUMNAS[modalidad]} = %s WHERE id = %s", (vector, pid))
                        if cur.rowcount != 1:
                            raise ErrorPreguntas(f"La actualización de {pid} no afectó exactamente una pregunta.")
                    if not _mismas_preguntas(esperadas, _leer_preguntas(cur)):
                        raise ErrorPreguntas("La relectura no coincide con las preguntas y vectores esperados.")
                    commit_en_curso = apply
                commit_en_curso = False
                if apply:
                    resumen["resultado"] = "COMMIT"
                    resumen["actualizaciones_persistentes"] = resumen["actualizaciones"].copy()
    except (Exception, KeyboardInterrupt) as exc:
        if commit_en_curso and (
            isinstance(exc, KeyboardInterrupt)
            or isinstance(exc, psycopg.Error) and (
                not exc.sqlstate or exc.sqlstate.startswith("08") or exc.sqlstate in ("57P01", "57P02")
            )
        ):
            resumen["resultado"] = "INDETERMINADO"
            resumen["actualizaciones_persistentes"] = None
        if isinstance(exc, (ErrorModelo, ErrorPreguntas)):
            resumen["error"] = str(exc)
        else:
            sqlstate = getattr(exc, "sqlstate", None)
            resumen["error"] = f"Falló la fase de {fase} ({sqlstate or type(exc).__name__})."
        raise OperacionFallida(resumen) from exc

    if verbose:
        print(json.dumps(resumen, ensure_ascii=False, indent=2, allow_nan=False))
    return resumen


def validar_informe_preguntas(
    cur: Any, informe: dict[str, Any], modelos: dict[str, ModeloCargado],
    *, total_esperado: int | None = None,
) -> None:
    """Coteja el informe con el estado SQL bloqueado y los checkpoints verificados."""
    if (
        informe.get("version_informe") != VERSION_INFORME or informe.get("error")
        or informe.get("tolerancias") != TOLERANCIAS
        or (informe.get("modo"), informe.get("resultado")) not in {
            ("auditoria", "SIN_ESCRITURAS"), ("actualizacion", "COMMIT"),
        }
    ):
        raise ErrorPreguntas("Se requiere un informe exitoso de auditoría o de una actualización confirmada.")
    if any(informe["modelos"].get(m) != CONTRATOS[m] for m in modelos):
        raise ErrorPreguntas("El contrato de modelos del informe no cubre las modalidades de la ingesta.")
    filas = _leer_preguntas(cur)
    registros = {r["pregunta_id"]: r for r in informe["preguntas"]}
    if (
        not filas or (total_esperado is not None and len(filas) != total_esperado)
        or len(filas) != informe.get("total_preguntas")
        or len(registros) != len(informe["preguntas"])
        or set(registros) != {str(f[0]) for f in filas}
    ):
        raise ErrorPreguntas("El conjunto de UUID o el conteo del informe difiere del requerido en la base.")
    codificadores = {
        m: cargado.modelo if m == "minilm" else (cargado.modelo, tokenizador_clip())
        for m, cargado in modelos.items()
    }
    for fila in filas:
        identidad = _identidad(fila)
        registro = registros[identidad["pregunta_id"]]
        if any(registro.get(k) != v for k, v in identidad.items()):
            raise ErrorPreguntas(f"Cambió el texto o expediente de la pregunta {fila[0]}.")
        for modalidad, valor in zip(COLUMNAS, fila[4:], strict=True):
            if modalidad not in codificadores:
                continue
            detalle = registro["modalidades"][modalidad]
            regenerado = detalle["accion"] == "regenerar" and informe["resultado"] == "COMMIT"
            campo = "huella_recalculada" if regenerado else "huella_historica"
            huella = detalle.get("huella_vector_verificado")
            try:
                vector = parsear_vector_pg(valor, CONTRATOS[modalidad]["dimension"])
            except ValueError as exc:
                raise ErrorPreguntas(f"El vector vigente de {fila[0]}, {modalidad}, es inválido.") from exc
            norma = np.linalg.norm(vector.astype(np.float64))
            if (
                (not regenerado and detalle["estado"] != "compatible") or huella != detalle.get(campo)
                or huella != _huella_vector(vector)
                or not np.isclose(norma, 1.0, rtol=NORMA_RTOL, atol=NORMA_ATOL)
            ):
                raise ErrorPreguntas(f"Falta una verificación vigente para {fila[0]}, {modalidad}.")
            comparacion, _ = _evaluar(modalidad, fila[1], vector, codificadores[modalidad])
            if comparacion["estado"] != "compatible":
                raise ErrorPreguntas(f"El vector de {fila[0]}, {modalidad}, difiere del checkpoint verificado.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audita o actualiza embeddings de preguntas. ROLLBACK por defecto.")
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument("--auditar", action="store_true", help="Compara ambos modelos en modo de solo lectura (por defecto).")
    modo.add_argument("--actualizar", choices=("minilm", "clip", "ambos"))
    parser.add_argument("--apply", action="store_true", help="Confirma la actualización seleccionada.")
    parser.add_argument("--dispositivo", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--strict-tokens", action="store_true", help="Rechaza preguntas largas también en CLIP.")
    parser.add_argument("--resumen", default="preguntas_compatibilidad.json", metavar="ARCHIVO.json")
    args = parser.parse_args(argv)
    if args.apply and not args.actualizar:
        parser.error("--apply requiere --actualizar.")
    salida = PROJECT_ROOT / "outputs"
    nombre = args.resumen
    destino = salida / nombre
    if (
        Path(nombre).name != nombre or any(c in nombre for c in "/\\:")
        or not nombre.lower().endswith(".json") or salida.resolve() != salida
        or destino.resolve() != destino or (destino.exists() and not destino.is_file())
    ):
        parser.error("--resumen requiere un nombre .json simple dentro de outputs/.")
    try:
        salida.mkdir(exist_ok=True)
        archivo = NamedTemporaryFile(mode="w", encoding="utf-8", dir=salida, delete=False)
    except OSError:
        parser.error("No se pudo preparar la escritura del informe en outputs/.")

    temporal = Path(archivo.name)
    codigo = 0
    try:
        with archivo:
            try:
                resumen = vectorizar_preguntas(
                    actualizar=args.actualizar, apply=args.apply, dispositivo=args.dispositivo,
                    estricto_tokens=args.strict_tokens, verbose=False,
                )
                if not args.actualizar and any(
                    c["incompatible"] or c["faltante"] for c in resumen["comparaciones"].values()
                ):
                    codigo = 2
            except OperacionFallida as exc:
                resumen, codigo = exc.resumen, 1
            contenido = json.dumps(resumen, ensure_ascii=False, indent=2, allow_nan=False)
            print(contenido)
            archivo.write(contenido + "\n")
        temporal.replace(destino)
    except OSError:
        print("No se pudo guardar el informe en outputs/.", file=sys.stderr)
        return 1
    finally:
        temporal.unlink(missing_ok=True)
    return codigo


if __name__ == "__main__":
    raise SystemExit(main())
