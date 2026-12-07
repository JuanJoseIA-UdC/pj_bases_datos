"""Ejecuta y exporta consultas clásicas, vectoriales e híbridas en modo de solo lectura."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from src.consultas.sql_hibrido import SQL_H01, SQL_H02, SQL_H03, SQL_H04
from src.consultas.sql_vectorial import SQL_V01, SQL_V02, SQL_V03
from src.modelos import (
    CLIP_QUICK_GELU,
    DIM_EMBEDDING_CLIP,
    DIM_EMBEDDING_TEXTO,
    IDENTIDAD_CLIP,
    MODELO_CLIP_ARCH,
    MODELO_CLIP_NOMBRE,
    MODELO_CLIP_PRETRAINED,
    MODELO_EMBEDDING_TEXTO,
    NORMA_ATOL,
    NORMA_RTOL,
    REVISION_CLIP,
    REVISION_TEXTO,
    SHA256_CLIP,
    SHA256_TEXTO,
)

if TYPE_CHECKING:
    from psycopg import Connection


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SQL_C01 = """
SELECT x.codigo_radicado AS radicado,
       e.codigo_rotulo AS codigo_evidencia,
       e.tipo_evidencia,
       f.codigo_foto,
       f.tipo_encuadre,
       f.descripcion_tecnica,
       m.etiquetas,
       f.url_almacenamiento,
       f.fecha_captura
FROM expedientes_judiciales AS x
JOIN evidencias AS e ON e.expediente_id = x.id
JOIN fotografias_evidencia AS f ON f.evidencia_id = e.id
JOIN LATERAL (
    SELECT ei.metadata -> 'etiquetas' AS etiquetas
    FROM embeddings_imagen AS ei
    WHERE ei.fotografia_id = f.id
      AND (ei.metadata -> 'etiquetas') @> jsonb_build_array(%(etiqueta)s::text)
    ORDER BY ei.modelo_vectorizador, ei.id
    LIMIT 1
) AS m ON TRUE
WHERE x.codigo_radicado = %(radicado)s
ORDER BY f.codigo_foto;
""".strip()

SQL_C02 = """
SELECT x.codigo_radicado AS radicado,
       e.codigo_rotulo AS codigo_evidencia,
       b.id AS embalaje_id,
       b.numero_precinto,
       t.fecha_hora,
       entrega.nombre_completo AS funcionario_entrega,
       recibe.nombre_completo AS funcionario_recibe,
       t.motivo_traslado,
       t.condicion_embalaje,
       t.observaciones
FROM transferencias_custodia AS t
JOIN embalajes AS b ON b.id = t.embalaje_id
JOIN evidencias AS e ON e.id = b.evidencia_id
JOIN expedientes_judiciales AS x ON x.id = e.expediente_id
JOIN funcionarios AS entrega ON entrega.id = t.funcionario_entrega_id
JOIN funcionarios AS recibe ON recibe.id = t.funcionario_recibe_id
WHERE b.numero_precinto = %(precinto)s
ORDER BY t.fecha_hora, t.id;
""".strip()

SQL_C03 = """
SELECT estado, COUNT(*) AS cantidad_evidencias
FROM evidencias
GROUP BY estado
ORDER BY estado;
""".strip()

PREGUNTA_DEMO = "08efdcfa-13d0-4611-8606-f0eae6187df3"
PREGUNTA_PERITAJE_DEMO = "56e8d16d-d227-40cd-84e7-1cb0803afe03"
TIPO_PERITAJE_DEMO = "lofoscopia"
FOTO_DEMO = "FOTO-002"
ESTRATEGIA_DEMO = "sentence_aware"
TOP_K_DEMO = 5

_PARAMETROS_TEXTO = {
    "modelo": MODELO_EMBEDDING_TEXTO,
    "modelo_metadata": MODELO_EMBEDDING_TEXTO,
    "revision": REVISION_TEXTO,
    "checkpoint_sha256": SHA256_TEXTO,
    "dimension": DIM_EMBEDDING_TEXTO,
    "normalizacion": "L2",
    "tolerancia_norma": NORMA_RTOL + NORMA_ATOL,
}
_PARAMETROS_IMAGEN = {
    "modelo": IDENTIDAD_CLIP,
    "modelo_metadata": MODELO_CLIP_NOMBRE,
    "revision": REVISION_CLIP,
    "checkpoint_sha256": SHA256_CLIP,
    "dimension": DIM_EMBEDDING_CLIP,
    "normalizacion": "L2",
    "tolerancia_norma": NORMA_RTOL + NORMA_ATOL,
    "arquitectura": MODELO_CLIP_ARCH,
    "pesos": MODELO_CLIP_PRETRAINED,
    "quick_gelu": CLIP_QUICK_GELU,
}


@dataclass(frozen=True)
class ResultadoConsulta:
    identificador: str
    tipo: str
    objetivo: str
    sql: str
    parametros: dict[str, Any]
    tiempo_ejecucion_ms: float
    fecha_utc: datetime
    columnas: list[str]
    resultados: list[dict[str, Any]]

    @property
    def cantidad_resultados(self) -> int:
        return len(self.resultados)


@dataclass(frozen=True)
class ResultadoVectorial(ResultadoConsulta):
    modelo_referencia: str
    dimension: int


class ErrorReferenciaVectorial(ValueError):
    """La referencia solicitada no dispone de un vector compatible."""


def _leer_select(
    conn: Connection, sql: str, parametros: dict[str, Any],
) -> tuple[float, datetime, list[str], list[dict[str, Any]]]:
    from psycopg.rows import dict_row

    modo_anterior = conn.read_only
    # Psycopg exige una conexión inactiva y genera BEGIN READ ONLY con este ajuste.
    conn.read_only = True
    try:
        with conn.transaction(), conn.cursor(row_factory=dict_row) as cur:
            fecha_utc = datetime.now(timezone.utc)
            inicio = time.perf_counter()
            cur.execute(sql, parametros or None)
            filas = cur.fetchall()
            tiempo_ms = (time.perf_counter() - inicio) * 1000
            columnas = [columna.name for columna in cur.description]
    finally:
        if not conn.closed:
            conn.read_only = modo_anterior

    return tiempo_ms, fecha_utc, columnas, filas


def _ejecutar_select(
    conn: Connection, identificador: str, objetivo: str, sql: str, parametros: dict[str, str],
) -> ResultadoConsulta:
    return ResultadoConsulta(
        identificador, "clasica", objetivo, sql, parametros, *_leer_select(conn, sql, parametros),
    )


def consultar_fotografias(conn: Connection, radicado: str, etiqueta: str) -> ResultadoConsulta:
    """Busca fotografías por expediente y etiqueta exacta con una conexión inactiva."""
    return _ejecutar_select(
        conn, "C01", "Listar fotografías de un expediente con una etiqueta dada.",
        SQL_C01, {"radicado": radicado, "etiqueta": etiqueta},
    )


def consultar_cadena_custodia(conn: Connection, precinto: str) -> ResultadoConsulta:
    """Recupera el historial del embalaje identificado por su precinto."""
    return _ejecutar_select(
        conn, "C02", "Obtener las transferencias de custodia de un embalaje por precinto.",
        SQL_C02, {"precinto": precinto},
    )


def contar_evidencias_por_estado(conn: Connection) -> ResultadoConsulta:
    """Cuenta toda fila de evidencias en el grupo correspondiente a su estado."""
    return _ejecutar_select(
        conn, "C03", "Contar las evidencias por su estado registrado.", SQL_C03, {},
    )


CONSULTAS = {
    "C01": (consultar_fotografias, {"radicado": "EXP-001", "etiqueta": "macro"}),
    "C02": (consultar_cadena_custodia, {"precinto": "SELLO-98421"}),
    "C03": (contar_evidencias_por_estado, {}),
}


def _validar_top_k(top_k: int) -> int:
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k debe ser un entero positivo.")
    return top_k


def _ejecutar_vectorial(
    conn: Connection, identificador: str, objetivo: str, sql: str,
    parametros: dict[str, Any], referencia: str, *, tipo: str = "vectorial",
) -> ResultadoVectorial:
    tiempo_ms, fecha_utc, columnas, filas = _leer_select(conn, sql, parametros)
    if not filas:
        raise ErrorReferenciaVectorial(f"{identificador}: no existe la referencia {referencia}.")
    estado = filas[0]["estado_referencia"]
    if estado == "sin_embedding":
        raise ErrorReferenciaVectorial(f"{identificador}: la referencia {referencia} carece de embedding.")
    if estado != "compatible":
        raise ErrorReferenciaVectorial(f"{identificador}: el embedding de {referencia} es incompatible.")

    # El LEFT JOIN conserva el estado aun cuando la referencia válida no tiene vecinos.
    columnas.remove("estado_referencia")
    resultados = [
        {campo: fila[campo] for campo in columnas}
        for fila in filas if fila["embedding_id"] is not None
    ]
    return ResultadoVectorial(
        identificador, tipo, objetivo, sql, parametros, tiempo_ms, fecha_utc, columnas, resultados,
        modelo_referencia=parametros["modelo"], dimension=parametros["dimension"],
    )


def _parametros_busqueda_texto(
    pregunta_id: str | UUID, estrategia_chunking: str, top_k: int,
) -> dict[str, Any]:
    from src.rag.db import validar_estrategia

    return {
        **_PARAMETROS_TEXTO, "pregunta_id": str(UUID(str(pregunta_id))),
        "estrategia_chunking": validar_estrategia(estrategia_chunking), "top_k": _validar_top_k(top_k),
    }


def consultar_texto_a_texto(
    conn: Connection, pregunta_id: str | UUID, estrategia_chunking: str = ESTRATEGIA_DEMO, top_k: int = TOP_K_DEMO,
) -> ResultadoVectorial:
    """Recupera fragmentos del corpus cercanos al embedding MiniLM de una pregunta."""
    parametros = _parametros_busqueda_texto(pregunta_id, estrategia_chunking, top_k)
    return _ejecutar_vectorial(
        conn, "V01", "Recuperar fragmentos similares a una pregunta mediante MiniLM.",
        SQL_V01, parametros, parametros["pregunta_id"],
    )


def consultar_imagen_a_imagen(
    conn: Connection, codigo_foto: str, top_k: int = TOP_K_DEMO,
) -> ResultadoVectorial:
    """Recupera fotografías distintas de la referencia en el espacio visual de OpenCLIP."""
    parametros = {**_PARAMETROS_IMAGEN, "codigo_foto": codigo_foto, "top_k": _validar_top_k(top_k)}
    return _ejecutar_vectorial(
        conn, "V02", "Recuperar fotografías similares a una fotografía mediante OpenCLIP.",
        SQL_V02, parametros, codigo_foto,
    )


def consultar_texto_a_imagen(
    conn: Connection, pregunta_id: str | UUID, top_k: int = TOP_K_DEMO,
) -> ResultadoVectorial:
    """Recupera fotografías con el embedding textual de OpenCLIP ya almacenado."""
    referencia = str(UUID(str(pregunta_id)))
    parametros = {**_PARAMETROS_IMAGEN, "pregunta_id": referencia, "top_k": _validar_top_k(top_k)}
    return _ejecutar_vectorial(
        conn, "V03", "Recuperar fotografías similares a una pregunta mediante el espacio compartido de OpenCLIP.",
        SQL_V03, parametros, referencia,
    )


CONSULTAS_VECTORIALES = {
    "V01": (consultar_texto_a_texto, {
        "pregunta_id": PREGUNTA_DEMO, "estrategia_chunking": ESTRATEGIA_DEMO, "top_k": TOP_K_DEMO,
    }),
    "V02": (consultar_imagen_a_imagen, {"codigo_foto": FOTO_DEMO, "top_k": TOP_K_DEMO}),
    "V03": (consultar_texto_a_imagen, {"pregunta_id": PREGUNTA_DEMO, "top_k": TOP_K_DEMO}),
}


def consultar_texto_por_expediente(
    conn: Connection, pregunta_id: str | UUID, radicado: str,
    estrategia_chunking: str = ESTRATEGIA_DEMO, top_k: int = TOP_K_DEMO,
) -> ResultadoVectorial:
    """Recupera fragmentos similares a una pregunta dentro de un expediente."""
    parametros = {**_parametros_busqueda_texto(pregunta_id, estrategia_chunking, top_k), "radicado": radicado}
    return _ejecutar_vectorial(
        conn, "H01", "Recuperar fragmentos similares a una pregunta dentro de un expediente.",
        SQL_H01, parametros, parametros["pregunta_id"], tipo="hibrida",
    )


def consultar_texto_por_tipo_peritaje(
    conn: Connection, pregunta_id: str | UUID, tipo_peritaje: str,
    estrategia_chunking: str = ESTRATEGIA_DEMO, top_k: int = TOP_K_DEMO,
) -> ResultadoVectorial:
    """Recupera fragmentos similares de documentos vinculados a esa disciplina."""
    parametros = {
        **_parametros_busqueda_texto(pregunta_id, estrategia_chunking, top_k), "tipo_peritaje": tipo_peritaje,
    }
    return _ejecutar_vectorial(
        conn, "H02", "Recuperar fragmentos similares a una pregunta por disciplina de peritaje.",
        SQL_H02, parametros, parametros["pregunta_id"], tipo="hibrida",
    )


def consultar_imagen_por_etiqueta(
    conn: Connection, codigo_foto: str, etiqueta: str, top_k: int = TOP_K_DEMO,
) -> ResultadoVectorial:
    """Recupera otras fotografías similares con la etiqueta exacta solicitada."""
    parametros = {
        **_PARAMETROS_IMAGEN, "codigo_foto": codigo_foto, "etiqueta": etiqueta, "top_k": _validar_top_k(top_k),
    }
    return _ejecutar_vectorial(
        conn, "H03", "Recuperar fotografías similares a una fotografía con una etiqueta exacta.",
        SQL_H03, parametros, codigo_foto, tipo="hibrida",
    )


def consultar_texto_a_imagen_por_expediente(
    conn: Connection, pregunta_id: str | UUID, radicado: str, top_k: int = TOP_K_DEMO,
) -> ResultadoVectorial:
    """Recupera fotografías similares a una pregunta dentro de un expediente."""
    referencia = str(UUID(str(pregunta_id)))
    parametros = {
        **_PARAMETROS_IMAGEN, "pregunta_id": referencia, "radicado": radicado, "top_k": _validar_top_k(top_k),
    }
    return _ejecutar_vectorial(
        conn, "H04", "Recuperar fotografías similares a una pregunta dentro de un expediente.",
        SQL_H04, parametros, referencia, tipo="hibrida",
    )


CONSULTAS_HIBRIDAS = {
    "H01": (consultar_texto_por_expediente, {
        "pregunta_id": PREGUNTA_DEMO, "radicado": "EXP-001", "estrategia_chunking": ESTRATEGIA_DEMO,
        "top_k": TOP_K_DEMO,
    }),
    "H02": (consultar_texto_por_tipo_peritaje, {
        "pregunta_id": PREGUNTA_PERITAJE_DEMO, "tipo_peritaje": TIPO_PERITAJE_DEMO,
        "estrategia_chunking": ESTRATEGIA_DEMO, "top_k": TOP_K_DEMO,
    }),
    "H03": (consultar_imagen_por_etiqueta, {"codigo_foto": FOTO_DEMO, "etiqueta": "macro", "top_k": TOP_K_DEMO}),
    "H04": (consultar_texto_a_imagen_por_expediente, {
        "pregunta_id": PREGUNTA_DEMO, "radicado": "EXP-001", "top_k": TOP_K_DEMO,
    }),
}

GRUPOS_CONSULTAS = {
    "todas": ("clasicas", CONSULTAS),
    "vectoriales": ("vectoriales", CONSULTAS_VECTORIALES),
    "hibridas": ("hibridas", CONSULTAS_HIBRIDAS),
}


def _serializar(valor: Any) -> str:
    if isinstance(valor, date):
        return valor.isoformat()
    if isinstance(valor, (UUID, Decimal)):
        return str(valor)
    raise TypeError(f"Tipo no serializable: {type(valor).__name__}")


def _valor_csv(valor: Any) -> Any:
    if isinstance(valor, (list, dict)):
        return json.dumps(valor, ensure_ascii=False, default=_serializar, allow_nan=False)
    if isinstance(valor, (date, UUID, Decimal)):
        return _serializar(valor)
    return valor


def exportar_resultado(resultado: ResultadoConsulta, destino: Path, *, incluir_csv: bool = False) -> None:
    """Escribe el informe JSON y, opcionalmente, un CSV de las filas."""
    informe = asdict(resultado)
    informe["cantidad_resultados"] = resultado.cantidad_resultados
    opciones_json = {"ensure_ascii": False, "default": _serializar, "allow_nan": False}
    base = destino / resultado.identificador
    base.with_suffix(".json").write_text(
        json.dumps(informe, indent=2, **opciones_json) + "\n", encoding="utf-8",
    )
    if incluir_csv:
        with base.with_suffix(".csv").open("w", newline="", encoding="utf-8") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=resultado.columnas)
            escritor.writeheader()
            for fila in resultado.resultados:
                escritor.writerow({campo: _valor_csv(valor) for campo, valor in fila.items()})


def _abrir_conexion() -> Connection:
    import psycopg

    from src.rag.db import get_database_url

    return psycopg.connect(get_database_url(), autocommit=True)


def main(argv: list[str] | None = None) -> int:
    selecciones = dict(GRUPOS_CONSULTAS)
    for carpeta, grupo in GRUPOS_CONSULTAS.values():
        for identificador, consulta in grupo.items():
            selecciones[identificador] = (carpeta, {identificador: consulta})
    selecciones["suite"] = ("suite", {**CONSULTAS, **CONSULTAS_VECTORIALES, **CONSULTAS_HIBRIDAS})
    opciones_consulta = " o ".join(
        "{" + ",".join((alias, *grupo)) + "}" for alias, (_, grupo) in GRUPOS_CONSULTAS.items()
    )
    parser = argparse.ArgumentParser(description="Ejecuta consultas clásicas, vectoriales e híbridas del corpus forense.")
    parser.add_argument("--consulta", choices=selecciones, default="todas", metavar=f"{opciones_consulta} o suite",
                        help="consulta individual, todas las clásicas (por defecto), vectoriales, hibridas o suite")
    parser.add_argument("--radicado", default=argparse.SUPPRESS,
                        help="radicado para C01, H01 y H04 (por defecto EXP-001)")
    parser.add_argument("--etiqueta", default=argparse.SUPPRESS,
                        help="etiqueta exacta para C01 y H03 (por defecto macro)")
    parser.add_argument("--precinto", default=argparse.SUPPRESS,
                        help="número de precinto para C02 (por defecto SELLO-98421)")
    parser.add_argument("--pregunta-id", type=UUID, default=argparse.SUPPRESS,
                        help=f"UUID de pregunta para V01, V03, H01 y H04 (por defecto {PREGUNTA_DEMO}). "
                             f"H02 usa {PREGUNTA_PERITAJE_DEMO} por defecto")
    parser.add_argument("--codigo-foto", default=argparse.SUPPRESS,
                        help=f"código de fotografía para V02 y H03 (por defecto {FOTO_DEMO})")
    parser.add_argument("--tipo-peritaje", default=argparse.SUPPRESS,
                        help=f"disciplina del peritaje para H02 (por defecto {TIPO_PERITAJE_DEMO})")
    parser.add_argument("--estrategia", dest="estrategia_chunking", default=argparse.SUPPRESS,
                        help=f"estrategia para V01, H01 y H02 (por defecto {ESTRATEGIA_DEMO})")
    parser.add_argument("--top-k", type=int, default=argparse.SUPPRESS,
                        help=f"máximo de resultados por consulta vectorial o híbrida (por defecto {TOP_K_DEMO})")
    parser.add_argument("--csv", action="store_true", help="exporta también un CSV por consulta")
    args = parser.parse_args(argv)

    carpeta, seleccion = selecciones[args.consulta]
    admitidos = {nombre for _, valores in seleccion.values() for nombre in valores}
    opciones = {campo: valor for campo, valor in vars(args).items() if campo not in ("consulta", "csv")}
    for nombre in sorted(opciones.keys() - admitidos):
        bandera = "estrategia" if nombre == "estrategia_chunking" else nombre.replace("_", "-")
        parser.error(f"--{bandera} no aplica a la selección {args.consulta}")
    try:
        if "top_k" in opciones:
            _validar_top_k(opciones["top_k"])
        if "estrategia_chunking" in opciones:
            from src.rag.db import validar_estrategia

            validar_estrategia(opciones["estrategia_chunking"])
    except ValueError as error:
        parser.error(str(error))

    resultados = []
    try:
        with _abrir_conexion() as conn:
            for ejecutar, valores in seleccion.values():
                parametros = {nombre: opciones.get(nombre, defecto) for nombre, defecto in valores.items()}
                resultados.append(ejecutar(conn, **parametros))
    except ErrorReferenciaVectorial as error:
        parser.exit(1, f"{error}\n")

    fecha = resultados[0].fecha_utc.strftime("%Y%m%dT%H%M%SZ")
    destino = PROJECT_ROOT / "outputs" / f"consultas_{carpeta}" / f"{fecha}-{uuid4().hex}"
    destino.mkdir(parents=True)
    for resultado in resultados:
        exportar_resultado(resultado, destino, incluir_csv=args.csv)
        print(f"{resultado.identificador} · {resultado.cantidad_resultados} filas "
              f"· {resultado.tiempo_ejecucion_ms:.2f} ms")
    print(f"Informes guardados en {destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
