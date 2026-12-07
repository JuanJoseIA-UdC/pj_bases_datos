"""Ejecuta y exporta las consultas relacionales clásicas en modo de solo lectura."""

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


@dataclass(frozen=True)
class ResultadoConsulta:
    identificador: str
    tipo: str
    objetivo: str
    sql: str
    parametros: dict[str, str]
    tiempo_ejecucion_ms: float
    fecha_utc: datetime
    columnas: list[str]
    resultados: list[dict[str, Any]]

    @property
    def cantidad_resultados(self) -> int:
        return len(self.resultados)


def _ejecutar_select(
    conn: Connection, identificador: str, objetivo: str, sql: str, parametros: dict[str, str],
) -> ResultadoConsulta:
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

    return ResultadoConsulta(
        identificador, "clasica", objetivo, sql, parametros, tiempo_ms, fecha_utc, columnas, filas,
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
    parser = argparse.ArgumentParser(description="Ejecuta las consultas clásicas del corpus forense.")
    parser.add_argument("--consulta", choices=("todas", *CONSULTAS), default="todas",
                        help="consulta individual o todas (por defecto)")
    parser.add_argument("--radicado", default=argparse.SUPPRESS, help="radicado para C01 (por defecto EXP-001)")
    parser.add_argument("--etiqueta", default=argparse.SUPPRESS, help="etiqueta exacta para C01 (por defecto macro)")
    parser.add_argument("--precinto", default=argparse.SUPPRESS,
                        help="número de precinto para C02 (por defecto SELLO-98421)")
    parser.add_argument("--csv", action="store_true", help="exporta también un CSV por consulta")
    args = parser.parse_args(argv)

    seleccion = CONSULTAS if args.consulta == "todas" else {args.consulta: CONSULTAS[args.consulta]}
    admitidos = {nombre for _, valores in seleccion.values() for nombre in valores}
    opciones = vars(args)
    for nombre in ("radicado", "etiqueta", "precinto"):
        if nombre in opciones and nombre not in admitidos:
            parser.error(f"--{nombre} no aplica a la selección {args.consulta}")

    resultados = []
    with _abrir_conexion() as conn:
        for ejecutar, valores in seleccion.values():
            parametros = {nombre: opciones.get(nombre, defecto) for nombre, defecto in valores.items()}
            resultados.append(ejecutar(conn, **parametros))

    fecha = resultados[0].fecha_utc.strftime("%Y%m%dT%H%M%SZ")
    destino = PROJECT_ROOT / "outputs" / "consultas_clasicas" / f"{fecha}-{uuid4().hex}"
    destino.mkdir(parents=True)
    for resultado in resultados:
        exportar_resultado(resultado, destino, incluir_csv=args.csv)
        print(f"{resultado.identificador} · {resultado.cantidad_resultados} filas "
              f"· {resultado.tiempo_ejecucion_ms:.2f} ms")
    print(f"Informes guardados en {destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
