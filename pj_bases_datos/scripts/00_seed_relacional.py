"""
Carga relacional para Neon Serverless (PostgreSQL + pgvector).
Lee data/parte1/ y data/parte2/ en orden de claves foráneas.
Sin --apply, prueba las inserciones y revierte la transacción (ROLLBACK).
Con --apply, guarda los cambios (COMMIT).
Ejecutar una sola instancia del cargador a la vez.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
import psycopg

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PARTES = [ROOT_DIR / "data" / "parte1", ROOT_DIR / "data" / "parte2"]


def cargar_json(ruta: Path):
    # No permitir una carga parcial si falta un archivo de alguno de los corpus.
    with ruta.open("r", encoding="utf-8") as f:
        return json.load(f)


def leer_texto_documento(ruta_relativa: str) -> str:
    ruta = ROOT_DIR / ruta_relativa
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el documento de texto: {ruta}")
    return ruta.read_text(encoding="utf-8").strip()


def obtener_o_insertar_funcionario(cur, func: dict) -> str:
    cur.execute(
        """
        INSERT INTO funcionarios (
            documento_identidad, nombre_completo, rol, institucion, correo_institucional
        )
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (documento_identidad) DO NOTHING
        RETURNING id;
        """,
        (
            func["documento_identidad"],
            func["nombre_completo"],
            func["rol"],
            func["institucion"],
            func["correo_institucional"],
        ),
    )
    row = cur.fetchone()
    if row:
        return str(row[0])
    cur.execute(
        "SELECT id FROM funcionarios WHERE documento_identidad = %s;",
        (func["documento_identidad"],),
    )
    return str(cur.fetchone()[0])


def obtener_o_insertar_expediente(cur, exp: dict, funcionarios_map: dict) -> str:
    fiscal_id = funcionarios_map[exp["fiscal_asignado_doc"]]
    cur.execute(
        """
        INSERT INTO expedientes_judiciales (
            codigo_radicado, delito_investigado, fecha_apertura, estado, fiscal_asignado_id
        )
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (codigo_radicado) DO NOTHING
        RETURNING id;
        """,
        (
            exp["codigo_radicado"],
            exp["delito_investigado"],
            exp["fecha_apertura"],
            exp["estado"],
            fiscal_id,
        ),
    )
    row = cur.fetchone()
    if row:
        return str(row[0])
    cur.execute(
        "SELECT id FROM expedientes_judiciales WHERE codigo_radicado = %s;",
        (exp["codigo_radicado"],),
    )
    return str(cur.fetchone()[0])


def obtener_o_insertar_evidencia(
    cur, ev: dict, expediente_id: str, funcionarios_map: dict, evidencias_map: dict
) -> str:
    padre_rotulo = ev.get("evidencia_padre_rotulo")
    padre_id = evidencias_map[padre_rotulo] if padre_rotulo else None
    cur.execute(
        """
        INSERT INTO evidencias (
            expediente_id, evidencia_padre_id, recolector_id, custodio_inicial_id,
            codigo_rotulo, tipo_evidencia, descripcion_macroscopica,
            lugar_fijacion, fecha_hora_hallazgo, estado
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (codigo_rotulo) DO NOTHING
        RETURNING id;
        """,
        (
            expediente_id,
            padre_id,
            funcionarios_map[ev["recolector_doc"]],
            funcionarios_map[ev["custodio_inicial_doc"]],
            ev["codigo_rotulo"],
            ev["tipo_evidencia"],
            ev["descripcion_macroscopica"],
            ev["lugar_fijacion"],
            ev["fecha_hora_hallazgo"],
            ev["estado"],
        ),
    )
    row = cur.fetchone()
    if row:
        return str(row[0])
    cur.execute(
        "SELECT id FROM evidencias WHERE codigo_rotulo = %s;",
        (ev["codigo_rotulo"],),
    )
    return str(cur.fetchone()[0])


def obtener_o_insertar_embalaje(cur, emb: dict, evidencia_id: str) -> str:
    cur.execute(
        """
        INSERT INTO embalajes (
            evidencia_id, tipo_recipiente, numero_precinto, estado_precinto, fecha_sellado
        )
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (numero_precinto) DO NOTHING
        RETURNING id;
        """,
        (
            evidencia_id,
            emb["tipo_recipiente"],
            emb["numero_precinto"],
            emb["estado_precinto"],
            emb["fecha_sellado"],
        ),
    )
    row = cur.fetchone()
    if row:
        return str(row[0])
    cur.execute(
        "SELECT id FROM embalajes WHERE numero_precinto = %s;",
        (emb["numero_precinto"],),
    )
    return str(cur.fetchone()[0])


def insertar_transferencia_si_no_existe(
    cur, tr: dict, evidencia_id: str, embalajes_map: dict, funcionarios_map: dict
):
    entrega_id = funcionarios_map[tr["funcionario_entrega_doc"]]
    recibe_id = funcionarios_map[tr["funcionario_recibe_doc"]]
    embalaje_id = embalajes_map[tr["numero_precinto_ref"]]

    cur.execute(
        """
        SELECT 1 FROM transferencias_custodia
        WHERE evidencia_id = %s
          AND fecha_hora = %s
          AND funcionario_entrega_id = %s
          AND funcionario_recibe_id = %s;
        """,
        (evidencia_id, tr["fecha_hora"], entrega_id, recibe_id),
    )
    if cur.fetchone():
        return

    cur.execute(
        """
        INSERT INTO transferencias_custodia (
            evidencia_id, embalaje_id, funcionario_entrega_id, funcionario_recibe_id,
            fecha_hora, motivo_traslado, condicion_embalaje, observaciones
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
        """,
        (
            evidencia_id,
            embalaje_id,
            entrega_id,
            recibe_id,
            tr["fecha_hora"],
            tr["motivo_traslado"],
            tr["condicion_embalaje"],
            tr.get("observaciones"),
        ),
    )


def obtener_o_insertar_peritaje(
    cur, per: dict, expediente_id: str, funcionarios_map: dict
) -> str:
    cur.execute(
        """
        INSERT INTO peritajes (
            expediente_id, perito_id, numero_dictamen, disciplina,
            metodologia_aplicada, analisis_tecnico, conclusiones, fecha_emision
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (numero_dictamen) DO NOTHING
        RETURNING id;
        """,
        (
            expediente_id,
            funcionarios_map[per["perito_doc"]],
            per["numero_dictamen"],
            per["disciplina"],
            per["metodologia_aplicada"],
            per["analisis_tecnico"],
            per["conclusiones"],
            per["fecha_emision"],
        ),
    )
    row = cur.fetchone()
    if row:
        return str(row[0])
    cur.execute(
        "SELECT id FROM peritajes WHERE numero_dictamen = %s;",
        (per["numero_dictamen"],),
    )
    return str(cur.fetchone()[0])


def insertar_documento_si_no_existe(
    cur, doc: dict, expediente_id: str, peritajes_map: dict
):
    cur.execute(
        "SELECT 1 FROM documentos_forenses WHERE ruta_archivo = %s;",
        (doc["ruta_archivo"],),
    )
    if cur.fetchone():
        return

    contenido = leer_texto_documento(doc["ruta_archivo"])
    dictamen_ref = doc.get("numero_dictamen_ref")

    # Regla CHECK XOR: o expediente_id o peritaje_id, nunca ambos.
    exp_fk = None if dictamen_ref else expediente_id
    per_fk = peritajes_map[dictamen_ref] if dictamen_ref else None

    cur.execute(
        """
        INSERT INTO documentos_forenses (
            expediente_id, peritaje_id, titulo, tipo_documento,
            idioma, fecha_documento, ruta_archivo, contenido_texto
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
        """,
        (
            exp_fk,
            per_fk,
            doc["titulo"],
            doc["tipo_documento"],
            doc.get("idioma", "es"),
            doc["fecha_documento"],
            doc["ruta_archivo"],
            contenido,
        ),
    )


def insertar_fotografia_si_no_existe(
    cur, foto: dict, evidencias_map: dict, peritajes_map: dict
):
    evidencia_id = evidencias_map[foto["evidencia_rotulo"]]
    dictamen_ref = foto.get("numero_dictamen_ref")
    peritaje_id = peritajes_map[dictamen_ref] if dictamen_ref else None

    cur.execute(
        """
        INSERT INTO fotografias_evidencia (
            evidencia_id, peritaje_id, codigo_foto, tipo_encuadre,
            descripcion_tecnica, url_almacenamiento, fecha_captura
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (codigo_foto) DO NOTHING;
        """,
        (
            evidencia_id,
            peritaje_id,
            foto["codigo_foto"],
            foto["tipo_encuadre"],
            foto["descripcion_tecnica"],
            foto["url_almacenamiento"],
            foto["fecha_captura"],
        ),
    )


def insertar_pregunta_si_no_existe(cur, preg: dict, expedientes_map: dict):
    expediente_id = expedientes_map[preg["codigo_radicado"]]

    cur.execute(
        """
        SELECT id, ground_truth, expediente_id
        FROM preguntas
        WHERE texto_pregunta = %s;
        """,
        (preg["texto_pregunta"],),
    )
    registros = cur.fetchall()

    if len(registros) > 1:
        raise ValueError("Existen preguntas duplicadas")

    if registros:
        pregunta_id, ground_truth, expediente_actual = registros[0]

        if ground_truth != preg["ground_truth"]:
            raise ValueError("Ground truth diferente al registrado")

        if expediente_actual is None:
            cur.execute(
                """
                UPDATE preguntas
                SET expediente_id = %s
                WHERE id = %s;
                """,
                (expediente_id, pregunta_id),
            )
        elif str(expediente_actual) != expediente_id:
            raise ValueError("La pregunta pertenece a otro expediente")

        return

    cur.execute(
        """
        INSERT INTO preguntas (texto_pregunta, ground_truth, expediente_id)
        VALUES (%s, %s, %s);
        """,
        (preg["texto_pregunta"], preg["ground_truth"], expediente_id),
    )


def procesar_parte(cur, carpeta: Path, mapas: dict):
    exp_data = cargar_json(carpeta / "expedientes.json")
    if not isinstance(exp_data, dict) or not exp_data.get("funcionarios") or not exp_data.get("expedientes"):
        raise ValueError(f"Corpus vacío o sin adaptar: {carpeta / 'expedientes.json'}")

    print(f"[CARGANDO] {carpeta.relative_to(ROOT_DIR)}...")

    # 1. Funcionarios
    for func in exp_data["funcionarios"]:
        fid = obtener_o_insertar_funcionario(cur, func)
        mapas["funcionarios"][func["documento_identidad"]] = fid

    # 2. Expedientes
    for exp in exp_data["expedientes"]:
        exp_id = obtener_o_insertar_expediente(cur, exp, mapas["funcionarios"])
        mapas["expedientes"][exp["codigo_radicado"]] = exp_id

        # 3. Evidencias: primero padres, luego submuestras.
        evidencias = exp.get("evidencias", [])
        evidencias_ordenadas = sorted(
            evidencias, key=lambda e: 0 if not e.get("evidencia_padre_rotulo") else 1
        )
        for ev in evidencias_ordenadas:
            ev_id = obtener_o_insertar_evidencia(
                cur, ev, exp_id, mapas["funcionarios"], mapas["evidencias"]
            )
            mapas["evidencias"][ev["codigo_rotulo"]] = ev_id

            # 4. Embalajes
            for emb in ev.get("embalajes", []):
                emb_id = obtener_o_insertar_embalaje(cur, emb, ev_id)
                mapas["embalajes"][emb["numero_precinto"]] = emb_id

            # 5. Transferencias en orden cronológico
            transferencias = sorted(
                ev.get("transferencias_custodia", []), key=lambda t: t["fecha_hora"]
            )
            for tr in transferencias:
                insertar_transferencia_si_no_existe(
                    cur, tr, ev_id, mapas["embalajes"], mapas["funcionarios"]
                )

        # 6. Peritajes y 7. Evidencias analizadas
        for per in exp.get("peritajes", []):
            per_id = obtener_o_insertar_peritaje(cur, per, exp_id, mapas["funcionarios"])
            mapas["peritajes"][per["numero_dictamen"]] = per_id

            for rotulo in per.get("evidencias_analizadas", []):
                cur.execute(
                    """
                    INSERT INTO evidencias_analizadas (evidencia_id, peritaje_id)
                    VALUES (%s, %s)
                    ON CONFLICT (evidencia_id, peritaje_id) DO NOTHING;
                    """,
                    (mapas["evidencias"][rotulo], per_id),
                )

        # 8. Documentos forenses (XOR expediente vs peritaje)
        for doc in exp.get("documentos_forenses", []):
            insertar_documento_si_no_existe(cur, doc, exp_id, mapas["peritajes"])

    # 9. Fotografías de evidencia
    imagenes_data = cargar_json(carpeta / "imagenes_meta.json")
    if not isinstance(imagenes_data, list) or not imagenes_data:
        raise ValueError(f"Metadatos fotográficos vacíos o inválidos: {carpeta}")
    for foto in imagenes_data:
        insertar_fotografia_si_no_existe(
            cur, foto, mapas["evidencias"], mapas["peritajes"]
        )

    # 10. Preguntas con ground_truth y expediente
    preguntas_data = cargar_json(carpeta / "preguntas.json")
    if not isinstance(preguntas_data, list) or not preguntas_data:
        raise ValueError(f"Preguntas vacías o inválidas: {carpeta}")
    for preg in preguntas_data:
        insertar_pregunta_si_no_existe(cur, preg, mapas["expedientes"])


def imprimir_resumen(cur):
    tablas = [
        "funcionarios",
        "expedientes_judiciales",
        "evidencias",
        "embalajes",
        "transferencias_custodia",
        "peritajes",
        "evidencias_analizadas",
        "fotografias_evidencia",
        "documentos_forenses",
        "preguntas",
    ]
    print("\n--- RESUMEN DE REGISTROS EN LA TRANSACCION ---")
    for tabla in tablas:
        cur.execute(f"SELECT COUNT(*) FROM {tabla};")
        total = cur.fetchone()[0]
        print(f"  {tabla:<25} : {total}")


def main():
    parser = argparse.ArgumentParser(description="Carga relacional de ambos corpus")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Guardar permanentemente los datos en Neon",
    )
    args = parser.parse_args()

    load_dotenv(ROOT_DIR / ".env")
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        print("ERROR: Falta DATABASE_URL en el archivo .env", file=sys.stderr)
        sys.exit(1)

    mapas = {
        "funcionarios": {},
        "expedientes": {},
        "evidencias": {},
        "embalajes": {},
        "peritajes": {},
    }

    # Una sola conexión. El cierre explícito evita un COMMIT implícito.
    conn = psycopg.connect(database_url, autocommit=False)
    try:
        with conn.cursor() as cur:
            for carpeta in DATA_PARTES:
                procesar_parte(cur, carpeta, mapas)
            imprimir_resumen(cur)

        if args.apply:
            conn.commit()
            print("\nCarga relacional guardada exitosamente.")
        else:
            conn.rollback()
            print("\nPrueba exitosa. Se ejecutó ROLLBACK.")
            print("No se guardaron los registros nuevos.")
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()
