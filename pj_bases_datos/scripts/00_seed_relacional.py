"""Carga estricta del corpus relacional (F01/F02), con custodia normalizada (F05).

Primero valida una instantánea local de ambas partes, sin leer credenciales.
--validate-only termina aquí; sin --apply la transacción de carga se revierte.
Una recarga compara los atributos existentes y nunca actualiza datos divergentes.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import runpy
from uuid import UUID

ROOT_DIR = Path(__file__).resolve().parent.parent

# Lista cerrada: los identificadores SQL nunca proceden del corpus.
CAMPOS = {
    "funcionarios": ("documento_identidad", "nombre_completo", "rol", "institucion", "correo_institucional"),
    "expedientes_judiciales": ("codigo_radicado", "delito_investigado", "fecha_apertura", "estado", "fiscal_asignado_id"),
    "evidencias": ("expediente_id", "evidencia_padre_id", "recolector_id", "custodio_inicial_id",
                  "codigo_rotulo", "tipo_evidencia", "descripcion_macroscopica", "lugar_fijacion",
                  "fecha_hora_hallazgo", "estado"),
    "embalajes": ("evidencia_id", "tipo_recipiente", "numero_precinto", "estado_precinto", "fecha_sellado"),
    "transferencias_custodia": ("embalaje_id", "funcionario_entrega_id", "funcionario_recibe_id",
                                "fecha_hora", "motivo_traslado", "condicion_embalaje", "observaciones"),
    "peritajes": ("expediente_id", "perito_id", "numero_dictamen", "disciplina",
                 "metodologia_aplicada", "analisis_tecnico", "conclusiones", "fecha_emision"),
    "evidencias_analizadas": ("evidencia_id", "peritaje_id"),
    "documentos_forenses": ("expediente_id", "peritaje_id", "titulo", "tipo_documento",
                           "idioma", "fecha_documento", "ruta_archivo", "contenido_texto"),
    "fotografias_evidencia": ("evidencia_id", "peritaje_id", "codigo_foto", "tipo_encuadre",
                            "descripcion_tecnica", "url_almacenamiento", "fecha_captura"),
    "preguntas": ("texto_pregunta", "ground_truth", "expediente_id"),
}
CLAVES = {
    "funcionarios": ("documento_identidad",),
    "expedientes_judiciales": ("codigo_radicado",),
    "evidencias": ("codigo_rotulo",),
    "embalajes": ("numero_precinto",),
    "peritajes": ("numero_dictamen",),
    "evidencias_analizadas": ("evidencia_id", "peritaje_id"),
    "documentos_forenses": ("ruta_archivo",),
    "fotografias_evidencia": ("codigo_foto",),
    "preguntas": ("texto_pregunta",),
}
FECHAS = {"fecha_apertura", "fecha_hora_hallazgo", "fecha_sellado", "fecha_hora",
          "fecha_emision", "fecha_documento", "fecha_captura"}
ANULABLES = {"evidencia_padre_id", "observaciones", "metodologia_aplicada",
             "analisis_tecnico", "conclusiones", "fecha_emision", "descripcion_tecnica"}


def normalizar_valor(campo, valor):
    if valor is None:
        return None
    if campo in FECHAS:
        fecha = datetime.fromisoformat(valor) if isinstance(valor, str) else valor
        if not isinstance(fecha, datetime) or fecha.utcoffset() is None:
            raise ValueError(f"{campo}: se requiere fecha con zona horaria")
        return fecha.astimezone(timezone.utc)
    if campo == "id" or campo.endswith("_id"):
        return str(UUID(str(valor)))
    return valor


def preparar_corpus(root=ROOT_DIR):
    """Lee una sola vez los seis JSON y los TXT; valida exactamente esa copia."""
    root = Path(root).resolve()
    modulo = runpy.run_path(str(ROOT_DIR / "scripts" / "02_validar_corpus.py"))
    jsons, textos, partes = {}, {}, {}
    for parte in modulo["ESPERADO"]:
        base = root / "data" / parte
        contenido = {}
        for nombre in ("expedientes.json", "imagenes_meta.json", "preguntas.json"):
            ruta = base / nombre
            contenido[nombre] = json.loads(ruta.read_text(encoding="utf-8"))
            jsons[ruta.resolve()] = contenido[nombre]
        datos = contenido["expedientes.json"]
        # Acceso obligatorio: ninguna colección ausente se convierte en [].
        if not isinstance(datos, dict) or not isinstance(datos["expedientes"], list):
            raise ValueError(f"{parte}: estructura de expedientes inválida")
        for exp in datos["expedientes"]:
            for campo in ("evidencias", "peritajes", "documentos_forenses"):
                if not isinstance(exp[campo], list):
                    raise ValueError(f"{parte}: {campo} debe ser una lista")
            for ev in exp["evidencias"]:
                for campo in ("embalajes", "transferencias_custodia"):
                    if not isinstance(ev[campo], list):
                        raise ValueError(f"{ev['codigo_rotulo']}: {campo} debe ser una lista")
            for per in exp["peritajes"]:
                # NULL está permitido; '' no es un TIMESTAMPTZ válido.
                fecha = per.get("fecha_emision")
                if fecha is not None:
                    normalizar_valor("fecha_emision", fecha)
                for campo in ("metodologia_aplicada", "analisis_tecnico", "conclusiones"):
                    if per.get(campo) is not None and not isinstance(per[campo], str):
                        raise ValueError(f"{per['numero_dictamen']}: {campo} debe ser texto o NULL")
            for doc in exp["documentos_forenses"]:
                ruta = (root / doc["ruta_archivo"]).resolve()
                if not ruta.is_relative_to((base / "documentos").resolve()):
                    raise ValueError(f"{parte}: documento fuera del corpus")
                textos[ruta] = ruta.read_text(encoding="utf-8")
        for foto in contenido["imagenes_meta.json"]:
            if foto.get("descripcion_tecnica") is not None and not isinstance(foto["descripcion_tecnica"], str):
                raise ValueError(f"{parte}: descripcion_tecnica debe ser texto o NULL")
        partes[parte] = contenido

    class ValidadorInstantanea(modulo["Validador"]):
        def leer_json(self, ruta):
            return jsons[ruta.resolve()]

        def leer_texto(self, ruta):
            return textos[ruta.resolve()]

    validador = ValidadorInstantanea(root)
    if validador.ejecutar() != 0:
        raise ValueError("Prevalidación del corpus fallida; no se abrió una conexión")
    esperados = {tabla: sum(c[tabla] for c in validador.conteos.values())
                 for tabla in CAMPOS}
    return {"root": root, "partes": partes, "textos": textos, "esperados": esperados}


def comparar_fila(tabla, campos, fila, esperados, contexto):
    diferentes = [campo for campo, actual in zip(campos, fila)
                  if normalizar_valor(campo, actual) != normalizar_valor(campo, esperados[campo])]
    if diferentes:
        # No imprimir valores potencialmente sensibles ni reemplazarlos.
        raise ValueError(f"{tabla} ({contexto}): datos diferentes en {', '.join(diferentes)}")


def asegurar_registro(cur, tabla, valores, contexto, evidencia_transferencia=None):
    """Inserta lo ausente y verifica lo existente, sin UPDATE ni reconciliación."""
    campos = CAMPOS[tabla]
    if set(valores) != set(campos):
        raise ValueError(f"{tabla}: atributos incompletos o desconocidos")
    tiene_id = tabla != "evidencias_analizadas"
    retorno = (("id",) if tiene_id else ()) + campos
    seleccion = ", ".join("t." + campo for campo in retorno)
    if tabla == "transferencias_custodia":
        # La evidencia se deriva del embalaje. El instante identifica el evento
        # de una evidencia, incluso si se cambió su embalaje en el JSON.
        origen = "transferencias_custodia t JOIN embalajes b ON b.id = t.embalaje_id"
        filtro = "b.evidencia_id = %s AND t.fecha_hora = %s"
        parametros = (evidencia_transferencia, valores["fecha_hora"])
    else:
        origen = tabla + " t"
        filtro = " AND ".join(f"t.{campo} = %s" for campo in CLAVES[tabla])
        parametros = tuple(valores[campo] for campo in CLAVES[tabla])
    consulta = f"SELECT {seleccion} FROM {origen} WHERE {filtro}"
    cur.execute(consulta, parametros)
    filas = cur.fetchall()
    if len(filas) > 1:
        raise ValueError(f"{tabla} ({contexto}): registros duplicados")
    if filas:
        fila = filas[0]
    else:
        # La carga posee un bloqueo de escritura de las diez tablas; no hay
        # ventana SELECT/INSERT entre dos cargadores o escrituras externas.
        cur.execute(
            f"INSERT INTO {tabla} ({', '.join(campos)}) "
            f"VALUES ({', '.join(['%s'] * len(campos))}) "
            f"RETURNING {', '.join(retorno)}",
            tuple(valores[campo] for campo in campos),
        )
        fila = cur.fetchone()
        if fila is None:
            raise ValueError(f"{tabla} ({contexto}): no se insertó el registro")
    if len(fila) != len(retorno):
        raise ValueError(f"{tabla}: respuesta de base de datos incompleta")
    comparar_fila(tabla, campos, fila[1:] if tiene_id else fila, valores, contexto)
    return str(fila[0]) if tiene_id else None


def obtener_o_insertar_funcionario(cur, func):
    return asegurar_registro(cur, "funcionarios",
                             {c: func[c] for c in CAMPOS["funcionarios"]},
                             func["documento_identidad"])


def obtener_o_insertar_expediente(cur, exp, funcionarios):
    valores = {c: exp[c] for c in CAMPOS["expedientes_judiciales"] if c != "fiscal_asignado_id"}
    valores["fiscal_asignado_id"] = funcionarios[exp["fiscal_asignado_doc"]]
    return asegurar_registro(cur, "expedientes_judiciales", valores, exp["codigo_radicado"])


def obtener_o_insertar_evidencia(cur, ev, expediente_id, funcionarios, evidencias):
    valores = {c: ev[c] for c in CAMPOS["evidencias"]
               if c not in {"expediente_id", "evidencia_padre_id", "recolector_id", "custodio_inicial_id"}}
    padre = ev.get("evidencia_padre_rotulo")
    valores.update(expediente_id=expediente_id,
                   evidencia_padre_id=evidencias[padre] if padre else None,
                   recolector_id=funcionarios[ev["recolector_doc"]],
                   custodio_inicial_id=funcionarios[ev["custodio_inicial_doc"]])
    return asegurar_registro(cur, "evidencias", valores, ev["codigo_rotulo"])


def obtener_o_insertar_embalaje(cur, emb, evidencia_id):
    valores = {c: emb[c] for c in CAMPOS["embalajes"] if c != "evidencia_id"}
    valores["evidencia_id"] = evidencia_id
    return asegurar_registro(cur, "embalajes", valores, emb["numero_precinto"])


def insertar_transferencia_si_no_existe(cur, tr, evidencia_id, embalajes, funcionarios):
    embalaje_id = embalajes[tr["numero_precinto_ref"]]
    cur.execute("SELECT evidencia_id FROM embalajes WHERE id = %s", (embalaje_id,))
    fila = cur.fetchone()
    if fila is None or normalizar_valor("evidencia_id", fila[0]) != normalizar_valor("evidencia_id", evidencia_id):
        raise ValueError("La transferencia referencia un embalaje de otra evidencia")
    valores = {c: tr.get(c) if c in ANULABLES else tr[c]
               for c in CAMPOS["transferencias_custodia"]
               if c not in {"embalaje_id", "funcionario_entrega_id", "funcionario_recibe_id"}}
    valores.update(embalaje_id=embalaje_id,
                   funcionario_entrega_id=funcionarios[tr["funcionario_entrega_doc"]],
                   funcionario_recibe_id=funcionarios[tr["funcionario_recibe_doc"]])
    return asegurar_registro(cur, "transferencias_custodia", valores, tr["fecha_hora"],
                             evidencia_transferencia=evidencia_id)


def obtener_o_insertar_peritaje(cur, per, expediente_id, funcionarios):
    valores = {c: per.get(c) if c in ANULABLES else per[c]
               for c in CAMPOS["peritajes"] if c not in {"expediente_id", "perito_id"}}
    valores.update(expediente_id=expediente_id, perito_id=funcionarios[per["perito_doc"]])
    return asegurar_registro(cur, "peritajes", valores, per["numero_dictamen"])


def insertar_documento_si_no_existe(cur, doc, expediente_id, peritajes, contenido):
    referencia = doc.get("numero_dictamen_ref")
    valores = {c: doc[c] for c in CAMPOS["documentos_forenses"]
               if c not in {"expediente_id", "peritaje_id", "contenido_texto"}}
    valores.update(expediente_id=None if referencia else expediente_id,
                   peritaje_id=peritajes[referencia] if referencia else None,
                   contenido_texto=contenido.strip())
    return asegurar_registro(cur, "documentos_forenses", valores, doc["ruta_archivo"])


def insertar_fotografia_si_no_existe(cur, foto, evidencias, peritajes):
    referencia = foto.get("numero_dictamen_ref")
    valores = {c: foto.get(c) if c in ANULABLES else foto[c]
               for c in CAMPOS["fotografias_evidencia"] if c not in {"evidencia_id", "peritaje_id"}}
    valores.update(evidencia_id=evidencias[foto["evidencia_rotulo"]],
                   peritaje_id=peritajes[referencia] if referencia else None)
    return asegurar_registro(cur, "fotografias_evidencia", valores, foto["codigo_foto"])


def insertar_pregunta_si_no_existe(cur, preg, expedientes):
    valores = {"texto_pregunta": preg["texto_pregunta"], "ground_truth": preg["ground_truth"],
               "expediente_id": expedientes[preg["codigo_radicado"]]}
    return asegurar_registro(cur, "preguntas", valores, str(preg["id_pregunta_ref"]))


def procesar_parte(cur, parte, corpus, mapas):
    contenido = corpus["partes"][parte]
    datos = contenido["expedientes.json"]
    print(f"[CARGANDO] data/{parte}...")
    for func in datos["funcionarios"]:
        mapas["funcionarios"][func["documento_identidad"]] = obtener_o_insertar_funcionario(cur, func)
    for exp in datos["expedientes"]:
        exp_id = obtener_o_insertar_expediente(cur, exp, mapas["funcionarios"])
        mapas["expedientes"][exp["codigo_radicado"]] = exp_id
        for ev in sorted(exp["evidencias"], key=lambda e: bool(e.get("evidencia_padre_rotulo"))):
            ev_id = obtener_o_insertar_evidencia(cur, ev, exp_id, mapas["funcionarios"], mapas["evidencias"])
            mapas["evidencias"][ev["codigo_rotulo"]] = ev_id
            for emb in ev["embalajes"]:
                mapas["embalajes"][emb["numero_precinto"]] = obtener_o_insertar_embalaje(cur, emb, ev_id)
            for tr in sorted(ev["transferencias_custodia"], key=lambda t: normalizar_valor("fecha_hora", t["fecha_hora"])):
                insertar_transferencia_si_no_existe(cur, tr, ev_id, mapas["embalajes"], mapas["funcionarios"])
        for per in exp["peritajes"]:
            per_id = obtener_o_insertar_peritaje(cur, per, exp_id, mapas["funcionarios"])
            mapas["peritajes"][per["numero_dictamen"]] = per_id
            for rotulo in per["evidencias_analizadas"]:
                asegurar_registro(cur, "evidencias_analizadas",
                                  {"evidencia_id": mapas["evidencias"][rotulo], "peritaje_id": per_id},
                                  per["numero_dictamen"] + "/" + rotulo)
        for doc in exp["documentos_forenses"]:
            texto = corpus["textos"][(corpus["root"] / doc["ruta_archivo"]).resolve()]
            insertar_documento_si_no_existe(cur, doc, exp_id, mapas["peritajes"], texto)
    for foto in contenido["imagenes_meta.json"]:
        insertar_fotografia_si_no_existe(cur, foto, mapas["evidencias"], mapas["peritajes"])
    for preg in contenido["preguntas.json"]:
        insertar_pregunta_si_no_existe(cur, preg, mapas["expedientes"])


def verificar_conteos(cur, esperados):
    print("\n--- CONCILIACION DE REGISTROS EN LA TRANSACCION ---")
    errores = []
    for tabla in CAMPOS:
        cur.execute(f"SELECT COUNT(*) FROM {tabla}")
        total = cur.fetchone()[0]
        print(f"  {tabla:<25}: {total} (esperado {esperados[tabla]})")
        if total != esperados[tabla]:
            errores.append(f"{tabla}: {total}, esperado {esperados[tabla]}")
    if errores:
        raise ValueError("Carga incompleta o registros ajenos al corpus: " + "; ".join(errores))


def verificar_esquema(cur):
    cur.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema = current_schema() AND table_name = 'transferencias_custodia'"
    )
    columnas = {fila[0] for fila in cur.fetchall()}
    requeridas = {"id", *CAMPOS["transferencias_custodia"]}
    if "evidencia_id" in columnas or not requeridas <= columnas:
        raise ValueError("Esquema de custodia incompatible: revisar sql/migracion_f05_3fn.sql antes de cargar")


def cargar_corpus(conn, corpus, aplicar=False):
    """Una transacción en una base dedicada al corpus; nunca borra sobrantes."""
    try:
        with conn.cursor() as cur:
            # Mantiene estable la comparación y la conciliación hasta COMMIT.
            cur.execute("LOCK TABLE " + ", ".join(CAMPOS) + " IN SHARE ROW EXCLUSIVE MODE")
            verificar_esquema(cur)
            mapas = {k: {} for k in ("funcionarios", "expedientes", "evidencias", "embalajes", "peritajes")}
            for parte in corpus["partes"]:
                procesar_parte(cur, parte, corpus, mapas)
            verificar_conteos(cur, corpus["esperados"])
        if aplicar:
            conn.commit()
            print("\nCarga relacional verificada y guardada exitosamente.")
        else:
            conn.rollback()
            print("\nPrueba exitosa. Se ejecutó ROLLBACK; no se guardaron registros nuevos.")
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Confirmar la carga relacional verificada")
    parser.add_argument("--validate-only", action="store_true", help="Validar localmente sin leer .env ni abrir conexiones")
    parser.add_argument("--root", type=Path, default=ROOT_DIR, help="Raíz de pj_bases_datos")
    args = parser.parse_args(argv)
    if args.apply and args.validate_only:
        parser.error("--apply y --validate-only son excluyentes")
    corpus = preparar_corpus(args.root)
    if args.validate_only:
        print("OK: prevalidación local completa; 305 registros esperados. Sin conexión.")
        return 0

    # Las dependencias de red y credenciales se usan únicamente tras prevalidar.
    from dotenv import load_dotenv
    import psycopg
    load_dotenv(ROOT_DIR / ".env")
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("Falta DATABASE_URL")
    conn = psycopg.connect(database_url, autocommit=False)
    cargar_corpus(conn, corpus, aplicar=args.apply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
