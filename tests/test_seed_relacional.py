"""Regresión F01/F02 y compatibilidad de la custodia normalizada de F05.

SQLite ejecuta las consultas del cargador con el DDL relacional adaptado a su
dialecto. No sustituye pruebas de triggers/migraciones en PostgreSQL.
"""
import contextlib
import copy
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import re
import runpy
import sqlite3
import sys
import types
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
SEED = runpy.run_path(str(ROOT / "scripts" / "00_seed_relacional.py"))


class Cursor:
    def __init__(self, db):
        self.raw = db.cursor()
        self.bloqueo = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.raw.close()

    def execute(self, sql, params=()):
        if sql.startswith("LOCK TABLE "):
            # Solo PostgreSQL implementa el bloqueo. No simular su eficacia.
            self.bloqueo = True
            return
        if sql.startswith("SELECT column_name FROM information_schema.columns "):
            self.raw.execute("SELECT name FROM pragma_table_info('transferencias_custodia')")
            return
        self.raw.execute(sql.replace("%s", "?"), params)

    def fetchone(self):
        return self.raw.fetchone()

    def fetchall(self):
        return self.raw.fetchall()


class Conexion:
    def __init__(self, db):
        self.db, self.eventos = db, []
        self.cerrada = False

    def cursor(self):
        if self.cerrada:
            raise RuntimeError("Conexión cerrada")
        return Cursor(self.db)

    def commit(self):
        self.db.commit()
        self.eventos.append("commit")

    def rollback(self):
        self.db.rollback()
        self.eventos.append("rollback")

    def close(self):
        # El propietario del SQLite en memoria conserva el handle para observar
        # durabilidad/rollback después de liberar este doble de conexión.
        self.cerrada = True
        self.eventos.append("close")


def nueva_base():
    db = sqlite3.connect(":memory:")
    db.execute("PRAGMA foreign_keys=ON")
    db.create_function("gen_random_uuid", 0, lambda: str(uuid4()))
    db.create_function("clock_timestamp", 0, lambda: datetime.now(timezone.utc).isoformat())
    db.create_function("btrim", 1, str.strip)
    db.create_function("num_nonnulls", -1, lambda *args: sum(x is not None for x in args))
    def comparar_instantes(a, b):
        a, b = datetime.fromisoformat(a), datetime.fromisoformat(b)
        return (a > b) - (a < b)
    db.create_collation("INSTANTE", comparar_instantes)
    esquema = (ROOT / "sql" / "schema.sql").read_text(encoding="utf-8")
    tablas = re.findall(r"CREATE TABLE (\w+) \([\s\S]*?\n\);", esquema)
    for tabla in tablas:
        if tabla not in SEED["CAMPOS"]:
            continue
        ddl = re.search(r"CREATE TABLE " + tabla + r" \([\s\S]*?\n\);", esquema).group()
        # Los vectores de preguntas son anulables y no participan en esta carga.
        ddl = re.sub(r"^.*VECTOR\(\d+\).*\n", "", ddl, flags=re.M)
        ddl = ddl.replace("DEFAULT gen_random_uuid()", "DEFAULT (gen_random_uuid())")
        ddl = ddl.replace("DEFAULT clock_timestamp()", "DEFAULT (clock_timestamp())")
        ddl = ddl.replace("TIMESTAMPTZ", "TEXT COLLATE INSTANTE")
        db.execute(ddl)
    db.commit()
    return db


class CargaRelacionalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with contextlib.redirect_stdout(io.StringIO()):
            cls.corpus = SEED["preparar_corpus"](ROOT)

    def setUp(self):
        self.db = nueva_base()
        self.addCleanup(self.db.close)

    def cargar(self, corpus=None, aplicar=True):
        conn = Conexion(self.db)
        with contextlib.redirect_stdout(io.StringIO()):
            SEED["cargar_corpus"](conn, corpus or self.corpus, aplicar=aplicar)
        return conn

    def conteos(self):
        return {tabla: self.db.execute("SELECT COUNT(*) FROM " + tabla).fetchone()[0]
                for tabla in SEED["CAMPOS"]}

    def test_carga_completa_305_y_recarga_sin_duplicados(self):
        primera = self.cargar()
        ids_antes = {t: self.db.execute("SELECT * FROM " + t).fetchall() for t in SEED["CAMPOS"]}
        segunda = self.cargar()
        self.assertEqual(sum(self.conteos().values()), 305)
        self.assertEqual(self.conteos(), self.corpus["esperados"])
        self.assertEqual(ids_antes, {t: self.db.execute("SELECT * FROM " + t).fetchall() for t in SEED["CAMPOS"]})
        self.assertEqual(primera.eventos, ["commit", "close"])
        self.assertEqual(segunda.eventos, ["commit", "close"])

    def test_dry_run_revierte_305(self):
        conn = self.cargar(aplicar=False)
        self.assertEqual(sum(self.conteos().values()), 0)
        self.assertEqual(conn.eventos, ["rollback", "close"])

    def test_discrepancias_en_cada_entidad_rechazan_sin_actualizar(self):
        self.cargar()
        cambios = [
            ("funcionarios", "nombre_completo"),
            ("expedientes_judiciales", "estado"),
            ("evidencias", "descripcion_macroscopica"),
            ("embalajes", "tipo_recipiente"),
            ("transferencias_custodia", "observaciones"),
            ("peritajes", "analisis_tecnico"),
            ("documentos_forenses", "contenido_texto"),
            ("fotografias_evidencia", "descripcion_tecnica"),
            ("preguntas", "ground_truth"),
        ]
        for tabla, campo in cambios:
            with self.subTest(tabla=tabla):
                original = self.db.execute(f"SELECT id, {campo} FROM {tabla} LIMIT 1").fetchone()
                self.db.execute(f"UPDATE {tabla} SET {campo} = ? WHERE id = ?", ("dato distinto", original[0]))
                self.db.commit()
                conn = Conexion(self.db)
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(ValueError, campo):
                        SEED["cargar_corpus"](conn, self.corpus, aplicar=True)
                self.assertEqual(conn.eventos, ["rollback", "close"])
                self.assertEqual(self.db.execute(f"SELECT {campo} FROM {tabla} WHERE id = ?", (original[0],)).fetchone()[0], "dato distinto")
                self.db.execute(f"UPDATE {tabla} SET {campo} = ? WHERE id = ?", (original[1], original[0]))
                self.db.commit()

    def test_texto_cambiado_en_instantanea_no_se_omite(self):
        self.cargar()
        corpus = copy.deepcopy(self.corpus)
        ruta = next(iter(corpus["textos"]))
        corpus["textos"][ruta] += "\nContenido nuevo."
        with self.assertRaisesRegex(ValueError, "contenido_texto"):
            self.cargar(corpus)

    def test_relacion_de_pregunta_distinta_no_se_repara_silenciosamente(self):
        self.cargar()
        self.db.execute("UPDATE preguntas SET expediente_id = NULL")
        self.db.commit()
        with self.assertRaisesRegex(ValueError, "expediente_id"):
            self.cargar()
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM preguntas WHERE expediente_id IS NULL").fetchone()[0], 20)

    def test_transferencia_compara_receptor_y_embalaje(self):
        self.cargar()
        exp = self.corpus["partes"]["parte1"]["expedientes.json"]["expedientes"][0]
        tr = exp["evidencias"][0]["transferencias_custodia"][0]
        corpus = copy.deepcopy(self.corpus)
        nuevo = corpus["partes"]["parte1"]["expedientes.json"]["expedientes"][0]["evidencias"][0]["transferencias_custodia"][0]
        nuevo["funcionario_recibe_doc"] = tr["funcionario_entrega_doc"]
        with self.assertRaisesRegex(ValueError, "funcionario_recibe_id"):
            self.cargar(corpus)

    def test_48_transferencias_conservan_su_evidencia_sin_columna_redundante(self):
        self.cargar()
        columnas = {row[1] for row in self.db.execute("PRAGMA table_info(transferencias_custodia)")}
        self.assertNotIn("evidencia_id", columnas)
        filas = self.db.execute(
            "SELECT e.codigo_rotulo, b.numero_precinto, t.fecha_hora "
            "FROM transferencias_custodia t JOIN embalajes b ON b.id=t.embalaje_id "
            "JOIN evidencias e ON e.id=b.evidencia_id"
        ).fetchall()
        esperado = [(v["codigo_rotulo"], t["numero_precinto_ref"], t["fecha_hora"])
                    for parte in self.corpus["partes"].values()
                    for exp in parte["expedientes.json"]["expedientes"]
                    for v in exp["evidencias"] for t in v["transferencias_custodia"]]
        self.assertCountEqual(filas, esperado)
        self.assertEqual(len(filas), 48)

    def test_esquema_anterior_se_rechaza_antes_de_insertar(self):
        self.db.execute("ALTER TABLE transferencias_custodia ADD COLUMN evidencia_id UUID")
        conn = Conexion(self.db)
        with self.assertRaisesRegex(ValueError, "migracion_f05_3fn.sql"):
            SEED["cargar_corpus"](conn, self.corpus, aplicar=True)
        self.assertEqual(conn.eventos, ["rollback", "close"])
        self.assertEqual(sum(self.conteos().values()), 0)

    def test_transferencia_no_ignora_cambio_de_embalaje_de_la_misma_evidencia(self):
        self.cargar()
        cur = self.db.execute("SELECT * FROM transferencias_custodia LIMIT 1")
        row = dict(zip([d[0] for d in cur.description], cur.fetchone()))
        evidencia = self.db.execute("SELECT evidencia_id FROM embalajes WHERE id=?", (row["embalaje_id"],)).fetchone()[0]
        nuevo = str(uuid4())
        self.db.execute("INSERT INTO embalajes(id,evidencia_id,tipo_recipiente,numero_precinto,estado_precinto,fecha_sellado) "
                        "SELECT ?,evidencia_id,tipo_recipiente,'PRECINTO-NUEVO',estado_precinto,fecha_sellado "
                        "FROM embalajes WHERE id=?", (nuevo, row["embalaje_id"]))
        valores = {c: row[c] for c in SEED["CAMPOS"]["transferencias_custodia"]}
        valores["embalaje_id"] = nuevo
        with Conexion(self.db).cursor() as cursor:
            with self.assertRaisesRegex(ValueError, "embalaje_id"):
                SEED["asegurar_registro"](cursor, "transferencias_custodia", valores,
                                           "reembalaje", evidencia_transferencia=evidencia)

    def test_parametros_sql_preservan_comillas_sin_ejecutar_sentencias(self):
        corpus = copy.deepcopy(self.corpus)
        texto = "O'Brien; DROP TABLE preguntas; --"
        corpus["partes"]["parte1"]["expedientes.json"]["funcionarios"][0]["nombre_completo"] = texto
        self.cargar(corpus)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM preguntas").fetchone()[0], 20)
        self.assertIsNotNone(self.db.execute("SELECT id FROM funcionarios WHERE nombre_completo=?", (texto,)).fetchone())

    def test_falta_coleccion_despues_de_prevalidar_no_confirma_carga_parcial(self):
        corpus = copy.deepcopy(self.corpus)
        corpus["partes"]["parte2"]["expedientes.json"]["expedientes"][0]["documentos_forenses"] = []
        conn = Conexion(self.db)
        salida = io.StringIO()
        with contextlib.redirect_stdout(salida):
            with self.assertRaisesRegex(ValueError, "documentos_forenses: 37, esperado 40"):
                SEED["cargar_corpus"](conn, corpus, aplicar=True)
        self.assertEqual(conn.eventos, ["rollback", "close"])
        self.assertEqual(sum(self.conteos().values()), 0)
        self.assertNotIn("exitosamente", salida.getvalue())

    def test_error_en_segunda_parte_revierte_primera(self):
        corpus = copy.deepcopy(self.corpus)
        del corpus["partes"]["parte2"]["expedientes.json"]["expedientes"][0]["evidencias"]
        conn = Conexion(self.db)
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyError):
                SEED["cargar_corpus"](conn, corpus, aplicar=True)
        self.assertEqual(conn.eventos, ["rollback", "close"])
        self.assertEqual(sum(self.conteos().values()), 0)

    def test_registro_ajeno_se_reporta_sin_borrarlo(self):
        self.db.execute(
            "INSERT INTO funcionarios(documento_identidad,nombre_completo,rol,institucion,correo_institucional) "
            "VALUES('AJENO','Externo','custodio','Ejemplo','ajeno@example.test')"
        )
        self.db.commit()
        with self.assertRaisesRegex(ValueError, "funcionarios: 34, esperado 33"):
            self.cargar()
        self.assertEqual(self.db.execute("SELECT documento_identidad FROM funcionarios").fetchall(), [("AJENO",)])

    def test_carga_previa_incompleta_compatible_se_completa(self):
        self.cargar()
        self.db.execute("DELETE FROM preguntas WHERE id=(SELECT id FROM preguntas LIMIT 1)")
        self.db.commit()
        self.cargar()
        self.assertEqual(sum(self.conteos().values()), 305)

    def test_pregunta_duplicada_preexistente_se_rechaza(self):
        self.cargar()
        self.db.execute("INSERT INTO preguntas(texto_pregunta,ground_truth,expediente_id) "
                        "SELECT texto_pregunta,ground_truth,expediente_id FROM preguntas LIMIT 1")
        self.db.commit()
        with self.assertRaisesRegex(ValueError, "duplicados"):
            self.cargar()

    def test_asociacion_sobrante_se_rechaza(self):
        self.cargar()
        fila = self.db.execute(
            "SELECT e.id,p.id FROM evidencias e JOIN peritajes p ON p.expediente_id=e.expediente_id "
            "WHERE NOT EXISTS(SELECT 1 FROM evidencias_analizadas a WHERE a.evidencia_id=e.id AND a.peritaje_id=p.id) LIMIT 1"
        ).fetchone()
        self.assertIsNotNone(fila)
        self.db.execute("INSERT INTO evidencias_analizadas VALUES(?,?)", fila)
        self.db.commit()
        with self.assertRaisesRegex(ValueError, "evidencias_analizadas: 25, esperado 24"):
            self.cargar()

    def test_timestamps_equivalentes_no_son_discrepancias(self):
        self.cargar()
        for tabla, campo in [("expedientes_judiciales", "fecha_apertura"),
                             ("embalajes", "fecha_sellado"),
                             ("transferencias_custodia", "fecha_hora")]:
            fila = self.db.execute(f"SELECT id,{campo} FROM {tabla} LIMIT 1").fetchone()
            fecha = datetime.fromisoformat(fila[1]).astimezone(timezone.utc).isoformat()
            self.db.execute(f"UPDATE {tabla} SET {campo}=? WHERE id=?", (fecha, fila[0]))
        self.db.commit()
        self.cargar()
        self.assertEqual(sum(self.conteos().values()), 305)

    def test_usa_instantanea_txt_sin_releer_archivos_al_cargar(self):
        with patch.object(Path, "read_text", side_effect=AssertionError("Relectura no esperada")):
            self.cargar()
        self.assertEqual(sum(self.conteos().values()), 305)


class PrevalidacionTests(unittest.TestCase):
    def ejecutar_con_json_alterado(self, mutar, nombre="expedientes.json"):
        ruta = (ROOT / "data" / "parte2" / nombre).resolve()
        real = Path.read_text
        datos = json.loads(real(ruta, encoding="utf-8"))
        mutar(datos)

        def leer(path, *args, **kwargs):
            return json.dumps(datos, ensure_ascii=False) if path.resolve() == ruta else real(path, *args, **kwargs)

        dotenv, psycopg = types.ModuleType("dotenv"), types.ModuleType("psycopg")
        dotenv.load_dotenv, psycopg.connect = Mock(), Mock()
        with patch.object(Path, "read_text", leer), patch.dict(sys.modules, {"dotenv": dotenv, "psycopg": psycopg}):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises((ValueError, KeyError)):
                    SEED["main"]([])
        dotenv.load_dotenv.assert_not_called()
        psycopg.connect.assert_not_called()

    def test_documentos_omitidos_rechazados_antes_de_env_y_conexion(self):
        self.ejecutar_con_json_alterado(lambda d: d["expedientes"][0].pop("documentos_forenses"))

    def test_documentos_vacios_rechazados_antes_de_conexion(self):
        self.ejecutar_con_json_alterado(lambda d: d["expedientes"][0].update(documentos_forenses=[]))

    def test_transferencias_omitidas_rechazadas(self):
        self.ejecutar_con_json_alterado(lambda d: d["expedientes"][0]["evidencias"][0].pop("transferencias_custodia"))

    def test_referencias_ajenas_rechazadas(self):
        self.ejecutar_con_json_alterado(lambda d: d["expedientes"][0]["peritajes"][0]["evidencias_analizadas"].append("EV-009-01"))

    def test_fecha_peritaje_vacia_rechazada(self):
        self.ejecutar_con_json_alterado(lambda d: d["expedientes"][0]["peritajes"][0].update(fecha_emision=""))

    def test_ground_truth_vacio_rechazado(self):
        self.ejecutar_con_json_alterado(lambda d: d[0].update(ground_truth=""), "preguntas.json")

    def test_varchar_fuera_del_limite_rechazado(self):
        self.ejecutar_con_json_alterado(lambda d: d["funcionarios"][0].update(nombre_completo="x" * 121))

    def test_json_invalido_rechazado_sin_importar_dependencias_de_red(self):
        ruta = (ROOT / "data" / "parte2" / "preguntas.json").resolve()
        real = Path.read_text

        def leer(path, *args, **kwargs):
            return "{invalido" if path.resolve() == ruta else real(path, *args, **kwargs)

        with patch.object(Path, "read_text", leer), patch.dict(sys.modules, {"dotenv": None, "psycopg": None}):
            with self.assertRaises(json.JSONDecodeError):
                SEED["main"]([])

    def test_json_ausente_rechazado_antes_de_conexion(self):
        ruta = (ROOT / "data" / "parte2" / "imagenes_meta.json").resolve()
        real = Path.read_text

        def leer(path, *args, **kwargs):
            if path.resolve() == ruta:
                raise FileNotFoundError("JSON ausente")
            return real(path, *args, **kwargs)

        with patch.object(Path, "read_text", leer), patch.dict(sys.modules, {"dotenv": None, "psycopg": None}):
            with self.assertRaises(FileNotFoundError):
                SEED["main"]([])

    def test_archivo_faltante_rechazado_antes_de_conexion(self):
        ruta = ROOT / "data" / "parte2" / "documentos" / "doc_30.txt"
        real = Path.read_text

        def leer(path, *args, **kwargs):
            if path.resolve() == ruta.resolve():
                raise FileNotFoundError("Documento ausente")
            return real(path, *args, **kwargs)

        with patch.object(Path, "read_text", leer), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(FileNotFoundError):
                SEED["main"]([])

    def test_validate_only_no_importa_dependencias_de_red(self):
        with patch.dict(sys.modules, {"dotenv": None, "psycopg": None}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(SEED["main"](["--validate-only"]), 0)


if __name__ == "__main__":
    unittest.main()
