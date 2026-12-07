"""Pruebas sin servicios externos para las consultas T06, T07 y T08."""

import contextlib
import csv
import io
import json
import math
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

import psycopg
from psycopg.rows import dict_row

from scripts import validar_consultas_hibridas as auditoria
from src.consultas import pruebas_consultas as consultas
from src import modelos


class PruebasConsultas(unittest.TestCase):
    def setUp(self):
        for objeto, metodo in (
            (psycopg, "connect"), (socket, "getaddrinfo"),
            (socket.socket, "connect"), (socket.socket, "connect_ex"),
        ):
            self.enterContext(patch.object(objeto, metodo, side_effect=AssertionError("Conexión externa")))

    def simular(self, columnas=(), filas=(), *, responder=None):
        conn = MagicMock(spec=psycopg.Connection)
        conn.read_only = None
        conn.closed = False
        conn.__enter__.return_value = conn
        cur = conn.cursor.return_value.__enter__.return_value
        cur.description = [SimpleNamespace(name=nombre) for nombre in columnas]
        cur.fetchall.return_value = filas
        eventos = []
        transaccion_activa = False

        @contextlib.contextmanager
        def transaccion():
            nonlocal transaccion_activa
            self.assertIs(conn.read_only, True)
            eventos.append("BEGIN READ ONLY")
            transaccion_activa = True
            try:
                yield
            except Exception:
                eventos.append("ROLLBACK")
                raise
            else:
                eventos.append("COMMIT")
            finally:
                transaccion_activa = False

        def ejecutar(sql, parametros):
            self.assertTrue(transaccion_activa)
            self.assertIs(conn.read_only, True)
            eventos.append("SELECT")
            if responder is not None:
                nombres, resultados = responder(sql, parametros)
                cur.description = [SimpleNamespace(name=nombre) for nombre in nombres]
                cur.fetchall.return_value = resultados

        conn.transaction.side_effect = transaccion
        cur.execute.side_effect = ejecutar
        return conn, cur, eventos

    def simular_sql_tabular(self, db):
        def responder(sql, parametros):
            sql = re.sub(r"%\((\w+)\)s", r":\1", sql)
            cursor = db.execute(sql, parametros or {})
            columnas = [columna[0] for columna in cursor.description]
            return columnas, [dict(zip(columnas, fila, strict=True)) for fila in cursor.fetchall()]

        return self.simular(responder=responder)

    def leer_corpus(self, parte, nombre):
        ruta = consultas.PROJECT_ROOT / "data" / parte / f"{nombre}.json"
        return json.loads(ruta.read_text(encoding="utf-8"))

    @contextlib.contextmanager
    def carpeta_temporal(self):
        padre = Path(tempfile.gettempdir()).resolve()
        raiz = padre / f"pruebas-consultas-{uuid4().hex}"
        raiz.mkdir()
        try:
            yield raiz
        finally:
            self.assertEqual(raiz.resolve(), raiz)
            shutil.rmtree(raiz)

    def test_fotografias_usan_fk_etiqueta_exacta_y_desempate_por_modelo(self):
        datos = self.leer_corpus("parte1", "imagenes_meta")
        esperadas = [f for f in datos if f["codigo_radicado"] == "EXP-001" and "macro" in f["etiquetas"]]
        self.assertEqual([f["codigo_foto"] for f in esperadas], ["FOTO-002"])
        self.assertTrue(any(f["codigo_radicado"] != "EXP-001" and "macro" in f["etiquetas"] for f in datos))

        conn, cur, _ = self.simular(("codigo_foto",), [{"codigo_foto": "FOTO-002"}])
        resultado = consultas.consultar_fotografias(conn, "EXP-001", "macro")
        sql, parametros = cur.execute.call_args.args
        self.assertEqual(parametros, {"radicado": "EXP-001", "etiqueta": "macro"})
        self.assertIn("e.expediente_id = x.id", sql)
        self.assertIn("f.evidencia_id = e.id", sql)
        self.assertIn("ei.fotografia_id = f.id", sql)
        self.assertIn("(ei.metadata -> 'etiquetas') @> jsonb_build_array(%(etiqueta)s::text)", sql)
        self.assertIn("x.codigo_radicado = %(radicado)s", sql)
        self.assertRegex(sql, r"JOIN LATERAL \([\s\S]*ORDER BY ei.modelo_vectorizador, ei.id\s+LIMIT 1")
        self.assertTrue(sql.endswith("ORDER BY f.codigo_foto;"))
        self.assertNotRegex(sql, r"ei\.embedding|<=>|<->|<#>")
        self.assertEqual(resultado.resultados, [{"codigo_foto": "FOTO-002"}])

    def test_valores_externos_siempre_viajan_como_parametros(self):
        valor = "Texto con 'comillas', % y barra\\"
        for funcion, parametros in (
            (consultas.consultar_fotografias, {"radicado": valor, "etiqueta": valor}),
            (consultas.consultar_cadena_custodia, {"precinto": valor}),
        ):
            with self.subTest(funcion=funcion.__name__):
                conn, cur, _ = self.simular(("codigo_evidencia",), [])
                resultado = funcion(conn, **parametros)
                sql, enviados = cur.execute.call_args.args
                self.assertEqual(enviados, parametros)
                self.assertNotIn(valor, sql)
                self.assertEqual(resultado.cantidad_resultados, 0)

    def test_custodia_excluye_otros_embalajes_y_ordena_por_fecha_e_id(self):
        with contextlib.closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
                CREATE TABLE expedientes_judiciales (id, codigo_radicado);
                CREATE TABLE evidencias (id, expediente_id, codigo_rotulo);
                CREATE TABLE embalajes (id, evidencia_id, numero_precinto);
                CREATE TABLE funcionarios (id, nombre_completo);
                CREATE TABLE transferencias_custodia (
                    id, embalaje_id, fecha_hora, funcionario_entrega_id, funcionario_recibe_id,
                    motivo_traslado, condicion_embalaje, observaciones
                );
                INSERT INTO expedientes_judiciales VALUES (1, 'EXP');
                INSERT INTO evidencias VALUES (2, 1, 'EV');
                INSERT INTO embalajes VALUES (3, 2, 'SELLO-98421'), (4, 2, 'OTRO');
                INSERT INTO funcionarios VALUES (1, 'Entrega'), (2, 'Recibe');
                INSERT INTO transferencias_custodia VALUES
                    (3, 3, '2026-03-15T12:00:00', 1, 2, 'tercera', 'integro', NULL),
                    (2, 3, '2026-03-15T12:00:00', 2, 1, 'segunda', 'integro', NULL),
                    (4, 3, '2026-03-15T11:00:00', 1, 2, 'primera', 'integro', NULL),
                    (1, 4, '2026-03-15T10:00:00', 1, 2, 'otro embalaje', 'integro', NULL);
            """)
            conn, cur, _ = self.simular_sql_tabular(db)
            resultado = consultas.consultar_cadena_custodia(conn, "SELLO-98421")
        self.assertIn("b.id = t.embalaje_id", cur.execute.call_args.args[0])
        self.assertEqual([f["motivo_traslado"] for f in resultado.resultados], ["primera", "segunda", "tercera"])
        self.assertEqual([f["funcionario_entrega"] for f in resultado.resultados], ["Entrega", "Recibe", "Entrega"])
        self.assertEqual({f["embalaje_id"] for f in resultado.resultados}, {3})

    def test_c03_cuenta_todas_las_evidencias_y_ordena_estados(self):
        estados = [e["estado"] for parte in ("parte1", "parte2")
                   for exp in self.leer_corpus(parte, "expedientes")["expedientes"] for e in exp["evidencias"]]
        with contextlib.closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE evidencias (estado TEXT NOT NULL)")
            db.executemany("INSERT INTO evidencias VALUES (?)", [(estado,) for estado in reversed(estados)])
            conn, cur, _ = self.simular_sql_tabular(db)
            resultado = consultas.contar_evidencias_por_estado(conn)
            total, = db.execute("SELECT COUNT(*) FROM evidencias").fetchone()
        self.assertIsNone(cur.execute.call_args.args[1])
        conteos = [(f["estado"], f["cantidad_evidencias"]) for f in resultado.resultados]
        self.assertEqual(conteos, sorted(Counter(estados).items()))
        self.assertEqual(conteos, [("en_custodia", 14), ("en_laboratorio", 11), ("en_peritaje", 1)])
        self.assertEqual(sum(cantidad for _, cantidad in conteos), total)
        self.assertEqual(total, 26)

    def test_transaccion_solo_lectura_restaura_modo_y_mide_execute_y_fetchall(self):
        conn, cur, eventos = self.simular(("estado", "cantidad_evidencias"), [])
        conn.read_only = False
        marcas = iter((25.0, 25.125))

        def medir():
            eventos.append("reloj")
            return next(marcas)

        def obtener():
            eventos.append("fetchall")
            return []

        cur.fetchall.side_effect = obtener
        with patch.object(consultas.time, "perf_counter", side_effect=medir):
            resultado = consultas.contar_evidencias_por_estado(conn)
        conn.cursor.assert_called_once_with(row_factory=dict_row)
        self.assertEqual(eventos, ["BEGIN READ ONLY", "reloj", "SELECT", "fetchall", "reloj", "COMMIT"])
        self.assertIs(conn.read_only, False)
        self.assertEqual(resultado.tiempo_ejecucion_ms, 125.0)

    def test_error_revierte_la_transaccion_y_restaura_modo(self):
        def responder(*_):
            raise RuntimeError("Fallo simulado")

        conn, _, eventos = self.simular(responder=responder)
        with self.assertRaisesRegex(RuntimeError, "Fallo simulado"):
            consultas.contar_evidencias_por_estado(conn)
        self.assertEqual(eventos, ["BEGIN READ ONLY", "SELECT", "ROLLBACK"])
        self.assertIsNone(conn.read_only)

    def test_exportacion_con_datos_y_resultados_vacios(self):
        identificador = UUID("b91b650a-9685-4993-9105-bf45a0e82ffd")
        fecha = datetime.fromisoformat("2026-03-15T11:00:00-05:00")
        fila = {"embalaje_id": identificador, "fecha_hora": fecha, "etiquetas": ["área", "vidrio"], "observaciones": None}
        for filas in ([fila], []):
            with self.subTest(filas=filas), self.carpeta_temporal() as raiz:
                conn, _, _ = self.simular(tuple(fila), filas)
                resultado = consultas.consultar_cadena_custodia(conn, "SELLO-98421")
                consultas.exportar_resultado(resultado, raiz, incluir_csv=True)
                informe = json.loads((raiz / "C02.json").read_text(encoding="utf-8"))
                self.assertEqual(informe["identificador"], "C02")
                self.assertEqual(informe["tipo"], "clasica")
                self.assertTrue(informe["objetivo"])
                self.assertEqual(informe["sql"], consultas.SQL_C02)
                self.assertEqual(informe["parametros"], {"precinto": "SELLO-98421"})
                self.assertGreaterEqual(informe["tiempo_ejecucion_ms"], 0)
                self.assertTrue(informe["fecha_utc"].endswith("+00:00"))
                self.assertEqual(informe["cantidad_resultados"], len(filas))
                esperado = dict(fila, embalaje_id=str(identificador), fecha_hora=fecha.isoformat())
                self.assertEqual(informe["resultados"], [esperado] if filas else [])
                with (raiz / "C02.csv").open(encoding="utf-8", newline="") as archivo:
                    lector = csv.DictReader(archivo)
                    self.assertEqual(lector.fieldnames, list(fila))
                    esperado["etiquetas"] = json.dumps(fila["etiquetas"], ensure_ascii=False)
                    esperado["observaciones"] = ""
                    self.assertEqual(list(lector), [esperado] if filas else [])

    def test_cli_seleccion_exportacion_y_parametros(self):
        casos = [
            ([], ["C01", "C02", "C03"], [{"radicado": "EXP-001", "etiqueta": "macro"},
                                        {"precinto": "SELLO-98421"}, None]),
            (["--consulta", "C01", "--radicado", "EXP-003", "--etiqueta", "general"], ["C01"],
             [{"radicado": "EXP-003", "etiqueta": "general"}]),
            (["--consulta", "C02", "--precinto", "OTRO"], ["C02"], [{"precinto": "OTRO"}]),
            (["--consulta", "C03"], ["C03"], [None]),
        ]
        for args, ids, parametros in casos:
            with self.subTest(args=args), self.carpeta_temporal() as raiz:
                conn, cur, _ = self.simular(("columna",), [])
                with (patch.object(consultas, "_abrir_conexion", return_value=conn),
                      patch.object(consultas, "PROJECT_ROOT", raiz), contextlib.redirect_stdout(io.StringIO())):
                    self.assertEqual(consultas.main([*args, "--csv"]), 0)
                destino, = (raiz / "outputs" / "consultas_clasicas").iterdir()
                self.assertEqual(sorted(f.name for f in destino.iterdir()),
                                 sorted(f"{identificador}.{ext}" for identificador in ids for ext in ("json", "csv")))
                self.assertEqual([llamada.args[1] for llamada in cur.execute.call_args_list], parametros)

    def test_ayuda_y_argumentos_invalidos_no_abren_conexion(self):
        with (patch.object(consultas, "_abrir_conexion") as abrir,
              contextlib.redirect_stdout(io.StringIO()) as stdout, contextlib.redirect_stderr(io.StringIO())):
            for args, codigo in ((["--help"], 0), (["--consulta", "C03", "--radicado", "EXP-001"], 2)):
                with self.assertRaises(SystemExit) as error:
                    consultas.main(args)
                self.assertEqual(error.exception.code, codigo)
        self.assertIn("{todas,C01,C02,C03}", stdout.getvalue())
        abrir.assert_not_called()

    def test_importacion_en_proceso_limpio_sin_entorno_conexion_ni_modelos(self):
        codigo = """
import sys
from pathlib import Path

def vigilar(evento, args):
    if evento.startswith('socket.') or (evento == 'open' and Path(str(args[0])).name == '.env'):
        raise AssertionError(evento)

sys.addaudithook(vigilar)
import src.consultas.pruebas_consultas
assert not {'psycopg', 'torch', 'open_clip', 'sentence_transformers', 'src.rag.db'} & sys.modules.keys()
"""
        comprobacion = subprocess.run(
            [sys.executable, "-c", codigo], cwd=consultas.PROJECT_ROOT, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(comprobacion.returncode, 0, comprobacion.stderr)

    def simular_sql_vectorial(self, db):
        """Ejecuta una traducción en SQLite con coseno simulado, sin PostgreSQL."""
        def coseno(a, b):
            a, b = json.loads(a), json.loads(b)
            return 1 - math.fsum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))

        def contiene_etiqueta(etiquetas, etiqueta):
            arreglo = json.loads(etiquetas) if etiquetas else None
            return isinstance(arreglo, list) and etiqueta in arreglo

        db.create_function("distancia_coseno", 2, coseno)
        db.create_function("vector_dims", 1, lambda vector: len(json.loads(vector)) if vector else None)
        db.create_function("vector_norm", 1, lambda vector: math.hypot(*json.loads(vector)) if vector else None)
        db.create_function("contiene_etiqueta", 2, contiene_etiqueta)

        def responder(sql, parametros):
            sql = re.sub(r"(\w+\.embedding) <=> (\w+\.embedding)", r"distancia_coseno(\1, \2)", sql)
            sql = re.sub(r"\((\w+\.metadata -> 'etiquetas')\) @> jsonb_build_array\(%\(etiqueta\)s::text\)",
                         r"contiene_etiqueta(\1, :etiqueta)", sql)
            sql = re.sub(r"%\((\w+)\)s(?:::(?:text|uuid|jsonb))?", r":\1", sql)
            sql = sql.replace("jsonb_each_text(", "json_each(").replace("jsonb_typeof(", "json_type(")
            sql = sql.replace("jsonb_array_elements(", "json_each(").replace("'[]'::jsonb", "'[]'")
            sql = sql.replace("AS etiqueta(valor)", "AS etiqueta").replace(
                "etiqueta.valor = to_jsonb(:etiqueta)", "etiqueta.type = 'text' AND etiqueta.value = :etiqueta",
            )
            cursor = db.execute(sql, parametros)
            columnas = [columna[0] for columna in cursor.description]
            filas = [dict(zip(columnas, fila, strict=True)) for fila in cursor.fetchall()]
            for fila in filas:
                if fila.get("etiquetas") is not None:
                    fila["etiquetas"] = json.loads(fila["etiquetas"])
            return columnas, filas

        return self.simular(responder=responder)

    @staticmethod
    def vector(dimension, x=1.0, y=0.0):
        return json.dumps([x, y, *([0] * (dimension - 2))])

    @staticmethod
    def metadata_texto(**cambios):
        return json.dumps({
            "modelo": modelos.MODELO_EMBEDDING_TEXTO, "revision": modelos.REVISION_TEXTO,
            "checkpoint_sha256": modelos.SHA256_TEXTO, "dimension": 384, "normalizacion": "L2",
            **cambios,
        })

    @staticmethod
    def metadata_imagen(**cambios):
        return json.dumps({
            "modelo": modelos.MODELO_CLIP_NOMBRE, "revision": modelos.REVISION_CLIP,
            "checkpoint_sha256": modelos.SHA256_CLIP, "dimension": 512, "normalizacion": "L2",
            "modelo_completo": modelos.IDENTIDAD_CLIP, "arquitectura": modelos.MODELO_CLIP_ARCH,
            "pesos": modelos.MODELO_CLIP_PRETRAINED, "quick_gelu": True, "etiquetas": ["área", "vidrio"],
            **cambios,
        })

    @contextlib.contextmanager
    def base_vectorial(self):
        with contextlib.closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
                CREATE TABLE preguntas (id TEXT PRIMARY KEY, embedding_texto TEXT, embedding_clip TEXT,
                                        expediente_id TEXT);
                CREATE TABLE expedientes_judiciales (id TEXT PRIMARY KEY, codigo_radicado TEXT);
                CREATE TABLE documentos_forenses (id TEXT PRIMARY KEY, titulo TEXT, expediente_id TEXT,
                                                  peritaje_id TEXT);
                CREATE TABLE peritajes (id TEXT PRIMARY KEY, expediente_id TEXT, disciplina TEXT);
                CREATE TABLE embeddings_texto (id TEXT PRIMARY KEY, documento_id TEXT, estrategia_chunking TEXT,
                                                chunk_index INTEGER, chunk_texto TEXT, modelo_vectorizador TEXT,
                                                metadata TEXT, embedding TEXT);
                CREATE TABLE evidencias (id TEXT PRIMARY KEY, expediente_id TEXT, codigo_rotulo TEXT,
                                         tipo_evidencia TEXT);
                CREATE TABLE fotografias_evidencia (id TEXT PRIMARY KEY, evidencia_id TEXT, codigo_foto TEXT UNIQUE,
                                                    tipo_encuadre TEXT, descripcion_tecnica TEXT,
                                                    url_almacenamiento TEXT, fecha_captura TEXT);
                CREATE TABLE embeddings_imagen (id TEXT PRIMARY KEY, fotografia_id TEXT, modelo_vectorizador TEXT,
                                                 metadata TEXT, embedding TEXT, UNIQUE(fotografia_id, modelo_vectorizador));
                INSERT INTO expedientes_judiciales VALUES ('x1', 'EXP-001'), ('x2', 'EXP-002');
                INSERT INTO peritajes VALUES ('p2', 'x2', 'lofoscopia');
                INSERT INTO documentos_forenses VALUES ('d1', 'Directo', 'x1', NULL), ('d2', 'Dictamen', NULL, 'p2');
                INSERT INTO evidencias VALUES ('ev1', 'x1', 'EV-1', 'huella'), ('ev2', 'x2', 'EV-2', 'vidrio');
                INSERT INTO fotografias_evidencia VALUES
                    ('f1', 'ev1', 'FOTO-002', 'macro', 'Referencia', 'f1.jpg', '2026-03-01'),
                    ('f2', 'ev2', 'FOTO-003', 'general', 'Otra', 'f2.jpg', '2025-01-01'),
                    ('f3', 'ev2', 'FOTO-004', 'detalle', 'Detalle', 'f3.jpg', '2026-12-02'),
                    ('f4', 'ev1', 'FOTO-005', 'macro', 'Incompatible', 'f4.jpg', '2026-03-01'),
                    ('f5', 'ev1', 'FOTO-006', 'macro', 'Sin embedding', 'f5.jpg', '2026-03-01');
            """)
            db.execute("INSERT INTO preguntas VALUES (?, ?, ?, 'x1')", (
                consultas.PREGUNTA_DEMO, self.vector(384), self.vector(512, -1),
            ))
            yield db

    def poblar_imagenes(self, db):
        db.executemany("INSERT INTO embeddings_imagen VALUES (?, ?, ?, ?, ?)", [
            ("05", "f1", modelos.IDENTIDAD_CLIP, self.metadata_imagen(), self.vector(512)),
            ("03", "f2", modelos.IDENTIDAD_CLIP, self.metadata_imagen(etiquetas=["panorámica"]), self.vector(512, -1)),
            ("01", "f3", modelos.IDENTIDAD_CLIP, self.metadata_imagen(), self.vector(512, -1)),
            ("02", "f3", "otro", self.metadata_imagen(), self.vector(512)),
            ("04", "f4", modelos.IDENTIDAD_CLIP, self.metadata_imagen(quick_gelu=False), self.vector(512)),
        ])

    def test_v01_estrategias_modelo_distancia_desempate_y_expediente_por_peritaje(self):
        with self.base_vectorial() as db:
            db.executemany("INSERT INTO embeddings_texto VALUES (?, ?, ?, 0, ?, ?, ?, ?)", [
                ("06", "d1", "sentence_aware", "Alfa", modelos.MODELO_EMBEDDING_TEXTO,
                 self.metadata_texto(), self.vector(384, 0, 1)),
                ("02", "d2", "sentence_aware", "Beta", modelos.MODELO_EMBEDDING_TEXTO,
                 self.metadata_texto(), self.vector(384, 0, -1)),
                ("03", "d2", "sentence_aware", "Gamma", modelos.MODELO_EMBEDDING_TEXTO,
                 self.metadata_texto(), self.vector(384, -1)),
                ("04", "d1", "fixed_size", "Delta", modelos.MODELO_EMBEDDING_TEXTO,
                 self.metadata_texto(), self.vector(384)),
                ("05", "d2", "semantic", "Épsilon", modelos.MODELO_EMBEDDING_TEXTO,
                 self.metadata_texto(), self.vector(384)),
                ("07", "d1", "sentence_aware", "Otra revisión", modelos.MODELO_EMBEDDING_TEXTO,
                 self.metadata_texto(revision="otra"), self.vector(384)),
                ("08", "d2", "sentence_aware", "Otro modelo", "otro",
                 self.metadata_texto(), self.vector(384)),
                ("09", "d2", "sentence_aware", "Otro checkpoint", modelos.MODELO_EMBEDDING_TEXTO,
                 self.metadata_texto(checkpoint_sha256="otro"), self.vector(384)),
                ("10", "d2", "sentence_aware", "Sin normalizar", modelos.MODELO_EMBEDDING_TEXTO,
                 self.metadata_texto(), self.vector(384, 2)),
                ("11", "d2", "sentence_aware", "Dimensión incompatible", modelos.MODELO_EMBEDDING_TEXTO,
                 self.metadata_texto(), self.vector(512)),
            ])
            conn, cur, eventos = self.simular_sql_vectorial(db)
            resultado = consultas.consultar_texto_a_texto(conn, UUID(consultas.PREGUNTA_DEMO))
            filas = resultado.resultados
            self.assertEqual([f["embedding_id"] for f in filas], ["02", "06", "03"])
            self.assertEqual([f["posicion"] for f in filas], [1, 2, 3])
            self.assertEqual([f["distancia_coseno"] for f in filas], [1, 1, 2])
            self.assertEqual([f["score_similitud"] for f in filas], [0, 0, -1])
            self.assertEqual([(f["radicado"], f["titulo_documento"]) for f in filas],
                             [("EXP-002", "Dictamen"), ("EXP-001", "Directo"), ("EXP-002", "Dictamen")])
            sql, parametros = cur.execute.call_args.args
            self.assertIn("p.embedding_texto", sql)
            self.assertNotIn("p.embedding_clip", sql)
            self.assertEqual((resultado.modelo_referencia, resultado.dimension), (modelos.MODELO_EMBEDDING_TEXTO, 384))
            self.assertEqual((parametros["estrategia_chunking"], parametros["top_k"]), ("sentence_aware", 5))
            self.assertEqual(eventos, ["BEGIN READ ONLY", "SELECT", "COMMIT"])
            self.assertIsNone(conn.read_only)
            for estrategia, id_esperado in (("fixed_size", "04"), ("semantic", "05"), ("sentence_aware", "02")):
                with self.subTest(estrategia=estrategia):
                    fila, = consultas.consultar_texto_a_texto(conn, consultas.PREGUNTA_DEMO, estrategia, 1).resultados
                    self.assertEqual((fila["embedding_id"], fila["estrategia_chunking"]), (id_esperado, estrategia))

    def test_v02_excluye_referencia_y_v03_usa_clip_con_resultados_de_otros_expedientes(self):
        with self.base_vectorial() as db:
            self.poblar_imagenes(db)
            conn, _, _ = self.simular_sql_vectorial(db)
            v02 = consultas.consultar_imagen_a_imagen(conn, "FOTO-002")
            v03 = consultas.consultar_texto_a_imagen(conn, consultas.PREGUNTA_DEMO)
        self.assertIn("FROM embeddings_imagen AS ei", v02.sql)
        self.assertIn("ei.fotografia_id <> r.fotografia_id", v02.sql)
        self.assertIn("p.embedding_clip", v03.sql)
        self.assertNotIn("p.embedding_texto", v03.sql)
        for resultado, fotos, scores in (
            (v02, ["FOTO-004", "FOTO-003"], [-1, -1]),
            (v03, ["FOTO-004", "FOTO-003", "FOTO-002"], [1, 1, -1]),
        ):
            filas = resultado.resultados
            self.assertEqual((resultado.modelo_referencia, resultado.dimension), (modelos.IDENTIDAD_CLIP, 512))
            self.assertEqual([f["codigo_foto"] for f in filas], fotos)
            self.assertEqual([f["score_similitud"] for f in filas], scores)
            self.assertEqual([f["distancia_coseno"] for f in filas], [1 - score for score in scores])
            self.assertEqual([f["posicion"] for f in filas], list(range(1, len(fotos) + 1)))
            self.assertEqual(filas[0]["codigo_evidencia"], "EV-2")
            self.assertEqual(filas[0]["radicado"], "EXP-002")
            self.assertEqual(filas[1]["etiquetas"], ["panorámica"])
            self.assertEqual(filas[1]["url_almacenamiento"], "f2.jpg")
        self.assertEqual(v02.resultados[0]["codigo_foto_referencia"], "FOTO-002")
        self.assertEqual(v03.resultados[0]["pregunta_id"], consultas.PREGUNTA_DEMO)

    def test_referencias_invalidas_se_distinguen_de_busquedas_vacias(self):
        with self.base_vectorial() as db:
            conn, _, _ = self.simular_sql_vectorial(db)
            self.assertEqual(consultas.consultar_texto_a_texto(conn, consultas.PREGUNTA_DEMO).resultados, [])
            self.assertEqual(consultas.consultar_texto_a_imagen(conn, consultas.PREGUNTA_DEMO).resultados, [])
            for consultar, columna, dimension in (
                (consultas.consultar_texto_a_texto, "embedding_texto", 384),
                (consultas.consultar_texto_a_imagen, "embedding_clip", 512),
            ):
                with self.assertRaisesRegex(consultas.ErrorReferenciaVectorial, "no existe"):
                    consultar(conn, uuid4())
                for valor, mensaje in ((None, "carece"), (self.vector(2), "incompatible"),
                                       (self.vector(dimension, 0), "incompatible")):
                    with self.subTest(columna=columna, mensaje=mensaje):
                        db.execute(f"UPDATE preguntas SET {columna} = ?", (valor,))
                        with self.assertRaisesRegex(consultas.ErrorReferenciaVectorial, mensaje):
                            consultar(conn, consultas.PREGUNTA_DEMO)

            for codigo, mensaje in (("FOTO-'inexistente", "no existe"), ("FOTO-006", "carece")):
                with self.assertRaisesRegex(consultas.ErrorReferenciaVectorial, mensaje):
                    consultas.consultar_imagen_a_imagen(conn, codigo)
            db.execute("INSERT INTO embeddings_imagen VALUES (?, ?, ?, ?, ?)",
                       ("0", "f1", "otro", self.metadata_imagen(), self.vector(512)))
            with self.assertRaisesRegex(consultas.ErrorReferenciaVectorial, "incompatible"):
                consultas.consultar_imagen_a_imagen(conn, "FOTO-002")
            db.execute("UPDATE embeddings_imagen SET modelo_vectorizador = ?, metadata = ?",
                       (modelos.IDENTIDAD_CLIP, self.metadata_imagen(checkpoint_sha256="otro")))
            with self.assertRaisesRegex(consultas.ErrorReferenciaVectorial, "incompatible"):
                consultas.consultar_imagen_a_imagen(conn, "FOTO-002")
            db.execute("UPDATE embeddings_imagen SET metadata = ?", (self.metadata_imagen(),))
            self.assertEqual(consultas.consultar_imagen_a_imagen(conn, "FOTO-002").resultados, [])

    def test_validacion_de_argumentos_vectoriales_previa_al_sql(self):
        conn, cur, _ = self.simular()
        for consultar, referencia in (
            (consultas.consultar_texto_a_texto, consultas.PREGUNTA_DEMO),
            (consultas.consultar_imagen_a_imagen, "FOTO-002"),
            (consultas.consultar_texto_a_imagen, consultas.PREGUNTA_DEMO),
        ):
            for top_k in (0, -1, 1.5, True, "5", None):
                with self.subTest(consulta=consultar.__name__, top_k=top_k):
                    with self.assertRaisesRegex(ValueError, "entero positivo"):
                        consultar(conn, referencia, top_k=top_k)
        with self.assertRaisesRegex(ValueError, "Estrategia"):
            consultas.consultar_texto_a_texto(conn, consultas.PREGUNTA_DEMO, "incorrecta")
        with self.assertRaises(ValueError):
            consultas.consultar_texto_a_imagen(conn, "identificador incorrecto")
        cur.execute.assert_not_called()

    def test_parametrizacion_y_ausencia_de_filtros_de_dominio(self):
        with self.base_vectorial() as db:
            conn, cur, _ = self.simular_sql_vectorial(db)
            codigo = "FOTO-002' OR TRUE -- %"
            with self.assertRaises(consultas.ErrorReferenciaVectorial):
                consultas.consultar_imagen_a_imagen(conn, codigo, 7)
            sql, parametros = cur.execute.call_args.args
            self.assertNotIn(codigo, sql)
            self.assertEqual((parametros["codigo_foto"], parametros["top_k"]), (codigo, 7))
        for sql in (consultas.SQL_V01, consultas.SQL_V02, consultas.SQL_V03):
            with self.subTest(sql=sql[:30]):
                self.assertEqual(sql.count("<=>"), 1)
                self.assertIn("distancias AS MATERIALIZED", sql)
                self.assertIn("LIMIT %(top_k)s", sql)
                self.assertIn("ORDER BY distancia_coseno ASC, embedding_id ASC", sql)
                self.assertIn("1 - c.distancia_coseno AS score_similitud", sql)
                self.assertNotRegex(sql, r"\b(INSERT|UPDATE|DELETE|ROUND|GREATEST)\b")
                filtros = " ".join(re.findall(r"WHERE .*?(?=\n\)|\n    ORDER BY|\Z)", sql, flags=re.S))
                self.assertNotRegex(filtros, r"expediente|etiqueta|fecha|tipo_evidencia|tipo_documento|chunk_texto")

    def test_cli_vectorial_y_exportaciones_json_csv(self):
        with self.base_vectorial() as db, self.carpeta_temporal() as raiz:
            self.poblar_imagenes(db)
            conn, cur, _ = self.simular_sql_vectorial(db)
            casos = [
                (["vectoriales", "--pregunta-id", consultas.PREGUNTA_DEMO, "--codigo-foto", "FOTO-002",
                  "--estrategia", "semantic", "--top-k", "1"], ("V01", "V02", "V03")),
                (["V01"], ("V01",)), (["V02"], ("V02",)), (["V03"], ("V03",)),
            ]
            for argumentos, identificadores in casos:
                with (patch.object(consultas, "_abrir_conexion", return_value=conn),
                      patch.object(consultas, "PROJECT_ROOT", raiz), contextlib.redirect_stdout(io.StringIO())):
                    self.assertEqual(consultas.main(["--consulta", *argumentos, "--csv"]), 0)
            ejecuciones = list((raiz / "outputs" / "consultas_vectoriales").iterdir())
            self.assertEqual(len(ejecuciones), len(casos))
            destino, = [ruta for ruta in ejecuciones if len(list(ruta.iterdir())) == 6]
            for identificador, sql in zip(("V01", "V02", "V03"),
                                          (consultas.SQL_V01, consultas.SQL_V02, consultas.SQL_V03), strict=True):
                informe = json.loads((destino / f"{identificador}.json").read_text(encoding="utf-8"))
                self.assertEqual((informe["identificador"], informe["tipo"], informe["sql"]),
                                 (identificador, "vectorial", sql))
                self.assertTrue(informe["objetivo"])
                self.assertTrue(informe["fecha_utc"].endswith("+00:00"))
                self.assertGreaterEqual(informe["tiempo_ejecucion_ms"], 0)
                self.assertEqual(informe["parametros"]["top_k"], 1)
                self.assertEqual(informe["cantidad_resultados"], int(identificador != "V01"))
                self.assertTrue({"distancia_coseno", "score_similitud", "posicion"} <= set(informe["columnas"]))
                self.assertTrue({"embedding", "estado_referencia"}.isdisjoint(informe["columnas"]))
                with (destino / f"{identificador}.csv").open(encoding="utf-8", newline="") as archivo:
                    csv_filas = csv.DictReader(archivo)
                    self.assertEqual(csv_filas.fieldnames, informe["columnas"])
                    registros = list(csv_filas)
                    self.assertEqual(len(registros), informe["cantidad_resultados"])
                    if registros:
                        self.assertEqual(json.loads(registros[0]["etiquetas"]), informe["resultados"][0]["etiquetas"])
            self.assertEqual(cur.execute.call_args_list[0].args[1]["estrategia_chunking"], "semantic")

    def test_cli_rechaza_opciones_invalidas_y_referencia_ausente(self):
        with (patch.object(consultas, "_abrir_conexion") as abrir, contextlib.redirect_stderr(io.StringIO())):
            for args in (["vectoriales", "--top-k", "0"], ["V01", "--estrategia", "otra"],
                         ["V03", "--pregunta-id", "no-uuid"], ["V02", "--estrategia", "semantic"],
                         ["todas", "--top-k", "5"]):
                with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                    consultas.main(["--consulta", *args])
                self.assertEqual(error.exception.code, 2)
            abrir.assert_not_called()
        conn, _, _ = self.simular()
        with (patch.object(consultas, "_abrir_conexion", return_value=conn),
              contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as error):
            consultas.main(["--consulta", "V02"])
        self.assertEqual(error.exception.code, 1)
        self.assertIn("no existe la referencia FOTO-002", stderr.getvalue())

    def poblar_texto_hibrido(self, db):
        db.executescript("""
            INSERT INTO peritajes VALUES ('p1', 'x1', 'lofoscopia'), ('p3', 'x1', 'lofoscopia_aux');
            INSERT INTO documentos_forenses VALUES ('d3', 'Pericial local', NULL, 'p1'),
                                                   ('d4', 'Otra disciplina', NULL, 'p3');
        """)
        db.executemany("INSERT INTO embeddings_texto VALUES (?, ?, ?, 0, ?, ?, ?, ?)", [
            (identificador, documento, estrategia, f"Fragmento {identificador}", modelos.MODELO_EMBEDDING_TEXTO,
             self.metadata_texto(**metadata), self.vector(384, x, y))
            for identificador, documento, estrategia, x, y, metadata in (
                ("01", "d2", "sentence_aware", 1, 0, {}),
                ("05", "d1", "sentence_aware", 0, 1, {}),
                ("04", "d3", "sentence_aware", 0, 1, {}),
                ("06", "d4", "sentence_aware", -1, 0, {}),
                ("02", "d3", "sentence_aware", 1, 0, {"revision": "incorrecta"}),
                ("03", "d3", "semantic", 1, 0, {}),
            )
        ])
        db.execute("INSERT INTO preguntas SELECT ?, embedding_texto, embedding_clip, expediente_id FROM preguntas",
                   (consultas.PREGUNTA_PERITAJE_DEMO,))

    def poblar_imagenes_hibridas(self, db):
        self.poblar_imagenes(db)
        for foto, etiquetas in (("f1", ["macro"]), ("f2", ["macro"]), ("f3", ["macrofoto", "Macro", ["macro"]]),
                                ("f4", ["macro"])):
            db.execute("UPDATE embeddings_imagen SET metadata = json_set(metadata, '$.etiquetas', json(?)) "
                       "WHERE fotografia_id = ?", (json.dumps(etiquetas), foto))
        db.execute("INSERT INTO embeddings_imagen VALUES (?, ?, ?, ?, ?)", (
            "06", "f5", modelos.IDENTIDAD_CLIP, self.metadata_imagen(etiquetas={"macro": True}), self.vector(512),
        ))

    def test_h01_y_h02_filtran_documentos_antes_del_limite(self):
        with self.base_vectorial() as db:
            self.poblar_texto_hibrido(db)
            conn, _, _ = self.simular_sql_vectorial(db)
            h01 = consultas.consultar_texto_por_expediente(conn, consultas.PREGUNTA_DEMO, "EXP-001")
            self.assertEqual(h01.columnas, consultas.consultar_texto_a_texto(conn, consultas.PREGUNTA_DEMO).columnas)
            self.assertEqual([(f["embedding_id"], f["documento_id"], f["radicado"], f["score_similitud"])
                              for f in h01.resultados], [
                ("04", "d3", "EXP-001", 0), ("05", "d1", "EXP-001", 0), ("06", "d4", "EXP-001", -1),
            ])
            h01_top1 = consultas.consultar_texto_por_expediente(conn, consultas.PREGUNTA_DEMO, "EXP-001", top_k=1)
            self.assertEqual(h01_top1.resultados, h01.resultados[:1])
            h02 = consultas.consultar_texto_por_tipo_peritaje(conn, consultas.PREGUNTA_PERITAJE_DEMO, "lofoscopia")
            self.assertEqual([(f["embedding_id"], f["peritaje_id"], f["tipo_peritaje"], f["radicado"])
                              for f in h02.resultados], [
                ("01", "p2", "lofoscopia", "EXP-002"), ("04", "p1", "lofoscopia", "EXP-001"),
            ])
            self.assertEqual([f["posicion"] for f in h01.resultados], [1, 2, 3])
            self.assertEqual([f["posicion"] for f in h02.resultados], [1, 2])
            exacto = consultas.consultar_texto_por_tipo_peritaje(
                conn, consultas.PREGUNTA_PERITAJE_DEMO, "lofoscopia_aux", top_k=1,
            )
            self.assertEqual([f["embedding_id"] for f in exacto.resultados], ["06"])

    def test_h03_etiqueta_exacta_y_h04_expediente_antes_del_limite(self):
        with self.base_vectorial() as db:
            self.poblar_imagenes_hibridas(db)
            conn, _, _ = self.simular_sql_vectorial(db)
            h03 = consultas.consultar_imagen_por_etiqueta(conn, "FOTO-002", "macro", top_k=1)
            foto, = h03.resultados
            self.assertEqual((foto["embedding_id"], foto["codigo_foto"], foto["radicado"], foto["score_similitud"]),
                             ("03", "FOTO-003", "EXP-002", -1))
            self.assertEqual(h03.columnas, consultas.consultar_imagen_a_imagen(conn, "FOTO-002").columnas)
            h04 = consultas.consultar_texto_a_imagen_por_expediente(conn, consultas.PREGUNTA_DEMO, "EXP-001", top_k=1)
            foto, = h04.resultados
            self.assertEqual((foto["embedding_id"], foto["radicado"], foto["distancia_coseno"], foto["posicion"]),
                             ("05", "EXP-001", 2, 1))
            self.assertEqual(h04.columnas, consultas.consultar_texto_a_imagen(conn, consultas.PREGUNTA_DEMO).columnas)

    def test_hibridas_parametros_vacio_referencia_invalida_y_solo_lectura(self):
        filtros = {"H01": "radicado", "H02": "tipo_peritaje", "H03": "etiqueta", "H04": "radicado"}
        valor = "' OR TRUE -- %"
        with self.base_vectorial() as db:
            self.poblar_texto_hibrido(db)
            self.poblar_imagenes_hibridas(db)
            conn, cur, eventos = self.simular_sql_vectorial(db)
            for identificador, (ejecutar, parametros) in consultas.CONSULTAS_HIBRIDAS.items():
                with self.subTest(consulta=identificador):
                    filtro = filtros[identificador]
                    resultado = ejecutar(conn, **{**parametros, filtro: valor})
                    sql, enlaces = cur.execute.call_args.args
                    self.assertNotIn(valor, sql)
                    self.assertEqual(enlaces[filtro], valor)
                    self.assertLess(sql.index(f"%({filtro})s"), sql.index("LIMIT %(top_k)s"))
                    self.assertEqual((resultado.tipo, resultado.resultados), ("hibrida", []))
                    referencia, inexistente = ("codigo_foto", "FOTO-INVÁLIDA") if identificador == "H03" else (
                        "pregunta_id", uuid4(),
                    )
                    with self.assertRaisesRegex(consultas.ErrorReferenciaVectorial, "no existe"):
                        ejecutar(conn, **{**parametros, referencia: inexistente})
                    self.assertEqual(eventos[-6:], ["BEGIN READ ONLY", "SELECT", "COMMIT"] * 2)
                    self.assertIsNone(conn.read_only)

    def test_cli_hibridas_e_individuales_y_suite_exportan(self):
        with self.carpeta_temporal() as raiz:
            def responder(sql, _):
                if sql in (consultas.SQL_C01, consultas.SQL_C02, consultas.SQL_C03):
                    return ("columna",), []
                fila = {"estado_referencia": "compatible", "embedding_id": UUID(int=7),
                        "distancia_coseno": 1.2, "score_similitud": -0.2, "posicion": 1}
                return tuple(fila), [fila]

            conn, cur, _ = self.simular(responder=responder)
            sentencias = {getattr(consultas, f"SQL_{identificador}"): identificador for identificador in (
                "C01", "C02", "C03", "V01", "V02", "V03", "H01", "H02", "H03", "H04",
            )}
            ids_hibridas = tuple(consultas.CONSULTAS_HIBRIDAS)
            casos = [("hibridas", ids_hibridas, ()), ("suite", (
                "C01", "C02", "C03", "V01", "V02", "V03", "H01", "H02", "H03", "H04",
            ), ())]
            casos.extend((identificador, (identificador,), ()) for identificador in ids_hibridas)
            casos.append(("H02", ("H02",), ("--tipo-peritaje", "otra disciplina")))
            with (patch.object(consultas, "_abrir_conexion", return_value=conn),
                  patch.object(consultas, "PROJECT_ROOT", raiz), contextlib.redirect_stdout(io.StringIO())):
                for seleccion, ids, opciones in casos:
                    carpeta = "suite" if seleccion == "suite" else "hibridas"
                    base = raiz / "outputs" / f"consultas_{carpeta}"
                    anteriores = set(base.glob("*"))
                    ejecutadas = cur.execute.call_count
                    with self.subTest(seleccion=seleccion):
                        self.assertEqual(consultas.main(["--consulta", seleccion, *opciones, "--csv"]), 0)
                        destino, = set(base.iterdir()) - anteriores
                        self.assertEqual({r.stem for r in destino.glob("*.json")}, set(ids))
                        self.assertEqual({r.stem for r in destino.glob("*.csv")}, set(ids))
                        self.assertEqual(tuple(sentencias[llamada.args[0]]
                                               for llamada in cur.execute.call_args_list[ejecutadas:]), ids)
                        for identificador in set(ids) & set(ids_hibridas):
                            informe = json.loads((destino / f"{identificador}.json").read_text(encoding="utf-8"))
                            self.assertEqual((informe["identificador"], informe["tipo"]), (identificador, "hibrida"))
                            self.assertEqual(informe["dimension"], 384 if identificador in ("H01", "H02") else 512)
                            self.assertTrue(informe["modelo_referencia"] and informe["objetivo"])
                            self.assertTrue(informe["fecha_utc"].endswith("+00:00"))
                            self.assertGreaterEqual(informe["tiempo_ejecucion_ms"], 0)
                            self.assertEqual(informe["cantidad_resultados"], 1)
                            self.assertEqual(informe["resultados"][0]["score_similitud"], -0.2)
                            with (destino / f"{identificador}.csv").open(encoding="utf-8", newline="") as archivo:
                                fila, = csv.DictReader(archivo)
                            self.assertEqual(fila["embedding_id"], informe["resultados"][0]["embedding_id"])
                            self.assertEqual(fila["posicion"], "1")
            self.assertEqual(cur.execute.call_args.args[1]["tipo_peritaje"], "otra disciplina")

    def test_auditoria_hibrida_independiente_detecta_discrepancias(self):
        with self.base_vectorial() as db, self.carpeta_temporal() as raiz:
            self.poblar_texto_hibrido(db)
            self.poblar_imagenes_hibridas(db)
            conn, _, _ = self.simular_sql_vectorial(db)
            with (patch.object(psycopg, "connect", return_value=conn),
                  patch("src.rag.db.get_database_url", return_value="ignorado"),
                  patch.object(auditoria, "PROJECT_ROOT", raiz), contextlib.redirect_stdout(io.StringIO())):
                self.assertEqual(auditoria.main([]), 0)
            ruta, = raiz.glob("outputs/consultas_hibridas/validacion-*/resumen.json")
            informe = json.loads(ruta.read_text(encoding="utf-8"))
            self.assertTrue(informe["correcto"])
            self.assertEqual([c["candidatos_elegibles"] for c in informe["consultas"].values()], [3, 2, 1, 2])
            ejecutar, parametros = consultas.CONSULTAS_HIBRIDAS["H03"]
            _, ranking = auditoria._ranking_independiente(conn, "H03", parametros)
            filas = ejecutar(conn, **parametros).resultados
            filas[0].update(etiquetas=["macrofoto"], distancia_coseno=0.5, posicion=2)
            comparacion = auditoria._comparar("H03", parametros, filas, ranking)
            self.assertFalse(comparacion["correcto"])
            self.assertFalse(comparacion["cumple_filtro"])
            self.assertFalse(comparacion["comparaciones"][0]["coincide"]["distancia_coseno"])
            self.assertFalse(comparacion["comparaciones"][0]["coincide"]["posicion"])
