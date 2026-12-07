"""Pruebas locales sin Neon, descargas ni modelos reales."""

import hashlib
import io
import json
import shutil
import subprocess
import sys
import unittest
from contextlib import contextmanager, redirect_stdout
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import gettempdir
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import UUID, uuid4

import numpy as np
import psycopg
from PIL import Image

from src.ingesta import vectorizar as v
from src import modelos


FECHA = datetime(2026, 5, 1, tzinfo=timezone.utc)


def vector(dimension, cantidad=1):
    resultado = np.zeros((cantidad, dimension), dtype=np.float32)
    resultado[:, 0] = 1
    return resultado


class Cursor:
    def __init__(self, db):
        self.db = db
        self.filas = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def execute(self, sql, params=()):
        sql = " ".join(sql.split())
        self.db.consultas.append(sql)
        self.filas = []
        if sql.startswith(("SET TRANSACTION", "LOCK TABLE")):
            return
        origenes = {
            "FROM expedientes_judiciales": (self.db.expedientes, 1),
            "FROM documentos_forenses": (self.db.documentos, 10),
            "FROM fotografias_evidencia": (self.db.fotos, 9),
            "FROM embeddings_texto": (self.db.emb_texto, 1),
            "FROM embeddings_imagen": (self.db.emb_fotos, 1),
        }
        for tabla, (filas, indice) in origenes.items():
            if tabla in sql:
                self.filas = [f for f in filas if params[0] is None or f[indice] in params[0]]
                return
        raise AssertionError(sql)

    def fetchall(self):
        return self.filas

    def executemany(self, sql, filas):
        sql = " ".join(sql.split())
        self.db.consultas.append(sql)
        if sql.startswith("INSERT INTO embeddings_texto "):
            self.db.emb_texto.extend(
                (uuid4(), doc, estrategia, indice, texto, modelo, meta.obj, vec)
                for doc, estrategia, indice, texto, meta, vec, modelo in filas
            )
        elif sql.startswith("INSERT INTO embeddings_imagen "):
            if self.db.fallar_imagen:
                raise psycopg.errors.CheckViolation("postgresql://usuario:clave@privado")
            if not self.db.omitir_imagen:
                self.db.emb_fotos.extend(
                    (uuid4(), foto, modelo, meta.obj, vec) for foto, modelo, meta, vec in filas
                )
        else:
            raise AssertionError(sql)


class Conexion:
    def __init__(self, db):
        self.db = db
        self.cerrada = False

    @contextmanager
    def transaction(self, *, force_rollback):
        antes = list(self.db.emb_texto), list(self.db.emb_fotos)
        self.db.en_transaccion = True
        try:
            yield
        except BaseException:
            self.db.emb_texto, self.db.emb_fotos = antes
            self.db.resultados.append("ROLLBACK")
            raise
        else:
            if force_rollback:
                self.db.emb_texto, self.db.emb_fotos = antes
            self.db.resultados.append("ROLLBACK" if force_rollback else "COMMIT")
        finally:
            self.db.en_transaccion = False

    def cursor(self):
        return Cursor(self.db)

    def close(self):
        self.cerrada = True


class BaseSimulada:
    def __init__(self, num_docs=7, num_fotos=7):
        self.expedientes = [(UUID(int=i), f"EXP-{i:03}") for i in range(1, 4)]
        self.documentos = []
        self.fotos = []
        self.emb_texto = []
        self.emb_fotos = []
        self.conexiones = []
        self.consultas = []
        self.resultados = []
        self.en_transaccion = False
        self.fallar_imagen = False
        self.omitir_imagen = False
        for i in range(1, num_docs + 1):
            exp, radicado = self.expedientes[min((i - 1) // 3, 2)]
            peritaje = UUID(int=900) if i == 3 else None
            ruta = f"data/parte1/documentos/doc_{i:02}.txt"
            self.documentos.append((
                UUID(int=100 + i), None if peritaje else exp, peritaje, f"Documento {i}",
                "informe", "es", FECHA, ruta, f"Texto SQL {i}. Segunda oración.", exp, radicado,
            ))
        for i in range(1, num_fotos + 1):
            exp, radicado = self.expedientes[min((i - 1) // 3, 2)]
            parte = "parte1" if i <= 30 else "parte2"
            ruta = f"data/{parte}/imagenes/img_{i:02}.jpg"
            self.fotos.append((
                UUID(int=200 + i), UUID(int=400 + i), None, f"FOTO-{i:03}", "general",
                "Una descripción", ruta, FECHA, exp, radicado, f"EV-{i:03}", None,
            ))

    def conectar(self, *, autocommit):
        assert autocommit
        conexion = Conexion(self)
        self.conexiones.append(conexion)
        return conexion

    def crear_catalogo(self, raiz):
        catalogo = {"parte1": [], "parte2": []}
        for fila in self.fotos:
            foto = v.Fotografia(*fila)
            ruta = raiz / foto.url_almacenamiento
            ruta.parent.mkdir(parents=True, exist_ok=True)
            with Image.new("RGB", (4, 4), (23, 120, 85)) as imagen:
                imagen.save(ruta, format="JPEG")
            catalogo[ruta.parent.parent.name].append({
                "codigo_foto": foto.codigo_foto, "url_almacenamiento": foto.url_almacenamiento,
                "etiquetas": ["escena", "general"], "evidencia_rotulo": foto.evidencia_rotulo,
                "numero_dictamen_ref": foto.numero_dictamen, "tipo_encuadre": foto.tipo_encuadre,
                "descripcion_tecnica": foto.descripcion_tecnica, "fecha_captura": "2026-04-30T19:00:00-05:00",
            })
        for parte, entradas in catalogo.items():
            ruta = raiz / "data" / parte / "imagenes_meta.json"
            ruta.parent.mkdir(parents=True, exist_ok=True)
            ruta.write_text(json.dumps(entradas[::-1]), encoding="utf-8")


class PruebasVectorizar(unittest.TestCase):
    def setUp(self):
        temporal = Path(gettempdir()).resolve()
        self.raiz = temporal / f"pruebas-vectorizar-{uuid4().hex}"
        self.raiz.mkdir()
        self.addCleanup(shutil.rmtree, self.raiz)
        self.db = BaseSimulada()
        self.db.crear_catalogo(self.raiz)
        self.doc = tuple(f[7] for f in self.db.documentos[:5])
        self.fotos = tuple(f[3] for f in self.db.fotos[:5])
        self.seleccion = v.Seleccion("piloto", "ambos", ("EXP-002", "EXP-001"), self.doc, self.fotos)
        self.tokenizador = Mock(side_effect=lambda texto, add_special_tokens, **_: {
            "input_ids": list(range(len(texto.split()) + (2 if add_special_tokens else 0))),
        })
        self.minilm = v.ModeloCargado(
            SimpleNamespace(tokenizer=self.tokenizador, max_seq_length=128), v.REVISION_TEXTO, v.SHA256_TEXTO,
        )
        self.clip = v.ModeloCargado(Mock(), v.REVISION_CLIP, v.SHA256_CLIP, Mock())
        self.cargar_texto = self.parche("cargar_minilm", return_value=self.minilm)
        self.cargar_imagen = self.parche("cargar_openclip", return_value=self.clip)
        self.chunking = self.parche(
            "aplicar_chunking", side_effect=lambda t, e, **_: t.split(". ") if e == "fixed_size" else [t],
        )
        self.gen_texto = self.parche("generar_embeddings_texto", side_effect=self._texto)
        self.gen_imagen = self.parche("generar_embeddings_imagen", side_effect=self._imagen)
        self.informe = self.raiz / "informe.json"
        self.informe.write_text("{}", encoding="utf-8")
        self.verificar_preguntas = self.parche("validar_informe_preguntas")

    def parche(self, nombre, **opciones):
        parche = patch.object(v, nombre, **opciones)
        self.addCleanup(parche.stop)
        return parche.start()

    def _texto(self, textos, *_, **__):
        self.assertFalse(self.db.en_transaccion)
        return vector(v.DIM_EMBEDDING_TEXTO, len(textos))

    def _imagen(self, rutas, *_, **__):
        self.assertFalse(self.db.en_transaccion)
        for ruta in rutas:
            self.assertFalse(ruta.is_relative_to(self.raiz))
            with Image.open(ruta) as imagen:
                self.assertEqual(imagen.format, "JPEG")
        return vector(v.DIM_EMBEDDING_CLIP, len(rutas))

    def editar_catalogo(self, editar, parte="parte1"):
        ruta = self.raiz / "data" / parte / "imagenes_meta.json"
        entradas = json.loads(ruta.read_text(encoding="utf-8"))
        editar(entradas)
        ruta.write_text(json.dumps(entradas), encoding="utf-8")

    def leer(self, seleccion=None):
        return v.leer_fuentes(Cursor(self.db), seleccion or self.seleccion)

    def ejecutar(self, seleccion=None, *, apply=False, **opciones):
        if apply:
            opciones.setdefault("informe_preguntas", self.informe)
        return v.ejecutar_pipeline(
            seleccion or self.seleccion, conectar=self.db.conectar, raiz=self.raiz, apply=apply, **opciones,
        )

    def test_lee_texto_sql_y_resuelve_xor_por_peritaje(self):
        fuentes = self.leer()
        self.assertEqual([d.ruta_archivo for d in fuentes.documentos], list(self.doc))
        self.assertEqual(fuentes.documentos[0].contenido_texto, "Texto SQL 1. Segunda oración.")
        pericial = fuentes.documentos[2]
        self.assertIsNone(pericial.expediente_directo_id)
        self.assertEqual(pericial.peritaje_id, UUID(int=900))
        self.assertEqual(pericial.expediente_id, UUID(int=1))
        self.assertTrue(any("COALESCE(d.expediente_id, p.expediente_id)" in s for s in self.db.consultas))

    def test_rechaza_origen_documental_incoherente(self):
        self.db.documentos[2] = (self.db.documentos[2][0], UUID(int=1), *self.db.documentos[2][2:])
        with self.assertRaisesRegex(v.ErrorIngesta, "origen relacional"):
            self.leer()

    def test_asocia_fotos_por_codigo_y_hash_de_jpeg(self):
        fuentes = self.leer()
        resultado = v.validar_imagenes(self.raiz, fuentes, completo=False)
        foto = fuentes.fotos[0]
        esperado = hashlib.sha256((self.raiz / foto.url_almacenamiento).read_bytes()).hexdigest()
        self.assertEqual(resultado[foto.id].sha256, esperado)
        self.assertEqual(resultado[foto.id].metadata["codigo_foto"], "FOTO-001")
        self.assertEqual(resultado[foto.id].metadata["etiquetas"], ["escena", "general"])

    def test_faltan_metadatos(self):
        self.editar_catalogo(lambda entradas: entradas.pop())
        with self.assertRaisesRegex(v.ErrorIngesta, "FOTO-001"):
            v.validar_imagenes(self.raiz, self.leer(), completo=False)

    def test_etiquetas_incorrectas_o_ausentes(self):
        for cambio in (lambda e: e.pop("etiquetas"), lambda e: e.update(etiquetas=[True])):
            with self.subTest(cambio=cambio):
                self.db.crear_catalogo(self.raiz)
                self.editar_catalogo(lambda entradas: cambio(entradas[-1]))
                with self.assertRaisesRegex(v.ErrorIngesta, "etiquetas"):
                    v.validar_imagenes(self.raiz, self.leer(), completo=False)

    def test_jpeg_inexistente_o_formato_incorrecto(self):
        ruta = self.raiz / self.db.fotos[0][6]
        ruta.unlink()
        with self.assertRaisesRegex(v.ErrorIngesta, "JPEG inexistente"):
            v.validar_imagenes(self.raiz, self.leer(), completo=False)
        with Image.new("RGB", (4, 4)) as imagen:
            imagen.save(ruta, format="PNG")
        with self.assertRaisesRegex(v.ErrorIngesta, "no tiene formato JPEG"):
            v.validar_imagenes(self.raiz, self.leer(), completo=False)

    def test_rutas_invalidas(self):
        for ruta in ("https://example.invalid/foto.jpg", "data/parte1/imagenes/../img_01.jpg", "C:/img_01.jpg"):
            with self.subTest(ruta=ruta):
                self.editar_catalogo(lambda entradas: entradas[-1].update(url_almacenamiento=ruta))
                with self.assertRaisesRegex(v.ErrorIngesta, "ruta JPEG relativa inválida"):
                    v.validar_imagenes(self.raiz, self.leer(), completo=False)

    def test_ruta_del_json_debe_coincidir_con_sql(self):
        self.editar_catalogo(lambda entradas: entradas[-1].update(
            url_almacenamiento="data/parte1/imagenes/distinta.jpg",
        ))
        with self.assertRaisesRegex(v.ErrorIngesta, "difieren en url_almacenamiento"):
            v.validar_imagenes(self.raiz, self.leer(), completo=False)

    def test_codigos_de_foto_duplicados(self):
        self.editar_catalogo(lambda entradas: entradas.append(entradas[-1]))
        with self.assertRaisesRegex(v.ErrorIngesta, "código duplicado"):
            v.validar_imagenes(self.raiz, self.leer(), completo=False)
        self.db.fotos.append(self.db.fotos[0])
        with self.assertRaisesRegex(v.ErrorIngesta, "duplicados en SQL"):
            self.leer()

    def test_catalogo_piloto_ignora_entradas_fuera_de_su_seleccion(self):
        self.editar_catalogo(lambda entradas: entradas[0].pop("etiquetas"))
        resultado = v.validar_imagenes(self.raiz, self.leer(), completo=False)
        self.assertEqual(len(resultado), 5)

    def test_referencia_documental_faltante_en_el_catalogo(self):
        self.editar_catalogo(lambda entradas: entradas[-1].update(id_doc_ref="doc_99"))
        with self.assertRaisesRegex(v.ErrorIngesta, "id_doc_ref no corresponde"):
            v.validar_imagenes(self.raiz, self.leer(), completo=False)

    def test_fragmentos_estrategias_indices_metadatos_y_hashes(self):
        fuentes = self.leer()
        fragmentos = v.preparar_fragmentos(fuentes.documentos, self.minilm)
        self.assertEqual(len(fragmentos), 20)
        for doc in fuentes.documentos:
            for est in v.ESTRATEGIAS_VALIDAS:
                indices = [f.indice for f in fragmentos if f.documento == doc and f.estrategia == est]
                self.assertEqual(indices, [0, 1] if est == "fixed_size" else [0])
        f = fragmentos[0]
        self.assertEqual(f.metadata["fragmento_sha256"], hashlib.sha256(f.texto.encode()).hexdigest())
        self.assertEqual(f.metadata["documento_sha256"], hashlib.sha256(f.documento.contenido_texto.encode()).hexdigest())
        self.assertEqual(f.metadata["chunking"]["solapamiento_tokens"], 16)
        self.assertEqual(f.metadata["tokens_totales"], f.metadata["tokens_contenido"] + 2)
        self.assertEqual(f.metadata["revision"], v.REVISION_TEXTO)
        self.assertEqual(f.metadata, v.preparar_fragmentos(fuentes.documentos, self.minilm)[0].metadata)

    def test_fragmento_vacio_fuera_del_limite_o_estrategia_ausente(self):
        for salida, mensaje in (([], "no se generaron"), ([" "], "vacío"), (["a " * 121], "límite real")):
            with self.subTest(mensaje=mensaje):
                self.chunking.side_effect = None
                self.chunking.return_value = salida
                with self.assertRaisesRegex(v.EjecucionFallida, mensaje):
                    self.ejecutar()
        self.chunking.return_value = ["a b"]
        self.minilm.modelo.max_seq_length = 3
        with self.assertRaisesRegex(v.EjecucionFallida, "límite real"):
            self.ejecutar()
        self.assertEqual(self.db.emb_texto, [])

    def test_dimensiones_finitud_y_norma_vectoriales(self):
        for salida, mensaje in (
            (vector(383, 20), "forma vectorial"),
            (np.full((20, 384), np.nan), "norma L2"),
            (np.zeros((20, 384), dtype=np.float32), "norma L2"),
        ):
            with self.subTest(mensaje=mensaje):
                self.gen_texto.side_effect = None
                self.gen_texto.return_value = salida
                with self.assertRaisesRegex(v.EjecucionFallida, mensaje):
                    self.ejecutar()
        self.gen_texto.side_effect = self._texto
        self.gen_imagen.side_effect = lambda rutas, *_args, **_kw: vector(511, len(rutas))
        with self.assertRaisesRegex(v.EjecucionFallida, "forma vectorial"):
            self.ejecutar()

    def test_rollback_predeterminado_y_cierre_de_conexiones(self):
        res = self.ejecutar(lote_texto=7, lote_imagen=2, dispositivo="cuda")
        self.assertEqual(res["resultado"], "ROLLBACK")
        self.assertEqual(res["insertados_almacenados"], 0)
        self.assertEqual(res["registros"]["texto"]["insertados"], 20)
        self.assertEqual(res["registros"]["imagenes"]["insertados"], 5)
        self.assertEqual(res["documentos_por_estrategia"], dict.fromkeys(v.ESTRATEGIAS_VALIDAS, 5))
        self.assertEqual(self.db.resultados, ["ROLLBACK", "ROLLBACK"])
        self.assertTrue(all(c.cerrada for c in self.db.conexiones))
        self.assertEqual((self.db.emb_texto, self.db.emb_fotos), ([], []))
        self.assertEqual((self.gen_texto.call_count, self.gen_imagen.call_count), (3, 3))
        self.cargar_texto.assert_called_once_with("cuda")

    def test_commit_y_recarga_conservan_uuid(self):
        primero = self.ejecutar(apply=True)
        self.assertEqual(primero["resultado"], "COMMIT")
        self.assertEqual(primero["insertados_almacenados"], 25)
        ids = [f[0] for f in self.db.emb_texto + self.db.emb_fotos]
        segundo = self.ejecutar(apply=True)
        self.assertEqual(segundo["registros"], {
            "texto": {"insertados": 0, "compatibles": 20}, "imagenes": {"insertados": 0, "compatibles": 5},
        })
        self.assertEqual(ids, [f[0] for f in self.db.emb_texto + self.db.emb_fotos])
        meta = self.db.emb_fotos[0][3]
        self.assertEqual(meta["etiquetas"], ["escena", "general"])
        self.assertTrue(meta["quick_gelu"])
        self.assertEqual(meta["checkpoint_sha256"], v.SHA256_CLIP)

    def test_discrepancias_de_texto_modelo_y_metadata(self):
        self.ejecutar(apply=True)
        original = self.db.emb_texto[0]
        for posicion, distinto in ((4, "otro"), (5, "otro"), (6, {**original[6], "revision": "otra"})):
            with self.subTest(posicion=posicion):
                fila = list(original)
                fila[posicion] = distinto
                self.db.emb_texto[0] = tuple(fila)
                with self.assertRaisesRegex(v.EjecucionFallida, "fixed_size, fragmento 0") as fallo:
                    self.ejecutar(apply=True)
                self.assertEqual(fallo.exception.resumen["resultado"], "ROLLBACK")
                self.assertEqual(len(fallo.exception.resumen["discrepancias"]), 1)
                self.assertEqual(self.db.emb_texto[0], tuple(fila))

    def test_tolerancia_vectorial_explicita(self):
        self.ejecutar(apply=True)
        original = self.db.emb_texto[0]
        dentro = original[-1].copy()
        dentro[1] = v.VECTOR_ATOL / 2
        self.db.emb_texto[0] = (*original[:-1], dentro)
        self.assertEqual(self.ejecutar()["registros"]["texto"]["compatibles"], 20)
        fuera = dentro.copy()
        fuera[1] = v.VECTOR_ATOL * 2
        self.db.emb_texto[0] = (*original[:-1], fuera)
        with self.assertRaisesRegex(v.EjecucionFallida, "fuera de tolerancia"):
            self.ejecutar()

    def test_fragmentos_sobrantes_y_representaciones_visuales_incompatibles(self):
        self.ejecutar(apply=True)
        fila = self.db.emb_texto[0]
        self.db.emb_texto.append((uuid4(), fila[1], fila[2], 99, *fila[4:]))
        with self.assertRaisesRegex(v.EjecucionFallida, "fragmento 99: fragmento sobrante"):
            self.ejecutar()
        self.db.emb_texto.pop()
        foto = self.db.emb_fotos[0]
        self.db.emb_fotos.append((uuid4(), foto[1], "modelo distinto", *foto[3:]))
        with self.assertRaisesRegex(v.EjecucionFallida, "FOTO-001: representación visual"):
            self.ejecutar()

    def test_piloto_estricto_y_acotado_a_su_seleccion(self):
        fuera_doc = self.db.documentos[-1]
        self.db.emb_texto.append((uuid4(), fuera_doc[0], "semantic", 99, "otro", "otro", {}, None))
        self.assertEqual(self.ejecutar()["documentos_procesados"], 5)
        with self.assertRaisesRegex(v.EjecucionFallida, "selección faltante"):
            self.ejecutar(replace(self.seleccion, documentos=(*self.doc[:-1], fuera_doc[7])))
        with self.assertRaisesRegex(v.EjecucionFallida, "exactamente 5"):
            self.ejecutar(replace(self.seleccion, fotos=(*self.fotos[:-1], self.fotos[0])))

    def test_ingesta_completa_cubre_40_documentos_por_estrategia_y_60_fotos(self):
        self.db = BaseSimulada(40, 60)
        self.db.crear_catalogo(self.raiz)
        resultado = self.ejecutar(v.Seleccion("completo"), apply=True)
        self.assertEqual(resultado["documentos_por_estrategia"], dict.fromkeys(v.ESTRATEGIAS_VALIDAS, 40))
        self.assertEqual(resultado["fotografias_procesadas"], 60)
        self.assertEqual(len(self.db.emb_fotos), 60)

    def test_ingesta_completa_incompleta_o_foto_sin_registro_sql(self):
        with self.assertRaisesRegex(v.EjecucionFallida, "esperaban 40"):
            self.ejecutar(v.Seleccion("completo"))
        self.db = BaseSimulada(40, 60)
        self.db.crear_catalogo(self.raiz)
        self.db.fotos[-1] = (*self.db.fotos[-1][:3], "FOTO-999", *self.db.fotos[-1][4:])
        with self.assertRaisesRegex(v.EjecucionFallida, r"faltan en SQL \['FOTO-060'\]"):
            self.ejecutar(v.Seleccion("completo"), apply=True)
        self.assertFalse(self.cargar_texto.called)

    def test_solo_texto(self):
        seleccion = replace(self.seleccion, modalidad="texto", fotos=())
        resultado = self.ejecutar(seleccion, apply=True, revision_preguntas_clip=None)
        self.assertEqual(resultado["fotografias_procesadas"], 0)
        self.assertFalse(self.cargar_imagen.called)
        self.assertFalse(any("fotografias_evidencia" in s for s in self.db.consultas))

    def test_solo_imagenes(self):
        seleccion = replace(self.seleccion, modalidad="imagenes", documentos=())
        resultado = self.ejecutar(seleccion, apply=True, revision_preguntas_texto=None)
        self.assertEqual(resultado["documentos_procesados"], 0)
        self.assertFalse(self.cargar_texto.called)
        self.assertFalse(any("documentos_forenses" in s for s in self.db.consultas))

    def test_inventario_no_vectoriza_ni_abre_transaccion_de_persistencia(self):
        resultado = self.ejecutar(inventario=True)
        self.assertEqual(resultado["ejecucion"], "inventario")
        self.assertFalse(resultado["transaccion_persistencia_iniciada"])
        self.assertEqual(len(resultado["fotografias_seleccionadas"]), 5)
        self.assertFalse(self.cargar_texto.called or self.cargar_imagen.called)
        self.assertFalse(any(s.startswith("LOCK") for s in self.db.consultas))

    def test_apply_requiere_informe_y_verificacion_real_del_cargador(self):
        with self.assertRaisesRegex(v.EjecucionFallida, "--informe-preguntas"):
            self.ejecutar(
                apply=True, informe_preguntas=None, revision_preguntas_texto=v.REVISION_TEXTO,
                revision_preguntas_clip=v.REVISION_CLIP,
            )
        self.assertFalse(self.db.conexiones)
        self.cargar_texto.return_value = replace(self.minilm, revision="otra")
        with self.assertRaisesRegex(v.EjecucionFallida, "revisión efectiva"):
            self.ejecutar(apply=True)
        self.assertEqual(self.db.resultados, ["ROLLBACK"])

    def test_fallo_intermedio_revierte_texto_y_oculta_dsn(self):
        self.db.fallar_imagen = True
        with self.assertRaises(v.EjecucionFallida) as fallo:
            self.ejecutar(apply=True)
        self.assertEqual(fallo.exception.resumen["resultado"], "ROLLBACK")
        self.assertIn("SQLSTATE 23514", str(fallo.exception))
        self.assertNotIn("clave", json.dumps(fallo.exception.resumen))
        self.assertEqual(self.db.resultados, ["ROLLBACK", "ROLLBACK"])
        self.assertEqual(self.db.emb_texto, [])
        self.assertTrue(all(c.cerrada for c in self.db.conexiones))

    def test_cobertura_persistida_incompleta_cancela_commit(self):
        self.db.omitir_imagen = True
        with self.assertRaisesRegex(v.EjecucionFallida, "faltan registros tras la escritura"):
            self.ejecutar(apply=True)
        self.assertEqual((self.db.emb_texto, self.db.emb_fotos), ([], []))

    def test_fuente_sql_modificada_durante_generacion(self):
        def generar(textos, *args, **kwargs):
            fila = self.db.documentos[0]
            self.db.documentos[0] = (*fila[:8], "Texto modificado", *fila[9:])
            return self._texto(textos, *args, **kwargs)

        self.gen_texto.side_effect = generar
        with self.assertRaisesRegex(v.EjecucionFallida, "doc_01.txt"):
            self.ejecutar(apply=True)
        self.assertEqual(self.db.emb_texto, [])
        self.assertTrue(any(s.endswith("IN SHARE MODE") for s in self.db.consultas))

    def test_fuente_jpeg_modificada_durante_generacion(self):
        def generar(rutas, *args, **kwargs):
            ruta = self.raiz / self.db.fotos[0][6]
            with Image.new("RGB", (4, 4), (85, 120, 23)) as imagen:
                imagen.save(ruta, format="JPEG")
            return self._imagen(rutas, *args, **kwargs)

        self.gen_imagen.side_effect = generar
        with self.assertRaisesRegex(v.EjecucionFallida, "Cambiaron los JPEG.*FOTO-001"):
            self.ejecutar(apply=True)
        self.assertEqual(self.db.emb_fotos, [])

    def test_identificador_clip_cabe_sin_perder_bits(self):
        revision = v.REVISION_CLIP
        uno = v.identificador_clip_sql("sha256:" + "ab" * 32)
        otro = v.identificador_clip_sql("sha256:" + "ab" * 31 + "ac")
        self.assertNotEqual(uno, otro)
        self.assertNotEqual(uno, v.identificador_clip_sql(revision))
        self.assertLessEqual(max(map(len, (uno, otro, v.identificador_clip_sql(revision)))), 80)
        with self.assertRaises(ValueError):
            v.identificador_clip_sql("main")

    def test_sql_parametrizado_sin_operaciones_destructivas(self):
        self.ejecutar(apply=True)
        for sentencia in self.db.consultas:
            self.assertNotRegex(sentencia.upper(), r"\b(DELETE|TRUNCATE|UPDATE|DROP|ALTER)\b")
        self.assertTrue(any(s.endswith("IN SHARE ROW EXCLUSIVE MODE") for s in self.db.consultas))
        self.assertTrue(any("ANY(%s::uuid[])" in s for s in self.db.consultas))

    def test_cli_json_en_outputs_y_codigo_de_error(self):
        salida = io.StringIO()
        with patch.object(v, "PROJECT_ROOT", self.raiz), patch.object(
            v, "ejecutar_pipeline", side_effect=v.EjecucionFallida({"error": "fallo", "resultado": "ROLLBACK"}),
        ), redirect_stdout(salida):
            codigo = v.main(["--completo", "--resumen", "prueba.json"])
        guardado = self.raiz / "outputs" / "prueba.json"
        self.assertEqual(codigo, 1)
        self.assertEqual(json.loads(salida.getvalue()), json.loads(guardado.read_text(encoding="utf-8")))

    def test_importacion_no_abre_conexion_ni_importa_cargadores_pesados(self):
        programa = """
import sys
from unittest.mock import patch
with patch('src.rag.db.get_connection', side_effect=AssertionError('conexión')):
    import src.ingesta.vectorizar
assert not {'open_clip', 'sentence_transformers', 'huggingface_hub', 'torch'}.intersection(sys.modules)
"""
        proceso = subprocess.run([sys.executable, "-c", programa], capture_output=True, text=True)
        self.assertEqual(proceso.returncode, 0, proceso.stderr)


class PruebasCargadores(unittest.TestCase):
    def setUp(self):
        for cargador in (modelos._cargar_minilm, modelos._cargar_openclip):
            cargador.cache_clear()
            self.addCleanup(cargador.cache_clear)

    def test_minilm_usa_el_snapshot_fijado_y_el_hash_del_archivo_local(self):
        import huggingface_hub
        import sentence_transformers

        ruta = Path("cache") / "snapshots" / v.REVISION_TEXTO
        snapshot_download = Mock(return_value=str(ruta))
        st = Mock()
        st.return_value.get_sentence_embedding_dimension.return_value = v.DIM_EMBEDDING_TEXTO
        with patch.object(huggingface_hub, "snapshot_download", snapshot_download), patch.object(
            sentence_transformers, "SentenceTransformer", st,
        ), patch.object(
            modelos, "_sha256_archivo", side_effect=["b" * 64, v.SHA256_TEXTO],
        ) as hash_archivo:
            with self.assertRaisesRegex(modelos.ErrorModelo, "SHA-256"):
                v.cargar_minilm("cpu")
            st.assert_not_called()
            cargado = v.cargar_minilm("cpu")
        self.assertEqual(snapshot_download.call_args.kwargs["revision"], v.REVISION_TEXTO)
        st.assert_called_once_with(
            str(ruta), device="cpu", local_files_only=True, model_kwargs={"use_safetensors": True},
        )
        self.assertEqual(hash_archivo.call_count, 2)
        hash_archivo.assert_called_with(ruta / "model.safetensors")
        self.assertEqual((cargado.revision, cargado.sha256), (v.REVISION_TEXTO, v.SHA256_TEXTO))

    def test_clip_exige_hash_correcto_y_carga_los_pesos_del_tag_openai(self):
        import huggingface_hub
        import open_clip

        ruta = Path("cache") / "snapshots" / v.REVISION_CLIP / v.ARCHIVO_CLIP
        descarga = Mock(return_value=str(ruta))
        cfg = Mock(return_value={"hf_hub": v.REPO_CLIP + "/", "resize_mode": "shortest"})
        modelo = Mock(context_length=77)
        transformacion = Mock()
        fabrica = Mock(return_value=(modelo, None, transformacion))
        with patch.object(huggingface_hub, "hf_hub_download", descarga), patch.object(
            open_clip, "get_pretrained_cfg", cfg,
        ), patch.object(open_clip, "create_model_and_transforms", fabrica), patch.object(
            modelos, "_sha256_archivo", side_effect=["b" * 64, v.SHA256_CLIP],
        ):
            with self.assertRaisesRegex(modelos.ErrorModelo, "SHA-256"):
                v.cargar_openclip("cpu")
            fabrica.assert_not_called()
            cargado = v.cargar_openclip("cpu")
        descarga.assert_called_with(v.REPO_CLIP, v.ARCHIVO_CLIP, revision=v.REVISION_CLIP)
        cfg.assert_called_with(v.MODELO_CLIP_ARCH, "openai")
        self.assertEqual(fabrica.call_args.kwargs["pretrained"], str(ruta))
        self.assertTrue(fabrica.call_args.kwargs["force_quick_gelu"])
        self.assertEqual(fabrica.call_args.kwargs["image_resize_mode"], "shortest")
        self.assertEqual(cargado.preprocesador, transformacion)


if __name__ == "__main__":
    unittest.main()
