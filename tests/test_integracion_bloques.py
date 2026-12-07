"""Regresión local entre los bloques A y B, con PostgreSQL y modelos simulados."""

import copy
import io
import json
import subprocess
import sys
import unittest
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from pathlib import Path
from tempfile import gettempdir
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID, uuid4

import numpy as np
import torch
from pgvector import Vector
from psycopg.pq import TransactionStatus

from src import modelos
from src.ingesta import chunking, embeddings, vectorizar
from src.rag import retriever, vectorizar_preguntas as preguntas
from test_embeddings import CLIPSimulado, MiniLMSimulado, TokenizadorCLIPSimulado


def unitario(dimension, posicion=0):
    vector = np.zeros(dimension, dtype=np.float32)
    vector[posicion] = 1.0
    return vector


class Cursor:
    def __init__(self, db):
        self.db = db
        self.filas = []
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def execute(self, consulta, parametros=()):
        sql = " ".join(consulta.split())
        self.db.sql.append((sql, parametros))
        if sql.startswith(("SET TRANSACTION", "LOCK TABLE")):
            return
        if "FROM consultas c" in sql:
            self.filas = [f for f in self.db.dependencias if f[0] in parametros[0]]
        elif "FROM preguntas ORDER BY id" in sql:
            self.filas = [
                (*f[:4], *(Vector(v) if v is not None else None for v in f[4:]))
                for f in self.db.filas
            ]
        elif "FROM preguntas p" in sql:
            pid, texto, verdad, exp, minilm, clip = self.db.filas[0]
            self.filas = [(pid, texto, verdad, exp, "EXP-001", minilm, clip)]
        elif "FROM embeddings_" in sql:
            self.filas = []
        elif sql.startswith("UPDATE preguntas SET embedding_"):
            valor, pid = parametros
            assert not self.db.solo_lectura
            if self.db.error_en == len(self.db.actualizaciones) + 1:
                raise RuntimeError("fallo simulado")
            self.db.actualizaciones.append((pid, sql))
            col = 4 if "embedding_texto" in sql else 5
            self.db.filas = [
                (*f[:col], valor.copy(), *f[col + 1:]) if f[0] == pid else f for f in self.db.filas
            ]
            self.rowcount = 1
        else:
            raise AssertionError(sql)
        if sql.startswith("SELECT") and len(self.db.sql) > 1 and self.db.sql[-2][0].endswith("READ ONLY"):
            self.db.solo_lectura = True

    def fetchall(self):
        return self.filas

    def fetchone(self):
        return self.filas[0] if self.filas else None


class BaseSimulada:
    def __init__(self, filas):
        self.filas = filas
        self.dependencias = []
        self.sql = []
        self.actualizaciones = []
        self.transacciones = []
        self.error_en = None
        self.solo_lectura = False
        self.info = SimpleNamespace(transaction_status=TransactionStatus.IDLE)

    @contextmanager
    def transaction(self, *, force_rollback):
        antes = copy.deepcopy(self.filas)
        try:
            yield
        except BaseException:
            self.filas = antes
            self.transacciones.append("ROLLBACK")
            raise
        else:
            self.transacciones.append("ROLLBACK" if force_rollback else "COMMIT")
            if force_rollback:
                self.filas = antes
        finally:
            self.solo_lectura = False

    def cursor(self):
        return Cursor(self)


class ClipConParametros(CLIPSimulado):
    def __init__(self):
        super().__init__()
        self.ancla = torch.nn.Parameter(torch.zeros(1))


class IntegracionSimulada(unittest.TestCase):
    def setUp(self):
        self.minilm = MiniLMSimulado()
        self.clip = ClipConParametros().eval()
        self.tokenizador = TokenizadorCLIPSimulado()
        self.original = "¿Cuál fue el indicio?"
        bueno, _, _ = preguntas.codificar_texto_minilm(self.original, st_model=self.minilm)
        casi_igual = bueno.copy()
        casi_igual[(int(bueno.argmax()) + 1) % len(bueno)] = 5e-6
        self.db = BaseSimulada([
            (UUID(int=1), self.original, "Verdad A", UUID(int=5), casi_igual, unitario(512)),
            (UUID(int=2), " foto" * 80, "Verdad B", None, None, None),
        ])
        self.antes = copy.deepcopy(self.db.filas)
        self.modelos = {
            "minilm": modelos.ModeloCargado(self.minilm, modelos.REVISION_TEXTO, modelos.SHA256_TEXTO),
            "clip": modelos.ModeloCargado(self.clip, modelos.REVISION_CLIP, modelos.SHA256_CLIP),
        }
        for nombre, valor in (
            ("cargar_minilm", self.modelos["minilm"]),
            ("cargar_openclip", self.modelos["clip"]),
            ("tokenizador_clip", self.tokenizador),
        ):
            parche = patch.object(preguntas, nombre, return_value=valor)
            setattr(self, f"mock_{nombre}", parche.start())
            self.addCleanup(parche.stop)

    def ejecutar(self, **opciones):
        return preguntas.vectorizar_preguntas(self.db, verbose=False, **opciones)

    def validar(self, informe, *modalidades, **opciones):
        modelos_usados = {m: self.modelos[m] for m in modalidades}
        preguntas.validar_informe_preguntas(self.db.cursor(), informe, modelos_usados, **opciones)

    def test_audita_solo_lectura_con_metricas_y_faltantes_por_modelo(self):
        informe = self.ejecutar()
        p1, p2 = [r["modalidades"] for r in informe["preguntas"]]
        self.assertEqual(p1["minilm"]["estado"], "compatible")
        self.assertGreater(p1["minilm"]["max_diferencia_absoluta"], 0)
        self.assertGreater(p1["minilm"]["similitud_coseno"], preguntas.COSENO_MINIMO)
        self.assertEqual(p1["clip"]["estado"], "incompatible")
        self.assertEqual([m["estado"] for m in p2.values()], ["faltante", "faltante"])
        self.assertEqual(self.db.transacciones, ["ROLLBACK"])
        self.assertFalse(self.db.actualizaciones)
        self.assertTrue(preguntas._mismas_preguntas(self.antes, self.db.filas))

    def test_rollback_por_defecto_conserva_minilm_compatibles(self):
        informe = self.ejecutar(actualizar="minilm")
        self.mock_cargar_openclip.assert_not_called()
        self.assertEqual(informe["actualizaciones"], {"minilm": 1})
        self.assertEqual(informe["preguntas"][0]["modalidades"]["minilm"]["accion"], "conservar")
        self.assertEqual([pid for pid, _ in self.db.actualizaciones], [UUID(int=2)])
        self.assertEqual(self.db.transacciones, ["ROLLBACK", "ROLLBACK"])
        self.assertTrue(preguntas._mismas_preguntas(self.antes, self.db.filas))
        with self.assertRaisesRegex(preguntas.ErrorPreguntas, "informe exitoso"):
            self.validar(informe, "minilm")

    def test_commit_clip_exclusivo_regenera_incluso_un_vector_compatible(self):
        vec, _, _ = preguntas.codificar_texto_clip(self.original, clip_bundle=(self.clip, self.tokenizador))
        self.db.filas[0] = (*self.db.filas[0][:5], vec)
        informe = self.ejecutar(actualizar="clip", apply=True)
        self.mock_cargar_minilm.assert_not_called()
        self.assertEqual(informe["resultado"], "COMMIT")
        self.assertEqual(informe["actualizaciones"], {"clip": 2})
        self.assertTrue(all("embedding_clip" in sql for _, sql in self.db.actualizaciones))
        self.assertEqual([f[:4] for f in self.db.filas], [f[:4] for f in self.antes])
        np.testing.assert_array_equal(self.db.filas[0][4], self.antes[0][4])
        self.assertIsNone(self.db.filas[1][4])
        self.validar(informe, "clip")

    def test_commit_ambos_y_validacion_de_huella_vigente(self):
        aplicado = self.ejecutar(actualizar="ambos", apply=True)
        self.assertEqual(aplicado["actualizaciones"], {"minilm": 1, "clip": 2})
        self.validar(aplicado, "minilm", "clip", total_esperado=2)
        informe = self.ejecutar()
        self.validar(informe, "minilm", "clip")
        self.db.filas[0] = (*self.db.filas[0][:5], unitario(512, 511))
        with self.assertRaisesRegex(preguntas.ErrorPreguntas, "verificación vigente"):
            self.validar(informe, "clip")
        falsificada = preguntas._huella_vector(self.db.filas[0][5])
        detalle = informe["preguntas"][0]["modalidades"]["clip"]
        detalle.update(huella_historica=falsificada, huella_vector_verificado=falsificada)
        with self.assertRaisesRegex(preguntas.ErrorPreguntas, "difiere del checkpoint"):
            self.validar(informe, "clip")

    def test_informe_rechaza_configuracion_alterada_o_cobertura_incompleta(self):
        informe = self.ejecutar(actualizar="ambos", apply=True)
        with self.assertRaisesRegex(preguntas.ErrorPreguntas, "conteo"):
            self.validar(informe, "minilm", total_esperado=20)
        informe["modelos"]["clip"]["force_quick_gelu"] = False
        with self.assertRaisesRegex(preguntas.ErrorPreguntas, "contrato"):
            self.validar(informe, "clip")

    def test_error_en_segunda_escritura_revierte_ambas_modalidades(self):
        self.db.error_en = 2
        with self.assertRaises(preguntas.OperacionFallida) as fallo:
            self.ejecutar(actualizar="ambos", apply=True)
        self.assertEqual(fallo.exception.resumen["resultado"], "ROLLBACK")
        self.assertEqual(self.db.transacciones, ["ROLLBACK", "ROLLBACK"])
        self.assertTrue(preguntas._mismas_preguntas(self.antes, self.db.filas))

    def test_bloqueo_de_consulta_y_evaluacion_previas_antes_de_escribir(self):
        self.db.dependencias = [(UUID(int=1), UUID(int=6), UUID(int=7))]
        with self.assertRaisesRegex(preguntas.OperacionFallida, "consultas o evaluaciones previas") as fallo:
            self.ejecutar(actualizar="clip", apply=True)
        self.assertEqual(fallo.exception.resumen["dependencias"][0]["evaluacion_id"], str(UUID(int=7)))
        self.assertFalse(self.db.actualizaciones)

    def test_consulta_previa_de_minilm_compatible_no_bloquea_otra_pregunta(self):
        self.db.dependencias = [(UUID(int=1), UUID(int=6), None)]
        self.assertEqual(self.ejecutar(actualizar="minilm", apply=True)["actualizaciones"], {"minilm": 1})

    def test_preguntas_largas_clip_prefijo_eot_y_registro(self):
        informe = self.ejecutar()
        datos = informe["preguntas"][1]["modalidades"]["clip"]["tokens"]
        self.assertEqual((datos["contenido_original"], datos["contenido_usado"], datos["descartados_contenido"]),
                         (80, 75, 5))
        lista = self.clip.lotes_texto[-1].tolist()[0]
        self.assertEqual(lista, [91, *([4] * 75), 92])
        corta = self.clip.lotes_texto[-2].tolist()[0]
        eot = corta.index(92)
        self.assertEqual(corta[eot + 1:], [0] * (76 - eot))
        self.assertFalse(self.tokenizador.llamadas)

    def test_minilm_pregunta_admite_126_tokens_y_rechaza_127(self):
        original = (" foto" * 126) + " "
        _, usados, limite = preguntas.codificar_texto_minilm(original, st_model=self.minilm)
        self.assertEqual((usados, limite), (128, 128))
        self.assertEqual(self.minilm.llamadas[-1][0], [original])
        with self.assertRaisesRegex(modelos.ErrorModelo, "129 > 128"):
            preguntas.codificar_texto_minilm(" foto" * 127, st_model=self.minilm, estricto_tokens=False)

    def test_auditoria_identifica_pregunta_larga_sin_interrumpir_otras_comparaciones(self):
        fila = self.db.filas[0]
        self.db.filas[0] = (fila[0], " foto" * 127, *fila[2:])
        informe = self.ejecutar()
        minilm, clip = (informe["preguntas"][0]["modalidades"][m] for m in ("minilm", "clip"))
        self.assertEqual(minilm["estado"], "incompatible")
        self.assertIsNone(minilm["tokens"]["usado_con_especiales"])
        self.assertEqual(clip["tokens"]["descartados_contenido"], 52)
        self.assertIn("minilm", informe["preguntas"][1]["modalidades"])
        with self.assertRaisesRegex(preguntas.OperacionFallida, "129 > 128"):
            self.ejecutar(actualizar="minilm", apply=True)
        self.assertFalse(self.db.actualizaciones)

    def test_relectura_impide_actualizar_si_otra_transaccion_cambio_el_texto(self):
        codificar = preguntas.codificar_texto_clip

        def cambiar(*args, **kwargs):
            fila = self.db.filas[0]
            self.db.filas[0] = (fila[0], "Otra transacción", *fila[2:])
            return codificar(*args, **kwargs)

        with patch.object(preguntas, "codificar_texto_clip", side_effect=cambiar):
            with self.assertRaisesRegex(preguntas.OperacionFallida, "cambiaron durante la auditoría"):
                self.ejecutar(actualizar="clip", apply=True)
        self.assertFalse(self.db.actualizaciones)
        self.assertEqual(self.db.filas[0][1], "Otra transacción")

    def test_detecta_forma_finitud_y_norma_historicas(self):
        base = unitario(384)
        for previo in (base[:-1], base * 2, np.zeros(384), np.full(384, np.inf), np.full(384, np.nan)):
            with self.subTest(primer_valor=previo[0], forma=previo.shape):
                self.assertEqual(preguntas.comparar_embeddings(previo, base, 384)["estado"], "incompatible")

    def test_recuperacion_respeta_filtros_y_parametros_activos(self):
        with patch.object(retriever, "verificar_vector_pregunta") as verificar:
            retriever.recuperar_contexto(self.db, UUID(int=1), "fixed_size")
        texto, imagen = self.db.sql[-2:]
        self.assertIn("d.expediente_id = %s OR per.expediente_id = %s", texto[0])
        self.assertIn("et.estrategia_chunking = %s", texto[0])
        self.assertIn(modelos.REVISION_TEXTO, texto[1])
        self.assertEqual(texto[1][-1], 5)
        self.assertIn(modelos.IDENTIDAD_CLIP, imagen[1])
        self.assertIn(modelos.SHA256_CLIP, imagen[1])
        self.assertEqual(imagen[1][-1], 2)
        self.assertEqual([c.args[0] for c in verificar.call_args_list], ["minilm", "clip"])
        self.db.sql.clear()
        with patch.object(retriever, "verificar_vector_pregunta") as verificar:
            retriever.recuperar_contexto(self.db, UUID(int=1), "semantic", top_k_img=0)
        self.assertEqual([c.args[0] for c in verificar.call_args_list], ["minilm"])
        self.assertFalse(any("embeddings_imagen" in sql for sql, _ in self.db.sql))

    def test_recuperacion_rechaza_vector_historico_antes_de_buscar(self):
        with patch.object(preguntas, "cargar_modelo_texto", return_value=self.minilm):
            with self.assertRaisesRegex(preguntas.ErrorPreguntas, "clip: incompatible"):
                retriever.recuperar_contexto(self.db, UUID(int=1), "sentence_aware")
        self.assertFalse(any("FROM embeddings_" in sql for sql, _ in self.db.sql))

    def test_importacion_independiente_y_apis_compatibles(self):
        codigo = """
import sys
from pathlib import Path
def vigilar(evento, args):
    if evento.startswith('socket.') or (evento == 'open' and Path(str(args[0])).name == '.env'):
        raise AssertionError(evento)
sys.addaudithook(vigilar)
from src.rag import vectorizar_preguntas, retriever
from src.ingesta import vectorizar, embeddings, chunking
assert not {'huggingface_hub', 'open_clip', 'sentence_transformers', 'torch'} & sys.modules.keys()
"""
        salida = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True)
        self.assertEqual(salida.returncode, 0, salida.stderr)
        self.assertIs(chunking.cargar_modelo_texto, preguntas.cargar_modelo_texto)
        self.assertIs(vectorizar.cargar_openclip, modelos.cargar_openclip)
        self.assertIs(embeddings.identificar_modelo_clip, modelos.identificar_modelo_clip)

    def test_cli_genera_informe_y_exige_modalidad_para_apply(self):
        informe = self.ejecutar()
        raiz = Path(gettempdir()).resolve() / f"prueba-informe-{uuid4().hex}"
        raiz.mkdir()
        self.addCleanup(raiz.rmdir)
        salida = raiz / "outputs"
        salida.mkdir()
        self.addCleanup(salida.rmdir)
        destino = salida / "auditoria.json"
        self.addCleanup(destino.unlink, missing_ok=True)
        with patch.object(preguntas, "PROJECT_ROOT", raiz):
            with patch.object(preguntas, "vectorizar_preguntas", return_value=informe) as ejecutar:
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(preguntas.main(["--auditar", "--resumen", "auditoria.json"]), 2)
                self.assertEqual(json.loads(destino.read_text(encoding="utf-8")), informe)
                self.assertIsNone(ejecutar.call_args.kwargs["actualizar"])
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                preguntas.main(["--auditar", "--apply"])


if __name__ == "__main__":
    unittest.main()
