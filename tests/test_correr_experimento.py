"""Pruebas del orquestador sin Neon, Groq ni checkpoints."""

import io
import json
import shutil
import tempfile
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import UUID, uuid4

import pandas as pd
import psycopg

from src import modelos
from src.evaluacion import correr_experimento as exp
from src.evaluacion.generar_reporte import construir_markdown


FECHA = datetime(2026, 12, 6, tzinfo=timezone.utc)
FID = UUID(int=1)
EXPEDIENTE = UUID(int=2)
PUNTAJES = dict(zip(exp.METRICAS_OBLIGATORIAS, (0.0, 0.1, 0.25), strict=True))


class ConexionSimulada:
    def __init__(self):
        self.info = SimpleNamespace(host="ep-entrega2.region.aws.neon.tech", port=5432)
        self.preguntas = [
            {"pregunta_id": UUID(int=i), "expediente_id": EXPEDIENTE, "codigo_radicado": "EXP-001",
             "texto_pregunta": f"Pregunta {i}", "ground_truth": "Referencia", "embedding_texto": f"[1,{i}]"}
            for i in range(10, 30)
        ]
        self.fragmentos = [
            {"estrategia_chunking": est, "configuracion": {"estrategia": est, "max_tokens_contenido": 120},
             "cantidad": cantidad}
            for est, cantidad in zip(exp.ESTRATEGIAS_VALIDAS, (325, 440, 1147), strict=True)
        ]
        self.consultas = []
        self.eventos = []
        self.ocupado = False
        self.bloqueado = False
        self.closed = False

    def __enter__(self):
        self.closed = False
        return self

    def __exit__(self, *_):
        self.closed = True

    @contextmanager
    def cursor(self, **_):
        filas = []

        def ejecutar(sql, params=()):
            nonlocal filas
            if "pg_try_advisory_lock" in sql:
                assert params == (exp.CLAVE_BLOQUEO,)
                self.bloqueado = not self.ocupado
                self.eventos.append("bloqueo")
                filas = [(self.bloqueado,)]
            elif "pg_advisory_unlock" in sql:
                assert params == (exp.CLAVE_BLOQUEO,) and self.bloqueado
                self.bloqueado = False
                self.eventos.append("liberado")
                filas = [(True,)]
            elif "FROM preguntas AS p" in sql:
                assert self.bloqueado
                filas = self.preguntas
            elif "GROUP BY estrategia_chunking" in sql:
                filas = self.fragmentos
            elif "current_database()" in sql:
                filas = [{"nombre": "neondb", "esquema": "public", "postgresql": "180007", "pgvector": "0.8.6"}]
            elif "FROM consultas AS c" in sql:
                filas = [dict(fila) for fila in self.consultas]
            else:
                raise AssertionError(sql)

        yield SimpleNamespace(execute=ejecutar, fetchone=lambda: filas[0], fetchall=lambda: filas)

    def commit(self):
        self.eventos.append(("commit", self.bloqueado))

    def rollback(self):
        self.eventos.append(("rollback", self.bloqueado))

    def crear_consulta(self, pid, est, *, top_k=5, top_k_img=0, filtrar_expediente=True, modelo_llm=exp.MODELO_LLM_DEFAULT,
                       fid=FID):
        assert self.bloqueado or self.closed
        fila = {
            "consulta_id": UUID(int=100 + len(self.consultas)), "pregunta_id": pid, "estrategia_chunking": est,
            "fecha_hora": FECHA, "expediente_id": EXPEDIENTE if filtrar_expediente else None, "funcionario_id": fid,
            "modelo_llm": modelo_llm, "tiene_respuesta": True, "chunks_recuperados": min(2, top_k),
            "imagenes_recuperadas": top_k_img, "evaluacion_id": None, "fecha_evaluacion": None,
            "modelo_evaluador": None, **dict.fromkeys(exp.METRICAS_OBLIGATORIAS),
        }
        self.consultas.append(fila)
        return fila


class ExperimentoSimulado(unittest.TestCase):
    def setUp(self):
        padre = Path(tempfile.gettempdir()).resolve()
        self.raiz = padre / f"pruebas-experimento-{uuid4().hex}"
        self.raiz.mkdir()

        def limpiar():
            self.assertEqual(self.raiz.resolve(), self.raiz)
            shutil.rmtree(self.raiz)

        self.addCleanup(limpiar)
        self.conn = ConexionSimulada()
        self.groq = self.enterContext(patch.object(exp, "Groq"))
        self.enterContext(patch.object(exp, "get_groq_api_key", return_value="clave-simulada"))
        self.enterContext(patch.object(exp, "get_connection", return_value=self.conn))
        self.enterContext(patch.object(psycopg, "connect", side_effect=AssertionError("Conexión real")))
        self.generar = self.enterContext(patch.object(exp, "ejecutar_consulta_rag", side_effect=self._generar))
        wrapper = SimpleNamespace(langchain_llm=SimpleNamespace(reasoning_effort="low"))
        self.bundle = self.enterContext(patch.object(exp, "crear_evaluador_ragas", return_value=(wrapper, Mock())))
        self.embeddings = {
            "modelo": modelos.MODELO_EMBEDDING_TEXTO, "revision": modelos.REVISION_TEXTO,
            "sha256": modelos.SHA256_TEXTO, "dimension": modelos.DIM_EMBEDDING_TEXTO,
            "normalizacion": "l2", "dispositivo": "cpu", "limite_tokens": 128,
        }
        self.enterContext(patch.object(exp, "configuracion_embeddings_ragas", return_value=self.embeddings))
        self.evaluar = self.enterContext(patch.object(exp, "evaluar_y_guardar_consulta", side_effect=self._evaluar))
        self.cargar = self.enterContext(patch.object(exp, "cargar_datos_consulta_para_evaluar", side_effect=self._cargar))
        self.stdout = self.enterContext(redirect_stdout(io.StringIO()))
        self.stderr = self.enterContext(redirect_stderr(io.StringIO()))
        self.razon = "length"
        self.tokens = 1024

    def correr(self, **opciones):
        parametros = {"delay": 0, "limit": 1, "funcionario_id": FID, "reports_dir": self.raiz, **opciones}
        return exp.correr_experimento(**parametros)

    def _generar(self, conn, pid, fid, est, **opciones):
        self.assertEqual((opciones["temperature"], opciones["max_completion_tokens"], opciones["reasoning_effort"]),
                         (0.0, 1024, "low"))
        self.assertIs(conn, self.conn)
        self.assertTrue((self.raiz / exp.MANIFIESTO).exists())
        fila = conn.crear_consulta(pid, est, fid=fid, **{
            k: opciones[k] for k in ("top_k", "top_k_img", "filtrar_expediente", "modelo_llm")
        })
        conn.commit()
        cid = str(fila["consulta_id"])
        return {"consulta_id": cid, "texto_pregunta": "Pregunta", "respuesta_generada": "Respuesta",
                "ground_truth": "Referencia", "contexts": ["Uno", "Dos"], "imagenes": [],
                "tiempo_recuperacion_ms": 1.25, "tiempo_generacion_ms": 92.5, "finish_reason": self.razon,
                "usage": {"prompt_tokens": 73, "completion_tokens": self.tokens, "total_tokens": None}}

    def _cargar(self, conn, cid):
        fila = next(f for f in conn.consultas if str(f["consulta_id"]) == cid)
        return {"consulta_id": str(fila["consulta_id"]), "question": "Pregunta", "answer": "Respuesta",
                "contexts": ["Uno", "Dos"], "ground_truth": "Referencia"}

    def _evaluar(self, conn, cid, *, modelo_eval=exp.MODELO_EVAL_DEFAULT, puntajes=PUNTAJES, **_):
        fila = next(f for f in conn.consultas if str(f["consulta_id"]) == cid)
        fecha = (fila["fecha_evaluacion"] or FECHA).replace(second=int(fila["fecha_evaluacion"] is not None))
        eid = UUID(int=fila["consulta_id"].int + 1000)
        fila.update(evaluacion_id=eid, fecha_evaluacion=fecha, modelo_evaluador=modelo_eval, **puntajes)
        conn.commit()
        return {"evaluacion_id": str(eid), "fecha_evaluacion": fecha.isoformat(), **puntajes}

    def _leer_lineas(self, nombre=exp.TELEMETRIA):
        return [json.loads(fila) for fila in (self.raiz / nombre).read_text(encoding="utf-8").splitlines()]

    def test_fallo_ragas_deja_telemetria_y_reanuda_sin_generar(self):
        def falla(*_args, **_kwargs):
            fila, = self._leer_lineas()
            self.assertEqual((fila["finish_reason"], fila["tiempo_recuperacion_ms"], fila["tiempo_generacion_ms"]),
                             ("length", 1.25, 92.5))
            self.assertEqual(fila["usage"]["completion_tokens"], 1024)
            raise RuntimeError("postgresql://user:secret@neon.invalid/; groq-gsk_secreta")

        self.evaluar.side_effect = falla
        anterior = self.correr()
        self.assertEqual((anterior["estado"], anterior["completas"], anterior["errores"]), ("con_errores", 0, 1))
        self.assertEqual(anterior["progreso_bd"][0]["pendientes_evaluacion"], 1)
        self.assertEqual(anterior["progreso_bd"][0]["truncadas"], 1)
        self.assertNotIn("secret", self.stderr.getvalue())
        self.assertNotIn("secret", (self.raiz / exp.ERRORES).read_text(encoding="utf-8"))
        cid = self._leer_lineas()[0]["consulta_id"]
        self.evaluar.side_effect = self._evaluar
        self.groq.reset_mock()
        resumen = self.correr(delay=0.1)
        self.generar.assert_called_once()
        self.groq.assert_not_called()
        self.cargar.assert_called_once_with(self.conn, cid)
        self.assertEqual((resumen["estado"], resumen["completas"], resumen["total_objetivo"]), ("parcial", 1, 60))
        fila, = self._leer_lineas()
        self.assertEqual((fila["consulta_id"], fila["tiempo_recuperacion_ms"], fila["tiempo_generacion_ms"]),
                         (cid, 1.25, 92.5))
        self.assertEqual(fila["usage"], {"prompt_tokens": 73, "completion_tokens": 1024, "total_tokens": None})
        self.assertEqual({m: fila[m] for m in PUNTAJES}, PUNTAJES)
        self.assertIn(("commit", True), self.conn.eventos)
        self.assertEqual(self.conn.eventos.count("liberado"), 2)

    def test_reintenta_nulos_e_invalidos_y_omite_puntajes_bajos_validos(self):
        self.evaluar.side_effect = lambda *a, **kw: self._evaluar(
            *a, **kw, puntajes={**PUNTAJES, "faithfulness": None, "answer_relevancy": float("nan")},
        )
        primero = self.correr()
        avance = primero["progreso_bd"][0]
        self.assertEqual((avance["metricas_nulas"]["faithfulness"], avance["metricas_invalidas"]["answer_relevancy"]), (1, 1))
        self.assertIsNone(self._leer_lineas()[0]["faithfulness"])
        cid = self._leer_lineas()[0]["consulta_id"]
        self.evaluar.side_effect = self._evaluar
        self.correr(reintentar_nulos=False)
        self.assertEqual(self._leer_lineas()[0]["faithfulness"], 0.0)
        self.assertEqual(self._leer_lineas()[0]["fecha_evaluacion"], FECHA.replace(second=1).isoformat())
        self.assertEqual({str(l.args[1]) for l in self.evaluar.call_args_list}, {cid})
        self.correr()
        self.assertNotEqual(self.evaluar.call_args.args[1], cid)
        self.assertEqual(self.generar.call_count, 2)

    def test_distingue_limit_cero_estrategia_parcial_y_completitud_global(self):
        self.assertEqual(self.correr(limit=0)["estado"], "parcial")
        self.generar.assert_not_called()
        for est in exp.ESTRATEGIAS_VALIDAS:
            for pregunta in self.conn.preguntas:
                fila = self.conn.crear_consulta(pregunta["pregunta_id"], est)
                self._evaluar(self.conn, str(fila["consulta_id"]))
        self.conn.consultas[-1]["context_recall"] = None
        parcial = self.correr(estrategias=("fixed_size",))
        self.assertEqual((parcial["estado"], parcial["completas"], parcial["ejecutadas"]), ("parcial", 59, 0))
        final = self.correr(estrategias=("semantic",))
        self.assertEqual((final["estado"], final["completas"], final["ejecutadas"]), ("completo", 60, 1))
        self.assertTrue(final["completo"])
        self.generar.assert_not_called()

    def test_rechaza_duplicados_antes_de_cualquier_ejecucion(self):
        self.correr(limit=0)
        pid = self.conn.preguntas[0]["pregunta_id"]
        for _ in range(2):
            self.conn.crear_consulta(pid, "fixed_size")
        resumen = self.correr()
        self.assertEqual(resumen["estado"], "bloqueado")
        unico, = resumen["pares_duplicados"]
        self.assertEqual((unico["pregunta_id"], len(unico["consultas"])), (str(pid), 2))
        self.generar.assert_not_called()
        self.evaluar.assert_not_called()

    def test_manifiesto_previo_versiones_identidad_configuracion_y_huella(self):
        self.correr(limit=0)
        ruta = self.raiz / exp.MANIFIESTO
        original = ruta.read_bytes()
        manifiesto = json.loads(original)
        config = manifiesto["configuracion"]
        self.assertEqual(len(config["preguntas"]["ids"]), 20)
        self.assertEqual(config["estrategias"]["semantic"]["cantidad_fragmentos"], 1147)
        self.assertEqual(config["base_datos"]["host"], self.conn.info.host)
        self.assertEqual(set(config["base_datos"]), {"nombre", "esquema", "postgresql", "pgvector", "host", "puerto"})
        self.assertEqual(config["embeddings_evaluador"]["sha256"], modelos.SHA256_TEXTO)
        self.assertEqual(len(config["codigo_sha256"]), 64)
        self.assertEqual((config["max_completion_tokens"], config["reasoning_effort_generador"], config["temperatura"]),
                         (1024, "low", 0.0))
        self.correr(limit=0, delay=2, estrategias=("semantic",))
        for kwargs in ({"top_k": 3}, {"modelo_llm": "otro"}, {"modelo_eval": "otro"}, {"filtrar_expediente": False},
                       {"incluir_opcionales": True}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(exp.ErrorExperimento, "Configuración incompatible"):
                self.correr(**kwargs)
        with patch.object(exp, "_versiones", return_value={"ragas": "otra"}), self.assertRaisesRegex(
            exp.ErrorExperimento, "dependencias",
        ):
            self.correr()
        self.conn.preguntas[0]["ground_truth"] = "Referencia editada"
        with self.assertRaisesRegex(exp.ErrorExperimento, "preguntas"):
            self.correr()
        self.assertEqual(ruta.read_bytes(), original)
        self.generar.assert_not_called()

    def test_rechaza_modelos_en_bd_y_reanudacion_sin_manifiesto(self):
        self.correr()
        consulta = self.conn.consultas[0]
        with patch.dict(consulta, {"modelo_llm": "otro"}), self.assertRaisesRegex(exp.ErrorExperimento, "incompatibles"):
            self.correr()
        with patch.dict(consulta, {"modelo_evaluador": "otro"}), self.assertRaisesRegex(exp.ErrorExperimento, "evaluador"):
            self.correr()
        (self.raiz / exp.MANIFIESTO).unlink()
        with self.assertRaisesRegex(exp.ErrorExperimento, "Restaura el manifiesto"):
            self.correr()
        self.generar.assert_called_once()
        self.evaluar.assert_called_once()

    def test_ctrl_c_despues_del_commit_sin_telemetria_reutiliza_consulta(self):
        def interrumpir(*a, **kw):
            self._generar(*a, **kw)
            raise KeyboardInterrupt

        self.generar.side_effect = interrumpir
        resumen = self.correr()
        self.assertEqual(resumen["estado"], "interrumpido")
        self.assertEqual(self.conn.eventos.count("liberado"), 1)
        self.evaluar.assert_not_called()
        fila, = self._leer_lineas()
        for clave in ("tiempo_recuperacion_ms", "tiempo_generacion_ms", "usage", "finish_reason", "truncada"):
            self.assertIsNone(fila[clave])
        self.correr()
        cid = fila["consulta_id"]
        self.assertEqual(self.evaluar.call_args.args[1], cid)
        self.generar.assert_called_once()
        fila, = self._leer_lineas()
        self.assertIsNone(fila["usage"])
        self.assertIsNone(fila["tiempo_generacion_ms"])

    def test_eval_confirmada_antes_de_interrupcion_prevalece_sobre_jsonl(self):
        def interrumpir(*a, **kw):
            self._evaluar(*a, **kw)
            raise KeyboardInterrupt

        self.evaluar.side_effect = interrumpir
        self.correr()
        fila, = self._leer_lineas()
        self.assertEqual(fila["faithfulness"], 0.0)
        self.assertEqual(fila["finish_reason"], "length")
        self.assertEqual(fila["fecha_evaluacion"], FECHA.isoformat())
        self.correr(limit=0)
        self.evaluar.assert_called_once()

    def test_telemetria_compatible_con_reporte_y_reconcilia_duplicados_locales(self):
        self.razon = "stop"
        self.correr()
        fila, = self._leer_lineas()
        self.assertTrue(fila["truncada"])
        self.assertEqual(fila["embeddings_evaluador"], self.embeddings)
        ruta = self.raiz / exp.TELEMETRIA
        with ruta.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({**fila, "tiempo_recuperacion_ms": None, "tiempo_generacion_ms": None,
                                 "usage": {"completion_tokens": None, "total_tokens": 1097}}) + "\n")
        self.correr(limit=0)
        fila, = self._leer_lineas()
        self.assertEqual(fila["usage"], {"prompt_tokens": 73, "completion_tokens": 1024, "total_tokens": 1097})
        df = pd.DataFrame([{m: fila[m] for m in PUNTAJES} | {
            "estrategia_chunking": "fixed_size", "similitud_promedio": 0.8,
            "modelo_llm": fila["modelo_llm"], "modelo_evaluador": fila["modelo_evaluador"],
        }])
        reporte = construir_markdown(df, pd.DataFrame(), pd.DataFrame(), self.raiz)
        self.assertIn("| `fixed_size` | 1.2 | 92.5 |", reporte)

    def test_bloqueo_no_es_transaccional_y_rechaza_pooler(self):
        self.conn.ocupado = True
        with self.assertRaisesRegex(exp.ErrorExperimento, "en ejecución"):
            self.correr()
        self.assertNotIn("liberado", self.conn.eventos)
        self.conn.ocupado = False
        self.conn.info.host = "ep-entrega2-pooler.region.aws.neon.tech"
        with self.assertRaisesRegex(exp.ErrorExperimento, "endpoint directo"):
            self.correr()
        self.assertFalse((self.raiz / exp.MANIFIESTO).exists())
        self.generar.assert_not_called()

    def test_cliente_fija_presupuesto_y_falla_sin_reintento_ante_truncamiento_vacio(self):
        crear = self.groq.return_value.chat.completions.create
        crear.return_value = SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="length", message=SimpleNamespace(content=""),
        )])
        cliente = exp._cliente_generador(exp.MODELO_LLM_DEFAULT)
        with self.assertRaises(exp.GeneracionTruncada):
            cliente.chat.completions.create(max_completion_tokens=1024, reasoning_effort="low")
        with self.assertRaises(exp.ErrorExperimento):
            cliente.chat.completions.create(max_completion_tokens=2048, reasoning_effort="low")
        with self.assertRaises(exp.ErrorExperimento):
            cliente.chat.completions.create(max_completion_tokens=1024)
        crear.assert_called_once_with(max_completion_tokens=1024, reasoning_effort="low")


if __name__ == "__main__":
    unittest.main()
