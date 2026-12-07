import asyncio
import os
import socket
import subprocess
import sys
import unittest
import warnings
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock, call, patch
from uuid import UUID

import numpy as np
import pandas as pd
import psycopg

from src import modelos
from src.evaluacion import evaluar_ragas as evaluador


class EvaluadorRagasSimulado(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"RAGAS_DO_NOT_TRACK": "true"}))
        self.enterContext(patch.object(evaluador, "get_groq_api_key", return_value="clave-simulada"))
        self.enterContext(patch.object(psycopg, "connect", side_effect=AssertionError("Conexión SQL")))
        self.enterContext(patch.object(socket, "getaddrinfo", side_effect=AssertionError("Consulta DNS")))
        conectar = socket.socket.connect

        def conectar_local(sock, direccion):
            # El bucle de asyncio usa un par de sockets locales en Windows.
            if not isinstance(direccion, tuple) or direccion[0] not in {"127.0.0.1", "::1"}:
                raise AssertionError("Conexión externa")
            return conectar(sock, direccion)

        self.enterContext(patch.object(socket.socket, "connect", conectar_local))
        self.enterContext(patch.object(socket.socket, "connect_ex", side_effect=AssertionError("Conexión externa")))
        self.enterContext(warnings.catch_warnings())
        warnings.filterwarnings("ignore", category=DeprecationWarning, message="Langchain.*Wrapper is deprecated")

        self.minilm = Mock(max_seq_length=128)
        self.minilm.get_sentence_embedding_dimension.return_value = modelos.DIM_EMBEDDING_TEXTO
        self.minilm.encode.side_effect = self._codificar
        self.cargado = modelos.ModeloCargado(self.minilm, modelos.REVISION_TEXTO, modelos.SHA256_TEXTO)
        self.muestra = {
            "question": "¿Qué consta en el acta?",
            "answer": "Consta el\nregistro.",
            "contexts": ["acta\noriginal", "anexo"],
            "ground_truth": "El registro.",
        }

    @staticmethod
    def _codificar(textos, *, normalize_embeddings, show_progress_bar):
        matriz = np.zeros((len(textos), modelos.DIM_EMBEDDING_TEXTO), dtype=np.float32)
        matriz[:, :2] = (3.0, 4.0)
        return matriz / 5 if normalize_embeddings else matriz

    def test_reutiliza_minilm_para_documentos_y_consultas_sin_dividir_textos(self):
        from langchain_core.embeddings import Embeddings

        with patch.object(modelos, "cargar_minilm", return_value=self.cargado) as cargar:
            bundle = evaluador.crear_evaluador_ragas(modelo_embeddings=modelos.MODELO_EMBEDDING_TEXTO)
        cargar.assert_called_once_with(dispositivo="cpu")
        wrapper = bundle[1]
        self.assertIsInstance(wrapper.embeddings, Embeddings)
        texto_largo = "palabra " * 512
        documentos = wrapper.embed_documents(["acta\noriginal", texto_largo])
        self.minilm.encode.assert_called_once_with(
            ["acta original", texto_largo], normalize_embeddings=True, show_progress_bar=False,
        )
        self.assertEqual(wrapper.embed_query("acta\noriginal"), documentos[0])
        self.assertEqual(wrapper.embed_documents([]), [])
        self.assertEqual(np.shape(documentos), (2, 384))
        np.testing.assert_allclose(np.linalg.norm(documentos, axis=1), [1.0, 1.0])
        self.assertIsInstance(documentos[0][0], float)

        async def codificar():
            return await wrapper.aembed_query("acta original"), await wrapper.aembed_documents([texto_largo])

        self.assertEqual(asyncio.run(codificar()), (documentos[0], [documentos[1]]))
        self.assertEqual(evaluador.configuracion_embeddings_ragas(bundle), {
            "modelo": modelos.MODELO_EMBEDDING_TEXTO,
            "revision": modelos.REVISION_TEXTO,
            "sha256": modelos.SHA256_TEXTO,
            "dimension": 384,
            "normalizacion": "l2",
            "dispositivo": "cpu",
            "limite_tokens": 128,
        })

    def test_el_evaluador_exige_snapshot_y_hash_validos_antes_de_abrir_los_pesos(self):
        import huggingface_hub
        import sentence_transformers

        modelos._cargar_minilm.cache_clear()
        self.addCleanup(modelos._cargar_minilm.cache_clear)
        snapshots = Path("cache") / "snapshots"
        valido = snapshots / modelos.REVISION_TEXTO
        with (
            patch.object(huggingface_hub, "snapshot_download", side_effect=[snapshots / "otro", valido, valido]) as descargar,
            patch.object(modelos, "_sha256_archivo", side_effect=["0" * 64, modelos.SHA256_TEXTO]) as sha256,
            patch.object(sentence_transformers, "SentenceTransformer", return_value=self.minilm) as abrir,
        ):
            with self.assertRaisesRegex(modelos.ErrorModelo, "revisión"):
                evaluador.crear_evaluador_ragas()
            sha256.assert_not_called()
            with self.assertRaisesRegex(modelos.ErrorModelo, "SHA-256"):
                evaluador.crear_evaluador_ragas()
            abrir.assert_not_called()
            _, wrapper = evaluador.crear_evaluador_ragas()
            wrapper.embed_query("acta")

        self.assertEqual(descargar.call_count, 3)
        for llamada in descargar.call_args_list:
            self.assertEqual(llamada.args, (modelos.MODELO_EMBEDDING_TEXTO,))
            self.assertEqual(llamada.kwargs["revision"], modelos.REVISION_TEXTO)
        sha256.assert_called_with(valido / "model.safetensors")
        abrir.assert_called_once_with(
            str(valido), device="cpu", local_files_only=True, model_kwargs={"use_safetensors": True},
        )
        self.minilm.encode.assert_called_once_with(["acta"], normalize_embeddings=True, show_progress_bar=False)

    def test_rechaza_el_modelo_alternativo_y_el_bundle_con_embeddings_ajenos(self):
        from ragas.embeddings import LangchainEmbeddingsWrapper

        with patch.object(modelos, "cargar_minilm") as cargar:
            with self.assertRaisesRegex(modelos.ErrorModelo, "modelo verificado"):
                evaluador.crear_evaluador_ragas(modelo_embeddings="otro/modelo")
            for embeddings in (object(), LangchainEmbeddingsWrapper(Mock())):
                with self.subTest(embeddings=type(embeddings).__name__):
                    with self.assertRaisesRegex(modelos.ErrorModelo, "evaluator_bundle"):
                        evaluador.evaluar_muestras_ragas([self.muestra], evaluator_bundle=(Mock(), embeddings))
            cargar.assert_not_called()

    def test_reutiliza_el_bundle_y_preserva_metricas_y_sanitizacion(self):
        import ragas

        with patch.object(modelos, "cargar_minilm", return_value=self.cargado) as cargar:
            bundle = evaluador.crear_evaluador_ragas()
            resultado = Mock()
            resultado.to_pandas.return_value = pd.DataFrame([{
                "faithfulness": np.nan,
                "response_relevancy": "1.01",
                "llm_context_recall": -0.1,
                "llm_context_precision_with_reference": "inválido",
                "answer_correctness": np.inf,
            }])
            with patch.object(ragas, "evaluate", return_value=resultado) as evaluar:
                principales = evaluador.evaluar_muestras_ragas([self.muestra], evaluator_bundle=bundle)
                opcionales = evaluador.evaluar_muestras_ragas(
                    [self.muestra], evaluator_bundle=bundle, incluir_opcionales=True,
                )

        cargar.assert_called_once_with(dispositivo="cpu")
        esperados = {"faithfulness": None, "answer_relevancy": 1.0, "context_recall": 0.0}
        self.assertEqual(principales, [esperados])
        self.assertEqual(opcionales, [{**esperados, "context_precision": None, "answer_correctness": None}])
        self.assertEqual(evaluar.call_count, 2)
        primera, segunda = [llamada.kwargs for llamada in evaluar.call_args_list]
        self.assertEqual([metrica.name for metrica in primera["metrics"]], list(evaluador.METRICAS_OBLIGATORIAS))
        self.assertEqual(primera["metrics"][1].strictness, 1)
        self.assertEqual(len(segunda["metrics"]), 5)
        for llamada in (primera, segunda):
            self.assertIs(llamada["embeddings"], bundle[1])
            self.assertIs(llamada["llm"], bundle[0])
            muestra = llamada["dataset"].samples[0]
            self.assertEqual(muestra.retrieved_contexts, self.muestra["contexts"])
            self.assertEqual(muestra.response, self.muestra["answer"])

    def test_ragas_calcula_relevancia_con_la_instancia_verificada(self):
        from ragas.metrics import Faithfulness, LLMContextRecall
        from ragas.metrics._answer_relevance import ResponseRelevanceOutput, ResponseRelevancePrompt

        generada = ResponseRelevanceOutput(question="¿Qué se registró?", noncommittal=0)
        with (
            patch.object(modelos, "cargar_minilm", return_value=self.cargado) as cargar,
            patch.object(Faithfulness, "_single_turn_ascore", AsyncMock(return_value=0.6)),
            patch.object(LLMContextRecall, "_single_turn_ascore", AsyncMock(return_value=0.7)),
            patch.object(ResponseRelevancePrompt, "generate_multiple", AsyncMock(return_value=[generada])),
        ):
            puntajes = evaluador.evaluar_muestras_ragas([self.muestra])

        cargar.assert_called_once_with(dispositivo="cpu")
        self.assertEqual(puntajes, [{"faithfulness": 0.6, "answer_relevancy": 1.0, "context_recall": 0.7}])
        self.assertEqual(self.minilm.encode.call_args_list, [
            call([self.muestra["question"]], normalize_embeddings=True, show_progress_bar=False),
            call([generada.question], normalize_embeddings=True, show_progress_bar=False),
        ])

    def test_experimento_registra_la_configuracion_del_bundle_reutilizado(self):
        from src.evaluacion import correr_experimento as experimento

        pid, cid = UUID(int=1), UUID(int=2)
        conn = MagicMock()
        fecha = datetime.now(timezone.utc)
        pregunta = {"pregunta_id": pid, "codigo_radicado": "EXP-001", "expediente_id": pid}
        consulta = {
            "pregunta_id": pid, "consulta_id": cid, "fecha_hora": fecha, "expediente_id": pid,
            "estrategia_chunking": "fixed_size", "funcionario_id": pid, "modelo_llm": experimento.MODELO_LLM_DEFAULT,
            "tiene_respuesta": True, "chunks_recuperados": 2, "imagenes_recuperadas": 0,
            "evaluacion_id": None, "fecha_evaluacion": None, "modelo_evaluador": None,
            **dict.fromkeys(evaluador.METRICAS_OBLIGATORIAS),
        }
        resultado = {"evaluacion_id": str(UUID(int=3)), "fecha_evaluacion": fecha.isoformat(),
                     **dict.fromkeys(evaluador.METRICAS_OBLIGATORIAS, 0.5)}
        final = {**consulta, **resultado, "fecha_evaluacion": fecha, "modelo_evaluador": experimento.MODELO_EVAL_DEFAULT}
        with (
            patch.object(modelos, "cargar_minilm", return_value=self.cargado) as cargar,
            patch.multiple(
                experimento,
                get_connection=MagicMock(**{"return_value.__enter__.return_value": conn}),
                _bloquear_experimento=Mock(side_effect=lambda _: nullcontext()),
                _verificar_prerequisitos=Mock(return_value=([pregunta], {})),
                _estado_pares_existentes=Mock(side_effect=([consulta], [final])),
                _manifiesto=Mock(return_value="huella-de-prueba"),
                _leer_telemetria=Mock(return_value={}),
                cargar_datos_consulta_para_evaluar=Mock(return_value={**self.muestra, "consulta_id": str(cid)}),
            ),
            patch.object(experimento, "evaluar_y_guardar_consulta", return_value=resultado) as evaluar,
            patch.object(experimento, "_registrar_telemetria") as registrar,
            patch("builtins.print"),
        ):
            resumen = experimento.correr_experimento(estrategias=("fixed_size",), funcionario_id=pid, delay=0)
            registro = registrar.call_args.args[1][str(cid)]

        cargar.assert_called_once_with(dispositivo="cpu")
        self.assertEqual(resumen["ejecutadas"], 1)
        evaluar.assert_called_once()
        self.assertEqual(registro["consulta_id"], str(cid))
        bundle = evaluar.call_args.kwargs["evaluator_bundle"]
        self.assertEqual(registro["embeddings_evaluador"], evaluador.configuracion_embeddings_ragas(bundle))

    def test_importar_el_evaluador_no_abre_red_ni_carga_dependencias_de_modelos(self):
        script = """
import sys
from pathlib import Path

def vigilar(evento, args):
    if evento.startswith('socket.') or (evento == 'open' and Path(str(args[0])).name == '.env'):
        raise AssertionError(evento)

sys.addaudithook(vigilar)
from src.evaluacion import evaluar_ragas
assert not {
    'ragas', 'langchain_core', 'langchain_groq', 'langchain_huggingface',
    'huggingface_hub', 'sentence_transformers', 'torch',
} & sys.modules.keys()
"""
        proceso = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(proceso.returncode, 0, proceso.stderr)


if __name__ == "__main__":
    unittest.main()
