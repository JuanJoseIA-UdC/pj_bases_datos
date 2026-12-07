"""Pruebas locales de embeddings desde la raíz del repositorio.

Simuladas: python -m unittest discover -s tests -p test_embeddings.py -k Simuladas -v
Integración: activar EMBEDDINGS_REAL=1 y ejecutar el mismo comando con -k Integracion.
"""

import json
import os
import re
import subprocess
import sys
import unittest
import warnings
from importlib.metadata import version
from pathlib import Path
from tempfile import gettempdir
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch
from PIL import Image

from src import modelos
from src.ingesta import embeddings
from src.ingesta.chunking import aplicar_chunking
from src.rag.db import DIM_EMBEDDING_CLIP, DIM_EMBEDDING_TEXTO, ESTRATEGIAS_VALIDAS
from src.rag.vectorizar_preguntas import cargar_modelo_texto, codificar_texto_clip, codificar_texto_minilm

RAIZ = Path(__file__).resolve().parents[1]


class TokenizadorMiniLMSimulado:
    def __call__(self, texto, *, add_special_tokens, truncation, verbose):
        assert not truncation
        ids = texto.split()
        return {"input_ids": [101, *ids, 102] if add_special_tokens else ids}


class MiniLMSimulado:
    device = torch.device("cpu")

    def __init__(self, max_seq_length=128, salida=None):
        self.tokenizer = TokenizadorMiniLMSimulado()
        self.max_seq_length = max_seq_length
        self.salida = salida
        self.llamadas = []

    def encode(
        self, textos, *, batch_size=32, device="cpu", prompt, normalize_embeddings,
        convert_to_numpy, show_progress_bar,
    ):
        assert prompt == "" and normalize_embeddings and convert_to_numpy and not show_progress_bar
        individual = isinstance(textos, str)
        if individual:
            textos = [textos]
        self.llamadas.append((list(textos), batch_size, device))
        if self.salida is not None:
            return self.salida
        vectores = np.zeros((len(textos), DIM_EMBEDDING_TEXTO), dtype=np.float64)
        for vector, texto in zip(vectores, textos):
            vector[sum(map(ord, texto)) % DIM_EMBEDDING_TEXTO] = 1
        return vectores[0] if individual else vectores


class TokenizadorCLIPSimulado:
    sot_token_id = 91
    eot_token_id = 92

    def __init__(self, context_length=77):
        self.context_length = context_length
        self.llamadas = []

    def encode(self, texto):
        return [len(palabra) for palabra in texto.split()]

    def __call__(self, textos, *, context_length):
        self.llamadas.append((textos, context_length))
        tokens = torch.zeros((len(textos), context_length), dtype=torch.long)
        for fila, texto in zip(tokens, textos):
            ids = [91, *self.encode(texto), 92]
            fila[:len(ids)] = torch.tensor(ids)
        return tokens


class CLIPSimulado(torch.nn.Module):
    def __init__(self, context_length=77, salida=None):
        super().__init__()
        self.context_length = context_length
        self.salida = salida
        self.lotes_imagen = []
        self.lotes_texto = []

    def encode_image(self, imagenes):
        self.lotes_imagen.append(imagenes.clone())
        return self._codificar(imagenes)

    def encode_text(self, tokens):
        self.lotes_texto.append(tokens.clone())
        return self._codificar(tokens)

    def _codificar(self, entradas):
        assert not self.training and not torch.is_grad_enabled()
        assert entradas.device.type == "cpu"
        if self.salida is not None:
            return self.salida
        vectores = torch.zeros((len(entradas), DIM_EMBEDDING_CLIP), dtype=torch.float64)
        vectores[:, :3] = entradas[:, :3]
        return vectores


def preprocesar_pixels(imagen):
    assert imagen.mode == "RGB"
    return torch.tensor(imagen.getpixel((0, 0)), dtype=torch.float32)


class ComprobarVectores:
    def verificar_vectores(self, vectores, forma):
        self.assertIsInstance(vectores, np.ndarray)
        self.assertEqual(vectores.shape, forma)
        self.assertEqual(vectores.dtype, np.float32)
        self.assertTrue(np.isfinite(vectores).all())
        np.testing.assert_allclose(np.linalg.norm(vectores, axis=-1), 1, atol=1e-5)


class PruebasSimuladas(ComprobarVectores, unittest.TestCase):
    def setUp(self):
        disponibilidad_cuda = patch.object(torch.cuda, "is_available", return_value=False)
        disponibilidad_cuda.start()
        self.addCleanup(disponibilidad_cuda.stop)
        self.minilm = MiniLMSimulado()
        self.clip = CLIPSimulado()
        self.tokenizador_clip = TokenizadorCLIPSimulado()
        self.directorio = Path(gettempdir()) / f"pruebas-embeddings-{uuid4().hex}"
        self.directorio.mkdir()
        self.addCleanup(self.directorio.rmdir)
        colores = [(30, 2, 1), (1, 25, 1), (1, 1, 40)]
        self.rutas = [self.crear_imagen(f"{indice}.png", color) for indice, color in enumerate(colores)]

    def ruta_temporal(self, nombre):
        ruta = self.directorio / nombre
        self.addCleanup(ruta.unlink, missing_ok=True)
        return ruta

    def crear_imagen(self, nombre, color):
        ruta = self.ruta_temporal(nombre)
        with Image.new("RGB", (3, 2), color) as imagen:
            imagen.save(ruta)
        return ruta

    def test_minilm_individual_lote_orden_y_tipo(self):
        textos = ["acta de inspección", " Evidencia digital ", "fotografía", "acta de inspección"]
        opciones = {"modelo": self.minilm, "tokenizador": self.minilm.tokenizer, "dispositivo": "cpu"}
        lote = embeddings.generar_embeddings_texto(iter(textos), batch_size=2, **opciones)
        self.assertEqual(self.minilm.llamadas, [(textos, 2, "cpu")])
        self.assertGreater(len({int(np.argmax(vector)) for vector in lote}), 1)
        self.verificar_vectores(lote, (4, 384))
        for indice, texto in enumerate(textos):
            vector = embeddings.generar_embedding_texto(texto, **opciones)
            self.verificar_vectores(vector, (384,))
            np.testing.assert_allclose(vector, lote[indice], atol=1e-6)

    def test_minilm_textos_invalidos_se_rechazan_antes_de_codificar(self):
        for incorrecto, error in [("", ValueError), (" \n\t", ValueError), (None, TypeError)]:
            with self.subTest(entrada=incorrecto), self.assertRaisesRegex(error, "índice 1"):
                embeddings.generar_embeddings_texto(["válido", incorrecto], modelo=self.minilm)
        self.assertEqual(self.minilm.llamadas, [])

    def test_minilm_acepta_120_y_rechaza_121_tokens(self):
        maximo = "acta " * 120
        embeddings.generar_embedding_texto(maximo, modelo=self.minilm)
        with self.assertRaisesRegex(ValueError, r"índice 1.*121 tokens de contenido.*120"):
            embeddings.generar_embeddings_texto([maximo, maximo + "acta"], modelo=self.minilm)
        self.assertEqual(len(self.minilm.llamadas), 1)

    def test_minilm_limite_total_incluye_especiales(self):
        modelo = MiniLMSimulado(max_seq_length=4)
        embeddings.generar_embedding_texto("acta forense", modelo=modelo)
        with self.assertRaisesRegex(ValueError, r"5 tokens con especiales.*MiniLM es 4"):
            embeddings.generar_embedding_texto("acta forense digital", modelo=modelo)
        self.assertEqual(len(modelo.llamadas), 1)

    def test_minilm_exige_el_tokenizador_de_encode(self):
        with self.assertRaisesRegex(ValueError, "tokenizador que MiniLM utiliza"):
            embeddings.generar_embedding_texto(
                "acta", modelo=self.minilm, tokenizador=TokenizadorMiniLMSimulado()
            )
        self.assertEqual(self.minilm.llamadas, [])

    def test_clip_visual_individual_lote_orden_y_tipo(self):
        opciones = {"modelo": self.clip, "preprocesador": preprocesar_pixels, "dispositivo": "cpu"}
        rutas = [self.rutas[2], self.rutas[0], self.rutas[1], self.rutas[2]]
        lote = embeddings.generar_embeddings_imagen(iter(rutas), batch_size=3, **opciones)
        self.verificar_vectores(lote, (4, 512))
        self.assertEqual([len(x) for x in self.clip.lotes_imagen], [3, 1])
        self.assertEqual(np.argmax(lote, axis=1).tolist(), [2, 0, 1, 2])
        for indice, ruta in enumerate(rutas):
            vector = embeddings.generar_embedding_imagen(ruta, **opciones)
            self.verificar_vectores(vector, (512,))
            np.testing.assert_allclose(vector, lote[indice], atol=1e-6)

    def test_clip_visual_usa_pixeles_y_no_ruta(self):
        opciones = {"modelo": self.clip, "preprocesador": preprocesar_pixels, "dispositivo": "cpu"}
        otra_ruta = self.ruta_temporal("nombre_alternativo.png")
        otra_ruta.write_bytes(self.rutas[0].read_bytes())
        original, copia = embeddings.generar_embeddings_imagen([self.rutas[0], otra_ruta], **opciones)
        np.testing.assert_array_equal(original, copia)

    def test_clip_visual_rgb_y_orientacion_exif(self):
        ruta = self.ruta_temporal("gris_orientada.png")
        with Image.new("L", (2, 3), 10) as imagen:
            imagen.putpixel((0, 0), 99)
            exif = imagen.getexif()
            exif[274] = 6
            imagen.save(ruta, exif=exif)

        def inspeccionar(imagen):
            self.assertEqual(imagen.size, (3, 2))
            self.assertEqual(imagen.getpixel((2, 0)), (99, 99, 99))
            return preprocesar_pixels(imagen)

        embeddings.generar_embedding_imagen(ruta, modelo=self.clip, preprocesador=inspeccionar)
        self.assertEqual(len(self.clip.lotes_imagen), 1)

    def test_clip_visual_archivo_inexistente(self):
        ruta = self.directorio / "ausente.jpg"
        with self.assertRaisesRegex(FileNotFoundError, "ausente.jpg"):
            embeddings.generar_embeddings_imagen(
                [self.rutas[0], ruta], batch_size=1, modelo=self.clip, preprocesador=preprocesar_pixels
            )
        self.assertEqual(self.clip.lotes_imagen, [])

    def test_clip_visual_archivo_corrupto(self):
        archivos = [("inválida.jpg", b"contenido invalido"), ("incompleta.png", self.rutas[0].read_bytes()[:40])]
        for nombre, contenido in archivos:
            ruta = self.ruta_temporal(nombre)
            ruta.write_bytes(contenido)
            with self.subTest(ruta=nombre), self.assertRaisesRegex(ValueError, re.escape(nombre)):
                embeddings.generar_embedding_imagen(ruta, modelo=self.clip, preprocesador=preprocesar_pixels)
        self.assertEqual(self.clip.lotes_imagen, [])

    def test_clip_visual_decodifica_antes_del_preprocesador(self):
        ruta = self.ruta_temporal("pixeles_incompletos.bmp")
        with Image.new("RGB", (40, 40)) as imagen:
            imagen.save(ruta)
        ruta.write_bytes(ruta.read_bytes()[:100])
        with Image.open(ruta) as encabezado:
            self.assertEqual(encabezado.size, (40, 40))

        def preprocesar(_imagen):
            self.fail("El decodificador aceptó una imagen con píxeles incompletos.")

        with self.assertRaisesRegex(ValueError, "pixeles_incompletos.bmp"):
            embeddings.generar_embedding_imagen(ruta, modelo=self.clip, preprocesador=preprocesar)

    def test_clip_textual_individual_dimension_y_tipo(self):
        texto = "Evidencia digital en español"
        vector = embeddings.generar_embedding_clip_texto(
            texto, modelo=self.clip, tokenizador=self.tokenizador_clip, dispositivo="cpu"
        )
        self.verificar_vectores(vector, (512,))
        self.assertEqual(self.tokenizador_clip.llamadas, [([texto], 77)])
        self.assertEqual(len(self.clip.lotes_texto), 1)

    def test_clip_textual_rechaza_vacio(self):
        with self.assertRaisesRegex(ValueError, "está vacío"):
            embeddings.generar_embedding_clip_texto(" \t", modelo=self.clip, tokenizador=self.tokenizador_clip)
        self.assertEqual(self.tokenizador_clip.llamadas, [])

    def test_clip_textual_limite_modelo_y_tokenizador(self):
        for contexto_modelo, contexto_tokenizador in [(5, 77), (77, 5)]:
            modelo = CLIPSimulado(context_length=contexto_modelo)
            tokenizador = TokenizadorCLIPSimulado(context_length=contexto_tokenizador)
            with self.subTest(modelo=contexto_modelo, tokenizador=contexto_tokenizador):
                with self.assertRaisesRegex(ValueError, r"6 tokens con especiales; el máximo es 5"):
                    embeddings.generar_embedding_clip_texto("a b c d", modelo=modelo, tokenizador=tokenizador)
                self.assertEqual(tokenizador.llamadas, [])
                self.assertEqual(modelo.lotes_texto, [])
                embeddings.generar_embedding_clip_texto("a b c", modelo=modelo, tokenizador=tokenizador)
                self.assertEqual(tokenizador.llamadas, [(["a b c"], contexto_modelo)])

    def test_clip_textual_rechaza_tokenizador_sin_longitud_cruda(self):
        with self.assertRaisesRegex(TypeError, r"encode\(\) sin truncamiento"):
            embeddings.generar_embedding_clip_texto("foto", modelo=self.clip, tokenizador=lambda x: x)
        self.assertEqual(self.clip.lotes_texto, [])

    def test_salidas_invalidas_en_las_tres_modalidades(self):
        for tipo, valor, mensaje in [
            ("nan", np.nan, "NaN o infinitos"),
            ("infinito", np.inf, "NaN o infinitos"),
            ("cero", 0.0, "norma cero"),
            ("forma", 1.0, "forma"),
        ]:
            for origen, dim in [("minilm", 384), ("texto_clip", 512), ("imagen", 512)]:
                salida = np.full((1, dim - (tipo == "forma")), valor, dtype=np.float64)
                with self.subTest(tipo=tipo, origen=origen), self.assertRaisesRegex(ValueError, mensaje):
                    if origen == "minilm":
                        embeddings.generar_embedding_texto("acta", modelo=MiniLMSimulado(salida=salida))
                    elif origen == "texto_clip":
                        embeddings.generar_embedding_clip_texto(
                            "acta", modelo=CLIPSimulado(salida=torch.from_numpy(salida)),
                            tokenizador=self.tokenizador_clip,
                        )
                    else:
                        embeddings.generar_embedding_imagen(
                            self.rutas[0], modelo=CLIPSimulado(salida=torch.from_numpy(salida)),
                            preprocesador=preprocesar_pixels,
                        )

    def test_minilm_detecta_falta_de_normalizacion(self):
        with self.assertRaisesRegex(ValueError, "norma L2 distinta de 1"):
            embeddings.generar_embedding_texto("acta", modelo=MiniLMSimulado(salida=np.ones((1, 384))))

    def test_lotes_vacios_sin_carga(self):
        with patch.object(embeddings, "_obtener_modelo_texto") as cargar_texto, patch.object(
            embeddings, "_obtener_modelo_clip"
        ) as cargar_clip:
            self.verificar_vectores(embeddings.generar_embeddings_texto(iter(())), (0, 384))
            self.verificar_vectores(embeddings.generar_embeddings_imagen([]), (0, 512))
            cargar_texto.assert_not_called()
            cargar_clip.assert_not_called()

    def test_batch_size_invalido(self):
        for tamano in (0, -2, True, 1.5, "8"):
            with self.subTest(batch_size=tamano):
                for generar in (embeddings.generar_embeddings_texto, embeddings.generar_embeddings_imagen):
                    with self.assertRaisesRegex(ValueError, "batch_size debe ser un entero positivo"):
                        generar([], batch_size=tamano)

    def test_cache_minilm_comparte_cargador_del_bloque_b(self):
        cargado = modelos.ModeloCargado(self.minilm, modelos.REVISION_TEXTO, modelos.SHA256_TEXTO)
        with patch.object(modelos, "cargar_minilm", return_value=cargado):
            embeddings.generar_embedding_texto("primero", dispositivo="cpu")
            codificado, _, _ = codificar_texto_minilm("primero")
            self.verificar_vectores(codificado, (DIM_EMBEDDING_TEXTO,))
        self.assertEqual(len(self.minilm.llamadas), 2)

    def test_cache_clip_comparte_checkpoint_y_preprocesador_de_evaluacion(self):
        import huggingface_hub
        import open_clip

        def preprocesador_entrenamiento(_imagen):
            self.fail("Se usó la transformación de entrenamiento.")

        ruta = Path("cache") / "snapshots" / modelos.REVISION_CLIP / modelos.ARCHIVO_CLIP
        for cargador in (modelos._cargar_openclip, modelos.tokenizador_clip):
            cargador.cache_clear()
            self.addCleanup(cargador.cache_clear)
        with patch.object(huggingface_hub, "hf_hub_download", return_value=str(ruta)), patch.object(
            open_clip, "get_pretrained_cfg", return_value={"hf_hub": modelos.REPO_CLIP + "/"},
        ), patch.object(
            modelos, "_sha256_archivo", return_value=modelos.SHA256_CLIP
        ), patch.object(
            open_clip, "create_model_and_transforms",
            return_value=(self.clip, preprocesador_entrenamiento, preprocesar_pixels),
        ) as cargar, patch.object(open_clip, "get_tokenizer", return_value=self.tokenizador_clip) as tokenizar:
            embeddings.generar_embedding_imagen(self.rutas[0], dispositivo="cpu")
            for _ in range(2):
                embeddings.generar_embedding_clip_texto("foto", dispositivo="cpu")
            embeddings.generar_embeddings_imagen(self.rutas, dispositivo=torch.device("cpu"))
            cargar.assert_called_once()
            self.assertEqual(cargar.call_args.args, ("ViT-B-32",))
            self.assertEqual(cargar.call_args.kwargs["pretrained"], str(ruta))
            self.assertTrue(cargar.call_args.kwargs["force_quick_gelu"])
            self.assertEqual(cargar.call_args.kwargs["device"], "cpu")
            tokenizar.assert_called_once_with("ViT-B-32")
        self.assertEqual(len(self.clip.lotes_imagen), 2)
        self.assertEqual(len(self.clip.lotes_texto), 2)

    def test_cache_clip_distingue_activacion_en_el_mismo_dispositivo(self):
        import huggingface_hub
        import open_clip

        def construir(_arch, **kwargs):
            return CLIPSimulado(), None, preprocesar_pixels

        ruta = Path("cache") / "snapshots" / modelos.REVISION_CLIP / modelos.ARCHIVO_CLIP
        cpu = torch.device("cpu")
        modelos._cargar_openclip.cache_clear()
        self.addCleanup(modelos._cargar_openclip.cache_clear)
        with patch.object(huggingface_hub, "hf_hub_download", return_value=str(ruta)), patch.object(
            open_clip, "get_pretrained_cfg", return_value={"hf_hub": modelos.REPO_CLIP + "/"},
        ), patch.object(
            modelos, "_sha256_archivo", return_value=modelos.SHA256_CLIP
        ), patch.object(open_clip, "create_model_and_transforms", side_effect=construir) as cargar:
            quickgelu, _ = embeddings._obtener_modelo_clip(cpu)
            with patch.object(modelos, "CLIP_QUICK_GELU", False):
                gelu, _ = embeddings._obtener_modelo_clip(cpu)
                self.assertIs(gelu, embeddings._obtener_modelo_clip(cpu)[0])
            self.assertIs(quickgelu, embeddings._obtener_modelo_clip(cpu)[0])
        self.assertIsNot(quickgelu, gelu)
        self.assertEqual([llamada.kwargs["force_quick_gelu"] for llamada in cargar.call_args_list], [True, False])

    def test_identificador_clip_exige_revision_completa(self):
        revision = "a6f597a30f7b82c51704746581f9a4e41421e878"
        prefijo = "open_clip:ViT-B-32:openai:quickgelu"
        self.assertEqual(embeddings.identificar_modelo_clip(revision), f"{prefijo}@{revision}")
        digest = f"sha256:{'a' * 64}"
        self.assertEqual(embeddings.identificar_modelo_clip(digest), f"{prefijo}@{digest}")
        for ambiguo in ("", "main", "openai", revision[:7], "sha256:123"):
            with self.subTest(revision=ambiguo), self.assertRaisesRegex(ValueError, "commit completo"):
                embeddings.identificar_modelo_clip(ambiguo)

    def test_revision_clip_se_obtiene_del_archivo_cargado(self):
        ruta = self.ruta_temporal("checkpoint.pt")
        ruta.write_bytes(b"abc")
        self.assertEqual(
            modelos._sha256_archivo(ruta),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        )
        revision = "a6f597a30f7b82c51704746581f9a4e41421e878"
        with patch.object(modelos, "_sha256_archivo", return_value=modelos.SHA256_CLIP):
            modelos._verificar_checkpoint(
                Path("snapshots") / revision / modelos.ARCHIVO_CLIP, revision, modelos.SHA256_CLIP, "CLIP",
            )

    def test_cache_por_dispositivo_y_seleccion_cuda_simulada(self):
        import huggingface_hub
        import open_clip
        import sentence_transformers

        ruta_texto = Path("cache") / "snapshots" / modelos.REVISION_TEXTO
        ruta_clip = Path("cache") / "snapshots" / modelos.REVISION_CLIP / modelos.ARCHIVO_CLIP
        self.minilm.get_sentence_embedding_dimension = lambda: DIM_EMBEDDING_TEXTO
        for cargador in (modelos._cargar_minilm, modelos._cargar_openclip):
            cargador.cache_clear()
            self.addCleanup(cargador.cache_clear)
        with patch.object(huggingface_hub, "snapshot_download", return_value=str(ruta_texto)), patch.object(
            huggingface_hub, "hf_hub_download", return_value=str(ruta_clip),
        ), patch.object(
            open_clip, "get_pretrained_cfg", return_value={"hf_hub": modelos.REPO_CLIP + "/"},
        ), patch.object(
            open_clip, "create_model_and_transforms", side_effect=lambda *_, **__: (
                CLIPSimulado(), None, preprocesar_pixels
            ),
        ), patch.object(torch.cuda, "is_available", return_value=True), patch.object(
            torch.cuda, "current_device", return_value=1
        ), patch.object(
            modelos, "_sha256_archivo", side_effect=lambda p: (
                modelos.SHA256_TEXTO if p.parent == ruta_texto else modelos.SHA256_CLIP
            ),
        ), patch.object(
            sentence_transformers, "SentenceTransformer", return_value=self.minilm
        ) as constructor_texto:
            cpu = embeddings._resolver_dispositivo("cpu")
            cuda = embeddings._resolver_dispositivo(None)
            self.assertEqual(cuda, torch.device("cuda:1"))
            self.assertEqual(cuda, embeddings._resolver_dispositivo("cuda"))
            self.assertIs(embeddings._obtener_modelo_texto(cpu), embeddings._obtener_modelo_texto(cpu))
            constructor_texto.assert_called_once_with(
                str(ruta_texto), device="cpu", local_files_only=True, model_kwargs={"use_safetensors": True},
            )
            clip_cpu, _ = embeddings._obtener_modelo_clip(cpu)
            clip_cuda, _ = embeddings._obtener_modelo_clip(cuda)
            self.assertIsNot(clip_cpu, clip_cuda)
            self.assertIs(clip_cuda, embeddings._obtener_modelo_clip(cuda)[0])

    def test_importacion_sin_modelos_ni_conexiones(self):
        codigo = """
import sys

def bloquear_red(evento, argumentos):
    if evento in {'socket.connect', 'socket.getaddrinfo'}:
        raise AssertionError(f'Acceso a red durante la importación: {evento}')

sys.addaudithook(bloquear_red)
from src.ingesta import embeddings
from src import modelos
assert not {'sentence_transformers', 'open_clip', 'torch'} & sys.modules.keys()
assert modelos._cargar_minilm.cache_info().currsize == modelos._cargar_openclip.cache_info().currsize == 0
assert modelos.tokenizador_clip.cache_info().currsize == 0
"""
        resultado = subprocess.run([sys.executable, "-c", codigo], cwd=RAIZ, capture_output=True, text=True)
        self.assertEqual(resultado.returncode, 0, resultado.stderr)


def registrar_integracion(nombre, dispositivo, dependencias, revision, segundos, detalle):
    versiones = {paquete: version(paquete) for paquete in ("torch", "numpy", *dependencias)}
    gpu = torch.cuda.get_device_name(dispositivo) if dispositivo.type == "cuda" else None
    print(f"\n{nombre} | dispositivo={dispositivo} | GPU={gpu} | Python={sys.version.split()[0]} "
          f"| versiones={versiones} | revisión={revision or 'no identificada'} "
          f"| tiempos_s={segundos} | {detalle}", flush=True)


@unittest.skipUnless(os.getenv("EMBEDDINGS_REAL") == "1", "Requiere EMBEDDINGS_REAL=1 y checkpoints reales")
class PruebasIntegracion(ComprobarVectores, unittest.TestCase):
    def test_minilm_tres_estrategias_y_bloque_b(self):
        inicio = perf_counter()
        modelo = cargar_modelo_texto()
        dispositivo = modelo.device
        carga = perf_counter() - inicio
        self.assertEqual(modelo.max_seq_length, 128)
        documentos = [RAIZ / "data" / parte / "documentos" / f"doc_{numero:02}.txt"
                      for parte, numeros in (("parte1", (1, 2)), ("parte2", (21, 22)))
                      for numero in numeros]
        conteos = {}
        tiempos = {}
        for estrategia in ESTRATEGIAS_VALIDAS:
            inicio = perf_counter()
            fragmentos = [fragmento for ruta in documentos for fragmento in aplicar_chunking(
                ruta.read_text(encoding="utf-8-sig"), estrategia, modelo=modelo
            )]
            self.assertTrue(fragmentos)
            lote = embeddings.generar_embeddings_texto(fragmentos, batch_size=16, dispositivo=dispositivo)
            self.verificar_vectores(lote, (len(fragmentos), DIM_EMBEDDING_TEXTO))
            for indice in (0, len(fragmentos) - 1):
                texto = fragmentos[indice]
                vector = embeddings.generar_embedding_texto(texto, dispositivo=dispositivo)
                bloque_b, _, _ = codificar_texto_minilm(texto, st_model=modelo, estricto_tokens=True)
                self.verificar_vectores(vector, (DIM_EMBEDDING_TEXTO,))
                np.testing.assert_allclose(vector, lote[indice], rtol=1e-3, atol=1e-4)
                np.testing.assert_allclose(vector, bloque_b, rtol=1e-3, atol=1e-4)
            conteos[estrategia] = len(fragmentos)
            tiempos[estrategia] = round(perf_counter() - inicio, 3)

        with self.assertRaisesRegex(ValueError, r"tokens de contenido; el máximo es 120"):
            embeddings.generar_embedding_texto("foto " * 200, dispositivo=dispositivo)

        cargado = modelos.cargar_minilm(dispositivo)
        self.assertIs(modelo, cargado.modelo)
        self.assertEqual((cargado.revision, cargado.sha256), (modelos.REVISION_TEXTO, modelos.SHA256_TEXTO))
        registrar_integracion(
            embeddings.MODELO_EMBEDDING_TEXTO, dispositivo, ("sentence-transformers", "transformers"),
            cargado.revision, {"carga": round(carga, 3), **tiempos}, f"fragmentos={conteos}",
        )

    def test_clip_fotografias_reales_y_similitud_texto_imagen(self):
        from open_clip.transformer import QuickGELU

        dispositivo = embeddings._resolver_dispositivo(None)
        inicio = perf_counter()
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=r"QuickGELU mismatch\b")
            cargado = modelos.cargar_openclip(dispositivo)
        modelo = cargado.modelo
        carga = perf_counter() - inicio
        self.assertTrue(any(isinstance(capa, QuickGELU) for capa in modelo.visual.modules()), "QuickGELU visual")
        self.assertTrue(any(isinstance(capa, QuickGELU) for capa in modelo.transformer.modules()), "QuickGELU textual")
        self.assertEqual((cargado.revision, cargado.sha256), (modelos.REVISION_CLIP, modelos.SHA256_CLIP))

        rutas = []
        for parte in ("parte1", "parte2"):
            archivo = RAIZ / "data" / parte / "imagenes_meta.json"
            metadata = json.loads(archivo.read_text(encoding="utf-8-sig"))
            rutas.extend(RAIZ / fila["url_almacenamiento"] for fila in metadata[:3])
        self.assertGreaterEqual(len(set(rutas)), 5)

        inicio = perf_counter()
        lote = embeddings.generar_embeddings_imagen(rutas, batch_size=2, dispositivo=dispositivo)
        tiempo_lote = perf_counter() - inicio
        self.verificar_vectores(lote, (len(rutas), DIM_EMBEDDING_CLIP))
        inicio = perf_counter()
        individuales = [embeddings.generar_embedding_imagen(ruta, dispositivo=dispositivo) for ruta in rutas]
        tiempo_individual = perf_counter() - inicio
        for indice, vector in enumerate(individuales):
            self.verificar_vectores(vector, (DIM_EMBEDDING_CLIP,))
            np.testing.assert_allclose(vector, lote[indice], rtol=1e-3, atol=1e-4)
        propia = float(lote[0] @ individuales[0])
        self.assertAlmostEqual(propia, 1.0, places=5)

        inicio = perf_counter()
        original = "Una vitrina de vidrio"
        texto = embeddings.generar_embedding_clip_texto(original, dispositivo=dispositivo)
        tiempo_texto = perf_counter() - inicio
        self.verificar_vectores(texto, (DIM_EMBEDDING_CLIP,))
        tokenizador = modelos.tokenizador_clip()
        de_pregunta, _, contexto = codificar_texto_clip(original, clip_bundle=(modelo, tokenizador))
        self.assertEqual(contexto, 77)
        np.testing.assert_allclose(de_pregunta, texto, rtol=1e-4, atol=1e-5)
        largo = "Una vitrina de vidrio y piezas de cerámica. " * 30
        vector_largo, total, contexto = codificar_texto_clip(largo, clip_bundle=(modelo, tokenizador))
        self.assertGreater(total, contexto)
        with torch.inference_mode():
            tokens = tokenizador([largo], context_length=contexto).to(dispositivo)
            esperado = torch.nn.functional.normalize(modelo.encode_text(tokens))[0].float().cpu().numpy()
        np.testing.assert_allclose(vector_largo, esperado, rtol=1e-4, atol=1e-5)
        cruzada = float(lote[0] @ texto)
        self.assertTrue(np.isfinite(cruzada))
        self.assertLessEqual(abs(cruzada), 1.0 + 1e-5)
        with self.assertRaisesRegex(ValueError, r"tokens con especiales; el máximo es \d+"):
            embeddings.generar_embedding_clip_texto("foto " * 200, dispositivo=dispositivo)

        registrar_integracion(
            modelos.IDENTIDAD_CLIP, dispositivo, ("open-clip-torch", "torchvision", "pillow"), cargado.revision,
            {k: round(t, 3) for k, t in (("carga", carga), ("lote", tiempo_lote),
                                        ("individuales", tiempo_individual), ("texto", tiempo_texto))},
            f"archivo={modelos.ARCHIVO_CLIP}, QuickGELU visual y textual, "
            f"fotos={len(rutas)}, autoconsimilitud={propia:.6f}, coseno texto-imagen={cruzada:.6f} "
            "(compatibilidad matemática)",
        )
