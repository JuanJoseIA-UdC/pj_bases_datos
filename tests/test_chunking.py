"""Pruebas locales desde la raíz del repositorio.

Simuladas: python -m unittest discover -s tests -p test_chunking.py -k Simuladas -v
Integración: mismo comando con -k Integracion y CHUNKING_MINILM=1. En Colab,
copiar este archivo local a tests/ e instalar los requisitos del repositorio.
"""

import json
import os
import re
import unittest
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

from src.ingesta import chunking
from src.rag.db import DIM_EMBEDDING_TEXTO, ESTRATEGIAS_VALIDAS


class TokenizadorSimulado:
    patron = re.compile(r"\w+|[^\w\s]")
    is_fast = True

    def __call__(self, texto, *, add_special_tokens, truncation, verbose, return_offsets_mapping=False):
        if truncation:
            raise AssertionError("El chunker solicitó truncamiento al tokenizador.")
        offsets = self.offsets(texto)
        ids = list(range(1, len(offsets) + 1))
        resultado = {"input_ids": [0, *ids, 0] if add_special_tokens else ids}
        if return_offsets_mapping:
            resultado["offset_mapping"] = offsets
        return resultado

    def offsets(self, texto):
        return [m.span() for m in self.patron.finditer(texto)]


class ModeloSimulado:
    def __init__(self, *, tokenizador=None, max_secuencia=128, vectores=None):
        self.tokenizer = tokenizador if tokenizador is not None else TokenizadorSimulado()
        self.max_seq_length = max_secuencia
        self.vectores = vectores
        self.lotes = []

    def encode(self, textos, *, prompt, convert_to_numpy, show_progress_bar):
        if prompt:
            raise AssertionError("MiniLM recibió un prefijo.")
        self.lotes.append(textos)
        for texto in textos:
            longitud = chunking.contar_tokens(texto, self.tokenizer, incluir_especiales=True)
            if longitud > self.max_seq_length:
                raise AssertionError("MiniLM truncaría la unidad enviada a encode.")
        vectores = [(1, 0)] * len(textos) if self.vectores is None else self.vectores
        return [[*vector, *([0] * (DIM_EMBEDDING_TEXTO - len(vector)))] for vector in vectores]


def palabras(cantidad):
    return " ".join(f"t{i}" for i in range(cantidad))


def oracion(palabra, cantidad):
    return " ".join([palabra] * (cantidad - 1)) + "."


class Comprobaciones:
    def verificar_limites(self, fragmentos, modelo):
        for fragmento in fragmentos:
            self.assertTrue(fragmento.strip())
            for texto in {fragmento, fragmento.strip()}:
                self.assertLessEqual(chunking.contar_tokens(texto, modelo.tokenizer), 120)
                self.assertLessEqual(
                    chunking.contar_tokens(texto, modelo.tokenizer, incluir_especiales=True),
                    modelo.max_seq_length,
                )

    def verificar_cobertura(self, texto, fragmentos):
        cubierto = 0
        ultimo_inicio = -1
        for fragmento in fragmentos:
            inicio = texto.rfind(fragmento, ultimo_inicio + 1, cubierto + len(fragmento))
            self.assertGreaterEqual(inicio, 0)
            self.assertLessEqual(inicio, cubierto)
            self.assertGreater(inicio + len(fragmento), cubierto)
            cubierto = inicio + len(fragmento)
            ultimo_inicio = inicio
        self.assertEqual(cubierto, len(texto))


class PruebasSimuladas(Comprobaciones, unittest.TestCase):
    def setUp(self):
        self.modelo = ModeloSimulado()

    def test_texto_vacio(self):
        with patch.object(chunking, "cargar_modelo_texto", side_effect=AssertionError("Carga inesperada")):
            for estrategia in ESTRATEGIAS_VALIDAS:
                with self.subTest(estrategia=estrategia):
                    self.assertEqual(chunking.aplicar_chunking("", estrategia), [])

    def test_texto_solo_con_espacios(self):
        with patch.object(chunking, "cargar_modelo_texto", side_effect=AssertionError("Carga inesperada")):
            for estrategia in ESTRATEGIAS_VALIDAS:
                with self.subTest(estrategia=estrategia):
                    self.assertEqual(chunking.aplicar_chunking(" \r\n\t\u2003 ", estrategia), [])

    def test_texto_corto_y_api_publica(self):
        texto = "  Evidencia íntegra.\r\n"
        with patch.object(chunking, "cargar_modelo_texto", return_value=self.modelo):
            for estrategia in ESTRATEGIAS_VALIDAS:
                with self.subTest(estrategia=estrategia):
                    self.assertEqual(chunking.aplicar_chunking(texto, estrategia), [texto])
        self.assertEqual(self.modelo.lotes, [])

    def test_exactamente_120_tokens(self):
        texto = palabras(120)
        self.assertEqual(chunking.chunk_fixed_size(texto, tokenizador=self.modelo.tokenizer), [texto])
        self.assertEqual(chunking.contar_tokens(texto, self.modelo.tokenizer, incluir_especiales=True), 122)

    def test_mas_de_120_tokens_y_ventana_parcial(self):
        texto = palabras(135)
        fragmentos = chunking.chunk_fixed_size(texto, modelo=self.modelo)
        self.assertEqual([len(f.split()) for f in fragmentos], [120, 31])
        self.assertEqual(fragmentos[-1].split()[-1], "t134")
        self.verificar_cobertura(texto, fragmentos)

    def test_overlap_fijo_de_16_tokens_y_avance_de_104(self):
        fragmentos = chunking.chunk_fixed_size(palabras(240), modelo=self.modelo)
        self.assertEqual([f.split()[0] for f in fragmentos], ["t0", "t104", "t208"])
        for anterior, siguiente in zip(fragmentos, fragmentos[1:]):
            self.assertEqual(anterior.split()[-16:], siguiente.split()[:16])

    def test_sin_ventana_redundante_cuando_llega_al_final(self):
        for cantidad, esperado in [(120, 1), (224, 2), (328, 3)]:
            with self.subTest(cantidad=cantidad):
                fragmentos = chunking.chunk_fixed_size(palabras(cantidad), modelo=self.modelo)
                self.assertEqual(len(fragmentos), esperado)
                self.assertTrue(all(len(f.split()) == 120 for f in fragmentos))

    def test_limite_modelo_incluye_especiales_y_avanza_con_overlap_grande(self):
        modelo = ModeloSimulado(max_secuencia=8)
        texto = palabras(9)
        fragmentos = chunking.chunk_fixed_size(texto, modelo=modelo)
        self.assertEqual([f.split()[0] for f in fragmentos], ["t0", "t1", "t2", "t3"])
        self.verificar_limites(fragmentos, modelo)
        self.verificar_cobertura(texto, fragmentos)

    def test_cinco_oraciones_permanecen_juntas(self):
        texto = "Primera. Segunda. Tercera. Cuarta. Quinta."
        self.assertEqual(chunking.chunk_sentence_aware(texto, modelo=self.modelo), [texto])

    def test_mas_de_cinco_oraciones_con_overlap_de_una(self):
        texto = "Primera. Segunda. Tercera. Cuarta. Quinta. Sexta. Séptima."
        self.assertEqual(chunking.chunk_sentence_aware(texto, modelo=self.modelo), [
            "Primera. Segunda. Tercera. Cuarta. Quinta. ", "Quinta. Sexta. Séptima.",
        ])

    def test_sentence_aware_limitado_por_tokens(self):
        primera, segunda, tercera = [oracion(p, 50) for p in ["uno", "dos", "tres"]]
        texto = f"{primera} {segunda} {tercera}"
        self.assertEqual(chunking.chunk_sentence_aware(texto, modelo=self.modelo), [
            f"{primera} {segunda} ", f"{segunda} {tercera}",
        ])

    def test_oracion_larga_subdividida_sin_overlap(self):
        texto = palabras(255) + "."
        for estrategia in ("sentence_aware", "semantic"):
            with self.subTest(estrategia=estrategia):
                fragmentos = chunking.aplicar_chunking(texto, estrategia, modelo=self.modelo)
                self.assertEqual([chunking.contar_tokens(f, self.modelo.tokenizer) for f in fragmentos], [120, 120, 16])
                self.assertEqual("".join(fragmentos), texto)

    def test_subdivision_no_se_repite_como_oracion_completa(self):
        larga = palabras(130) + "."
        texto = f"{larga} {oracion('segunda', 100)} {oracion('tercera', 110)}"
        fragmentos = chunking.chunk_sentence_aware(texto, modelo=self.modelo)
        self.assertEqual(len(fragmentos), 3)
        self.assertEqual("".join(fragmentos), texto)

    def test_omitir_overlap_que_impide_avanzar(self):
        texto = oracion("evidencia", 120) + " Segunda oración. Tercera oración."
        fragmentos = chunking.chunk_sentence_aware(texto, modelo=self.modelo)
        self.assertEqual(len(fragmentos), 2)
        self.assertEqual("".join(fragmentos), texto)

    def test_semantic_superior_al_umbral_compara_unidades_consecutivas(self):
        modelo = ModeloSimulado(vectores=[(4, 0), (9, 3), (1, 1)])
        texto = "Primera unidad. Segunda unidad. Tercera unidad."
        self.assertEqual(chunking.chunk_semantic(texto, modelo=modelo), [texto])
        self.assertEqual(modelo.lotes, [["Primera unidad.", "Segunda unidad.", "Tercera unidad."]])

    def test_semantic_inferior_al_umbral(self):
        modelo = ModeloSimulado(vectores=[(1, 0), (79, 61)])
        self.assertEqual(chunking.chunk_semantic("Primera. Segunda.", modelo=modelo), ["Primera. ", "Segunda."])

    def test_semantic_igual_a_080(self):
        modelo = ModeloSimulado(vectores=[(2, 0), (4, 3)])
        self.assertEqual(chunking.chunk_semantic("Primera. Segunda.", modelo=modelo), ["Primera. Segunda."])

    def test_semantic_limitado_por_tokens(self):
        oraciones = [oracion(p, 70) for p in ["uno", "dos", "tres"]]
        texto = " ".join(oraciones)
        self.assertEqual(chunking.chunk_semantic(texto, modelo=self.modelo), [
            oraciones[0] + " ", oraciones[1] + " ", oraciones[2],
        ])

    def test_semantic_verifica_max_seq_length_antes_de_codificar(self):
        modelo = ModeloSimulado(max_secuencia=9)
        texto = palabras(13) + "."
        fragmentos = chunking.chunk_semantic(texto, modelo=modelo)
        self.assertEqual(len(modelo.lotes), 1)
        self.assertEqual(len(modelo.lotes[0]), 2)
        self.verificar_limites(fragmentos, modelo)
        self.assertEqual("".join(fragmentos), texto)

    def test_semantic_requiere_el_tokenizador_del_modelo(self):
        with self.assertRaisesRegex(ValueError, "mismo modelo"):
            chunking.chunk_semantic("Primera. Segunda.", modelo=self.modelo, tokenizador=TokenizadorSimulado())

    def test_estrategia_invalida_aun_con_texto_vacio(self):
        for estrategia in ("fixed-size", "Semantic", "desconocida", None):
            with self.subTest(estrategia=estrategia), self.assertRaises(ValueError):
                chunking.aplicar_chunking("", estrategia, modelo=self.modelo)

    def test_unicode_codigos_y_puntuacion_conservados_en_orden(self):
        texto = ("\n  La Dra. Peña citó el acta N.º 20 del 15.03.2026 a las 08:30 a. m. en el registro.\r\n"
                 "1. Informe — EV-001-A, EXP-001 y CC-1053800109\n"
                 "Indicó p. ej. un valor de 8.000,50 y escribió «ñ, café, cafe\u0301, 漢字, 🧪». "
                 "¿Se selló? ¡Sí!\n")
        esperado = [
            "La Dra. Peña citó el acta N.º 20 del 15.03.2026 a las 08:30 a. m. en el registro.",
            "1. Informe — EV-001-A, EXP-001 y CC-1053800109",
            "Indicó p. ej. un valor de 8.000,50 y escribió «ñ, café, cafe\u0301, 漢字, 🧪».",
            "¿Se selló?", "¡Sí!",
        ]
        unidades = chunking.segmentar_oraciones(texto)
        self.assertEqual([unidad.strip() for unidad in unidades], esperado)
        self.assertEqual("".join(unidades), texto)
        modelo = ModeloSimulado(max_secuencia=32)
        for estrategia in ESTRATEGIAS_VALIDAS:
            with self.subTest(estrategia=estrategia):
                fragmentos = chunking.aplicar_chunking(texto, estrategia, modelo=modelo)
                self.verificar_limites(fragmentos, modelo)
                self.verificar_cobertura(texto, fragmentos)
                if estrategia == "semantic":
                    self.assertEqual("".join(fragmentos), texto)

    def test_determinismo(self):
        texto = f"{palabras(140)}. ¡Continuó la inspección! Luego hubo un traslado."
        for estrategia in ESTRATEGIAS_VALIDAS:
            with self.subTest(estrategia=estrategia):
                self.assertEqual(
                    chunking.aplicar_chunking(texto, estrategia, modelo=ModeloSimulado()),
                    chunking.aplicar_chunking(texto, estrategia, modelo=ModeloSimulado()),
                )

    def test_retokeniza_la_ventana_reconstruida(self):
        class TokenizadorContextual(TokenizadorSimulado):
            def offsets(self, texto):
                offsets = super().offsets(texto)
                if texto.startswith("t104 "):
                    return [offsets[0]] * 3 + offsets
                return offsets

        modelo = ModeloSimulado(tokenizador=TokenizadorContextual())
        texto = palabras(230)
        fragmentos = chunking.chunk_fixed_size(texto, modelo=modelo)
        self.assertEqual(fragmentos[1].split()[0], "t104")
        self.assertEqual(len(fragmentos[1].split()), 117)
        self.verificar_limites(fragmentos, modelo)
        self.verificar_cobertura(texto, fragmentos)

    def test_retokeniza_oraciones_concatenadas(self):
        class TokenizadorContextual(TokenizadorSimulado):
            def offsets(self, texto):
                offsets = super().offsets(texto)
                if ". segunda" in texto:
                    return [offsets[0]] * 4 + offsets
                return offsets

        modelo = ModeloSimulado(tokenizador=TokenizadorContextual())
        primera = oracion("primera", 60) + " "
        segunda = oracion("segunda", 60)
        for estrategia in ("sentence_aware", "semantic"):
            with self.subTest(estrategia=estrategia):
                self.assertEqual(chunking.aplicar_chunking(primera + segunda, estrategia, modelo=modelo), [primera, segunda])

    def test_tokenizador_sin_offsets_preserva_texto(self):
        tokenizador = TokenizadorSimulado()
        tokenizador.is_fast = False
        modelo = ModeloSimulado(tokenizador=tokenizador, max_secuencia=24)
        texto = " ".join(f"EV-{i:03d}-ñ🧪" for i in range(14)) + "."
        for estrategia in ESTRATEGIAS_VALIDAS:
            with self.subTest(estrategia=estrategia):
                fragmentos = chunking.aplicar_chunking(texto, estrategia, modelo=modelo)
                self.verificar_cobertura(texto, fragmentos)
                self.verificar_limites(fragmentos, modelo)
                if estrategia != "fixed_size":
                    self.assertEqual("".join(fragmentos), texto)

    def test_offsets_coincidentes_no_impiden_avanzar(self):
        class TokenizadorOffsetsCoincidentes(TokenizadorSimulado):
            def offsets(self, texto):
                return [(0, len(texto))] * len(super().offsets(texto))

        modelo = ModeloSimulado(tokenizador=TokenizadorOffsetsCoincidentes(), max_secuencia=12)
        texto = palabras(35)
        fragmentos = chunking.chunk_fixed_size(texto, modelo=modelo)
        self.verificar_cobertura(texto, fragmentos)
        self.verificar_limites(fragmentos, modelo)


@unittest.skipUnless(os.getenv("CHUNKING_MINILM") == "1", "Requiere CHUNKING_MINILM=1 y MiniLM real")
class PruebasIntegracionMiniLM(Comprobaciones, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modelo = chunking.cargar_modelo_texto()

    def test_tokenizador_real_y_limite_total(self):
        modelo = self.modelo
        self.assertEqual(modelo.get_sentence_embedding_dimension(), DIM_EMBEDDING_TEXTO)
        self.assertEqual(modelo.max_seq_length, 128)
        texto = ("La Dra. Peña registró 3,14 g y el código EV-001-A. ¿Quedó íntegro? ¡Sí!\n" * 25)
        for estrategia in ESTRATEGIAS_VALIDAS:
            with self.subTest(estrategia=estrategia):
                fragmentos = chunking.aplicar_chunking(texto, estrategia, modelo=modelo)
                self.verificar_limites(fragmentos, modelo)
                self.verificar_cobertura(texto, fragmentos)
                if estrategia == "semantic":
                    self.assertEqual("".join(fragmentos), texto)

    def test_piloto_corpus_de_ambos_integrantes(self):
        modelo = self.modelo
        raiz = Path(__file__).resolve().parents[1]
        rutas = {"parte1": ("doc_01.txt", "doc_14.txt"), "parte2": ("doc_21.txt", "doc_37.txt")}
        for parte, nombres in rutas.items():
            for nombre in nombres:
                ruta = raiz / "data" / parte / "documentos" / nombre
                with ruta.open(encoding="utf-8", newline="") as documento:
                    texto = documento.read()
                for estrategia in ESTRATEGIAS_VALIDAS:
                    with self.subTest(parte=parte, documento=nombre, estrategia=estrategia):
                        inicio = perf_counter()
                        fragmentos = chunking.aplicar_chunking(texto, estrategia, modelo=modelo)
                        segundos = perf_counter() - inicio
                        self.assertTrue(fragmentos)
                        contenido = [chunking.contar_tokens(f, modelo.tokenizer) for f in fragmentos]
                        totales = [chunking.contar_tokens(f, modelo.tokenizer, incluir_especiales=True) for f in fragmentos]
                        print(json.dumps({
                            "documento": f"{parte}/{nombre}", "estrategia": estrategia,
                            "fragmentos": len(fragmentos), "mínimo": min(contenido), "máximo": max(contenido),
                            "promedio": round(mean(contenido), 2), "máximo_con_especiales": max(totales),
                            "vacíos": sum(not f.strip() for f in fragmentos),
                            "excedidos": sum(c > 120 or t > modelo.max_seq_length for c, t in zip(contenido, totales)),
                            "segundos": round(segundos, 4), "ejemplos": [f[:180] for f in fragmentos[:2]],
                        }, ensure_ascii=False))
                        self.verificar_limites(fragmentos, modelo)
                        self.verificar_cobertura(texto, fragmentos)
                        if estrategia == "semantic":
                            self.assertEqual("".join(fragmentos), texto)
