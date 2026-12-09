"""Pruebas locales de la consola sin credenciales, servicios ni checkpoints."""

import io
import os
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import gettempdir
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch
from uuid import UUID, uuid4

import groq
import httpx
import numpy as np
import psycopg
from PIL import Image

import demo_rag as demo
from src import modelos


URL = "postgresql://demo:clave-ficticia@db.invalid/demo?sslmode=require"
CLAVE = "gsk_prueba_local"
UUID_EXP = UUID("d3f30a28-383d-4faf-b124-1ba987f80612")
FILA_TEXTO = ("Informe pericial", "informe.txt", 7, "Hallazgo documentado.", 0.125)
FILA_FOTO = ("FOTO-007", "macro", "Detalle de la muestra", "foto.jpg", 0.25)


@contextmanager
def carpeta_temporal():
    carpeta = Path(gettempdir()).resolve() / f"pruebas-demo-rag-{uuid4().hex}"
    carpeta.mkdir()
    try:
        yield carpeta
    finally:
        for archivo in carpeta.iterdir():
            archivo.unlink()
        carpeta.rmdir()


class ConfiguracionTests(unittest.TestCase):
    def setUp(self):
        self.ruta = self.enterContext(carpeta_temporal()) / ".env"
        self.enterContext(patch.dict(os.environ, {}, clear=True))

    def escribir_env(self, url=URL, clave=CLAVE):
        self.ruta.write_text(f"DATABASE_URL={url}\nGROQ_API_KEY={clave}\n", encoding="utf-8-sig")

    def test_fuentes_independientes_o_coincidentes_sin_mutar_entorno(self):
        os.environ.update(DATABASE_URL=URL, GROQ_API_KEY=CLAVE)
        self.assertEqual(demo.cargar_configuracion(self.ruta), (URL, CLAVE))
        self.escribir_env()
        self.assertEqual(demo.cargar_configuracion(self.ruta), (URL, CLAVE))
        os.environ.clear()
        self.assertEqual(demo.cargar_configuracion(self.ruta), (URL, CLAVE))
        self.assertEqual(dict(os.environ), {})

    def test_conflicto_en_cualquiera_de_las_variables_sin_exponer_valores(self):
        self.escribir_env()
        for nombre in ("DATABASE_URL", "GROQ_API_KEY"):
            with self.subTest(variable=nombre), patch.dict(os.environ, {nombre: "otro-secreto-ficticio"}):
                with self.assertRaisesRegex(demo.ErrorConsola, f"{nombre} difiere") as error:
                    demo.cargar_configuracion(self.ruta)
                for secreto in ("otro-secreto-ficticio", "clave-ficticia", CLAVE):
                    self.assertNotIn(secreto, str(error.exception))

    def test_modo_tls_explicito_y_configuracion_invalida(self):
        for modo in ("require", "verify-ca", "verify-full"):
            with self.subTest(modo=modo):
                url = URL.replace("require", modo)
                self.escribir_env(url=url)
                self.assertEqual(demo.cargar_configuracion(self.ruta), (url, CLAVE))
        for url, clave, mensaje in (
            (URL.split("?")[0], CLAVE, "sslmode"),
            (URL.replace("require", "prefer"), CLAVE, "sslmode"),
            ("malformado-clave-ficticia", CLAVE, "formato válido"),
            ("", CLAVE, "Falta DATABASE_URL"),
            (URL, "", "Falta GROQ_API_KEY"),
            (URL, "gsk_reemplazar_con_tu_api_key", "valor de ejemplo"),
            (URL, "gsk_prueba local", "espacios"),
        ):
            with self.subTest(mensaje=mensaje, modo=url.rpartition("=")[2]):
                self.escribir_env(url, clave)
                with self.assertRaisesRegex(demo.ErrorConsola, mensaje) as error:
                    demo.cargar_configuracion(self.ruta)
                self.assertNotIn("clave-ficticia", str(error.exception))
                self.assertNotIn(CLAVE, str(error.exception))

    def test_dotenv_sin_interpolacion_desde_el_entorno(self):
        clave = "gsk_$" "{SUFIJO}"
        self.escribir_env(clave=clave)
        with patch.dict(os.environ, {"SUFIJO": "otro-valor"}):
            self.assertEqual(demo.cargar_configuracion(self.ruta), (URL, clave))


class ArgumentosTests(unittest.TestCase):
    def test_defaults_y_argumentos_existentes(self):
        args = demo.parsear_argumentos([])
        self.assertEqual((args.estrategia, args.top_k, args.top_k_img), ("fixed_size", 5, 2))
        self.assertIsNone(args.expediente)
        self.assertFalse(args.incluir_imagenes)
        self.assertFalse(args.mostrar_imagenes)
        args = demo.parsear_argumentos([
            "--estrategia", "semantic", "--top-k", "3", "--top-k-img", "1",
            "--expediente", f" {UUID_EXP} ", "--incluir-imagenes", "--mostrar-imagenes",
        ])
        self.assertEqual((args.estrategia, args.top_k, args.top_k_img), ("semantic", 3, 1))
        self.assertEqual(args.expediente, UUID_EXP)
        self.assertTrue(args.incluir_imagenes and args.mostrar_imagenes)

    def test_argumentos_invalidos_fallan_antes_de_cargar_configuracion(self):
        for argv, error in (
            (["--estrategia", "otra"], "--estrategia"),
            (["--top-k", "0"], "entero positivo"),
            (["--top-k", "-1"], "entero positivo"),
            (["--top-k", "2.5"], "--top-k"),
            (["--top-k", str(2**63)], "rango de LIMIT"),
            (["--top-k-img", "-1"], "entero no negativo"),
            (["--expediente", " "], "código de radicado"),
            (["--expediente", "x" * 31], "hasta 30 caracteres"),
            (["--top-k-img", "0", "--mostrar-imagenes"], "requieren --top-k-img"),
            (["--top-k-img", "0", "--incluir-imagenes"], "requieren --top-k-img"),
            (["--mostrar-imagenes=false"], "--mostrar-imagenes"),
        ):
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()) as salida:
                with patch.object(demo, "cargar_configuracion") as config, self.assertRaises(SystemExit) as fin:
                    demo.main(argv)
                self.assertEqual(fin.exception.code, 2)
                self.assertIn(error, salida.getvalue())
                config.assert_not_called()


class LecturaTests(unittest.TestCase):
    def setUp(self):
        self.conn = MagicMock()
        self.cur = self.conn.cursor.return_value.__enter__.return_value

    def test_radicado_uuid_existente_y_sin_filtro(self):
        self.cur.fetchone.return_value = (UUID_EXP,)
        self.assertIsNone(demo.resolver_expediente_id(self.conn, None))
        self.conn.cursor.assert_not_called()
        self.assertEqual(demo.resolver_expediente_id(self.conn, " EXP-001 "), str(UUID_EXP))
        self.cur.execute.assert_called_once_with(
            "SELECT id FROM public.expedientes_judiciales WHERE codigo_radicado = %s", ("EXP-001",),
        )
        self.cur.reset_mock()
        self.assertEqual(demo.resolver_expediente_id(self.conn, str(UUID_EXP).upper()), str(UUID_EXP))
        self.cur.execute.assert_called_once_with(
            "SELECT id FROM public.expedientes_judiciales WHERE id = %s", (UUID_EXP,),
        )

    def test_expediente_inexistente_y_radicado_parametrizado(self):
        self.cur.fetchone.return_value = None
        radicado = "EXP-'001"
        for valor in (str(UUID_EXP), radicado):
            with self.subTest(valor=valor), self.assertRaisesRegex(demo.ErrorConsola, "No existe el expediente"):
                demo.resolver_expediente_id(self.conn, valor)
        sql, parametros = self.cur.execute.call_args.args
        self.assertNotIn(radicado, sql)
        self.assertEqual(parametros, (radicado,))

    def test_conexion_exige_tls_y_configura_aislamiento_y_solo_lectura(self):
        self.conn.pgconn.ssl_in_use = True
        with patch.object(psycopg, "connect", return_value=self.conn) as conectar:
            with demo.conexion_lectura(URL) as conn:
                self.assertIs(conn, self.conn)
                self.assertIs(conn.read_only, True)
                self.assertEqual(conn.isolation_level, psycopg.IsolationLevel.REPEATABLE_READ)
            conectar.assert_called_once_with(URL, connect_timeout=10, gssencmode="disable", autocommit=False)
        self.conn.close.assert_called_once_with()

    def test_tls_ausente_cierra_la_conexion_antes_de_sql(self):
        self.conn.pgconn.ssl_in_use = False
        with patch.object(psycopg, "connect", return_value=self.conn):
            with self.assertRaisesRegex(demo.ErrorConsola, "no negoció TLS"), demo.conexion_lectura(URL):
                self.fail("La conexión sin TLS llegó al cuerpo de lectura")
        self.conn.close.assert_called_once_with()
        self.conn.cursor.assert_not_called()

    def test_verificacion_de_estado_rechaza_cualquier_politica_indebida(self):
        for fila in (("off", "repeatable read"), ("on", "read committed"), None):
            with self.subTest(estado=fila):
                self.cur.fetchone.return_value = fila
                with self.assertRaisesRegex(demo.ErrorConsola, "REPEATABLE READ"):
                    demo.verificar_transaccion(self.conn)

    def test_recuperacion_sin_expediente_conserva_contrato_y_similitud(self):
        self.cur.fetchall.return_value = [FILA_TEXTO]
        contextos = demo.buscar_fragmentos_texto(self.conn, "vector", "semantic", 3)
        sql, params = self.cur.execute.call_args.args
        self.assertNotIn("peritajes", sql)
        self.assertEqual(params, ("vector", "semantic", modelos.MODELO_EMBEDDING_TEXTO,
                                  modelos.REVISION_TEXTO, modelos.SHA256_TEXTO, "vector", 3))
        self.assertEqual(contextos[0]["similitud"], 0.875)

        self.cur.fetchall.return_value = [FILA_FOTO]
        fotos = demo.buscar_imagenes_clip(self.conn, "vector_clip", 2)
        sql, params = self.cur.execute.call_args.args
        self.assertNotIn("JOIN public.evidencias", sql)
        self.assertEqual(params, ("vector_clip", modelos.IDENTIDAD_CLIP, modelos.SHA256_CLIP, "vector_clip", 2))
        self.assertEqual(fotos[0]["similitud"], 0.75)


class SesionTests(unittest.TestCase):
    def setUp(self):
        self.salida = self.enterContext(redirect_stdout(io.StringIO()))
        self.errores = self.enterContext(redirect_stderr(io.StringIO()))
        self.config = self.enterContext(patch.object(demo, "cargar_configuracion", return_value=(URL, CLAVE)))
        self.texto = self.enterContext(patch.object(demo, "cargar_modelo_texto", return_value=object()))
        self.clip = self.enterContext(patch.object(demo, "cargar_modelo_clip", return_value=(object(), object())))
        self.codificar_texto = self.enterContext(patch.object(demo, "codificar_texto_minilm",
                                                            return_value=(np.ones(384) / np.sqrt(384), 5, 128)))
        self.codificar_clip = self.enterContext(patch.object(demo, "codificar_texto_clip",
                                                           return_value=(np.ones(512) / np.sqrt(512), 5, 77)))
        self.visor = self.enterContext(patch.object(demo, "mostrar_imagenes_matplotlib"))
        self.conectar = self.enterContext(patch.object(psycopg, "connect", side_effect=self.conexion))
        self.groq = self.enterContext(patch.object(groq, "Groq"))
        self.solicitar = self.groq.return_value.__enter__.return_value.chat.completions.create
        self.solicitar.side_effect = self.completar
        self.conexiones = []
        self.sentencias = []
        self.cierres_tx = []
        self.activa = None
        self.filas_texto = [FILA_TEXTO]
        self.filas_foto = [FILA_FOTO]

    def conexion(self, *_args, **_kwargs):
        numero = len(self.conexiones)
        conn = MagicMock()
        self.conexiones.append(conn)
        conn.pgconn.ssl_in_use = True
        cur = conn.cursor.return_value.__enter__.return_value

        @contextmanager
        def transaccion():
            self.assertIsNone(self.activa)
            self.assertIs(conn.read_only, True)
            self.assertEqual(conn.isolation_level, psycopg.IsolationLevel.REPEATABLE_READ)
            self.activa = numero
            try:
                yield
            except BaseException:
                self.cierres_tx.append((numero, "rollback"))
                raise
            else:
                self.cierres_tx.append((numero, "fin"))
            finally:
                self.activa = None

        def ejecutar(sql, parametros=None):
            self.assertEqual(self.activa, numero)
            sentencia = " ".join(sql.split())
            self.assertTrue(sentencia.startswith("SELECT "), sentencia)
            self.assertNotIn("ground_truth", sentencia)
            self.sentencias.append((numero, sentencia, parametros))
            if "current_setting" in sentencia:
                cur.fetchone.return_value = ("on", "repeatable read")
            elif "FROM public.expedientes_judiciales" in sentencia:
                cur.fetchone.return_value = (UUID_EXP,)
            elif "FROM public.embeddings_texto" in sentencia:
                cur.fetchall.return_value = self.filas_texto
            elif "FROM public.embeddings_imagen" in sentencia:
                cur.fetchall.return_value = self.filas_foto
            else:
                self.fail(f"SQL inesperado: {sentencia}")

        conn.transaction.side_effect = transaccion
        cur.execute.side_effect = ejecutar
        return conn

    def completar(self, **_kwargs):
        self.assert_sin_conexion()
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Respuesta con [1]."), finish_reason="stop")],
            usage=None,
        )

    def assert_sin_conexion(self):
        self.assertIsNone(self.activa)
        for conn in self.conexiones:
            conn.close.assert_called_once_with()

    def ejecutar(self, argv, *entradas):
        turnos = iter(entradas)

        def responder(_prompt):
            self.assert_sin_conexion()
            entrada = next(turnos)
            if isinstance(entrada, BaseException):
                raise entrada
            return entrada

        with patch("builtins.input", side_effect=responder):
            return demo.main(argv)

    def test_flujo_multimodal_parametrizado_en_una_sola_transaccion(self):
        args = ["--expediente", "EXP-001", "--estrategia", "sentence_aware", "--top-k", "3",
                "--incluir-imagenes", "--mostrar-imagenes"]
        self.assertEqual(self.ejecutar(args, "¿Cuál fue el hallazgo?", "salir"), 0)
        self.texto.assert_called_once_with()
        self.clip.assert_called_once_with()
        self.codificar_texto.assert_called_once_with("¿Cuál fue el hallazgo?", st_model=self.texto.return_value,
                                                     estricto_tokens=True)
        self.codificar_clip.assert_called_once_with("¿Cuál fue el hallazgo?", clip_bundle=self.clip.return_value,
                                                    estricto_tokens=True)
        self.assertEqual(len(self.sentencias), 4)
        self.assertEqual([n for n, _, _ in self.sentencias], [0, 0, 1, 1])
        _, sql_texto, params_texto = self.sentencias[2]
        _, sql_foto, params_foto = self.sentencias[3]
        self.assertIn("d.expediente_id = %s OR per.expediente_id = %s", sql_texto)
        self.assertIn("ev.expediente_id = %s", sql_foto)
        texto_pg, clip_pg = params_texto[0], params_foto[0]
        self.assertEqual(len(texto_pg[1:-1].split(",")), 384)
        self.assertEqual(len(clip_pg[1:-1].split(",")), 512)
        self.assertEqual(params_texto, (texto_pg, "sentence_aware", modelos.MODELO_EMBEDDING_TEXTO,
                                      modelos.REVISION_TEXTO, modelos.SHA256_TEXTO,
                                      str(UUID_EXP), str(UUID_EXP), texto_pg, 3))
        self.assertEqual(params_foto, (clip_pg, modelos.IDENTIDAD_CLIP, modelos.SHA256_CLIP,
                                     str(UUID_EXP), clip_pg, 2))
        self.assertEqual(self.cierres_tx, [(0, "fin"), (1, "fin")])
        self.groq.assert_called_once_with(api_key=CLAVE, timeout=15.0, max_retries=0)
        self.solicitar.assert_called_once()
        prompt = self.solicitar.call_args.kwargs["messages"][-1]["content"]
        self.assertIn("Hallazgo documentado.", prompt)
        self.assertIn("Detalle de la muestra", prompt)
        self.assertIn("metadatos", prompt)
        self.assertNotIn("ground_truth", prompt)
        self.assertIn("similitud=0.8750", self.salida.getvalue())
        self.assertIn("similitud=0.7500", self.salida.getvalue())
        self.assertIn("[Tiempos]", self.salida.getvalue())
        self.visor.assert_called_once()

    def test_solo_texto_no_carga_clip_y_excluye_metadatos_por_defecto(self):
        self.assertEqual(self.ejecutar(["--top-k-img", "0"], "Pregunta", EOFError()), 0)
        self.clip.assert_not_called()
        self.codificar_clip.assert_not_called()
        self.visor.assert_not_called()
        self.assertEqual(len(self.sentencias), 2)
        prompt = self.solicitar.call_args.kwargs["messages"][-1]["content"]
        self.assertNotIn("FOTO-007", prompt)

    def test_preguntas_vacias_o_fuera_de_limite_no_llegan_a_sql_y_permiten_continuar(self):
        self.codificar_texto.side_effect = [
            demo.PreguntaDemasiadoLarga("MiniLM", 129, 128),
            self.codificar_texto.return_value, self.codificar_texto.return_value,
        ]
        self.codificar_clip.side_effect = [
            demo.PreguntaDemasiadoLarga("CLIP", 78, 77),
            self.codificar_clip.return_value,
        ]
        self.assertEqual(self.ejecutar([], " ", "Larga MiniLM", "Larga CLIP", "Pregunta", "salir"), 0)
        self.assertEqual(self.conectar.call_count, 2)
        self.solicitar.assert_called_once()
        self.assertIn("Escribe una pregunta", self.salida.getvalue())
        self.assertIn("129 > 128", self.salida.getvalue())
        self.assertIn("78 > 77", self.salida.getvalue())
        self.assertNotIn("FOTO-007", self.solicitar.call_args.kwargs["messages"][-1]["content"])

    def test_sin_documentos_utiles_no_invoca_groq_y_mantiene_el_visor(self):
        self.filas_texto = []
        self.assertEqual(self.ejecutar(["--incluir-imagenes", "--mostrar-imagenes"], "Pregunta", "salir"), 0)
        self.solicitar.assert_not_called()
        self.visor.assert_called_once()
        self.assertIn("Contexto documental insuficiente", self.salida.getvalue())

    def test_sin_resultados_informa_y_permite_otra_pregunta(self):
        self.filas_texto = []
        self.filas_foto = []
        self.assertEqual(self.ejecutar([], "Pregunta", "Otra", "salir"), 0)
        self.solicitar.assert_not_called()
        self.assertEqual(self.salida.getvalue().count("No se encontraron resultados"), 2)

    def test_caida_de_bd_y_errores_groq_no_exponen_detalles_ni_reintentan(self):
        def conectar(*args, **kwargs):
            if self.conectar.call_count == 2:
                raise psycopg.OperationalError("detalle-secreto-ficticio")
            return self.conexion(*args, **kwargs)

        request = httpx.Request("POST", "https://api.invalid")
        cuota = groq.RateLimitError(
            "detalle-secreto-ficticio",
            response=httpx.Response(429, request=request, headers={"Retry-After": "120"}),
            body=None,
        )
        autenticacion = groq.AuthenticationError(
            "detalle-secreto-ficticio", response=httpx.Response(401, request=request), body=None,
        )
        self.conectar.side_effect = conectar
        errors = iter([cuota, autenticacion, groq.APITimeoutError(request), None])

        def completar(**kwargs):
            self.assert_sin_conexion()
            error = next(errors)
            if error:
                raise error
            return self.completar(**kwargs)

        self.solicitar.side_effect = completar
        with patch("src.rag.generator.time.sleep") as esperar:
            self.assertEqual(self.ejecutar(["--top-k-img", "0"], "Uno", "Dos", "Tres", "Cuatro", "Cinco", "salir"), 0)
        esperar.assert_not_called()
        self.assertEqual(self.solicitar.call_count, 4)
        resultado = self.salida.getvalue()
        for texto in ("PostgreSQL", "HTTP 429", "HTTP 401", "Groq no respondió", "Respuesta con [1]."):
            self.assertIn(texto, resultado)
        self.assertNotIn("detalle-secreto-ficticio", resultado + self.errores.getvalue())

    def test_configuracion_y_conexion_se_validan_antes_de_cargar_modelos(self):
        self.config.side_effect = demo.ErrorConsola("DATABASE_URL difiere")
        self.assertEqual(demo.main([]), 1)
        self.conectar.assert_not_called()
        self.texto.assert_not_called()
        self.clip.assert_not_called()
        self.groq.assert_not_called()

        self.config.side_effect = None
        self.conectar.side_effect = psycopg.OperationalError("detalle-secreto-ficticio")
        self.assertEqual(demo.main([]), 1)
        self.texto.assert_not_called()
        self.clip.assert_not_called()
        self.groq.assert_not_called()
        self.assertNotIn("detalle-secreto-ficticio", self.errores.getvalue())

    def test_ctrl_c_en_sql_revierte_cierra_y_termina_la_sesion(self):
        recuperar = self.enterContext(patch.object(demo, "buscar_fragmentos_texto", side_effect=KeyboardInterrupt))
        self.assertEqual(self.ejecutar([], "Pregunta"), 130)
        self.assertEqual(self.cierres_tx, [(0, "fin"), (1, "rollback")])
        self.assert_sin_conexion()
        self.solicitar.assert_not_called()
        recuperar.assert_called_once()


class ModelosYVisorTests(unittest.TestCase):
    def test_cargadores_reutilizan_revisiones_checkpoints_y_tokenizador_del_corpus(self):
        minilm, clip, tokenizer = object(), object(), object()
        with (
            patch.object(modelos, "resolver_dispositivo", return_value="cpu"),
            patch.object(modelos, "_cargar_minilm", return_value=SimpleNamespace(modelo=minilm)) as cargar_texto,
            patch.object(modelos, "_cargar_openclip", return_value=SimpleNamespace(modelo=clip)) as cargar_clip,
            patch("src.rag.vectorizar_preguntas.tokenizador_clip", return_value=tokenizer),
        ):
            self.assertIs(demo.cargar_modelo_texto(), minilm)
            self.assertEqual(demo.cargar_modelo_clip(), (clip, tokenizer))
        cargar_texto.assert_called_once_with(modelos.MODELO_EMBEDDING_TEXTO, modelos.REVISION_TEXTO,
                                            modelos.SHA256_TEXTO, "cpu")
        cargar_clip.assert_called_once_with(modelos.MODELO_CLIP_ARCH, modelos.MODELO_CLIP_PRETRAINED,
                                           modelos.REVISION_CLIP, modelos.SHA256_CLIP, True, "cpu")

    def test_visor_salta_archivos_ausentes_e_ilegibles_y_muestra_los_validos(self):
        fotos = [
            {"codigo_foto": f"FOTO-{i}", "url_almacenamiento": ruta, "tipo_encuadre": "macro", "similitud": 0.75}
            for i, ruta in enumerate(("", "ausente.jpg", "ilegible.jpg", "valida.jpg"))
        ]
        with carpeta_temporal() as carpeta:
            (carpeta / "ilegible.jpg").write_bytes(b"archivo corrupto")
            Image.new("RGB", (2, 2)).save(carpeta / "valida.jpg")
            fig, eje = Mock(), Mock()
            with (
                patch.object(demo, "BASE_DIR", carpeta),
                patch("matplotlib.pyplot.subplots", return_value=(fig, [[eje]])) as subplots,
                patch("matplotlib.pyplot.show") as show,
                patch("matplotlib.pyplot.close") as close,
                redirect_stdout(io.StringIO()) as salida,
            ):
                demo.mostrar_imagenes_matplotlib(fotos, "Pregunta")
            subplots.assert_called_once_with(1, 1, figsize=(5, 4.5), squeeze=False)
            eje.imshow.assert_called_once()
            show.assert_called_once_with()
            close.assert_called_once_with(fig)
        self.assertIn("FOTO-0: falta la ruta", salida.getvalue())
        self.assertIn("FOTO-1: no se encontró", salida.getvalue())
        self.assertIn("FOTO-2: no se pudo leer", salida.getvalue())


if __name__ == "__main__":
    unittest.main()
