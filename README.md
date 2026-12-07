# Sistema Híbrido Relacional-Vectorial para Evidencias Forenses (RAG)

Proyecto final de Bases de Datos Relacionales, Universidad de Caldas.  
Dominio: gestión de expedientes judiciales, cadena de custodia de evidencias forenses físicas y digitales (datos ficticios) y recuperación aumentada por generación (RAG) con evaluación RAGAS.

## Entorno y arquitectura

El sistema opera sobre **Neon Serverless PostgreSQL** con la extensión **pgvector** habilitada de forma nativa:
- **Motor:** PostgreSQL en Neon Serverless (AWS). [Versión observada en el entorno de pruebas](docs/protocolo.md#7-entorno-y-reproducibilidad)
- **Extensión vectorial:** `pgvector` (`VECTOR(384)` para texto y `VECTOR(512)` para imágenes)
- **Embeddings de texto (español):** `paraphrase-multilingual-MiniLM-L12-v2` (384 dims)
- **Embeddings multimodales (imagen / texto-imagen):** OpenCLIP `ViT-B-32`, pesos `openai` y QuickGELU en ambas torres (512 dims)
- **LLM generador (RAG):** Groq API (`openai/gpt-oss-20b`, `temperature = 0.0`)

## Contenido del repositorio

`pj_bases_datos/` es la raíz del repositorio: contiene `.git/`, este README,
`.gitignore`, `requirements.txt`, `.env.example` y las carpetas `data/`, `docs/`,
`scripts/`, `sql/` y `src/`. No se necesita una carpeta contenedora adicional.
Las rutas `data/parte1/...` y `data/parte2/...` del corpus son relativas a esta raíz.

| Archivo / Carpeta | Propósito |
|---|---|
| `.env.example` | Plantilla de variables de entorno (`DATABASE_URL` y `GROQ_API_KEY`), sin credenciales reales. |
| `requirements.txt` | Dependencias de Python para carga relacional, embeddings, pipeline RAG y evaluación RAGAS. |
| `sql/schema.sql` | DDL de 15 tablas (incluye `preguntas` con `ground_truth`), restricciones, triggers de custodia e integridad y dos índices HNSW coseno. |
| `sql/pruebas_schema.sql` | Casos válidos e inválidos con datos ficticios y `ROLLBACK`. |
| `scripts/validar_entrega.ps1` | Aplicación del esquema y ejecución de pruebas de integridad en Neon desde PowerShell. |
| `scripts/00_seed_relacional.py` | Prevalidación local y carga estrictamente idempotente; rechaza diferencias y concilia los 305 registros antes de confirmar. |
| `sql/migracion_f05_3fn.sql` | Migración del esquema anterior de 15 tablas para derivar la evidencia desde el embalaje en transferencias, conservando el historial. |
| `data/` | Corpus ficticio dividido en `parte1/` y `parte2/` (expedientes, documentos `.txt`, fotografías y preguntas de evaluación). |
| `docs/protocolo.md` | Protocolo experimental para comparar las estrategias de chunking (`fixed_size`, `sentence_aware`, `semantic`). |

## Configuración inicial

Requisitos: Python 3.10 o posterior, cliente `psql` (opcional para scripts SQL) y acceso a una base de datos en **Neon Serverless** con `pgvector`.

1. Clonar el repositorio en una carpeta llamada `pj_bases_datos`, entrar en esa raíz (donde está este README) y crear el archivo `.env` a partir de la plantilla:
   ```powershell
   Copy-Item .env.example .env
   ```
   Luego completar `DATABASE_URL` (conexión directa a Neon) y `GROQ_API_KEY` dentro de `.env`.

2. Crear un entorno virtual e instalar las dependencias de Python:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   En Git Bash, activar el entorno con `source .venv/Scripts/activate`.
   Si se cambia la ubicación del proyecto, recrear `.venv` en la nueva raíz
   e instalar las dependencias; no reutilizar sus ejecutables desde la ruta anterior.

3. Para una base nueva y vacía, ejecutar `sql/schema.sql` con `psql -X -v ON_ERROR_STOP=1` o desde el SQL Editor de Neon. Para una base existente, seguir la sección de migración antes de usar el cargador actualizado.

4. Prevalidar el corpus completo antes de cualquier conexión (no requiere dependencias de red ni lee `.env`):
   ```powershell
   python scripts/00_seed_relacional.py --validate-only
   ```

5. El comando de carga sin `--apply` prueba y revierte la transacción:
   ```powershell
   python scripts/00_seed_relacional.py
   ```
   Para persistir los datos se requiere añadir explícitamente `--apply`, después de validar el destino y el esquema. Ambos corpus y los TXT se leen en una instantánea antes de abrir la conexión. Cada registro existente debe coincidir en todos sus atributos relacionales; las discrepancias producen error y `ROLLBACK`, sin actualizaciones automáticas.

   El cargador requiere una base dedicada al corpus: comprueba los diez conteos acordados (305 registros) y rechaza sobrantes, sin borrarlos. Durante la transacción bloquea escrituras en esas diez tablas para mantener estable la verificación y la conciliación. Los embeddings, consultas y evaluaciones no forman parte de ese conteo ni se sobrescriben.

### Custodia en 3FN y actualización de bases existentes

En el esquema nuevo, `transferencias_custodia` conserva `embalaje_id` y obtiene la evidencia mediante `JOIN embalajes`. Ya no contiene `evidencia_id`. El origen del embalaje es inmutable y el custodio vigente se deriva de las transferencias de todos sus embalajes.

- Base nueva: usar el `sql/schema.sql` actual; no aplicar después la migración F05.
- Base con el esquema anterior de 15 tablas: preparar y probar `sql/migracion_f05_3fn.sql` en una copia desechable. Rechaza datos incoherentes y verifica la conservación de todos los eventos antes/después.
- Esquema histórico de 14 tablas vacío: la migración histórica `sql/migracion_fase0.sql` sigue siendo el primer paso; la migración F05 se aplica después. No sirve para migrar 14 tablas con datos.

Editar estos archivos no despliega la migración. El cargador actualizado necesita el esquema normalizado; no es compatible con una base que conserve la columna redundante obligatoria.

## Protocolo experimental

El tope experimental es de **120 tokens de contenido por fragmento**. La secuencia completa debe caber en la ventana efectiva de MiniLM. Se recuperan hasta cinco fragmentos por consulta, con `top_k_img = 0` en RAGAS y `top_k_img = 2` en las demostraciones visuales. El piloto de ingesta verificó la reversión y la persistencia en una rama aislada de Neon. [Protocolo experimental y revisiones de los checkpoints](docs/protocolo.md)

### Auditoría y actualización de preguntas

Desde la raíz del repositorio, auditar las dos modalidades en modo de solo lectura.

```powershell
python -m src.rag.vectorizar_preguntas --auditar --dispositivo cpu --resumen auditoria_preguntas.json
```

El informe en `outputs/` incluye la configuración, los UUID, las huellas, los conteos de tokens y las comparaciones. La salida `0` indica una auditoría sin incompatibilidades, `2` señala hallazgos y `1` indica un fallo de ejecución. MiniLM usa la pregunta completa dentro de su contexto efectivo. CLIP usa un prefijo de hasta 75 tokens BPE de contenido más SOT y EOT. En español, los matices del vocabulario y del texto que quede fuera del prefijo pueden afectar la búsqueda visual.

Probar una actualización selectiva con `ROLLBACK` al terminar.

```powershell
python -m src.rag.vectorizar_preguntas --actualizar minilm --dispositivo cpu --resumen prueba_minilm.json
python -m src.rag.vectorizar_preguntas --actualizar clip --dispositivo cpu --resumen prueba_clip.json
python -m src.rag.vectorizar_preguntas --actualizar ambos --dispositivo cpu --resumen prueba_ambos.json
```

Para confirmar se usa `--apply` con la modalidad elegida. MiniLM conserva los vectores compatibles y CLIP regenera todos los seleccionados. La operación se detiene si hay consultas o evaluaciones previas para una pregunta que cambiaría.

```powershell
python -m src.rag.vectorizar_preguntas --actualizar minilm --apply --dispositivo cpu --resumen aplicado_minilm.json
python -m src.rag.vectorizar_preguntas --actualizar clip --apply --dispositivo cpu --resumen aplicado_clip.json
python -m src.rag.vectorizar_preguntas --actualizar ambos --apply --dispositivo cpu --resumen aplicado_ambos.json
```

Después de una actualización selectiva, ejecutar de nuevo la auditoría de ambas modalidades para obtener un informe común. La ingesta persistente comprueba las huellas y los UUID contra los vectores vigentes en Neon.

```powershell
python -m src.ingesta.vectorizar --completo --modalidad ambos --dispositivo cpu --apply --informe-preguntas outputs/auditoria_preguntas.json --resumen ingesta_completa.json
```

`.env` y `outputs/` están excluidos de Git para evitar exponer credenciales o artefactos locales.

## Consultas relacionales clásicas (T06)

Para validar las consultas en Google Colab, ejecutar desde la raíz del repositorio con `DATABASE_URL` de la rama `entrega2-piloto` configurada en el entorno. Cada consulta se ejecuta en una transacción de solo lectura.

```shell
python -m src.consultas.pruebas_consultas --help
python -m src.consultas.pruebas_consultas --consulta todas --csv
python -m src.consultas.pruebas_consultas --consulta C01 --radicado EXP-001 --etiqueta macro --csv
python -m src.consultas.pruebas_consultas --consulta C02 --precinto SELLO-98421 --csv
python -m src.consultas.pruebas_consultas --consulta C03 --csv
```

| Consulta | Parámetros y referencias del corpus | Resultado esperado según los JSON |
| --- | --- | --- |
| C01 | `EXP-001` y `macro` en [el catálogo fotográfico de la parte 1](data/parte1/imagenes_meta.json) | `FOTO-002`, asociada a `EV-001-A`. Otros expedientes también usan la etiqueta `macro`. |
| C02 | `SELLO-98421` en [los expedientes de la parte 1](data/parte1/expedientes.json) | Tres transferencias de `EV-001-A` en `EXP-001`. `EMB-001-A` es el código del corpus. La consulta retorna el UUID asignado al embalaje en PostgreSQL. |
| C03 | Todas las evidencias de [la parte 1](data/parte1/expedientes.json) y [la parte 2](data/parte2/expedientes.json) | `en_custodia` (14), `en_laboratorio` (11) y `en_peritaje` (1), para un total de 26. |

C01 combina relaciones SQL con un filtro de pertenencia exacta sobre el arreglo JSONB `embeddings_imagen.metadata.etiquetas`. Selecciona los metadatos de una fila coincidente por foto en orden de modelo e identificador. C02 obtiene la evidencia a través del embalaje y ordena por fecha e identificador de transferencia. C03 agrupa todas las filas de `evidencias` y ordena por estado.

Cada ejecución crea un directorio propio dentro de `outputs/consultas_clasicas/`. El JSON de cada consulta incluye identificador, tipo, objetivo, SQL parametrizado, parámetros, columnas, cantidad de filas, resultados completos, fecha UTC y duración en milisegundos. `time.perf_counter` mide desde el envío del `SELECT` hasta que el cliente termina de obtener las filas. La conexión, el inicio y cierre de la transacción y la escritura de los informes quedan fuera de ese intervalo. Con `--csv` se exportan las filas con encabezados, incluso cuando el resultado está vacío.

## Consultas vectoriales puras (T07)

Para la validación en Google Colab, ejecuta estos comandos desde la raíz del repositorio con `DATABASE_URL` de la rama de Neon donde quedó el corpus auditado en T05. `--consulta todas` sigue seleccionando C01, C02 y C03. `--consulta vectoriales` selecciona V01, V02 y V03.

```shell
python -m src.consultas.pruebas_consultas --consulta vectoriales --csv
python -m src.consultas.pruebas_consultas --consulta V01 --pregunta-id 08efdcfa-13d0-4611-8606-f0eae6187df3 --estrategia sentence_aware --top-k 5 --csv
python -m src.consultas.pruebas_consultas --consulta V02 --codigo-foto FOTO-002 --top-k 5 --csv
python -m src.consultas.pruebas_consultas --consulta V03 --pregunta-id 08efdcfa-13d0-4611-8606-f0eae6187df3 --top-k 5 --csv
python -m src.consultas.pruebas_consultas --consulta V01 --estrategia fixed_size --csv
python -m src.consultas.pruebas_consultas --consulta V01 --estrategia semantic --csv
```

| Consulta | Referencia predeterminada | Espacio vectorial |
| --- | --- | --- |
| V01 · texto a texto | Pregunta sobre el número de sello de la huella de la vitrina principal de `EXP-001`. Estrategia `sentence_aware`. | `preguntas.embedding_texto` frente a `embeddings_texto.embedding`, MiniLM multilingüe de 384 dimensiones. |
| V02 · imagen a imagen | `FOTO-002`, detalle de la huella de `EV-001-A`. La foto de referencia se excluye de los candidatos. | `embeddings_imagen.embedding` frente a otros embeddings visuales de OpenCLIP, 512 dimensiones. |
| V03 · texto a imagen | La misma pregunta que V01. | `preguntas.embedding_clip` frente a `embeddings_imagen.embedding`, 512 dimensiones del espacio compartido de OpenCLIP. |

Las tres consultas usan `top_k=5` por defecto. `--pregunta-id` se aplica a V01 y V03, `--codigo-foto` a V02 y `--estrategia` a V01. El modo `vectoriales` comparte la pregunta y el límite entre las consultas a las que corresponden.

V03 reutiliza el embedding textual CLIP generado y auditado en T03.1 y T05. Cada búsqueda se resuelve con los vectores almacenados. El SQL comprueba existencia, dimensión y norma L2 de la referencia. Los embeddings del corpus también se comprueban por modelo, revisión, SHA-256 y metadatos de configuración. Para OpenCLIP se exige ViT-B-32 con pesos `openai` y QuickGELU. `preguntas` solo almacena los vectores, por lo que su procedencia depende de la auditoría previa. Las constantes de los checkpoints están en [el contrato de modelos](src/modelos.py).

El SQL evalúa todos los candidatos compatibles con `<=>` y aplica el límite después de ordenar por distancia ascendente y UUID del embedding. Conserva la precisión original y calcula `score_similitud = 1 - distancia_coseno`, incluidos los valores negativos. El expediente, la evidencia y las etiquetas se devuelven como metadatos descriptivos. En V01, el expediente se obtiene del documento o de su peritaje. Cada búsqueda abarca todo el corpus compatible por estrategia y modelo sin filtrar por expediente, contenido, etiqueta, fecha ni tipo de evidencia.

Cada `SELECT` se ejecuta en una transacción de solo lectura. Un problema con la referencia produce un error de CLI con código 1. Una referencia válida sin coincidencias produce un informe de cero filas. Los informes se guardan en `outputs/consultas_vectoriales/<fecha-UTC>-<uuid>/`. Cada `V0x.json` incluye los mismos campos de T06 más `modelo_referencia` y `dimension`. `parametros` contiene los valores enlazados al SQL, incluida `estrategia_chunking` en V01. Cada fila contiene sus identificadores, metadatos, distancia, similitud y posición. `--csv` agrega un `V0x.csv` con esas filas y sus encabezados. La duración mide `execute` y `fetchall`, incluida la comprobación de la referencia dentro del `SELECT`.

Para consultar el SQL completo que se envía al servidor desde Python, con los marcadores de parámetros de Psycopg, ejecuta este comando sin abrir una conexión.

```shell
python -c "from src.consultas.sql_vectorial import SQL_V01, SQL_V02, SQL_V03; print(SQL_V01, SQL_V02, SQL_V03, sep=chr(10)*2)"
```

## Consultas híbridas (T08)

| Consulta | Parámetros de demostración | Relación y filtro antes del ranking |
| --- | --- | --- |
| H01 · texto a texto por expediente | Pregunta `08efdcfa-13d0-4611-8606-f0eae6187df3`, `EXP-001`, `sentence_aware`, `top_k=5`. | El documento apunta directamente al expediente o a un peritaje que pertenece al expediente. La restricción XOR asegura una sola ruta. Usa la misma referencia MiniLM de 384 dimensiones que V01. |
| H02 · texto a texto por disciplina | Pregunta `56e8d16d-d227-40cd-84e7-1cb0803afe03`, `lofoscopia`, `sentence_aware`, `top_k=5`. | El documento está vinculado a `peritajes`, donde `disciplina` identifica el tipo, y el peritaje determina el expediente. La pregunta se refiere al dictamen `PER-001-A` y se cotejó por SHA-256 con la auditoría de preguntas. Usa MiniLM de 384 dimensiones. |
| H03 · imagen a imagen por etiqueta | `FOTO-002`, etiqueta `macro`, `top_k=5`. | Busca en todos los expedientes. Exige que el arreglo `embeddings_imagen.metadata.etiquetas` contenga la cadena exacta y excluye la foto de referencia antes del ranking. Usa OpenCLIP de 512 dimensiones. |
| H04 · texto a imagen por expediente | Pregunta `08efdcfa-13d0-4611-8606-f0eae6187df3`, `EXP-001`, `top_k=5`. | Resuelve el expediente por fotografía → evidencia → expediente. Usa el mismo `preguntas.embedding_clip` de 512 dimensiones que V03. |

Ejecuta estos comandos desde la raíz del repositorio con `DATABASE_URL` de la rama de Neon que contiene el corpus auditado.

```shell
python -m src.consultas.pruebas_consultas --consulta hibridas --csv
python -m src.consultas.pruebas_consultas --consulta suite --csv
python -m src.consultas.pruebas_consultas --consulta H01 --pregunta-id 08efdcfa-13d0-4611-8606-f0eae6187df3 --radicado EXP-001 --estrategia sentence_aware --top-k 5 --csv
python -m src.consultas.pruebas_consultas --consulta H02 --pregunta-id 56e8d16d-d227-40cd-84e7-1cb0803afe03 --tipo-peritaje lofoscopia --estrategia sentence_aware --top-k 5 --csv
python -m src.consultas.pruebas_consultas --consulta H03 --codigo-foto FOTO-002 --etiqueta macro --top-k 5 --csv
python -m src.consultas.pruebas_consultas --consulta H04 --pregunta-id 08efdcfa-13d0-4611-8606-f0eae6187df3 --radicado EXP-001 --top-k 5 --csv
```

`--consulta hibridas` ejecuta H01–H04 y `--consulta suite` ejecuta C01–C03, V01–V03 y H01–H04. `--consulta todas` selecciona las tres clásicas y `--consulta vectoriales` selecciona las tres vectoriales. En una ejecución conjunta, un parámetro explícito se aplica a cada consulta que lo admite. Por ejemplo, `--pregunta-id` en `hibridas` sustituye las preguntas predeterminadas de H01, H02 y H04.

El SQL de T08 reutiliza las comprobaciones de T07 para dimensión, norma L2, identidad, revisión, SHA-256 y configuración del modelo. Ordena todos los candidatos elegibles por distancia coseno `<=>` y UUID del embedding antes de tomar `top_k`. El score es `1 - distancia_coseno` y conserva valores negativos. Una referencia inválida genera un error con código 1. Con una referencia válida se recuperan hasta `top_k` candidatos, incluidos cero cuando el filtro no coincide con ningún candidato compatible.

Cada consulta corre en una transacción de solo lectura. Los informes JSON incluyen `tipo: hibrida`, el SQL, los parámetros enlazados, el modelo, la dimensión, la fecha UTC, la duración y las filas ordenadas con distancia, similitud y posición. `--csv` agrega un CSV por consulta. Los informes híbridos se guardan en `outputs/consultas_hibridas/<fecha-UTC>-<uuid>/`. La suite completa guarda los diez informes juntos en `outputs/consultas_suite/<fecha-UTC>-<uuid>/`. Como en T06 y T07, la duración comprende `execute` y `fetchall`.

El SQL completo de las cuatro consultas se puede imprimir sin abrir una conexión.

```shell
python -c "from src.consultas.sql_hibrido import SQL_H01, SQL_H02, SQL_H03, SQL_H04; print(SQL_H01, SQL_H02, SQL_H03, SQL_H04, sep=chr(10)*2)"
```

### Validación en una celda de Colab

Desde la raíz de la copia que contiene T08, con `DATABASE_URL` configurada en el entorno de Colab, ejecuta esta celda.

```python
import subprocess
import sys

subprocess.run([sys.executable, "-m", "scripts.validar_consultas_hibridas"], check=True)
```

La ejecución corre H01–H04 con sus parámetros de demostración y calcula los rankings completos con SQL independiente. Compara UUID, posición, distancia y similitud, verifica los filtros de cada fila y registra cuántos candidatos elegibles y resultados recuperados hay por consulta. Escribe los cuatro informes y `resumen.json` en `outputs/consultas_hibridas/validacion-<fecha-UTC>-<uuid>/`. El proceso termina con código 1 si falla alguna comprobación.
