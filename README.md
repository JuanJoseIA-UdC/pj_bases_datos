# Sistema Híbrido Relacional-Vectorial para la Gestión y Consulta Inteligente de Evidencias Forenses Físicas y Digitales

**Universidad de Caldas · Bases de Datos Relacionales**

**Integrantes** · Juan José Ipia Achury y Jacobo González Márquez.

El proyecto integra expedientes judiciales, evidencias físicas y digitales, cadena de custodia, peritajes, documentos y fotografías en PostgreSQL. Permite consultar relaciones y metadatos, recuperar material por similitud y generar respuestas sustentadas en fragmentos recuperados. El experimento compara tres estrategias de fragmentación con RAGAS. El corpus es simulado y tiene fines académicos.

## Arquitectura

```mermaid
flowchart LR
    subgraph datos["Corpus simulado"]
        corpus["Expedientes, documentos, fotografías y preguntas"]
    end
    subgraph python["Procesamiento en Python"]
        carga["Validación y carga relacional"]
        fragmentacion["Chunking: fixed_size, sentence_aware y semantic"]
        miniLm["MiniLM · texto y preguntas"]
        openClip["OpenCLIP · fotografías y preguntas"]
        consultas["Consultas clásicas, vectoriales e híbridas"]
        rag["RAG · recuperación de contexto y generación"]
        ragas["RAGAS · evaluación de respuestas"]
    end
    subgraph persistencia["Persistencia"]
        neon[("Neon · PostgreSQL + pgvector")]
        archivos[("Manifiesto, telemetría y reportes")]
    end
    groq["Groq · inferencia del generador y del evaluador"]

    corpus --> carga --> neon
    corpus --> fragmentacion --> miniLm -->|"Vectores de 384 dimensiones"| neon
    corpus --> openClip -->|"Vectores de 512 dimensiones"| neon
    consultas <-->|"Filtros SQL y ranking coseno"| neon
    rag <-->|"Recupera fragmentos y guarda la ejecución"| neon
    rag -->|"Pregunta, respuesta y fragmentos usados"| ragas
    rag -.->|"Genera la respuesta"| groq
    ragas -.->|"Evalúa con el LLM"| groq
    ragas <-->|"Lee la respuesta de referencia y guarda métricas"| neon
    ragas --> archivos
```

El esquema contiene 15 tablas, restricciones y disparadores de integridad. En `transferencias_custodia` la evidencia se identifica a través de `embalaje_id` y `embalajes.evidencia_id`. `pgvector` almacena los embeddings normalizados y el esquema define dos índices HNSW con distancia coseno. Las consultas V/H de demostración ordenan exactamente todos los candidatos elegibles por distancia coseno (`<=>`) y UUID del embedding antes de aplicar el límite. [Esquema SQL](sql/schema.sql) · [Normalización](docs/normalizacion.md)

El texto se representa con `paraphrase-multilingual-MiniLM-L12-v2`. OpenCLIP usa `ViT-B-32`, pesos `openai` y QuickGELU. La fragmentación usa un tope común de 120 tokens de contenido, dentro de la ventana total de MiniLM. `fixed_size` solapa 16 tokens, `sentence_aware` agrupa hasta cinco oraciones con solapamiento de una si cabe y permite avanzar, y `semantic` agrupa oraciones consecutivas con similitud coseno de al menos 0,80. [Modelos](src/modelos.py) · [Protocolo experimental](docs/protocolo.md)

## Repositorio

| Ruta | Contenido |
| --- | --- |
| [data/parte1](data/parte1) y [data/parte2](data/parte2) | JSON del corpus, documentos TXT, fotografías JPG y preguntas con respuestas de referencia. |
| [scripts](scripts) | Prevalidación y carga relacional, adaptación histórica del corpus, normalización de fechas, validación SQL en PowerShell y validación de consultas híbridas. |
| [sql](sql) | Esquema inicial, pruebas con rollback, consultas de verificación y sustentación y migraciones históricas. |
| [src/ingesta](src/ingesta) | Fragmentación, embeddings de documentos y fotos, e ingesta vectorial. |
| [src/rag](src/rag) | Conexión, auditoría y vectorización de preguntas, recuperación y generación RAG. |
| [src/consultas](src/consultas) | CLI de las diez consultas y SQL parametrizado vectorial e híbrido. |
| [src/evaluacion](src/evaluacion) | Evaluación RAGAS, orquestación reanudable y reportes. |
| [docs](docs) y [notebooks](notebooks) | Protocolo, diccionario de datos, normalización, evidencia SQL y material de sustentación. |
| [requirements.txt](requirements.txt), [constraints-colab.txt](constraints-colab.txt), [requirements-demo.txt](requirements-demo.txt), [.env.example](.env.example) | Dependencias del experimento, restricciones de Colab, dependencias del notebook y plantilla de credenciales. |

## Instalación

Usa Git y Python. Python 3.13 es la versión con la que se verificó la suite local en Windows. Para ejecutar SQL desde la terminal instala el cliente `psql`. Puedes usar el SQL Editor de Neon como alternativa.

```bash
git clone --branch feat/ingesta-consultas https://github.com/JuanJoseIA-UdC/pj_bases_datos.git
cd pj_bases_datos
python -m venv .venv
```

En Linux, usa `python3 -m venv .venv` si el ejecutable se llama `python3`. Activa el entorno y copia la plantilla desde la raíz del repositorio.

| Entorno | Activar | Copiar plantilla |
| --- | --- | --- |
| PowerShell en Windows | `.\.venv\Scripts\Activate.ps1` | `Copy-Item .env.example .env` |
| Git Bash en Windows | `source .venv/Scripts/activate` | `cp .env.example .env` |
| Linux | `source .venv/bin/activate` | `cp .env.example .env` |

```bash
python -m pip install -r requirements.txt
```

En Colab CPU, ejecuta desde la raíz del clon o de una copia montada. El archivo fija las versiones observadas de parte del entorno. Pip resuelve las dependencias transitivas restantes.

```python
%pip install -r requirements.txt -c constraints-colab.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

- **`DATABASE_URL`** debe apuntar a la base y rama de Neon elegidas. Usa una conexión con TLS y el endpoint directo para el experimento, que emplea un bloqueo asesor de sesión.
- **`GROQ_API_KEY`** se requiere para generar respuestas y evaluar con el LLM. Las consultas C/V/H, las verificaciones de corpus y la sustentación con resultados persistidos se ejecutan sin esa clave.
- Completa `.env` localmente con valores propios. Las variables ya definidas en el entorno tienen prioridad para la CLI de Python. Git ignora `.env`. Si ejecutas la CLI desde Colab, pon los secretos a disposición del proceso mediante el entorno.
- Los módulos que calculan vectores requieren los checkpoints verificados de MiniLM y OpenCLIP, con acceso a los archivos del modelo la primera vez o a la caché correspondiente. La sección de sustentación incluye la instalación para ejecutar únicamente el notebook con los vectores persistidos.

## Preparar una base vacía

Ejecuta la instalación del esquema y la ingesta en una **rama de Neon desechable y separada de la base preparada o experimental**. Comprueba en Neon la rama, la base elegida, el esquema `public` y el inventario antes de ejecutar cualquier comando con `--apply`. Para una base ya preparada, empieza en [Consultas de demostración](#consultas-de-demostración).

### Esquema y carga relacional

1. Valida el corpus local sin dependencias externas ni credenciales.

   ```bash
   python scripts/02_validar_corpus.py
   python scripts/00_seed_relacional.py --validate-only
   ```

2. Ejecuta [sql/schema.sql](sql/schema.sql) en una base vacía con disponibilidad de pgvector y permisos para crear la extensión. El propio archivo habilita `vector` y confirma el DDL. Puedes pegarlo en el SQL Editor de Neon o usar uno de estos comandos con `DATABASE_URL` configurada como variable del proceso. `psql` requiere esa variable aparte de `.env`.

   ```powershell
   psql "$env:DATABASE_URL" -X -v ON_ERROR_STOP=1 -f sql/schema.sql
   ```

   ```bash
   psql "$DATABASE_URL" -X -v ON_ERROR_STOP=1 -f sql/schema.sql
   ```

   Para comprobar las reglas del esquema, usa los mismos parámetros de `psql` con `-f sql/pruebas_schema.sql` o ejecuta ese archivo en el SQL Editor. Las inserciones de prueba terminan en `ROLLBACK`. Para una base nueva basta el esquema actual. `sql/migracion_fase0.sql` corresponde a un esquema histórico de 14 tablas vacío. `sql/migracion_f05_3fn.sql` corresponde al esquema anterior de 15 tablas y conserva las transferencias al derivar la evidencia a través del embalaje. [Pruebas de esquema](sql/pruebas_schema.sql) · [Normalización y migración](docs/normalizacion.md#32-custodia-y-embalaje-corrección-f05)

3. Simula la carga y revisa que la conciliación alcance los 305 registros esperados. El primer comando revierte la transacción. El segundo confirma después de verificar coincidencia de atributos y conteos bajo bloqueo de escritura en las diez tablas del corpus. Cualquier discrepancia o sobrante se reporta y revierte la operación.

   ```bash
   python scripts/00_seed_relacional.py
   python scripts/00_seed_relacional.py --apply
   ```

### Preguntas e ingesta vectorial

1. Audita las modalidades MiniLM y CLIP en solo lectura. El informe queda en `outputs/auditoria_preguntas.json`. La salida `0` indica compatibilidad, `2` indica vectores faltantes o incompatibles y `1` indica un fallo de ejecución.

   ```bash
   python -m src.rag.vectorizar_preguntas --auditar --dispositivo cpu --resumen auditoria_preguntas.json
   ```

2. En la rama nueva, con preguntas recién cargadas, prueba la actualización con rollback. Confírmala solo después de revisar el resumen. Vuelve a auditar antes de usar el informe en la ingesta.

   ```bash
   python -m src.rag.vectorizar_preguntas --actualizar ambos --dispositivo cpu --resumen prueba_preguntas.json
   python -m src.rag.vectorizar_preguntas --actualizar ambos --dispositivo cpu --apply --resumen preguntas_aplicadas.json
   python -m src.rag.vectorizar_preguntas --auditar --dispositivo cpu --resumen auditoria_preguntas.json
   ```

   `--actualizar` admite `minilm`, `clip` o `ambos`. MiniLM conserva vectores compatibles y CLIP recalcula los seleccionados. El código bloquea los cambios en preguntas que ya tienen consultas o evaluaciones asociadas cuando la operación cambiaría sus vectores.

3. Ejecuta primero el piloto en la rama aislada. El ejemplo selecciona dos expedientes, cinco documentos y cinco fotos de la parte 1, con fuentes de ambos expedientes en cada modalidad. Puedes añadir `--inventario` para verificar la selección contra Neon antes de cargar modelos. El comando de abajo calcula e intenta persistir los vectores y finalmente revierte. Para un piloto con commit, añade `--apply --informe-preguntas outputs/auditoria_preguntas.json` al comando de prueba. El protocolo registra los conteos del piloto histórico.

   ```bash
   python -m src.ingesta.vectorizar --piloto --modalidad ambos --dispositivo cpu --expediente EXP-001 --expediente EXP-002 --documento data/parte1/documentos/doc_01.txt --documento data/parte1/documentos/doc_02.txt --documento data/parte1/documentos/doc_03.txt --documento data/parte1/documentos/doc_04.txt --documento data/parte1/documentos/doc_05.txt --foto FOTO-001 --foto FOTO-002 --foto FOTO-003 --foto FOTO-006 --foto FOTO-007 --resumen ingesta_piloto.json
   ```

4. Para la ingesta completa, omite los selectores del piloto. Revisa el resumen de la prueba con rollback y confirma con el informe de preguntas compatible con la misma base. `--apply` valida los UUID, las huellas y los vectores vigentes. El cargador reutiliza registros compatibles y rechaza discrepancias. Si el estado del commit se informa como `INDETERMINADO`, verifica la persistencia antes de reintentar.

   ```bash
   python -m src.ingesta.vectorizar --completo --modalidad ambos --dispositivo cpu --resumen prueba_ingesta_completa.json
   python -m src.ingesta.vectorizar --completo --modalidad ambos --dispositivo cpu --apply --informe-preguntas outputs/auditoria_preguntas.json --resumen ingesta_completa.json
   ```

## Corpus e ingesta verificada

| Registros relacionales | Total | Vectores y fragmentos | Total |
| --- | ---: | --- | ---: |
| Expedientes | 14 | Fragmentos `fixed_size` | 325 |
| Funcionarios | 33 | Fragmentos `sentence_aware` | 440 |
| Evidencias | 26 | Fragmentos `semantic` | 1147 |
| Embalajes | 26 | Embeddings textuales | 1912 |
| Transferencias | 48 | Embeddings visuales | 60 |
| Peritajes | 14 | Vectores de preguntas (20 MiniLM y 20 OpenCLIP) | 40 |
| Asociaciones de evidencias analizadas | 24 | **Total de vectores** | **2012** |
| Documentos | 40 | | |
| Fotografías | 60 | | |
| Preguntas | 20 | | |

Los dos validadores locales comprueban los 305 registros relacionales. Los conteos vectoriales corresponden a la ingesta completa ya verificada en Neon. `embeddings_texto` tiene un vector por fragmento y `preguntas` contiene `embedding_texto` y `embedding_clip`. [Guía de sustentación](docs/guia_sustentacion.md) · [Diccionario de datos](docs/diccionario_datos.md)

## Consultas de demostración

Ejecuta desde la raíz con `DATABASE_URL` de la base preparada. Las diez consultas abren transacciones de solo lectura y reutilizan los vectores persistidos.

| Código | Consulta |
| --- | --- |
| C01 | Fotografías por radicado y etiqueta exacta en `embeddings_imagen.metadata.etiquetas`. |
| C02 | Cronología de custodia por precinto de embalaje. |
| C03 | Conteo de evidencias por estado. |
| V01 | Pregunta a fragmentos MiniLM por estrategia en el corpus. |
| V02 | Foto a fotos OpenCLIP, excluyendo la foto de referencia. |
| V03 | Pregunta a fotos en el espacio compartido de OpenCLIP. |
| H01 | Pregunta a fragmentos MiniLM, limitados a un expediente y sus peritajes. |
| H02 | Pregunta a fragmentos MiniLM de documentos de peritajes de una disciplina. |
| H03 | Foto a fotos OpenCLIP con etiqueta exacta, excluyendo la foto de referencia. |
| H04 | Pregunta a fotos OpenCLIP de un expediente, vía fotografía–evidencia–expediente. |

Los comandos usan los UUID de preguntas de la base de sustentación. En una base creada desde cero, consulta los UUID correspondientes y pásalos a V01, V03, H01, H02 y H04. Para el primer UUID busca la pregunta sobre el **número de sello de la huella de la vitrina**. Para el segundo, la pregunta sobre **cómo se desarrolló la custodia de la huella y por qué el dictamen PER-001-A no identificó a una persona**.

```sql
SELECT p.id, p.texto_pregunta
FROM public.preguntas AS p
JOIN public.expedientes_judiciales AS e ON e.id = p.expediente_id
WHERE e.codigo_radicado = 'EXP-001'
ORDER BY p.texto_pregunta;
```

En una base recargada, ejecuta individualmente las consultas con sus UUID. Los grupos toman referencias predefinidas y `--pregunta-id` solo permite una referencia compartida por ejecución, mientras que H02 usa una pregunta distinta.

```bash
python -m src.consultas.pruebas_consultas --consulta C01 --radicado EXP-001 --etiqueta macro --csv
python -m src.consultas.pruebas_consultas --consulta C02 --precinto SELLO-98421 --csv
python -m src.consultas.pruebas_consultas --consulta C03 --csv
python -m src.consultas.pruebas_consultas --consulta V01 --pregunta-id 08efdcfa-13d0-4611-8606-f0eae6187df3 --estrategia sentence_aware --top-k 5 --csv
python -m src.consultas.pruebas_consultas --consulta V02 --codigo-foto FOTO-002 --top-k 5 --csv
python -m src.consultas.pruebas_consultas --consulta V03 --pregunta-id 08efdcfa-13d0-4611-8606-f0eae6187df3 --top-k 5 --csv
python -m src.consultas.pruebas_consultas --consulta H01 --pregunta-id 08efdcfa-13d0-4611-8606-f0eae6187df3 --radicado EXP-001 --estrategia sentence_aware --top-k 5 --csv
python -m src.consultas.pruebas_consultas --consulta H02 --pregunta-id 56e8d16d-d227-40cd-84e7-1cb0803afe03 --tipo-peritaje lofoscopia --estrategia sentence_aware --top-k 5 --csv
python -m src.consultas.pruebas_consultas --consulta H03 --codigo-foto FOTO-002 --etiqueta macro --top-k 5 --csv
python -m src.consultas.pruebas_consultas --consulta H04 --pregunta-id 08efdcfa-13d0-4611-8606-f0eae6187df3 --radicado EXP-001 --top-k 5 --csv
```

En la base de sustentación, ejecuta por grupo con `todas` (clásicas), `vectoriales`, `hibridas` o `suite` (las diez).

```bash
python -m src.consultas.pruebas_consultas --consulta todas --csv
python -m src.consultas.pruebas_consultas --consulta vectoriales --csv
python -m src.consultas.pruebas_consultas --consulta hibridas --csv
python -m src.consultas.pruebas_consultas --consulta suite --csv
```

Cada ejecución genera un JSON por consulta con SQL parametrizado, parámetros, columnas, resultados, fecha UTC y duración de `execute` y `fetchall`. `--csv` agrega un CSV de las filas con encabezados, incluso con cero filas. Los archivos quedan en subdirectorios únicos de `outputs/consultas_clasicas/`, `outputs/consultas_vectoriales/`, `outputs/consultas_hibridas/` o `outputs/consultas_suite/`, según la selección. Las filas de búsquedas V/H incluyen posición, distancia y similitud (`1 - distancia_coseno`).

## Experimento RAGAS

El experimento empareja las mismas 20 preguntas (10 puntuales y 10 multipárrafo) con las tres estrategias, para **60 ejecuciones objetivo**. Cada ejecución recupera hasta cinco fragmentos con MiniLM (`top_k=5`), con filtro por estrategia y por el expediente de la pregunta. Usa `top_k_img=0` en la comparación. Las demostraciones que solicitan recuperación multimodal usan `top_k_img=2`. El generador recibe la pregunta y los fragmentos, y usa un prompt fijo que pide citar las fuentes. `ground_truth` se reserva para la evaluación.

| Parámetro | Configuración del orquestador |
| --- | --- |
| Generador y evaluador por defecto | Groq, `openai/gpt-oss-20b` en ambos roles, temperatura `0.0`. |
| Presupuesto de completado | 1024 tokens para generar y 2048 para evaluar. Razonamiento `low` con GPT-OSS. |
| Métricas obligatorias | `faithfulness` (sustento en los contextos), `answer_relevancy` (pertinencia de la respuesta), `context_recall` (cobertura de la respuesta de referencia). |
| Embeddings para relevancia | El evaluador verifica el mismo MiniLM. `answer_relevancy` usa `strictness=1`. |

### Persistencia y reanudación

- PostgreSQL guarda la generación en `consultas` y `resultados_recuperacion`, y la evaluación en `evaluaciones`. La generación se confirma antes de evaluar. El orquestador evita pares duplicados de `pregunta_id` y `estrategia_chunking` con un bloqueo asesor y una comprobación de los registros.
- El directorio predeterminado es `reports/` y se puede elegir mediante `--reports-dir`. Para una corrida en curso, conserva el directorio **original** en almacenamiento persistente, por ejemplo, una carpeta privada montada desde Drive en Colab. El directorio conserva `manifiesto_experimento.json`, `telemetria_experimento.jsonl`, `errores_experimento.jsonl` y, si se habilitaron métricas opcionales, `metricas_opcionales.csv`. Git ignora `reports/`, `outputs/` y esos cuatro archivos por nombre.
- El manifiesto verifica preguntas, inventario, parámetros, modelos, versiones y huella del código. Para reanudar con consultas ya persistidas se requiere el manifiesto original. La telemetría se vincula por UUID y huella del manifiesto y registra tiempos, uso de tokens y razón de finalización cuando están disponibles. PostgreSQL y los archivos se confirman por separado. La reconciliación recupera el estado de la base y deja como desconocida la telemetría de generación que nunca se escribió.
- El orquestador omite pares con tres métricas válidas. Para consultas existentes con evaluación ausente, nula o inválida, reintenta la evaluación sobre el mismo UUID utilizando la respuesta y los contextos persistidos. Los nulos se cuentan aparte y se excluyen del promedio de cada métrica. Las consultas que falten generan una respuesta antes de evaluarse.
- Los límites diarios de tokens de Groq pueden interrumpir el avance. Reanuda cuando la cuota lo permita, usando la misma base, configuración y directorio original. `--limit` acota el número de pares pendientes de una sesión y `--delay` controla la pausa, de cinco segundos por defecto. Verifica `completo: true`, `completas: 60` y ausencia de duplicados en el resumen. **Un código de salida `0` también puede corresponder a un lote parcial sin errores.**

Ejemplo de reanudación futura con la configuración predeterminada, cuando esta coincida con la del manifiesto. Sustituye el marcador por la carpeta persistente original.

```bash
python -m src.evaluacion.correr_experimento --reports-dir "<directorio-persistente-original>" --limit 5
```

### Reportes y estado

Con el directorio original como destino, el generador de reportes lee las evaluaciones de Neon y la telemetría disponible en ese directorio. Exporta `detalle_evaluaciones.csv`, `resumen_estrategias.csv`, `resumen_estrategias.md` y dos gráficas PNG de barras y de caja. Este comando usa Neon y prescinde de nuevas llamadas a Groq.

```bash
python -m src.evaluacion.generar_reporte --output-dir "<directorio-persistente-original>"
```

El último estado parcial registra **30 consultas persistidas, 25 evaluaciones completas, 5 incompletas y 30 consultas pendientes de generación**. El límite diario de Groq interrumpió la corrida. Las métricas disponibles pueden representar tamaños de muestra distintos. La comparación definitiva se reserva para la corrida completa. [Protocolo experimental](docs/protocolo.md)

## Sustentación

El notebook usa transacciones de solo lectura sobre la base preparada. Consulta vectores, respuestas y métricas persistidas. No genera embeddings, no realiza llamadas a Groq y se ejecuta sin `GROQ_API_KEY`. Usa el notebook y el SQL de la misma copia del repositorio.

- [Consultas SQL de sustentación](sql/consultas_sustentacion.sql). Abre el archivo en el editor de Neon sobre la base de sustentación para ejecutar sus 19 consultas en solo lectura. En una base recargada, adapta en la sesión las referencias de preguntas según la sección de demostración. La celda 5 del notebook también requiere esos UUID propios para usar sus valores de demostración.
- [Guía de sustentación](docs/guia_sustentacion.md) y [protocolo](docs/protocolo.md). Incluyen la secuencia de demostración, los parámetros y el diseño de evaluación.

### VS Code y Jupyter

Desde la raíz del repositorio, ejecuta en PowerShell con Python 3.10 o posterior. Si `.venv` ya existe, reutilízalo.

```powershell
if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Edita `.env` en la raíz y completa `DATABASE_URL` para la base de sustentación. La cadena debe incluir `sslmode=require`, `sslmode=verify-ca` o `sslmode=verify-full`. También puedes definir `DATABASE_URL` en el entorno del kernel. Si ambos valores son distintos, corrige el que corresponde o deja una sola fuente. Para usar el archivo, puedes quitar la variable del PowerShell con `Remove-Item Env:DATABASE_URL -ErrorAction SilentlyContinue`. Reinicia el kernel y, si VS Code heredó el valor anterior, vuelve a abrirlo desde ese PowerShell.

En VS Code, ejecuta **Python: Select Interpreter** y elige `.venv\Scripts\python.exe`. Abre el notebook, usa **Seleccionar kernel** y elige el mismo Python. En Jupyter, selecciona el kernel de `.venv`. Ejecuta las seis celdas de código de arriba abajo. La primera muestra las versiones de PostgreSQL y pgvector, la base, el esquema, TLS del cliente, solo lectura, aislamiento y disponibilidad de funciones vectoriales. [Notebook de sustentación](notebooks/04_sustentacion.ipynb)

### Ejecución automatizada

Desde la raíz, registra el kernel dentro de `.venv` y ejecuta el notebook con `nbconvert`. El HTML se guarda en `outputs/sustentacion/`, que Git ignora.

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name sustentacion --display-name "Python (.venv sustentación)"
.\.venv\Scripts\python.exe -m nbconvert --to html --execute --ExecutePreprocessor.kernel_name=sustentacion --output-dir=outputs/sustentacion notebooks/04_sustentacion.ipynb
```

Mantén fuera del historial de Git las credenciales, los HTML privados y las salidas del notebook. Antes de guardar el notebook original, limpia las salidas de las celdas.

### Google Colab

Abre el notebook con una copia completa del repositorio en `/content/pj_bases_datos`. Si está en otra ubicación, monta la copia si hace falta y define `SUSTENTACION_ROOT` con la ruta a su raíz. En una celda auxiliar de la sesión ejecuta `%pip install -r /content/pj_bases_datos/requirements-demo.txt`, con la ruta que corresponda. En **Secrets**, agrega `DATABASE_URL` con un modo SSL admitido y concede acceso al notebook. Colab usa ese secreto cuando el entorno y el `.env` carecen de un valor. Ejecuta las seis celdas de código en orden.

La validación previa de T09.1 registró seis celdas y 19 consultas SQL correctas, con integridad relacional y vectorial conservada y cero modificaciones en Neon. Las demostraciones leen la base preparada y se pueden realizar sin nuevas llamadas a Groq.

## Limitaciones

- El corpus es simulado y pequeño. La similitud coseno mide cercanía en un espacio vectorial. La relevancia forense requiere revisión pericial.
- La recuperación visual con OpenCLIP es sensible al vocabulario español. Cuando una pregunta supera 75 tokens BPE de contenido, se usa ese prefijo más los tokens de inicio y fin. La búsqueda puede perder matices del texto truncado. `--strict-tokens` permite rechazar esas preguntas durante la vectorización.
- El evaluador LLM puede variar incluso con temperatura cero. Usar el mismo modelo para generar y evaluar puede sesgar las métricas.
- La disponibilidad de Neon, los modelos y la cuota de Groq condicionan la ejecución. La persistencia de PostgreSQL y la telemetría local son independientes. El estado parcial del experimento limita las comparaciones entre estrategias.

## Pruebas locales desde un clon limpio

Clona la rama de entrega, prepara el entorno de Python como se indica en [Instalación](#instalación) y ejecuta desde la raíz. Los dos validadores usan solo los archivos del corpus.

```bash
python scripts/02_validar_corpus.py
python scripts/00_seed_relacional.py --validate-only
```

La suite en `tests/` usa `unittest`, SQLite en memoria, modelos y clientes simulados y archivos temporales. Las pruebas simuladas se ejecutan sin `.env`, `DATABASE_URL` ni `GROQ_API_KEY`. Usa estos valores para mantener desactivadas las pruebas con modelos reales, el acceso de Hugging Face y la telemetría de RAGAS.

**PowerShell**

```powershell
$env:CHUNKING_MINILM = '0'
$env:EMBEDDINGS_REAL = '0'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:RAGAS_DO_NOT_TRACK = 'true'
python -m unittest discover -s tests
```

**Git Bash o Linux**

```bash
export CHUNKING_MINILM=0 EMBEDDINGS_REAL=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 RAGAS_DO_NOT_TRACK=true
python -m unittest discover -s tests
```

Con esa configuración se omiten cuatro pruebas. Dos de `test_chunking.py` necesitan MiniLM y se habilitan con `CHUNKING_MINILM=1`. Dos de `test_embeddings.py` necesitan los checkpoints reales de MiniLM y OpenCLIP y se habilitan con `EMBEDDINGS_REAL=1`. Ejecutarlas en modo sin conexión exige tener los checkpoints verificados en caché. Las pruebas de triggers e integridad en PostgreSQL son un paso separado y requieren una base desechable con pgvector. [Pruebas de esquema](sql/pruebas_schema.sql)

La validación de T09.3 ejecutó la suite desde una copia limpia con un entorno Python ya instalado. Quedan pendientes instalar las dependencias desde cero en Windows y Colab, ejecutar los casos con checkpoints reales y verificar el esquema y la sustentación sobre una base desechable.
