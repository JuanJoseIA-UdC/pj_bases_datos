# T09.2 — Auditoría final y documentación técnica

Rama `feat/ingesta-consultas`, base auditada `3387e8f`. La rama de seguimiento local `origin/feat/ingesta-consultas` apuntaba al mismo commit. La verificación desde un clon limpio se hizo con un paquete Git local de esa rama.

## Diagnóstico general

El árbol versionado contiene 149 archivos, incluidos el corpus de ambas partes, los módulos de producción, los scripts de carga y validación, el DDL, las migraciones históricas, el notebook y la documentación. Los módulos separan carga y fragmentación, vectorización, consultas C/V/H, RAG y evaluación. Las rutas productivas se resuelven a partir de la raíz del repositorio. El corpus usa rutas relativas para TXT y JPG. La ruta `/content/pj_bases_datos` del notebook es un valor de respaldo de Colab, con detección desde el directorio actual y opción `SUSTENTACION_ROOT`. El ejemplo de Drive de la guía es configurable. La evidencia SQL histórica contiene rutas temporales de su ejecución. [README](../README.md) · [Notebook](../notebooks/04_sustentacion.ipynb) · [Esquema](../sql/schema.sql)

El clon limpio contiene todo lo necesario para validar el corpus y revisar o instalar el esquema. Los dos validadores pasaron sobre las dos partes, con 305 registros relacionales esperados, 40 documentos, 60 fotografías y 20 preguntas. La demostración completa requiere la base preparada o una nueva ingesta en una rama aislada, con las referencias de preguntas correspondientes. La validación previa de T09.1 registró seis celdas y 19 consultas SQL correctas en Neon, con integridad conservada y cero modificaciones. El último avance de RAGAS sigue siendo parcial, con 30 consultas persistidas, 25 evaluaciones completas, 5 incompletas y 30 pendientes de generación. [Guía de sustentación](guia_sustentacion.md) · [Protocolo](protocolo.md)

## Problemas confirmados

| Gravedad | Hallazgo e impacto |
| --- | --- |
| Alta | La regla `/tests/` de [.gitignore](../.gitignore) excluye ocho módulos de pruebas Python. Un clon limpio trae los validadores del corpus y las pruebas SQL, pero carece de la suite unitaria y de integración simulada. |
| Alta | La CLI C/V/H, el notebook y el SQL de sustentación usan UUID de preguntas de la base preparada. El seed inserta las preguntas con clave natural `texto_pregunta` y PostgreSQL asigna el UUID. En una carga nueva, las consultas que reciben una pregunta como referencia requieren los UUID de esa base. El README documenta cómo encontrarlos y pasarlos a la CLI. [Seed](../scripts/00_seed_relacional.py) · [CLI](../src/consultas/pruebas_consultas.py) · [SQL de sustentación](../sql/consultas_sustentacion.sql) |
| Alta | El orquestador exige el manifiesto original cuando ya existen consultas y comprueba las versiones del entorno. Las dependencias mínimas y las restricciones parciales permiten instalar un entorno diferente. Además, el directorio predeterminado `reports/` queda visible para Git y puede perderse en un runtime efímero. El manifiesto y la telemetría del experimento en curso están ausentes de esta copia de trabajo. El README explica cómo elegir y conservar el directorio original. [Orquestador](../src/evaluacion/correr_experimento.py) · [Restricciones](../constraints-colab.txt) |
| Media | El [script PowerShell de entrega](../scripts/validar_entrega.ps1) invoca `psql` sin `-X` ni `ON_ERROR_STOP`. Depende del código de salida para detectar fallos, aunque un error SQL puede pasar sin un código distinto de cero. El README muestra los comandos directos con detención ante errores. |
| Media | [sql/verificar_datos.sql](../sql/verificar_datos.sql) enumera 14 tablas y omite `preguntas`. El esquema y el bloque de inventario de sustentación incluyen las 15. |
| Media | El [generador de reportes](../src/evaluacion/generar_reporte.py) toma sus filas de `evaluaciones` y presenta la desviación estándar como cero para un único dato válido. La sustentación deja la desviación muestral vacía con `n < 2`. El consolidado por tipo del generador muestra un `N` total aunque cada métrica puede tener distinto número de valores válidos. Para el cierre académico se debe verificar cobertura de los 60 pares aparte de los estadísticos del reporte. |
| Media | Con las dependencias locales resueltas aparecen avisos de obsolescencia en los imports de métricas de RAGAS. `requirements.txt` usa mínimos sin límites superiores. Un entorno nuevo puede resolver versiones con otra API, incluso si satisface los mínimos declarados. |
| Baja | La guía de Colab aún pide incorporar manualmente el notebook, el SQL y la guía a un clon remoto. Los tres ya están versionados en el commit auditado. La [evidencia SQL histórica](evidencias/validacion_sql.txt) registra las 14 tablas de una ejecución anterior y debe leerse como evidencia histórica. |
| Baja | Durante la auditoría aparecieron dos salidas locales de la primera celda del notebook y cambios en los metadatos del kernel. `HEAD` contiene el notebook sin salidas. El cambio local quedó intacto y la búsqueda de credenciales en ambos estados no señaló coincidencias. |

## Dependencias y plataformas

- `requirements.txt` declara 14 dependencias con versiones mínimas. En `.venv`, Python 3.13.7 y las 14 versiones instaladas satisfacen sus requisitos. `pip check` devolvió `No broken requirements found.`
- `constraints-colab.txt` fija 19 paquetes observados en Colab CPU, incluidos `torch` y `torchvision` con sufijo `+cpu`. Usa el índice de ruedas CPU señalado en el README. Las versiones del entorno local difieren de ese archivo para `datasets`, `sentence-transformers`, `transformers`, `torch`, `torchvision`, `numpy`, `pandas`, `huggingface-hub` y `pillow`. `torch`, `huggingface-hub` y `langchain-core` se importan directamente en producción y llegan por resolución transitiva en la instalación general. Conviene declararlas de forma explícita cuando se pueda revisar el entorno experimental.
- `ipykernel` e `IPython` faltan en `.venv` y en la lista de dependencias generales. El notebook local necesita el kernel. El README documenta la instalación opcional. `psql` es una herramienta externa y no estaba disponible en el `PATH` de la auditoría.
- PowerShell ejecutó los validadores y la suite sobre Windows. Revisé las rutas de activación de Git Bash y Linux. Git Bash no pudo iniciar en esta sesión por `CreateFileMapping, Win32 error 5`. La instalación de Colab se cotejó con el protocolo y sus restricciones. La resolución desde cero y la ejecución en Colab quedan pendientes.
- [.env.example](../.env.example) contiene marcadores de `DATABASE_URL` y `GROQ_API_KEY`. `.env` está ignorado. El escaneo por patrones de 162 versiones de archivos de texto alcanzables desde las referencias locales de Git no identificó candidatos de credenciales tras excluir los marcadores. Se revisaron el notebook versionado y las salidas que aparecieron localmente. Los valores del `.env` local se mantuvieron privados.

## Archivos ignorados y continuación en T09.3

| Ruta | Consecuencia en un clon limpio | Propuesta |
| --- | --- | --- |
| `tests/test_chunking.py`, `tests/test_correr_experimento.py`, `tests/test_embeddings.py`, `tests/test_evaluar_ragas.py`, `tests/test_integracion_bloques.py`, `tests/test_pruebas_consultas.py`, `tests/test_seed_relacional.py` y `tests/test_vectorizar.py` | Faltan las pruebas Python que cubren datos, modelos simulados, consultas, transacciones y reanudación. | Revisar fixtures y datos de prueba, retirar la regla `/tests/` en T09.3, versionar la suite y ejecutarla desde un clon con `python -m unittest discover -s tests`. Mantener las pruebas con modelos reales bajo sus opciones explícitas. |
| `outputs/auditoria_preguntas.json` | La ingesta vectorial con `--apply` necesita un informe válido que corresponda a los UUID y vectores de la base destino. El informe local existente pertenece a su propia base. | Regenerarlo en la rama de validación después de cargar y auditar sus preguntas. Mantener `outputs/` fuera del repositorio. |
| `.env` | Cada clon necesita sus propias credenciales para usar servicios externos. | Mantener la plantilla versionada, el archivo local ignorado y los secretos de Colab separados. |
| `docs/auditoria/`, `docs/correcciones_f01_f02_f05.md` y evidencias intermedias de `outputs/` | Son informes históricos o artefactos locales. Los comandos documentados usan el corpus y scripts versionados. | Conservar en la entrega los documentos o evidencias históricas que se decida compartir, tras revisar su vigencia y contenido. |
| `reports/` o el directorio original elegido con `--reports-dir` | El directorio predeterminado no está ignorado y suele crearse al ejecutar. El original es necesario para reanudar con consultas persistidas y conservar la telemetría de generación. | Respaldar el directorio experimental original en almacenamiento privado y persistente. Revisar las exclusiones de artefactos en T09.3 para futuras corridas. |

T09.3 debe probar desde un clon limpio la instalación documentada en Windows y Colab, e incluir una rama desechable para aplicar el esquema, probar la carga y comprobar la sustentación con UUID propios. Conviene resolver las preguntas de demostración con una referencia estable derivada del corpus, revisar el lanzador de `psql` y completar el inventario SQL. Para cerrar RAGAS, primero hay que recuperar el entorno y manifiesto originales y verificar los 60 pares completos. Las mejoras a dependencias, código evaluador o protocolo que cambien la configuración registrada deben tratarse como trabajo posterior a esa corrida. El reporte final debe expresar el `n` por métrica y la dispersión muestral de forma consistente con la sustentación.

## Huella experimental y archivos modificados

`_codigo()` calcula SHA-256 a partir del contenido de `src/evaluacion/correr_experimento.py`, `src/evaluacion/evaluar_ragas.py`, `src/evaluacion/_embeddings_minilm.py`, `src/rag/generator.py`, `src/rag/retriever.py`, `src/rag/db.py`, `src/rag/vectorizar_preguntas.py` y `src/modelos.py`. Leí la lista antes de editar. Los dos documentos de esta intervención quedan fuera del cálculo. Con la implementación del orquestador, la huella calculada antes y después coincidió con la de `HEAD`:

```text
6644ab157550925006e0943da5fa07b6bb55a94667d192b9e03ed12416626674
```

La coincidencia verifica el efecto de este cambio documental sobre `codigo_sha256`. La compatibilidad de una reanudación real también depende del manifiesto original, las versiones instaladas y el estado de la base. [Implementación de la huella y del manifiesto](../src/evaluacion/correr_experimento.py)

- [README.md](../README.md). Punto de entrada con arquitectura Mermaid, instalación, ingesta, consultas, RAGAS y sustentación.
- [docs/auditoria_t09_2.md](auditoria_t09_2.md). Diagnóstico, evidencia de reproducibilidad y propuestas para T09.3.

## Verificaciones

| Comprobación | Resultado |
| --- | --- |
| `python scripts/02_validar_corpus.py` y `python scripts/00_seed_relacional.py --validate-only` | Pasaron en el workspace y en un clon limpio, sin servicios externos. |
| `python -m unittest discover -s tests` | 179 pruebas registradas, 175 aprobadas y cuatro omitidas con la ejecución restringida a red local de loopback y la telemetría de RAGAS desactivada. Las omitidas requieren checkpoints reales mediante `CHUNKING_MINILM` o `EMBEDDINGS_REAL`. |
| Enlaces y comandos | 28 enlaces relativos del README válidos. 27 comandos de proyecto aceptados por sus parsers, detenidos antes de iniciar operaciones. Comprobé que el piloto cubre ambos expedientes con cada modalidad y cotejé los dos UUID de demostración contra las huellas del texto del corpus. |
| Esquema y sustentación | 15 tablas y dos índices HNSW en el DDL, con nombres de columnas contrastados. Las seis celdas del notebook compilan y el SQL contiene 19 bloques de lectura. La comprobación en esta tarea fue estática. |
| Dependencias | `pip check` correcto en `.venv`. |
| `git diff --check` | Código 0 y sin errores de espacios en blanco. Git avisó de la conversión de finales de línea del notebook local. |

Estado de `git status --short` al finalizar. El cambio del notebook corresponde a la edición local detectada durante la auditoría.

```text
 M README.md
 M notebooks/04_sustentacion.ipynb
?? docs/auditoria_t09_2.md
```
