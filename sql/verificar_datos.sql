-- Conteos exactos del esquema original (14 tablas).
SELECT 'consultas' AS tabla, COUNT(*) AS registros FROM public.consultas
UNION ALL
SELECT 'documentos_forenses' AS tabla, COUNT(*) AS registros FROM public.documentos_forenses
UNION ALL
SELECT 'embalajes' AS tabla, COUNT(*) AS registros FROM public.embalajes
UNION ALL
SELECT 'embeddings_imagen' AS tabla, COUNT(*) AS registros FROM public.embeddings_imagen
UNION ALL
SELECT 'embeddings_texto' AS tabla, COUNT(*) AS registros FROM public.embeddings_texto
UNION ALL
SELECT 'evaluaciones' AS tabla, COUNT(*) AS registros FROM public.evaluaciones
UNION ALL
SELECT 'evidencias' AS tabla, COUNT(*) AS registros FROM public.evidencias
UNION ALL
SELECT 'evidencias_analizadas' AS tabla, COUNT(*) AS registros FROM public.evidencias_analizadas
UNION ALL
SELECT 'expedientes_judiciales' AS tabla, COUNT(*) AS registros FROM public.expedientes_judiciales
UNION ALL
SELECT 'fotografias_evidencia' AS tabla, COUNT(*) AS registros FROM public.fotografias_evidencia
UNION ALL
SELECT 'funcionarios' AS tabla, COUNT(*) AS registros FROM public.funcionarios
UNION ALL
SELECT 'peritajes' AS tabla, COUNT(*) AS registros FROM public.peritajes
UNION ALL
SELECT 'resultados_recuperacion' AS tabla, COUNT(*) AS registros FROM public.resultados_recuperacion
UNION ALL
SELECT 'transferencias_custodia' AS tabla, COUNT(*) AS registros FROM public.transferencias_custodia
ORDER BY tabla;
