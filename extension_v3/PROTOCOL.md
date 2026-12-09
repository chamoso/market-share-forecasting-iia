# Etapa v3: comparación reciente y utilidad de seguimiento

Fijado el 16 septiembre 2026 antes de entrenar v3 o calcular sus métricas de decisión.
Todos los test existentes ya fueron inspeccionados: etapa exploratoria, sin nueva
reserva confirmatoria. Se conservan datasets, diez cortes, tres semillas y escalado
solo train de v2.1. No se seleccionarán variantes usando test.

## Comparador y control de capacidad

DeepHalo oficial: https://github.com/Asimov-Chuang/DeepHalo, commit
c2524ea5737e74985f11263c7c33d1dc438c4325, Model/FeatureBased.py.
Se ejecuta su clase original sin modificar, embed32, H4, dropout0, L1/L2.
Adaptación explícita: entrenamiento con entropía cruzada de cuotas fraccionarias,
mercados con igual peso, características y escalado del benchmark propio. No es
una reproducción integral de los resultados ni datasets del artículo original.
Dos arquitecturas se reportan por separado: deephalo_l1 y deephalo_l2; cada una
selecciona lr .001/.003 exclusivamente por TV validación. AdamW wd1e-4, batch512,
180 épocas, paciencia20, clip5, tres semillas; checkpoint inicial elegible.

Control residual_shared_capacity: encoder32 idéntico a v2, cabeza propia de
anchura63 (frente a32 en contexto). Su cabeza tiene 2143 parámetros frente a2113
del contexto, diferencia30; registrar cuenta total. Control aproximado de capacidad,
no equivalencia de función ni de optimización. Mismo presupuesto de ajuste.
Tres modelos × diez cortes × tres semillas =90 evaluaciones nuevas.
Comparaciones TV principales: cada DeepHalo frente a residual_context; contexto
frente al control de capacidad. Referencias adicionales: todos los modelos v2 y
comparadores v1/Dirichlet ya completados, sin proclamar selección confirmatoria.

La clase original agrega embeddings de padding sin enmascarar. Para diagnósticos
de subconjuntos se eliminarán físicamente columnas y se agruparán filas por máscara,
con lengths igual al número real de alternativas. No alterar el código oficial.
Verificar equivalencia, permutación y cambios de odds por contexto.

## Decisión: priorización de seguimiento competitivo

Un analista puede revisar k competidores por mercado y fecha. Score de selección:
abs(predicción-cuota_rezagada). Resultado observado: suma de cambios absolutos
reales de los competidores seleccionados; oracle ex post selecciona los k mayores
abs(target-cuota_rezagada). Regret = captura oracle - captura del modelo.
Primaria k1; sensibilidad k2. Menor regret es mejor. Unidades: masa de cuota
absoluta (puede sumar hasta2); no dinero ni porcentaje de beneficio.
Empates se resuelven por selección uniforme esperada entre empatados en el corte,
para evitar privilegios por índice. Persistencia tiene scores cero: equivale a
revisión aleatoria con presupuesto k. Referencia informada adicional: seleccionar
las mayores cuotas rezagadas. Oracle es solo cota evaluativa, nunca predictor.
Se evalúan pérdidas por semilla y luego se promedian, no ensambles.
Reportar todas las referencias v1, v2, Dirichlet y v3 donde existen, las dos k,
y diferencias emparejadas con referencia por tamaño y residual_context. IC95%
exploratorios: bootstrap cruzado grupos × bloques (8 semanas/3 meses), 2000 réplicas,
sin corrección múltiple. No tunear modelos con esta utilidad ni elegir k por test.
Esta decisión no cambia oferta ni demanda: evaluación de seguimiento sobre
resultados observados. No prueba rentabilidad, utilidad causal ni aceptación real
por analistas. Requiere validación posterior con usuarios para sostener esos usos.

## Integridad y alcance científico

Máximo dos GPUs compartidas, Slurm. Guardar código, hash, checkpoints, predicciones,
selecciones, costes y resultados negativos. No presentar el offset temporal ni la
media DeepSets como inventos nuevos. La contribución candidata es una evaluación
reproducible que separa memoria temporal, contexto, simetría y utilidad de selección.
La eventual aportación metodológica depende de evidencia adicional y novedad
verificada; una mejora en una métrica exploratoria no resuelve por sí sola Q1-Q2.
