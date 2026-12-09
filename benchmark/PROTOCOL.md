# Benchmark multiconjunto v1 — 16 septiembre 2026

Este protocolo se fija antes de consultar sus resultados de test. Extiende el piloto, cuyos resultados ya se conocían. No es una preregistración externa ni convierte el test del zumo en un conjunto completamente desconocido para el investigador.

## Preguntas

1. Beneficio incremental del contexto competitivo frente a un regressor compartido con los mismos atributos propios.
2. Coste/beneficio de simetrización por Monte Carlo y aumento de datos.
3. Comparación con respuestas composicionales, elección y redes equivariantes.
4. Robustez entre categorías y dominios, con datos públicos y particiones temporales.

## Conjuntos

- **orange**: 9.336 parejas tienda-semana, 83 tiendas, 11 productos seleccionados; contexto pasado a una semana. Conserva exactamente los datos del piloto.
- **tuna**: 328 parejas semanales consecutivas, una cadena, siete UPCs seleccionados. Fuente bayesm/Dominick's; es otro conjunto y categoría, pero **no una segunda fuente comercial independiente** respecto al zumo. Tamaño pequeño, útil para contrastar eficiencia muestral; no justifica conclusiones amplias por sí solo.
- **aviation**: BTS T100 Domestic Market, 2018–2025, servicio regular clase F, seis códigos de transportista principales de 2018 y resto. Rutas seleccionadas solo con 2018. Cuotas de pasajeros por mercado *on-flight*, no itinerarios O&D completos. Fuente independiente y dominio diferente. Rezago de seis meses en tráfico observado; calendario futuro conocido. Se emplean datos revisados descargados hoy: evaluación retrospectiva, no reconstrucción de vintages disponibles en cada fecha.

Los datos de consumidores no se transmiten a servicios externos: se transfieren al HPC autorizado únicamente código, paneles derivados de fuentes públicas y metadatos necesarios. Datos originales y transformados tienen SHA-256. Ausencia de registro de transportista en BTS se interpreta como cero tráfico reportado; debe comprobarse sensibilidad a cobertura. `OTHER` agrupa empresas heterogéneas y no constituye una empresa intercambiable idéntica a las demás. La identidad se incorpora como atributo, también para OTHER.

## Particiones

Tres folds temporales con entrenamiento expansivo, validación posterior y test aún posterior. Test no solapado dentro de cada conjunto. Los cortes están en cada ficha JSON. Las variables de cada fila se observan antes del target; no se ajustan escaladores ni imputadores con el test.

Se entrenan candidatos únicamente hasta `train_end`. Se selecciona configuración y, para redes, checkpoint con la validación (`train_end < t <= val_end`). Se evalúa el checkpoint seleccionado en `val_end < t <= test_end`, **sin reajuste con validación**; esto mantiene igual población de entrenamiento entre modelos. Se trata de pronósticos con modelo fijo y covariables rezagadas actualizadas, no de pronósticos recursivos de todo el bloque desde su primera fecha.

## Métodos

CPU: uniforme, persistencia, CLR-Ridge, adaptaciones individual/pooled/full con Ridge, individual/pooled/full con boosting, full-MC16 y full con aumento de tres permutaciones adicionales por conjunto de entrenamiento. El aumento no garantiza equivariancia.

GPU: logit fraccional con utilidad lineal compartida y atributos de identidad; regresión Dirichlet con concentraciones softplus lineales en la entrada aplanada; MLP compartida; Deep Sets de media aprendida; atención equivarante sin posiciones seguida de contexto medio. La red de atención es un comparador de conjuntos simple, no una reproducción integral de Set Transformer ni DeepHalo.

Dirichlet modela la densidad de la respuesta composicional. Se reemplazan ceros por un suelo fijo de 1e-5 y se renormaliza **solo para su ajuste**; CLR usa el mismo suelo para log-ratios. Se evalúan contra targets originales sin suavizar. Falta un barrido de sensibilidad del suelo y una alternativa explícita para ceros estructurales.

Dos configuraciones por método ajustable. Ridge alpha={1,100}. Boosting: 150 iteraciones y pares (hojas,L2)={(15,1),(31,10)}, sin early stopping interno aleatorio. Redes: (ancho,lr)={(32,.001),(64,.003)}; logit/Dirichlet usan lr={.001,.01}, cuya anchura no interviene. AdamW, 180 épocas máximas, batch512, paciencia20, selección por TV de validación, peso L2=1e-4, logits finales lineales. Presupuesto de candidatos común, **no FLOPs idénticos ni búsqueda exhaustiva**.

Semillas 0,1,2. En métodos deterministas no representan réplicas estadísticas independientes. Cada dataset/fold/GPU ejecuta las tres semillas; uso máximo previsto de dos GPUs simultáneas. Jobs CPU separados, cuatro CPUs por job, concurrencia máxima dos. Todo entrenamiento remoto se ejecuta mediante Slurm/srun; no en login.

Total previsto: 3 datasets × 3 folds × 3 semillas × 16 métodos = **432 evaluaciones finales**. Cada ajuste candidato y su selección se registra. Las evaluaciones uniformes/persistencia repetidas por semilla no añaden evidencia independiente.

## Resultados y criterios

Primaria: TV por mercado. Secundarias: JS con log natural, MAE por componente. No comparar MAE sin considerar b. Reportar medias por conjunto y resultados de cada fold; no permitir que el tamaño de aviación o zumo silencie al conjunto pequeño en un promedio global.

Guardar predicciones por instancia, target, mercado y tiempo. Medir tiempo de ajuste total incluyendo ambos candidatos, tiempo de predicción y defecto máximo ante una permutación de test independiente del muestreo MC. La comprobación no constituye una demostración exhaustiva de equivariancia; las arquitecturas exactas tienen además pruebas estructurales.

Comparaciones pareadas predefinidas: pooled vs individual boosting; full-MC16 vs full; aumentado vs full; Deep Sets vs MLP compartida; atención vs Deep Sets; cada modelo vs persistencia. Incertidumbre exploratoria por remuestreo de mercados y bloques de tiempo, promediando pérdidas sobre semillas antes de remuestrear. No declarar superioridad universal por ganar en tres conjuntos.

## Límites que este benchmark no resuelve

No estudia todavía tamaños de conjunto variables durante entrenamiento/test, máscaras de disponibilidad, entradas/salidas ni modelos económicos causales. No compara aún boosting-Dirichlet de Balzer et al. ni reproduce DeepHalo. Los baselines Dirichlet y atención de esta versión no se presentarán como reproducciones de esos artículos. Falta validación de impacto en decisiones y potencialmente una fuente comercial adicional.

Una evaluación negativa es un resultado válido. No cambiar cortes, covariables o métricas para mejorar retrospectivamente el ranking. Cualquier estudio posterior tendrá versión nueva con cambios registrados.
