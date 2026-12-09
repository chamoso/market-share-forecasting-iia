# Extensión v2: anclaje temporal y conjuntos variables

Fecha de fijación: 16 septiembre 2026. Protocolo interno, no preregistración externa.
Se diseña después de conocer v1: todos sus test históricos se consideran exploratorios.
Antes de descargar y evaluar los targets de 2026 se fijan las siguientes decisiones.

## Hipótesis y comparación principal

Una corrección de log-cuotas pasadas puede mejorar el pronóstico, y el contexto
competitivo puede aportar información incremental a esa misma corrección.
Modelo: softmax(log(pasado + epsilon) + g(X)), epsilon principal 1e-4.
No se reivindica como novedosa esta parametrización por sí misma.
Comparaciones principales: residual_context frente a residual_shared y persistencia.
Comparadores de arquitectura emparejados: direct_shared y direct_context.
Anchura32, activación ReLU, dos capas; contexto de media aprendida. Sin posiciones.
La salida residual se inicializa a cero. El checkpoint inicial también participa
en la selección por validación, para permitir una corrección nula.

Ablaciones: residual_context con epsilon 1e-6 y 1e-2; residual_context_maskaug,
que en la mitad de minibatches restringe a un subconjunto aleatorio de alternativas
(de 2 a b) y renormaliza target y cuota pasada; blend_context, mezcla convexa
entre persistencia y residual_context con peso {0,.25,.5,.75,1} por validación.
Persistencia exacta sin suavizado es el noveno método.

Cada red: lr {.001,.003}, AdamW weight_decay1e-4, batch512, max180 épocas,
paciencia20 por TV de validación, gradient clipping5; semillas0,1,2. Escalado
solo con entrenamiento, compartido entre alternativas. Target sin suavizar;
entropía cruzada de cuotas fraccionarias. Selección sin consultar test.
No reajuste con validación. Se guarda checkpoint, escalador y configuración.

## Datos y evaluación

Exploratorio: mismos tres datasets y tres cortes de v1. Confirmación temporal:
BTS 2026, enero-junio (o los meses consecutivos disponibles hasta junio), mismas
150 rutas y categorías seleccionadas exclusivamente en 2018; entrenamiento
hasta diciembre2024, validación enero-diciembre2025, test enero-junio2026.
La validación2025 fue test v1: se reconoce expresamente su reutilización para
esta nueva etapa. 2026 no se usará para ajustar variantes ni hiperparámetros.
Lag6 y vintages revisados: confirmación fuera de la etapa de desarrollo, no un
experimento prospectivo ni reconstrucción del histórico de publicaciones.
No ampliar ventana a meses posteriores aunque aparezcan durante la ejecución.

9 métodos × 3 semillas × (9 folds históricos + 1 nuevo) = 270 evaluaciones.
Métrica primaria TV por mercado; secundaria JS. Se promedian pérdidas de semillas.
IC exploratorios 95% por mercados y bloques temporales (8 semanas retail,
3 meses aviación), 2000 réplicas. El holdout tiene como máximo seis meses;
no se considerará prueba definitiva bajo dependencia temporal.

## Disponibilidad y cardinalidad

La predicción principal permite todas las categorías: cero cuota rezagada NO
es prueba de indisponibilidad y no se utiliza para prohibir entrada.
Diagnóstico natural BTS: entrada reportada = target>0 y lag=0; salida reportada
= target=0 y lag>0. Estratos estable/entrada/salida/ambos solo para evaluación,
nunca como características. No equivalen necesariamente a entrada económica.

Prueba controlada adicional en cada test: subconjuntos aleatorios de tamaño
b-1 y max(2,b//2), semilla fija909; target renormalizado dentro del subconjunto.
Se excluyen y contabilizan casos con masa target nula. Predicción con máscara
conocida y cuota pasada renormalizada dentro del subconjunto. Si masa pasada
cero, referencia uniforme. Se comunica masa original conservada.
Esto mide predicción condicional y cambio de cardinalidad, NO el efecto causal
de eliminar competidores, ni verdadera disponibilidad futura conocida.
La arquitectura admite b variable y padding enmascarado; la codificación de
identidad sigue referida al universo entrenado: no prueba marcas desconocidas.

## Integridad

No sobrescribir v1. Máximo dos H100 a la vez con Slurm. Hashes de código/datos,
predicciones individuales, tiempos, versiones, selección y trabajos guardados.
Pruebas: máscara/padding equivalentes a eliminar columnas; permutaciones;
ninguna probabilidad en alternativas prohibidas; inicialización residual;
transferencia a menor cardinalidad; causalidad temporal y meses del holdout.
Una evaluación desfavorable se conserva y no da lugar a retocar este protocolo.
