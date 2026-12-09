# Estudio controlado de escalabilidad y normalización

Fijado16septiembre2026 antes de ejecutar estas simulaciones. Complemento mecánico,
no sustituto de los datos reales ni evidencia de generalización universal.
Semillas0,1,2; atributos4; b={3,5,10,20}; n_train512, n_test64.
Generador: atributos normales estándar, utilidad x0 + .7*x1*mean(tanh(x2))
+ .5*x3^2, ruido normal independiente en logits sigma={0,.3}, luego softmax.
Targets siempre en simplex. No llamar al generador mercado realista.
Regresor HistGradientBoosting(max_iter100,leaf15,L2=1,early_stopping=False).
Adaptaciones individual, pooled y full. Full MC K={1,4,16,64,256}; exacto b<=5.
Dos normalizaciones sobre los mismos scores ajustados: clipped_linear y softmax.
Softmax aquí transforma scores de cuotas, no utilidades entrenadas por entropía;
es una ablación del adaptador original, no el mismo método que MNL/MLP.
Sin ajuste por test. Una medición de inferencia por configuración tras calentar
el estimador; tiempos de hardware compartido, no microbenchmark aislado.
Guardar TV/JS, defecto ante permutación fija y error de aproximación respecto al
promedio exacto (solo b<=5), coste de ajuste/inferencia. Mayor K aproxima el
promedio; no hay garantía de descenso monótono del error predictivo.
Máximo un trabajo CPU de4núcleos. No se usa GPU.
