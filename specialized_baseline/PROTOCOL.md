# Comparador especializado: Balzer et al.

Fijado antes de leer los resultados v2 o de este comparador, 16 septiembre2026.
Referencia: Balzer, Bergherr, Hutter y Hepp, publicado online28abril2025;
AStA Advances in Statistical Analysis110,149–189(2026), DOI10.1007/s10182-025-00526-5.
Código de autores: https://github.com/micbalz/DirichletRegBoost
Commit97f8a1e2c168afebd8af225ae6578e155fdaed9f, families/Dirichlet.R.

Se utiliza la familia original con glmboostLSS no cíclico (base-learners lineales
por componente), nu=.1, mstop candidato{100,300,1000}, seleccionado por TV de
validación. No es boosting de árboles ni reproducción de todas las simulaciones
del artículo. No se aplica stability selection porque la tarea es predicción.
Ceros al ajustar: suelo1e-5 y renormalización; evaluar targets sin suavizar.
Predicción: alpha/sum(alpha). Escalado por variable con entrenamiento, quitar
columnas constantes en entrenamiento. Mismos X aplanados y mismas particiones
que v1 y v2, incluido holdout2026. Una ejecución determinista por fold, no
triplicar artificialmente la evidencia. 10 evaluaciones (9históricas+1holdout).
Se conserva el camino hasta1000 incluso si un candidato anterior es elegido.
No combinar resultados fallidos como si fueran ausencia de mejora.

Compatibilidad: el fuente de autores declara a1…a9 como parámetros formales.
Para orange(K=11), añadir a10,a11=NULL a los formales de ambas funciones;
no cambiar gradientes, pérdida, offset ni ciclo de actualización. Guardar
fuente intacto y wrapper separado; verificar gradiente por diferencias finitas
para K=3 y K=11 antes de ejecutar los conjuntos reales.

Limitaciones: respuestas cerca del borde, ceros suavizados, solo bases lineales,
variables aplanadas y cardinalidad fija, búsqueda acotada. Entorno R aislado
propio de esta tarea; todo ajuste mediante Slurm, máx2 tareasCPU×2núcleos.
