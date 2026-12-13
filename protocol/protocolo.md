# Protocolo del análisis causal

Declarado en el notebook 3b. Entró al repositorio en el mismo commit que los primeros resultados, por lo que no es un preregistro.

## Pregunta y estimando

- **Tratamiento D**: el departamento incluye cochera en el alquiler (1) frente a no tener cochera (0). Las cocheras con costo extra y las ambiguas se excluyen porque son otra versión del tratamiento.
- **Resultado Y**: logaritmo natural del precio mensual de oferta (S/).
- **Estimando**: ATE en la población con soporte común, θ = E[Y(1) − Y(0) | 0.05 ≤ m(X) ≤ 0.95], con m(X) = P(D = 1 | X). En porcentaje: 100·(exp(θ) − 1). En soles, para un alquiler de referencia de S/ 2 650 (mediana de la muestra).
- **Población**: avisos de 13 distritos de Lima (marzo de 2025), sin duplicados y con dirección geocodificada como ROOFTOP.

## DAG y conjunto de ajuste

Figura: `notebooks/resultados/figuras/F1b_dag_cochera.png`.

| Variable | Papel | ¿Ajustar? |
|---|---|---|
| Distrito, latitud, longitud | Confusor | Sí |
| Área (log), dormitorios, baños | Confusores | Sí |
| Antigüedad e indicador de faltante | Confusor | Sí |
| Días publicado, tipo de ubicación | Previas al precio / artefacto de medición | Sí |
| Precio por m² | Descendiente de Y | No |
| Calidad del edificio (U) | Confusor no observado | Se acota con sensibilidad |

## Estimador e inferencia

- DML interactivo (IRM/AIPW) con histogram gradient boosting para m(X), g1(X) y g0(X).
- Cross-fitting de 5 folds agrupados por edificio, 10 repeticiones, mediana de las estimaciones.
- Errores estándar agrupados por edificio; alternativa por bloque de 1 km.
- Recorte de la propensión en [0.05, 0.95] como política declarada.

## Análisis declarados

| Código | Análisis | Regla de decisión |
|---|---|---|
| R3 | Bruto, hedónico OLS, PLR, IRM completo, IRM en soporte común | H1 se confirma si el IC del IRM excluye la diferencia bruta |
| R4 | Grilla C1–C9 y P1 (una decisión distinta cada vez) | H2 se confirma si la grilla varía más que los estimadores |
| R5 | Valor de robustez y benchmarks por bloques de confusores | Frágil si un confusor como uno observado anula el efecto |
| R7 | GATE por clase de distrito y quintil de área; CATE con bosque causal | H3 solo con Wald p < 0.05; CATE solo si la pendiente del BLP es significativa |
| R9 | Placebo permutado, causa común aleatoria, submuestras | El placebo debe centrarse en 0 y el efecto no debe cambiar de signo |
| R6 | Simulación semisintética con efecto conocido | Se reportan sesgo, RMSE y cobertura, también si son desfavorables |

## Amenazas

Calidad del edificio no observada, error de medición del texto (sin validación humana todavía), duplicados, reglas de depuración que usan el precio, extrapolación fuera del soporte y selección de avisos publicados con dirección exacta.
