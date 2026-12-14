# Protocolo del análisis causal

Declarado en el notebook 3b. Entró al repositorio en el mismo commit que los primeros resultados, por lo que no es un preregistro.

## Pregunta y estimando

- **Tratamiento D**: el aviso indica al menos una cochera incluida en el alquiler (1) frente a ninguna cochera (0). Agrupa avisos con una o más cocheras (26 % de los tratados tiene más de una). Las cocheras con costo extra y las ambiguas se excluyen porque son otras versiones del tratamiento; los avisos sin mención se tratan como sin cochera.
- **Resultado Y**: logaritmo natural del precio mensual de oferta (S/).
- **Estimando**: ATE en la población con soporte común, θ = E[Y(1) − Y(0) | 0.05 ≤ m(X) ≤ 0.95], con m(X) = P(D = 1 | X). Cada repetición del cross-fitting recorta con su propia propensión y θ es la mediana; también se reporta el efecto con una población fija. En porcentaje: 100·(exp(θ) − 1). En soles, para un alquiler de referencia de S/ 2 650 (mediana de los 2 051 avisos con tratamiento definido).
- **Población**: avisos de 13 distritos de Lima (marzo de 2025), sin duplicados y con dirección geocodificada como ROOFTOP.

## DAG y conjunto de ajuste

Figura: `notebooks/resultados/figuras/F1b_dag_cochera.png`.

| Variable | Papel | ¿Ajustar? |
|---|---|---|
| Distrito, latitud, longitud | Confusor | Sí |
| Área (log), dormitorios, baños | Confusores | Sí |
| Antigüedad e indicador de faltante | Confusor | Sí |
| Tipo de geocodificación | Artefacto de medición | Sí |
| Días publicado | Puede depender del precio (un aviso caro permanece más tiempo) | No; variante C10 |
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
| R3 | Bruto, hedónico OLS, PLR, IRM completo, IRM en soporte común | H1 (descriptiva): se informa la reducción de la diferencia bruta tras el ajuste |
| R4 | Grilla C1–C10, D1–D3 y P1 con la misma muestra base, semilla y 10 repeticiones | H2 (exploratoria): se compara el rango de las especificaciones válidas con el de los estimadores; C7 y C8 son estimandos alternativos |
| R5 | Valor de robustez y benchmarks por bloques de confusores | Frágil si un confusor como uno observado anula el efecto |
| R7 | GATE por clase de distrito y quintil de área; CATE con bosque causal | H3 solo con Wald p < 0.05; CATE solo si la pendiente del BLP es significativa |
| R8 | Validación de la medición con 249 avisos etiquetados a mano por el autor, sin ver la predicción | Métricas ponderadas por estrato; la corrección por el factor PPV + NPV − 1 es exploratoria |
| R9 | Placebo permutado, causa común aleatoria, submuestras | El placebo debe centrarse en 0 y el efecto no debe cambiar de signo |
| R6 | Simulación semisintética con efecto conocido | Se reportan sesgo, RMSE y cobertura, también si son desfavorables |

## Amenazas

Calidad del edificio no observada; error de medición del texto (validado a mano, con texto posiblemente truncado); duplicados y reglas de depuración que usan el precio (variantes D1–D3); extrapolación fuera del soporte; y selección de avisos publicados con dirección exacta.
