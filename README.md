# Replicación de Keramati & Gutkin (2014): aprendizaje por refuerzo homeostático

Este repositorio reproduce las simulaciones y el resultado teórico central de

> Keramati, M. & Gutkin, B. (2014). *Homeostatic reinforcement learning for integrating reward
> collection and physiological stability*. eLife 3:e04811. https://doi.org/10.7554/eLife.04811

Es el material reproducible de la monografía de **Aprendizaje por Refuerzo** (Maestría en Explotación
de Datos y Descubrimiento del Conocimiento, FCEN-UBA, 2026).

**¿Qué afirma el paper?** Si la recompensa se define como la reducción del impulso (*drive*), es decir, de la
distancia del estado interno a su punto de equilibrio, y el agente descuenta el futuro, entonces
maximizar la recompensa descontada y minimizar el desvío fisiológico descontado son el mismo
objetivo. Las simulaciones muestran que este agente reproduce además fenómenos conductuales que ni
el RL clásico ni la regulación homeostática clásica explican por separado.

**¿Qué hicimos?** Reimplementamos el modelo en Python 3 a partir del texto del paper. Verificamos
numéricamente el teorema, reprodujimos las figuras de simulación (3, 5, 6 con sus suplementos 2–7,
8, 9, 10, 11 y 12) y comprobamos las propiedades del impulso (Ec. 6–9). Contrastamos todo con las
figuras publicadas, las tablas de parámetros y el código de los autores. Todo corre en una laptop, sin GPU, en unos 4 minutos.

## Cómo reproducir

```bash
git clone <este repositorio> && cd hrrl-keramati-gutkin-2014
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py            # todo (~4 min)
python run_all.py --quick    # versión rápida de la Fig. 6 (~1 min)
pytest -q                    # pruebas del núcleo y de la identidad S5
```

Cada figura queda en `figures/` y cada número en `results/*.json`. Cada experimento también corre
solo, por ejemplo `python -m experiments.fig06_extreme_deviations`. Las semillas derivan de una
semilla maestra fija (`hrrl/io.py`), así que dos corridas dan resultados idénticos.

## De dónde salen los parámetros

Los parámetros salen de las tablas de datos fuente del artículo (*source data*, copiadas en
`docs/source_data/`, licencia CC-BY 4.0). Los detalles de protocolo que esas tablas omiten salen del
código público de los autores, [github.com/mehdiKeramati/HomeoRL](https://github.com/mehdiKeramati/HomeoRL). Cuando tabla y código se contradicen, usamos el valor que reproduce la
figura publicada y reportamos el otro como variante en `results/`. La validación externa compara contra:

- las figuras publicadas;
- los datos experimentales que los autores digitalizaron (McFarland, 1969; Mansfield & Cunningham, 1980);
- las salidas que los autores dejaron en su repositorio (`docs/authors_output_*.png`).

### Contraste con el código original

También ejecutamos los scripts originales de los autores en Python 3, con cambios mínimos de sintaxis
(`crosscheck/run_original.py`), y comparamos sus resultados con los nuestros (`crosscheck/compare.py`,
que escribe `results/crosscheck_original.json`). En las Figs. 3, 5, 8 y 10 las diferencias son del orden
del error de muestreo, por ejemplo P(tolerancia) en el bloque 8 de 0.77 contra 0.74 y un consumo de
350.9 contra 351.0. Para repetirlo:

```bash
git clone https://github.com/mehdiKeramati/HomeoRL /tmp/HomeoRL
python crosscheck/run_original.py /tmp/HomeoRL   # ~10 min
python crosscheck/compare.py
```

## Resultados: afirmación por afirmación

| Afirmación del paper | Qué obtuvimos | Script |
|---|---|---|
| Ec. 5 / S5: con γ<1, maximizar recompensa ⇔ minimizar desvío | La identidad SDR = D(H₀) + (γ−1)·SDD da error relativo máximo de 8·10⁻¹⁴ en 5000 trayectorias en 1-D y 3-D. En un MDP estocástico, la política óptima por recompensa coincide con la óptima por desvío para todo γ probado. | `eq5_equivalence` |
| Necesidad del descuento (γ=1) | Con γ=1 un camino directo y un desvío hasta 40 unidades empatan en recompensa (21.5 y 21.5). Con γ=0.9 el desvío vale −31.3 contra 15.0. | `eq5_equivalence` |
| Ec. 6, 7 y 9: dosis, privación y concavidad | Se cumplen, de forma analítica y numérica, para n>m>1. | `fig04_drive_properties` |
| Ec. 8: inhibición por impulsos irrelevantes | **El signo impreso (>0) está invertido**: con la Ec. 1 (raíz m-ésima de una suma) la derivada es estrictamente negativa, como dice el texto. | `fig04_drive_properties` |
| "Vale para cualquier descuento, p. ej. hiperbólico" | **Falso**: con pesos 1/(1+t), la trayectoria de mayor recompensa es la de menor desvío solo en el 53 % de los casos, frente al 100 % con descuento exponencial. | `eq5_equivalence` |
| Fig. 3: tolerancia anticipatoria al etanol | P(tolerancia) = 0.09 en el bloque 1 y 0.74 en el bloque 8, igual que la figura publicada bloque a bloque. Correlación con los datos de Mansfield & Cunningham: r = 0.95 (RMSE 0.21 °C). Con el n=4 de la tabla la curva no coincide con la publicada. | `fig03_anticipatory` |
| Fig. 5: aversión al riesgo | P(compartimento riesgoso) = 0.05 en los últimos 50 de 300 ensayos, como en la figura publicada. El control con recompensa lineal queda en 0.50. | `fig05_risk_aversion` |
| Fig. 6A: un agente nunca supera desvío 40 en 10⁶ ensayos | Máximo observado: 33. | `fig06_extreme_deviations` |
| Fig. 6C,D: la media converge al punto de equilibrio y el SD se estabiliza (10⁵ agentes) | Media 0.00 y SD 6.93 en los últimos 100 ensayos. | `fig06_extreme_deviations` |
| Desvío máximo de 61 entre 10⁵ agentes | Con 10⁵ agentes da 76–89. **La mediana es exactamente 61 con 10³ agentes**, el número que usa el script público. El "61" corresponde a 10³ agentes, no a 10⁵. | `fig06b_maxdev_scaling` |
| Fig. 6, supl. 3–7: la frontera existe para otros parámetros | Se sostiene: la media siempre vuelve a 0 y el SD se estabiliza. El ancho depende mucho de n/m: con m=n=1 un agente llega a 110 y la población a 142. | `fig06_extreme_deviations` |
| Fig. 8: patrón sube-baja oral y extinción en fístula | Tecla amarilla oral: 18 → 29 → 15 respuestas/5 min. En fístula queda plana en ~15. El estado interno oral llega a 50. Coincide con la salida original de los autores. | `fig08_09_oral_fistula` |
| Fig. 9: la saciedad depende del agua total, no de la vía | Agua total: 169 (oral) contra 171 (mitad oral). Llegar al punto de equilibrio toma 11.5 min contra 16.3 min, lo que confirma la predicción de velocidad. | `fig08_09_oral_fistula` |
| Fig. 10: sobreingesta de comida hiperpalatable | Estado estable de 13.1 (hiperpalatable) contra 1.0 (normal); consumo 363 contra 351, como en la figura publicada. La diferencia, 12.2, coincide con la predicción analítica T/(2K) = 12.5 (Ec. S6). Con elección concurrente se prefiere la hiperpalatable (0.23 contra 0.02). | `fig10_overeating` |
| Fig. 11: utilidad en U invertida y orden de los resultados | El pico está en K = privación, con recompensa negativa desde K = 2×privación. "Reducir primero" se prefiere para todo γ<1 y empata en γ=1. | `fig11_12_predictions` |
| Fig. 12: ráfaga transitoria tras reducir la dosis | Con los parámetros de la tabla (más duración del ensayo y caída del estado, calibradas con las tasas publicadas): 6.0 presiones en los 2 min posteriores a la primera dosis chica contra 2.0 del modelo clásico; ambos se estabilizan en 4.8 cada 5 min. | `fig11_12_predictions` |

## Discrepancias entre el artículo y el código de los autores

Las reproducimos como están en el código y las reportamos, porque cambian cómo leer algunas
afirmaciones.

1. **Fig. 6**: el texto dice 10⁵ agentes; el script usa 10³. El desvío máximo reportado (61) coincide
   con 10³ agentes. Un máximo crece con el número de agentes, así que la "frontera" es estadística,
   no absoluta.
2. **Fig. 8**: la leyenda dice "setpoint = 0"; el código usa punto de equilibrio 50 con estado inicial 0.
3. **Fig. 9**: el grupo oral usa punto de equilibrio 48 y el grupo mitad oral 46. Como control lo
   corrimos también con 50 para ambos (`figures/fig9_equal_setpoint.png`); la conclusión no cambia.
4. **Fig. 3**: la suma descontada de la primera hora no se reinicia antes de las horas post-inyección,
   así que el valor del estado posterior a la elección incluye dos veces la primera hora. El texto
   pide 500 agentes y el script público simula 1; usamos 500.
5. **Fig. 10**: la tabla fija el punto de equilibrio en 0 y el código en −5; la figura publicada
   coincide con −5. Con comida normal el estado estable queda ~6 unidades *por encima* del punto de
   equilibrio, por la exploración softmax (temperatura 50), pero la figura dibuja la línea de
   referencia en 0 y los dos errores se compensan visualmente. La tasa de aprendizaje de la tabla
   (0.25) es la que reproduce la figura; el script de opción única usa 0.7.
5b. **Fig. 3**: la tabla dice n=4, el código n=2; la figura publicada solo se reproduce con n=2.
6. **Fig. 8**: los datos de McFarland caen a 0 respuestas, pero el modelo se estanca en ~15/5 min por
   la exploración. El ajuste es cualitativo, no cuantitativo.
7. **Ec. 8** y **descuento hiperbólico**: ver la tabla de resultados.
8. **Fig. 12**: el script no está en el repositorio público; la duración del ensayo (4 s) y la caída del estado interno (0.4 por ensayo) no están en la tabla y las calibramos con las tasas publicadas.

## Estructura

```
hrrl/            núcleo: impulso (Ec. 1), recompensa (Ec. 2), softmax, paleta Okabe-Ito, semillas
experiments/     un script por figura o afirmación, cada uno con docstring que dice qué verifica
figures/         figuras generadas
results/         números generados (JSON)
docs/            tablas de datos fuente del artículo, salidas de los autores y la monografía
tests/           pruebas del núcleo y de la identidad S5
run_all.py       corre todo
```

## Licencia y uso de IA

Código bajo licencia MIT. El paper original es CC-BY 4.0. Este repositorio se desarrolló con
asistencia de un modelo de lenguaje (Claude Opus 5.5) para escribir y revisar código. El autor
revisó y verificó todo el código. Todas las cifras de esta página salen de `results/` y se pueden
regenerar con `run_all.py`.
