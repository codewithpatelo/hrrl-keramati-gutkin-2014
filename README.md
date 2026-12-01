# Replicación de Keramati & Gutkin (2014): aprendizaje por refuerzo homeostático

Este repositorio reproduce las simulaciones y el resultado teórico central de

> Keramati, M. & Gutkin, B. (2014). *Homeostatic reinforcement learning for integrating reward
> collection and physiological stability*. eLife 3:e04811. https://doi.org/10.7554/eLife.04811

Es el material reproducible de la monografía de **Aprendizaje por Refuerzo** (Maestría en Explotación
de Datos y Descubrimiento del Conocimiento, FCEN-UBA, 2026).

**¿Qué afirma el paper?** Si la recompensa se define como la reducción del *drive*, es decir de la
distancia del estado interno a su punto de equilibrio, y el agente descuenta el futuro, entonces
maximizar la recompensa descontada y minimizar el desvío fisiológico descontado son el mismo
objetivo. Las simulaciones muestran que este agente reproduce además fenómenos conductuales que ni
el RL clásico ni la regulación homeostática clásica explican por separado.

**¿Qué hicimos?** Reimplementamos el modelo en Python 3 a partir del texto del paper. Verificamos
numéricamente el teorema, reprodujimos las figuras de simulación (3, 5, 6 con sus suplementos 2–7,
8, 9, 10, 11 y 12) y comprobamos las propiedades del drive (Ec. 6–9). Contrastamos todo con las
salidas originales de los autores. Todo corre en una laptop, sin GPU, en unos 6 minutos.

## Cómo reproducir

```bash
git clone <este repositorio> && cd hrrl-keramati-gutkin-2014
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py            # todo (~6 min)
python run_all.py --quick    # versión rápida de la Fig. 6 (~1 min)
pytest -q                    # pruebas del núcleo y de la identidad S5
```

Cada figura queda en `figures/` y cada número en `results/*.json`. Cada experimento también corre
solo, por ejemplo `python -m experiments.fig06_extreme_deviations`. Las semillas derivan de una
semilla maestra fija (`hrrl/io.py`), así que dos corridas dan resultados idénticos.

## De dónde salen los parámetros

Las tablas de parámetros del artículo ("source data", archivos .docx) no se pudieron descargar desde
nuestro entorno. Los parámetros salen del código público de los autores,
[github.com/mehdiKeramati/HomeoRL](https://github.com/mehdiKeramati/HomeoRL), que trae un script
Matlab o Python 2 por figura. No ejecutamos ese código: lo leímos para extraer los parámetros y el
protocolo, y escribimos una implementación propia, vectorizada y documentada.

La validación externa se apoya en dos fuentes:

- las salidas que los autores dejaron en su repositorio (EPS, montadas en `docs/authors_output_*.png`);
- los datos experimentales que digitalizaron en sus scripts (McFarland, 1969; Mansfield & Cunningham, 1980).

La Fig. 12 es la excepción: su script no está en el repositorio público, así que sus parámetros son
nuestros y la tratamos como reproducción cualitativa.

## Resultados: afirmación por afirmación

| Afirmación del paper | Qué obtuvimos | Script |
|---|---|---|
| Ec. 5 / S5: con γ<1, maximizar recompensa ⇔ minimizar desvío | La identidad SDR = D(H₀) + (γ−1)·SDD da error relativo máximo de 8·10⁻¹⁴ en 5000 trayectorias en 1-D y 3-D. En un MDP estocástico, la política óptima por recompensa coincide con la óptima por desvío para todo γ probado. | `eq5_equivalence` |
| Necesidad del descuento (γ=1) | Con γ=1 un camino directo y un desvío hasta 40 unidades empatan en recompensa (21.5 y 21.5). Con γ=0.9 el desvío vale −31.3 contra 15.0. | `eq5_equivalence` |
| Ec. 6, 7 y 9: dosis, privación y concavidad | Se cumplen en el 100 % de 20 000 configuraciones con n>m>1. | `fig04_drive_properties` |
| Ec. 8: inhibición por drives irrelevantes | **No se sigue de la Ec. 1**: con el drive separable la derivada es exactamente 0. Con el drive no separable que usa el esquema de los autores es negativa (inhibe), lo que contradice el signo ">0" impreso. | `fig04_drive_properties` |
| Fig. 3: tolerancia anticipatoria al etanol | El agente aprende la respuesta de tolerancia: P = 0.09 en el bloque 1 y 0.74 en el bloque 8. Reproduce la hipertermia en la extinción y la caída en la readquisición. Correlación con los datos de Mansfield & Cunningham: r = 0.95 (RMSE 0.21 °C). | `fig03_anticipatory` |
| Fig. 5: aversión al riesgo | P(compartimento riesgoso) baja a 0.10 en los últimos 50 ensayos. El control sin drive (recompensa lineal) queda en 0.50. | `fig05_risk_aversion` |
| Fig. 6A: un agente nunca supera desvío 40 en 10⁶ ensayos | Máximo observado: 33. | `fig06_extreme_deviations` |
| Fig. 6C,D: la media converge al punto de equilibrio y el SD se estabiliza (10⁵ agentes) | Media 0.00 y SD 6.93 en los últimos 100 ensayos. | `fig06_extreme_deviations` |
| Desvío máximo de 61 entre 10⁵ agentes | Con 10⁵ agentes da 76–89. **La mediana es exactamente 61 con 10³ agentes**, el número que usa el script público. El "61" corresponde a 10³ agentes, no a 10⁵. | `fig06b_maxdev_scaling` |
| Fig. 6, supl. 3–7: la frontera existe para otros parámetros | Se sostiene: la media siempre vuelve a 0 y el SD se estabiliza. El ancho depende mucho de n/m: con m=n=1 un agente llega a 110 y la población a 142. | `fig06_extreme_deviations` |
| Fig. 8: patrón sube-baja oral y extinción en fístula | Tecla amarilla oral: 18 → 29 → 15 respuestas/5 min. En fístula queda plana en ~15. El estado interno oral llega a 50. Coincide con la salida original de los autores. | `fig08_09_oral_fistula` |
| Fig. 9: la saciedad depende del agua total, no de la vía | Agua total: 169 (oral) contra 171 (mitad oral). Llegar al punto de equilibrio toma 11.5 min contra 16.3 min, lo que confirma la predicción de velocidad. | `fig08_09_oral_fistula` |
| Fig. 10: sobreingesta de comida hiperpalatable | Estado estable de 13.3 (hiperpalatable) contra 0.9 (normal). La diferencia, 12.4, coincide con la predicción analítica T/(2K) = 12.5 (Ec. S6). Con elección concurrente se prefiere la hiperpalatable (0.23 contra 0.02). | `fig10_overeating` |
| Fig. 11: utilidad en U invertida y orden de los resultados | El pico está en K = privación, con recompensa negativa desde K = 2×privación. "Reducir primero" se prefiere para todo γ<1 y empata en γ=1. | `fig11_12_predictions` |
| Fig. 12: ráfaga transitoria tras reducir la dosis | Reconstrucción con parámetros propios. Hay ráfaga en el agente homeostático (pico/régimen = 1.52) y no en el modelo clásico (1.08). | `fig11_12_predictions` |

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
5. **Fig. 10**: con comida normal el estado estable queda ~6 unidades *por encima* del punto de
   equilibrio (−5), no sobre él. Es efecto de la exploración softmax (temperatura 50); también
   aparece en la salida original de los autores.
6. **Fig. 8**: los datos de McFarland caen a 0 respuestas, pero el modelo se estanca en ~15/5 min por
   la exploración. El ajuste es cualitativo, no cuantitativo.
7. **Ec. 8**: ver la tabla de resultados.

## Estructura

```
hrrl/            núcleo: drive (Ec. 1), recompensa (Ec. 2), softmax, paleta Okabe-Ito, semillas
experiments/     un script por figura o afirmación, cada uno con docstring que dice qué verifica
figures/         figuras generadas
results/         números generados (JSON)
docs/            salidas originales de los autores, para comparar
tests/           pruebas del núcleo y de la identidad S5
run_all.py       corre todo
```

## Licencia y uso de IA

Código bajo licencia MIT. El paper original es CC-BY 4.0. Este repositorio se desarrolló con
asistencia de un modelo de lenguaje (Claude) para escribir y revisar código. Todas las cifras de
esta página salen de `results/` y se pueden regenerar con `run_all.py`.
