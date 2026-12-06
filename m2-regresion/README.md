# m2-regresion: regresion lineal con descenso por gradiente

## Que contiene
- `src/main.rs` — descenso por gradiente que reproduce las
  fracciones exactas del ejemplo del libro (sec. 1.10).
- `src/bin/solucion_exacta.rs` — ecuaciones normales con las
  estructuras de m1; misma solucion sin iterar.
- `src/bin/datos_sinteticos.rs` — experimento ML real: datos de
  y = 2x + 1 + ruido, recuperacion de (w, b).
- `src/bin/con_rand.rs` — verificacion del LCG casero contra `rand`.
- `src/lib.rs` — `Lcg`: generador congruencial lineal + Box-Muller.

## Lecciones del hito
1. La tolerancia del assert no es arbitraria: es ~16 desviaciones
   estandar del estimador; si falla, hay bug, no "mala suerte".
2. alpha debe satisfacer alpha < n/lambda_max(X^T X); con x en [0,10]
   el limite es ~0.03. alpha = 0.05 diverge (verificado).
3. El MSE se estaciona en ~sigma^2: el ruido es irreductible.
4. El LCG con Box-Muller pasa el test de media/varianza con 100k
   muestras; la libreria `rand` da la misma calidad de estimacion.
