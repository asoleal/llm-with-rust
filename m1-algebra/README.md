# m1-algebra: vectores y matrices

## Por qué importa
Toda red neuronal es, en el fondo, álgebra lineal:
una entrada `x`, pesos `W`, y la salida es `Wx + b`.
Si dominas estas operaciones, el backpropagation del hito 3
no será magia: será derivar reglas de la cadena sobre estas mismas líneas.

## Objetos
- **Vector** `x ∈ R^n`: una fila de números. Representa datos
  (temperatura, humedad, CO2) o una fila de pesos.
- **Matriz** `A ∈ R^{m×n}`: tabla de números. Representa una
  transformación lineal: `y = Ax`.

## Operaciones implementadas aquí
1. Suma de vectores: `(x + y)_i = x_i + y_i`
2. Producto escalar (dot): `x · y = Σ_i x_i y_i`
   — es la base de la multiplicación matriz-vector y de la
   similitud entre vectores (coseno).
3. Multiplicación por escalar: `(αx)_i = α x_i`
4. Multiplicación matriz-vector: `(Ax)_i = Σ_j A_ij x_j`
   — cada fila de A se "pega" contra x con un dot product.
5. Multiplicación matriz-matriz: `C = AB`, `C_ij = Σ_k A_ik B_kj`

## Qué hace la librería por ti (nalgebra/ndarray)
Lo mismo, pero vectorizado (SIMD), con broadcasting, tipos
genéricos y verificación de dimensiones en compilación o con
errores claros. Nosotros lo hacemos a mano para sentir la
complejidad que la librería nos ahorra — y su costo.

## Verificación
Cada operación se valida con valores calculados a mano en `main.rs`
via `assert!`. Si un assert falla, algo está mal.

## Comparación: a mano vs ndarray (`src/bin/con_ndarray.rs`)

| Operación      | A mano                          | Con ndarray          |
|----------------|---------------------------------|----------------------|
| Suma           | zip + map + collect             | `&x + &y`            |
| Dot product    | zip + map + sum                 | `x.dot(&y)`          |
| Escalar        | map                             | `2.0 * &x`           |
| Matriz-vector  | extraer fila + dot, por fila    | `a.dot(&x)`          |
| Matriz-matriz  | triple ciclo                    | `a.dot(&b)`          |

ndarray además da: broadcasting (operar sin ciclos sobre
formas compatibles), indexación `[[i,j]]` sin aritmética
de posiciones, y validación de dimensiones con errores claros.
El costo: dependencia externa y tipos más complejos de aprender.

## Resultados del benchmark (`src/bin/bench.rs`)

Multiplicacion matriz-matriz 200x200, 20 iteraciones, modo release:

checksums: mano=9.3496 ndarray=9.3496 (deben coincidir)
a mano : 4.633831ms por iteracion
ndarray: 445.367µs por iteracion
ndarray es 10.4x mas rapido
plain


Interpretacion:
- Los checksums coinciden: las dos implementaciones calculan exactamente
  lo mismo. Eso valida nuestra version a mano.
- ndarray es ~10x mas rapido en el mismo hardware: uso de cache,
  vectorizacion (SIMD) y loops optimizados que nuestro triple ciclo
  naive no tiene.
- Conclusion: implementar a mano sirve para entender; usar la libreria
  sirve para calcular. Son habilidades distintas y complementarias.
- Nota metodologica: sin modo --release la diferencia se oculta,
  porque en debug Rust no aplica optimizaciones.

## Benchmark extendido: cuatro implementaciones (200x200, release)

| Version      | Tiempo/iter | vs Rust a mano |
|--------------|-------------|----------------|
| Python puro  | 416.3 ms    | ~90x mas lento |
| Rust a mano  | 4.63 ms     | 1x             |
| Rust ndarray | 0.445 ms    | 10.4x mas rapido |
| NumPy        | 0.290 ms    | 16x mas rapido |

Lecciones:
1. La implementacion pesa mas que el lenguaje: NumPy en Python
   supera al Rust naive.
2. El triple ciclo escolar pierde siempre, en cualquier lenguaje.
3. NumPy gana a ndarray aqui porque BLAS paraleliza en varios
   hilos del CPU; ndarray single-thread es mas lento en esta prueba.
