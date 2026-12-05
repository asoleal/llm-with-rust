// m1-algebra: la misma matemática con la librería ndarray.
// Objetivo: ver qué compramos con ndarray respecto a la versión a mano.

use ndarray::array;

fn main() {
    // --- Vectores ---
    // array! crea el vector directamente; f64 por defecto.
    let x: ndarray::Array1<f64> = array![1.0, 2.0, 3.0];
    let y: ndarray::Array1<f64> = array![4.0, 5.0, 6.0];

    // Suma componente a componente: el operador + ya viene definido.
    let suma = &x + &y;
    assert_eq!(suma, array![5.0, 7.0, 9.0]);

    // Dot product: método .dot(), valida dimensiones en tiempo de ejecución.
    let dot = x.dot(&y);
    assert!((dot - 32.0).abs() < 1e-12);

    // Multiplicación por escalar con el operador *.
    let escalado = 2.0 * &x;
    assert_eq!(escalado, array![2.0, 4.0, 6.0]);

    // --- Matriz-vector ---
    // array![[...],[...]] crea la matriz 2x2; no necesitamos get(i,j):
    // la operación matvec es un solo método, .dot().
    let a: ndarray::Array2<f64> = array![[1.0, 2.0],
                   [3.0, 4.0]];
    let x2 = array![3.0, 4.0];
    let ax = a.dot(&x2); // ndarray sabe que matriz . vector = matvec
    assert_eq!(ax, array![11.0, 25.0]);

    // --- Matriz-matriz ---
    let b: ndarray::Array2<f64> = array![[5.0, 6.0],
                   [7.0, 8.0]];
    let ab = a.dot(&b); // el mismo método .dot() decide según las dimensiones
    assert!((ab[[0, 0]] - 19.0).abs() < 1e-12);
    assert!((ab[[0, 1]] - 22.0).abs() < 1e-12);
    assert!((ab[[1, 0]] - 43.0).abs() < 1e-12);
    assert!((ab[[1, 1]] - 50.0).abs() < 1e-12);

    // --- Lo que ndarray hace y nuestra versión no ---
    // 1. Broadcasting: operar matrices de formas compatibles sin ciclos.
    let fila = array![10.0, 20.0];
    let suma_b = &a + &fila; // suma la "fila" a CADA fila de a
    assert_eq!(suma_b, array![[11.0, 22.0], [13.0, 24.0]]);

    // 2. Indexación con [[i, j]] sobre la estructura real, sin aritmética manual.
    assert_eq!(a[[1, 0]], 3.0);

    println!("con_ndarray: todas las verificaciones pasaron ✔");
}
