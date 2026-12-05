// Benchmark: multiplicacion matriz-matriz a mano vs ndarray.
// Leccion: medir siempre con --release; en debug no hay optimizacion.

use m1_algebra::Matrix;
use ndarray::Array2;
use std::time::Instant;

fn main() {
    let n = 200;     // matrices de 200x200
    let iters = 20;  // repeticiones para suavizar ruido

    // Misma matriz para ambas versiones (valores deterministicos).
    let datos: Vec<f64> = (0..n * n).map(|i| ((i % 97) as f64) * 0.001).collect();

    // --- Version a mano ---
    let a_mano = Matrix::new(n, n, datos.clone());
    let b_mano = Matrix::new(n, n, datos.clone());

    let t0 = Instant::now();
    let mut checksum = 0.0;
    for _ in 0..iters {
        let c = a_mano.matmul(&b_mano);
        checksum += c.get(0, 0); // sin esto el compilador eliminaria el calculo
    }
    let dt_mano = t0.elapsed() / iters;

    // --- Version ndarray ---
    let a_nd = Array2::from_shape_vec((n, n), datos.clone()).unwrap();
    let b_nd = Array2::from_shape_vec((n, n), datos).unwrap();

    let t0 = Instant::now();
    let mut checksum_nd = 0.0;
    for _ in 0..iters {
        let c = a_nd.dot(&b_nd);
        checksum_nd += c[[0, 0]];
    }
    let dt_nd = t0.elapsed() / iters;

    println!("checksums: mano={checksum:.4} ndarray={checksum_nd:.4} (deben coincidir)");
    println!("a mano : {dt_mano:?} por iteracion");
    println!("ndarray: {dt_nd:?} por iteracion");
    println!("ndarray es {:.1}x mas rapido", dt_mano.as_secs_f64() / dt_nd.as_secs_f64());
}
