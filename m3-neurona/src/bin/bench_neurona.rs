//! Benchmark de m3: N evaluaciones forward de la neurona hecha a
//! mano. Siempre en release (cargo run --release --bin bench_neurona).
use m1_algebra::Vector;
use m3_neurona::Neuron;
use std::time::Instant;

fn main() {
    let n = Neuron::new(Vector::new(vec![1.0, 2.0]), -3.0);
    let reps = 1_000_000;
    let t0 = Instant::now();
    let mut acc = 0.0;
    for i in 0..reps {
        // Entrada variable para que el compilador no precalcule nada.
        let x1 = (i % 1000) as f64 / 1000.0;
        let x = Vector::new(vec![x1, 1.0 - x1]);
        acc += n.activacion(&x);
    }
    println!("Rust a mano: {reps} evals en {:?}  (suma = {acc:.2})", t0.elapsed());
}
