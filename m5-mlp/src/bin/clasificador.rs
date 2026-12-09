//! Clasificador 2D de dos clases con la red 2-4-2.
//! Datos sinteticos: dos nubes gaussianas (LCG de m2, semilla fija).
use m1_algebra::{Matrix, Vector};
use m2_regresion::Lcg;
use m5_mlp::Mlp;
use std::time::Instant;

fn main() {
    // Datos: clase 0 alrededor de (0, 0), clase 1 alrededor de (1.5, 1.5).
    let mut rng = Lcg::nuevo(12345);
    let mut datos: Vec<(Vector, Vector)> = Vec::new();
    for _ in 0..50 {
        let x = Vector::new(vec![rng.normal(0.0, 0.3), rng.normal(0.0, 0.3)]);
        datos.push((x, Vector::new(vec![1.0, 0.0])));
    }
    for _ in 0..50 {
        let x = Vector::new(vec![rng.normal(1.5, 0.3), rng.normal(1.5, 0.3)]);
        datos.push((x, Vector::new(vec![0.0, 1.0])));
    }

    // Red 2-4-2, init con el mismo LCG.
    let capas = [2, 4, 2];
    let mut pesos = Vec::new();
    let mut sesgos = Vec::new();
    for l in 0..capas.len() - 1 {
        let (n_in, n_out) = (capas[l], capas[l + 1]);
        pesos.push(Matrix::new(
            n_out,
            n_in,
            (0..n_out * n_in).map(|_| rng.normal(0.0, 1.0)).collect(),
        ));
        sesgos.push(Vector::new(vec![0.0; n_out]));
    }
    let mut red = Mlp::new(pesos, sesgos);

    let alpha = 0.5;
    let epochs = 2000;
    let t0 = Instant::now();
    for _ in 0..epochs {
        for (x, y) in &datos {
            red.paso(x, y, alpha);
        }
    }
    println!("Rust a mano: {epochs} epochs en {:?}", t0.elapsed());

    // Evaluacion: exactitud sobre los 100 puntos.
    let mut aciertos = 0;
    let mut j = 0.0;
    for (x, y) in &datos {
        let (_, acts) = red.forward(x);
        let p = acts.last().unwrap();
        let pred = if p.get(0) > p.get(1) { 0 } else { 1 };
        let real = if y.get(0) > y.get(1) { 0 } else { 1 };
        if pred == real {
            aciertos += 1;
        }
        j += -(0..p.len()).map(|i| y.get(i) * p.get(i).ln()).sum::<f64>();
    }
    j /= datos.len() as f64;
    println!("exactitud: {aciertos}/{}   costo medio: {j:.6}", datos.len());
    assert!(aciertos >= 99, "exactitud insuficiente: {aciertos}");
    println!("clasificador: verificaciones OK ✔");
}
