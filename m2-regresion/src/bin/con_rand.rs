// Verificacion: el LCG casero frente a la libreria rand.
// 1) Calidad estadistica del LCG: media y varianza muestrales.
// 2) Mismo experimento de regresion con ruido de rand.

use m2_regresion::Lcg;
use rand_distr::{Distribution, Normal};
use rand::rng;
use rand::RngExt;

fn paso(xs: &[f64], ys: &[f64], w: f64, b: f64, alpha: f64) -> (f64, f64) {
    let n = xs.len() as f64;
    let (mut gw, mut gb) = (0.0, 0.0);
    for (x, y) in xs.iter().zip(ys) {
        let r = y - w * x - b;
        gw += r * x;
        gb += r;
    }
    (w + alpha * 2.0 / n * gw, b + alpha * 2.0 / n * gb)
}

fn main() {
    // --- 1) El LCG produce N(0,1) de verdad? ---
    let mut lcg = Lcg::nuevo(999);
    let m = 100_000;
    let z: Vec<f64> = (0..m).map(|_| lcg.gaussiana()).collect();
    let media: f64 = z.iter().sum::<f64>() / m as f64;
    let varianza: f64 = z.iter().map(|v| (v - media).powi(2)).sum::<f64>() / m as f64;
    println!("LCG gaussiana: media = {media:.4} (esperado 0), var = {varianza:.4} (esperado 1)");
    // Tolerancia ~ 20 desviaciones estandar del estimador: 1/sqrt(m) ~ 0.003
    assert!(media.abs() < 0.05, "media del LCG fuera de rango");
    assert!((varianza - 1.0).abs() < 0.1, "varianza del LCG fuera de rango");

    // --- 2) Mismo experimento con rand ---
    let n = 1000;
    let w_verdadero = 2.0;
    let b_verdadero = 1.0;
    let sigma = 0.5;

    let mut rng = rng();
    let normal = Normal::new(0.0, sigma).unwrap();
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for _ in 0..n {
        let x = rng.random::<f64>() * 10.0;      // U(0,10) con rand
        xs.push(x);
        ys.push(w_verdadero * x + b_verdadero + normal.sample(&mut rng));
    }

    let (mut w, mut b) = (0.0, 0.0);
    for _ in 0..2000 {
        let (nw, nb) = paso(&xs, &ys, w, b, 0.01);
        w = nw;
        b = nb;
    }
    println!("con rand: w = {w:.4}, b = {b:.4} (verdadero 2, 1)");
    assert!((w - 2.0).abs() < 0.1);
    assert!((b - 1.0).abs() < 0.1);

    println!("con_rand: verificaciones OK ✔");
}
