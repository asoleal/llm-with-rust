// Tiempo del descenso por gradiente: n = 1000 datos, 2000 pasos.
// Mismo experimento que datos_sinteticos, medido con Instant.
use m2_regresion::Lcg;
use std::time::Instant;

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
    let mut rng = Lcg::nuevo(12345);
    let n = 1000;
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let x = rng.uniforme() * 10.0;
        xs.push(x);
        ys.push(2.0 * x + 1.0 + rng.normal(0.0, 0.5));
    }

    // calentamiento (la primera corrida paga costos de inicializacion)
    let (mut w, mut b) = (0.0, 0.0);
    for _ in 0..100 { let t = paso(&xs, &ys, w, b, 0.01); w = t.0; b = t.1; }

    let t0 = Instant::now();
    for _ in 0..2000 { let t = paso(&xs, &ys, w, b, 0.01); w = t.0; b = t.1; }
    println!("Rust: 2000 pasos en {:?}  (w = {w:.4}, b = {b:.4})", t0.elapsed());
}
