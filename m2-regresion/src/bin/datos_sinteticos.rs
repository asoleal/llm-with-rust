// Experimento: datos de y = 2x + 1 + ruido N(0, 0.5^2).
// El descenso por gradiente debe recuperar (w, b) ~ (2, 1).

use m2_regresion::Lcg;

fn mse(xs: &[f64], ys: &[f64], w: f64, b: f64) -> f64 {
    let n = xs.len() as f64;
    xs.iter().zip(ys).map(|(x, y)| { let r = y - w * x - b; r * r }).sum::<f64>() / n
}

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
    let w_verdadero = 2.0;
    let b_verdadero = 1.0;
    let sigma = 0.5;
    let n = 1000;

    // Datos sinteticos: semilla fija => experimento reproducible
    let mut rng = Lcg::nuevo(12345);
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for _ in 0..n {
        let x = rng.uniforme() * 10.0; // x ~ U(0, 10)
        xs.push(x);
        ys.push(w_verdadero * x + b_verdadero + rng.normal(0.0, sigma));
    }

    // Descenso por gradiente desde (0, 0)
    let (mut w, mut b) = (0.0, 0.0);
    for i in 0..2000 {
        let (nw, nb) = paso(&xs, &ys, w, b, 0.01);
        w = nw; b = nb;
        if i % 400 == 0 {
            println!("paso {i:4}: w = {w:.4}, b = {b:.4}, J = {:.6}", mse(&xs, &ys, w, b));
        }
    }

    println!("estimado : w = {w:.4}, b = {b:.4}");
    println!("verdadero: w = {w_verdadero}, b = {b_verdadero}");

    // Tolerancia estadistica: el error de w es ~ sigma / sqrt(n * Var(x)).
    // Con Var(x) = 100/12 ~ 8.3 y n = 1000: ~ 0.006. Usamos 0.1 holgado.
    assert!((w - w_verdadero).abs() < 0.1, "w fuera de tolerancia");
    assert!((b - b_verdadero).abs() < 0.1, "b fuera de tolerancia");
    println!("datos_sinteticos: verificaciones OK ✔");
}
