// m2-regresion: descenso por gradiente para y = wx + b.
// Los asserts reproducen las fracciones exactas del ejemplo (libro, sec. 1.10).

use m1_algebra::{Matrix, Vector};

/// MSE: J(w,b) = (1/n) sum_i (y_i - w x_i - b)^2
fn mse(xs: &[f64], ys: &[f64], w: f64, b: f64) -> f64 {
    let n = xs.len() as f64;
    xs.iter().zip(ys).map(|(x, y)| {
        let r = y - w * x - b;
        r * r
    }).sum::<f64>() / n
}

/// Gradiente de J: dJ/dw = -(2/n) sum r_i x_i, dJ/db = -(2/n) sum r_i
fn gradiente(xs: &[f64], ys: &[f64], w: f64, b: f64) -> (f64, f64) {
    let n = xs.len() as f64;
    let (mut gw, mut gb) = (0.0, 0.0);
    for (x, y) in xs.iter().zip(ys) {
        let r = y - w * x - b; // residuo
        gw += r * x;
        gb += r;
    }
    (-2.0 / n * gw, -2.0 / n * gb) // regla de la cadena: factor -2/n
}

/// Un paso de descenso: theta <- theta - alpha * grad J
fn paso(xs: &[f64], ys: &[f64], w: f64, b: f64, alpha: f64) -> (f64, f64) {
    let (gw, gb) = gradiente(xs, ys, w, b);
    (w - alpha * gw, b - alpha * gb)
}

fn main() {
    // Datos del ejemplo del libro
    let xs = [1.0, 2.0, 3.0];
    let ys = [1.0, 2.0, 2.0];

    // Vector y Matrix de m1 siguen funcionando (integracion entre hitos)
    let _x = Vector::new(vec![1.0, 2.0, 3.0]);
    let _a = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]);

    // Costo inicial: J(0,0) = (1+4+4)/3 = 3
    assert!((mse(&xs, &ys, 0.0, 0.0) - 3.0).abs() < 1e-12);

    // Gradiente inicial: dJ/dw = -22/3, dJ/db = -10/3 (libro, iteracion 1)
    let (gw0, gb0) = gradiente(&xs, &ys, 0.0, 0.0);
    assert!((gw0 - (-22.0 / 3.0)).abs() < 1e-12);
    assert!((gb0 - (-10.0 / 3.0)).abs() < 1e-12);

    // Iteracion 1 con alpha = 0.1: w1 = 11/15, b1 = 1/3
    let (w1, b1) = paso(&xs, &ys, 0.0, 0.0, 0.1);
    assert!((w1 - 11.0 / 15.0).abs() < 1e-12);
    assert!((b1 - 1.0 / 3.0).abs() < 1e-12);
    assert!((mse(&xs, &ys, w1, b1) - 0.1096296296).abs() < 1e-9);

    // 15 pasos mas tarde debe acercarse a la solucion exacta (1/2, 2/3)
    let (mut w, mut b) = (w1, b1);
    for _ in 0..299 {
        let (nw, nb) = paso(&xs, &ys, w, b, 0.1);
        w = nw;
        b = nb;
    }
    println!("tras 300 pasos: w = {w:.6}, b = {b:.6}, J = {:.6}", mse(&xs, &ys, w, b));
    assert!((w - 0.5).abs() < 1e-3);
    assert!((b - 2.0 / 3.0).abs() < 1e-3);

    println!("m2-regresion: verificaciones OK ✔");
}
