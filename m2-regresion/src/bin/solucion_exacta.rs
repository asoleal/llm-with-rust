// m2-regresion: solucion exacta por ecuaciones normales.
// Compara contra el descenso por gradiente (mismo crate, binario main).

use m1_algebra::{Matrix, Vector};

/// Resuelve un sistema 2x2 A z = c por la formula de la inversa:
/// A = [[a,b],[c,d]] => A^{-1} = (1/det) [[d,-b],[-c,a]]
fn resuelve_2x2(a: &Matrix, c: &Vector) -> Vector {
    let det = a.get(0, 0) * a.get(1, 1) - a.get(0, 1) * a.get(1, 0);
    assert!(det.abs() > 1e-12, "sistema singular");
    let inv = Matrix::new(
        2, 2,
        vec![a.get(1, 1) / det, -a.get(0, 1) / det,
             -a.get(1, 0) / det, a.get(0, 0) / det],
    );
    inv.matvec(c)
}

fn main() {
    // Mismo ejemplo del libro: X con columna de unos, y
    let x = Matrix::new(3, 2, vec![1.0, 1.0, 2.0, 1.0, 3.0, 1.0]);
    let y = Vector::new(vec![1.0, 2.0, 2.0]);

    // Ecuaciones normales: (X^T X) beta = X^T y
    let xt = x.transpose();              // 2x3
    let xtx = xt.matmul(&x);             // 2x2
    let xty = xt.matvec(&y);             // 2

    // Verificacion de las entradas contra el libro (sec. 1.10.3)
    assert_eq!(xtx.get(0, 0), 14.0);
    assert_eq!(xtx.get(0, 1), 6.0);
    assert_eq!(xtx.get(1, 0), 6.0);
    assert_eq!(xtx.get(1, 1), 3.0);
    assert_eq!(xty, Vector::new(vec![11.0, 5.0]));

    // Sistema: 14w + 6b = 11 ; 6w + 3b = 5  =>  w = 1/2, b = 2/3
    let beta = resuelve_2x2(&xtx, &xty);
    println!("solucion exacta: w = {:.6}, b = {:.6}", beta.get(0), beta.get(1));
    assert!((beta.get(0) - 0.5).abs() < 1e-12);
    assert!((beta.get(1) - 2.0 / 3.0).abs() < 1e-12);

    // Ortogonalidad del residual: X^T (y - X beta) = 0
    let yhat = x.matvec(&beta);
    let r = Vector::new(vec![1.0 - yhat.get(0), 2.0 - yhat.get(1), 2.0 - yhat.get(2)]);
    let xtr = x.transpose().matvec(&r);
    assert!(xtr.get(0).abs() < 1e-9 && xtr.get(1).abs() < 1e-9);

    println!("solucion_exacta: verificaciones OK ✔");
}
