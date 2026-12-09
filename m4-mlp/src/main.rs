//! Ejemplo numerico del libro (sec. 2.5): un forward, un backward y
//! una actualizacion, verificados contra las fracciones exactas.
use m1_algebra::{Matrix, Vector};
use m4_mlp::Mlp;

fn main() {
    let mut red = Mlp::new(
        Matrix::new(2, 2, vec![1.0, -1.0, -1.0, 1.0]),
        Vector::new(vec![0.0, 0.0]),
        Vector::new(vec![1.0, -1.0]),
        0.0,
    );
    let x = Vector::new(vec![1.0, 1.0]);
    let y = 0.0;

    // Forward: z1 = (0, 0), a1 = (1/2, 1/2), z2 = 0, a2 = 1/2.
    let (z1, a1, z2, a2) = red.forward(&x);
    assert_eq!(z1.get(0), 0.0);
    assert_eq!(z1.get(1), 0.0);
    assert_eq!(a1.get(0), 0.5);
    assert_eq!(a1.get(1), 0.5);
    assert_eq!(z2, 0.0);
    assert_eq!(a2, 0.5);

    // Backward: J = 1/4, delta2 = 1/4, dw2 = (1/8, 1/8),
    // delta1 = (1/16, -1/16), dW1 = [[1/16, 1/16], [-1/16, -1/16]].
    let (j, g) = red.backward(&x, y);
    assert_eq!(j, 0.25);
    assert_eq!(g.b2, 0.25);
    assert_eq!(g.w2.get(0), 0.125);
    assert_eq!(g.w2.get(1), 0.125);
    assert_eq!(g.b1.get(0), 0.0625);
    assert_eq!(g.b1.get(1), -0.0625);
    assert_eq!(g.w1.get(0, 0), 0.0625);
    assert_eq!(g.w1.get(0, 1), 0.0625);
    assert_eq!(g.w1.get(1, 0), -0.0625);
    assert_eq!(g.w1.get(1, 1), -0.0625);

    // Actualizacion con alpha = 1: W1 -> [[15/16, -17/16], ...],
    // b1 -> (-1/16, 1/16), w2 -> (7/8, -9/8), b2 -> -1/4.
    red.paso(&x, y, 1.0);
    assert_eq!(red.w1.get(0, 0), 15.0 / 16.0);
    assert_eq!(red.w1.get(0, 1), -17.0 / 16.0);
    assert_eq!(red.w1.get(1, 0), -15.0 / 16.0);
    assert_eq!(red.w1.get(1, 1), 17.0 / 16.0);
    assert_eq!(red.b1.get(0), -0.0625);
    assert_eq!(red.b1.get(1), 0.0625);
    assert_eq!(red.w2.get(0), 0.875);
    assert_eq!(red.w2.get(1), -1.125);
    assert_eq!(red.b2, -0.25);

    println!("m4-mlp: verificaciones OK ✔");
}
