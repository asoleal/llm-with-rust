//! Ejemplo numerico del libro: red 2-2-2 con softmax + entropia
//! cruzada, verificada contra fracciones exactas.
use m1_algebra::{Matrix, Vector};
use m5_mlp::{entropia_cruzada, softmax, Mlp};

fn main() {
    // Softmax de z = (0, 0): p = (1/2, 1/2); L con y = (1, 0): ln 2.
    let z = Vector::new(vec![0.0, 0.0]);
    let p = softmax(&z);
    assert_eq!(p.get(0), 0.5);
    assert_eq!(p.get(1), 0.5);
    let y = Vector::new(vec![1.0, 0.0]);
    assert_eq!(entropia_cruzada(&p, &y), std::f64::consts::LN_2);

    // Red 2-2-2: W1 = W2 = [[1, -1], [-1, 1]], b = 0, x = (1, 1).
    let w = || Matrix::new(2, 2, vec![1.0, -1.0, -1.0, 1.0]);
    let mut red = Mlp::new(
        vec![w(), w()],
        vec![Vector::new(vec![0.0, 0.0]), Vector::new(vec![0.0, 0.0])],
    );
    let x = Vector::new(vec![1.0, 1.0]);

    // Forward: z1 = (0, 0), a1 = (1/2, 1/2), z2 = (0, 0), p = (1/2, 1/2).
    let (zs, acts) = red.forward(&x);
    assert_eq!(zs[0].get(0), 0.0);
    assert_eq!(zs[0].get(1), 0.0);
    assert_eq!(acts[1].get(0), 0.5);
    assert_eq!(acts[1].get(1), 0.5);
    assert_eq!(zs[1].get(0), 0.0);
    assert_eq!(zs[1].get(1), 0.0);
    assert_eq!(acts[2].get(0), 0.5);
    assert_eq!(acts[2].get(1), 0.5);

    // Backward: delta2 = (-1/2, 1/2); dW2 = [[-1/4, -1/4], [1/4, 1/4]];
    // delta1 = (-1/4, 1/4); dW1 = [[-1/4, -1/4], [1/4, 1/4]].
    let (j, g) = red.backward(&x, &y);
    assert_eq!(j, std::f64::consts::LN_2);
    assert_eq!(g.sesgos[1].get(0), -0.5);
    assert_eq!(g.sesgos[1].get(1), 0.5);
    assert_eq!(g.sesgos[0].get(0), -0.25);
    assert_eq!(g.sesgos[0].get(1), 0.25);
    for l in 0..2 {
        assert_eq!(g.pesos[l].get(0, 0), -0.25);
        assert_eq!(g.pesos[l].get(0, 1), -0.25);
        assert_eq!(g.pesos[l].get(1, 0), 0.25);
        assert_eq!(g.pesos[l].get(1, 1), 0.25);
    }

    // Actualizacion con alpha = 1:
    // W -> [[5/4, -3/4], [-5/4, 3/4]], b1 -> (1/4, -1/4), b2 -> (1/2, -1/2).
    red.paso(&x, &y, 1.0);
    for l in 0..2 {
        assert_eq!(red.pesos[l].get(0, 0), 5.0 / 4.0);
        assert_eq!(red.pesos[l].get(0, 1), -3.0 / 4.0);
        assert_eq!(red.pesos[l].get(1, 0), -5.0 / 4.0);
        assert_eq!(red.pesos[l].get(1, 1), 3.0 / 4.0);
    }
    assert_eq!(red.sesgos[0].get(0), 0.25);
    assert_eq!(red.sesgos[0].get(1), -0.25);
    assert_eq!(red.sesgos[1].get(0), 0.5);
    assert_eq!(red.sesgos[1].get(1), -0.5);

    println!("m5-mlp: verificaciones OK ✔");
}
