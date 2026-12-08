//! Verificacion de m3 con valores exactos calculados a mano.
use m1_algebra::Vector;
use m3_neurona::{sigmoide, sigmoide_derivada, Neuron};

fn main() {
    // sigma(0) = 1/2 exacto. Los numeros de la frontera de decision
    // del libro: w = (1, 2), b = -3, x = (1, 1) da z = 1 + 2 - 3 = 0.
    let n = Neuron::new(Vector::new(vec![1.0, 2.0]), -3.0);
    let x = Vector::new(vec![1.0, 1.0]);
    assert_eq!(n.z(&x), 0.0);
    let a = n.activacion(&x);
    assert_eq!(a, 0.5);

    // (3, 0) tambien esta sobre la frontera: z = 3 - 3 = 0.
    let x2 = Vector::new(vec![3.0, 0.0]);
    assert_eq!(n.z(&x2), 0.0);
    assert_eq!(n.activacion(&x2), 0.5);

    // sigma'(0) = 1/4 desde la salida: a(1-a) = (1/2)(1/2).
    assert_eq!(sigmoide_derivada(a), 0.25);

    // Simetria sigma(-z) = 1 - sigma(z). Identidad exacta en R; en
    // flotantes el error lo acota el redondeo de exp (~1e-16 por
    // operacion), asi que 1e-14 es cota rigurosa, no ensayo.
    for z in [0.3, 1.0, 2.5, 7.0] {
        assert!((sigmoide(-z) - (1.0 - sigmoide(z))).abs() < 1e-14);
    }

    // Estrictamente creciente (chequeo de forma, muestreo).
    let mut prev = sigmoide(-8.0);
    for i in 1..=100 {
        let z = -8.0 + 16.0 * f64::from(i) / 100.0;
        let s = sigmoide(z);
        assert!(s > prev);
        prev = s;
    }

    // Dentro de (0, 1) y acercandose a las cotas lejos del origen.
    assert!(sigmoide(8.0) > 0.999 && sigmoide(8.0) < 1.0);
    assert!(sigmoide(-8.0) < 0.001 && sigmoide(-8.0) > 0.0);

    println!("m3-neurona: verificaciones OK ✔");
}
