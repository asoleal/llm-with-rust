//! La red 2-2-1 aprende XOR: inicializacion con el LCG de m2
//! (semilla fija) y descenso por gradiente sobre los cuatro puntos.
use m1_algebra::{Matrix, Vector};
use m2_regresion::Lcg;
use m4_mlp::Mlp;
use std::time::Instant;

fn main() {
    let mut rng = Lcg::nuevo(12345);
    let mut red = Mlp::new(
        Matrix::new(2, 2, (0..4).map(|_| rng.normal(0.0, 1.0)).collect()),
        Vector::new(vec![0.0, 0.0]),
        Vector::new((0..2).map(|_| rng.normal(0.0, 1.0)).collect()),
        0.0,
    );

    let datos = [
        (vec![0.0, 0.0], 0.0),
        (vec![0.0, 1.0], 1.0),
        (vec![1.0, 0.0], 1.0),
        (vec![1.0, 1.0], 0.0),
    ];

    let alpha = 1.0;
    let epochs = 20_000;
    let t0 = Instant::now();
    for _ in 0..epochs {
        for (xd, y) in &datos {
            red.paso(&Vector::new(xd.clone()), *y, alpha);
        }
    }
    println!("Rust a mano: {epochs} epochs en {:?}", t0.elapsed());

    let mut j = 0.0;
    for (xd, y) in &datos {
        let (_, _, _, a2) = red.forward(&Vector::new(xd.clone()));
        j += (a2 - y) * (a2 - y);
        let correcto = if *y == 1.0 { a2 > 0.5 } else { a2 < 0.5 };
        println!(
            "x = ({:.0}, {:.0})  y = {:.0}  prediccion = {:.4}  {}",
            xd[0], xd[1], y, a2,
            if correcto { "✔" } else { "✘" }
        );
        assert!(correcto);
    }
    j /= 4.0;
    println!("costo medio final: {j:.6}");
    assert!(j < 0.01);
    println!("xor: verificaciones OK ✔");
}
