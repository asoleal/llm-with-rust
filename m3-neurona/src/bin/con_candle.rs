//! Misma neurona que el main de m3, pero evaluada con candle
//! (Rust profesional): debe reproducir los valores exactos, porque
//! los datos y la matematica son los mismos.
use candle_core::{Device, Tensor};
use m1_algebra::Vector;
use m3_neurona::Neuron;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let device = Device::Cpu;

    // Mismos pesos que la neurona a mano: w = (1, 2), b = -3.
    let w = Tensor::from_vec(vec![1.0f64, 2.0], 2, &device)?;
    let b = Tensor::from_vec(vec![-3.0f64], 1, &device)?;

    // z = w·x + b, a = sigmoide(z), con x = (1, 1) -> z = 0.
    let x = Tensor::from_vec(vec![1.0f64, 1.0], 2, &device)?;
    let z = w.mul(&x)?.sum_all()?.broadcast_add(&b)?;
    // candle-core no trae sigmoide como op primitiva: se construye
    // con neg/exp/recip, a = 1 / (1 + e^{-z}).
    let a_candle = (&z.neg()?.exp()? + 1.0f64)?.recip()?.to_vec1::<f64>()?[0];

    // Referencia: la neurona hecha a mano.
    let n = Neuron::new(Vector::new(vec![1.0, 2.0]), -3.0);
    let a_mano = n.activacion(&Vector::new(vec![1.0, 1.0]));

    println!("a mano : {a_mano}");
    println!("candle : {a_candle}");
    assert_eq!(a_candle, 0.5);
    assert_eq!(a_candle, a_mano);

    // Punto sobre la frontera (3, 0): z = 0 -> a = 1/2.
    let x2 = Tensor::from_vec(vec![3.0f64, 0.0], 2, &device)?;
    let z2 = w.mul(&x2)?.sum_all()?.broadcast_add(&b)?;
    let a2 = (&z2.neg()?.exp()? + 1.0f64)?.recip()?.to_vec1::<f64>()?[0];
    assert_eq!(a2, 0.5);

    println!("con_candle (m3): verificaciones OK ✔");

    // Benchmark: N evaluaciones forward. Cada eval reconstruye el
    // grafo de candle desde cero: el costo fijo domina (leccion de
    // m2: para problemas pequenos, el overhead supera al calculo).
    let reps = 10_000;
    let t0 = Instant::now();
    let mut acc = 0.0;
    for i in 0..reps {
        let x1 = (i % 1000) as f64 / 1000.0;
        let xi = Tensor::from_vec(vec![x1, 1.0 - x1], 2, &device)?;
        let zi = w.mul(&xi)?.sum_all()?.broadcast_add(&b)?;
        acc += (&zi.neg()?.exp()? + 1.0f64)?.recip()?.to_vec1::<f64>()?[0];
    }
    println!("Candle: {reps} evals en {:?}  (suma = {acc:.2})", t0.elapsed());
    Ok(())
}
