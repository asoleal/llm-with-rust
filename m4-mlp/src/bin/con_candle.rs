//! La red 2-2-1 delegando el gradiente en candle (autodiff).
//! 1) El ejemplo del libro: los gradientes deben reproducir las
//!    fracciones exactas (1/16, 1/8, 1/4).
//! 2) XOR: mismo init (LCG de m2, semilla 12345), mismo
//!    entrenamiento que xor.rs: debe resolver los cuatro puntos.
use candle_core::{Device, Tensor, Var};
use m1_algebra::{Matrix, Vector};
use m2_regresion::Lcg;
use m4_mlp::Mlp;
use std::time::Instant;

fn sigmoide_candle(z: &Tensor) -> anyhow::Result<Tensor> {
    // candle-core no trae sigmoide primitiva: 1 / (1 + e^{-z}).
    Ok((&z.neg()?.exp()? + 1.0f64)?.recip()?)
}

fn main() -> anyhow::Result<()> {
    let device = Device::Cpu;

    // ---------- 1) Ejemplo del libro (sec. 2.5) ----------
    let w1 = Var::from_tensor(&Tensor::from_vec(vec![1.0f64, -1.0, -1.0, 1.0], (2, 2), &device)?)?;
    let b1 = Var::from_tensor(&Tensor::from_vec(vec![0.0f64, 0.0], (2, 1), &device)?)?;
    let w2 = Var::from_tensor(&Tensor::from_vec(vec![1.0f64, -1.0], (1, 2), &device)?)?;
    let b2 = Var::from_tensor(&Tensor::from_vec(vec![0.0f64], (1, 1), &device)?)?;
    let x = Tensor::from_vec(vec![1.0f64, 1.0], (2, 1), &device)?;
    let y = Tensor::from_vec(vec![0.0f64], (1, 1), &device)?;

    let z1 = w1.as_tensor().matmul(&x)?.broadcast_add(b1.as_tensor())?;
    let a1 = sigmoide_candle(&z1)?;
    let z2 = w2.as_tensor().matmul(&a1)?.broadcast_add(b2.as_tensor())?;
    let a2 = sigmoide_candle(&z2)?;
    let r = a2.broadcast_sub(&y)?;
    let j = r.mul(&r)?;

    let grads = j.backward()?;
    let g_w1 = grads.get(w1.as_tensor()).unwrap().flatten_all()?.to_vec1::<f64>()?;
    let g_b1 = grads.get(b1.as_tensor()).unwrap().flatten_all()?.to_vec1::<f64>()?;
    let g_w2 = grads.get(w2.as_tensor()).unwrap().flatten_all()?.to_vec1::<f64>()?;
    let g_b2 = grads.get(b2.as_tensor()).unwrap().flatten_all()?.to_vec1::<f64>()?;

    // Fracciones exactas: dW1 = [[1/16, 1/16], [-1/16, -1/16]],
    // db1 = (1/16, -1/16), dw2 = (1/8, 1/8), db2 = 1/4.
    // Autodiff llega por otro camino de operaciones: cota 1e-15
    // (redondeo de unas pocas ops en f64), no ensayo.
    let esperado = [
        (g_w1[0], 1.0 / 16.0), (g_w1[1], 1.0 / 16.0),
        (g_w1[2], -1.0 / 16.0), (g_w1[3], -1.0 / 16.0),
        (g_b1[0], 1.0 / 16.0), (g_b1[1], -1.0 / 16.0),
        (g_w2[0], 0.125), (g_w2[1], 0.125),
        (g_b2[0], 0.25),
    ];
    for (obtenido, exacto) in esperado {
        assert!((obtenido - exacto).abs() < 1e-15,
                "gradiente candle {obtenido} != {exacto}");
    }
    println!("gradientes candle = fracciones del libro ✔");

    // ---------- 2) XOR: mismo init y mismo entrenamiento ----------
    let datos: [(Vec<f64>, f64); 4] = [
        (vec![0.0, 0.0], 0.0),
        (vec![0.0, 1.0], 1.0),
        (vec![1.0, 0.0], 1.0),
        (vec![1.0, 1.0], 0.0),
    ];

    // Init identico al de xor.rs: LCG semilla 12345, 4 normales para
    // W1 y 2 para w2, en el mismo orden.
    let mut rng = Lcg::nuevo(12345);
    let init_w1: Vec<f64> = (0..4).map(|_| rng.normal(0.0, 1.0)).collect();
    let init_w2: Vec<f64> = (0..2).map(|_| rng.normal(0.0, 1.0)).collect();

    let w1 = Var::from_tensor(&Tensor::from_vec(init_w1.clone(), (2, 2), &device)?)?;
    let b1 = Var::from_tensor(&Tensor::from_vec(vec![0.0f64, 0.0], (2, 1), &device)?)?;
    let w2 = Var::from_tensor(&Tensor::from_vec(init_w2.clone(), (1, 2), &device)?)?;
    let b2 = Var::from_tensor(&Tensor::from_vec(vec![0.0f64], (1, 1), &device)?)?;

    let alpha = 1.0f64;
    let epochs = 20_000;
    let t0 = Instant::now();
    for _ in 0..epochs {
        for (xd, yd) in &datos {
            let x = Tensor::from_vec(xd.clone(), (2, 1), &device)?;
            let y = Tensor::from_vec(vec![*yd], (1, 1), &device)?;
            let a1 = sigmoide_candle(&w1.as_tensor().matmul(&x)?.broadcast_add(b1.as_tensor())?)?;
            let a2 = sigmoide_candle(&w2.as_tensor().matmul(&a1)?.broadcast_add(b2.as_tensor())?)?;
            let r = a2.broadcast_sub(&y)?;
            let j = r.mul(&r)?;
            let grads = j.backward()?;
            for v in [&w1, &b1, &w2, &b2] {
                let g = grads.get(v.as_tensor()).unwrap();
                v.set(&v.as_tensor().sub(&(g * alpha)?)?)?;
            }
        }
    }
    println!("Candle: {epochs} epochs en {:?}", t0.elapsed());

    // Referencia: la red a mano con el mismo init y entrenamiento.
    let mut red = Mlp::new(
        Matrix::new(2, 2, init_w1),
        Vector::new(vec![0.0, 0.0]),
        Vector::new(init_w2),
        0.0,
    );
    for _ in 0..epochs {
        for (xd, yd) in &datos {
            red.paso(&Vector::new(xd.clone()), *yd, alpha);
        }
    }

    // Evaluacion de ambas redes en los cuatro puntos.
    let mut j_candle = 0.0;
    let mut j_mano = 0.0;
    for (xd, yd) in &datos {
        let x = Tensor::from_vec(xd.clone(), (2, 1), &device)?;
        let a1 = sigmoide_candle(&w1.as_tensor().matmul(&x)?.broadcast_add(b1.as_tensor())?)?;
        let a2 = sigmoide_candle(&w2.as_tensor().matmul(&a1)?.broadcast_add(b2.as_tensor())?)?;
        let p_c = a2.flatten_all()?.to_vec1::<f64>()?[0];
        let (_, _, _, p_m) = red.forward(&Vector::new(xd.clone()));
        j_candle += (p_c - yd) * (p_c - yd);
        j_mano += (p_m - yd) * (p_m - yd);
        let correcto = if *yd == 1.0 { p_c > 0.5 && p_m > 0.5 } else { p_c < 0.5 && p_m < 0.5 };
        println!("x = ({:.0}, {:.0})  y = {:.0}  mano = {:.4}  candle = {:.4}", xd[0], xd[1], yd, p_m, p_c);
        assert!(correcto);
    }
    println!("costo medio: mano = {:.6}, candle = {:.6}", j_mano / 4.0, j_candle / 4.0);
    assert!(j_candle / 4.0 < 0.01);
    println!("con_candle (m4): verificaciones OK ✔");
    Ok(())
}
