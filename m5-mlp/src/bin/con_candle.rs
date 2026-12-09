//! El clasificador 2-4-2 de m5 con candle (autodiff).
//! 1) El ejemplo del libro (2-2-2): los gradientes deben reproducir
//!    las fracciones exactas (±1/4, ±1/2).
//! 2) Clasificador: mismos datos y mismo init (LCG de m2, semilla
//!    12345: primero las 200 normales de los datos, luego 8+8 de
//!    pesos), mismo entrenamiento que clasificador.rs.
use candle_core::{Device, Tensor, Var};
use m2_regresion::Lcg;
use std::time::Instant;

/// Softmax sin desplazamiento (los logits del demo son pequenos).
fn softmax_candle(z: &Tensor) -> anyhow::Result<Tensor> {
    let e = z.exp()?;
    let s = e.sum_keepdim(0)?;
    Ok(e.broadcast_div(&s)?)
}

/// Entropia cruzada: L = -sum y ln p.
fn entropia_cruzada_candle(p: &Tensor, y: &Tensor) -> anyhow::Result<Tensor> {
    Ok(y.mul(&p.log()?)?.sum_all()?.neg()?)
}

fn main() -> anyhow::Result<()> {
    let device = Device::Cpu;

    // ---------- 1) Ejemplo del libro (sec. 3.2) ----------
    let w1 = Var::from_tensor(&Tensor::from_vec(vec![1.0f64, -1.0, -1.0, 1.0], (2, 2), &device)?)?;
    let b1 = Var::from_tensor(&Tensor::from_vec(vec![0.0f64, 0.0], 2, &device)?)?;
    let w2 = Var::from_tensor(&Tensor::from_vec(vec![1.0f64, -1.0, -1.0, 1.0], (2, 2), &device)?)?;
    let b2 = Var::from_tensor(&Tensor::from_vec(vec![0.0f64, 0.0], 2, &device)?)?;
    let x = Tensor::from_vec(vec![1.0f64, 1.0], (2, 1), &device)?;
    let y = Tensor::from_vec(vec![1.0f64, 0.0], 2, &device)?;

    let z1 = w1.as_tensor().matmul(&x)?.flatten_all()?.broadcast_add(b1.as_tensor())?;
    let a1 = (&z1.neg()?.exp()? + 1.0f64)?.recip()?;
    let z2 = w2.as_tensor().matmul(&a1.unsqueeze(1)?)?.flatten_all()?.broadcast_add(b2.as_tensor())?;
    let p = softmax_candle(&z2)?;
    let l = entropia_cruzada_candle(&p, &y)?;

    let grads = l.backward()?;
    let g_w1 = grads.get(w1.as_tensor()).unwrap().flatten_all()?.to_vec1::<f64>()?;
    let g_b1 = grads.get(b1.as_tensor()).unwrap().to_vec1::<f64>()?;
    let g_w2 = grads.get(w2.as_tensor()).unwrap().flatten_all()?.to_vec1::<f64>()?;
    let g_b2 = grads.get(b2.as_tensor()).unwrap().to_vec1::<f64>()?;

    // Fracciones exactas: dW = [[-1/4, -1/4], [1/4, 1/4]] (ambas
    // capas), db1 = (-1/4, 1/4), db2 = (-1/2, 1/2).
    // Cota 1e-15: autodiff llega por otro camino de operaciones.
    let esperado = [
        (g_w1[0], -0.25), (g_w1[1], -0.25), (g_w1[2], 0.25), (g_w1[3], 0.25),
        (g_b1[0], -0.25), (g_b1[1], 0.25),
        (g_w2[0], -0.25), (g_w2[1], -0.25), (g_w2[2], 0.25), (g_w2[3], 0.25),
        (g_b2[0], -0.5), (g_b2[1], 0.5),
    ];
    for (obtenido, exacto) in esperado {
        assert!((obtenido - exacto).abs() < 1e-15,
                "gradiente candle {obtenido} != {exacto}");
    }
    println!("gradientes candle = fracciones del libro ✔");

    // ---------- 2) Clasificador: mismos datos, init y entrenamiento ----------
    let mut rng = Lcg::nuevo(12345);
    let mut datos: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    for _ in 0..50 {
        datos.push((vec![rng.normal(0.0, 0.3), rng.normal(0.0, 0.3)], vec![1.0, 0.0]));
    }
    for _ in 0..50 {
        datos.push((vec![rng.normal(1.5, 0.3), rng.normal(1.5, 0.3)], vec![0.0, 1.0]));
    }
    let init_w1: Vec<f64> = (0..8).map(|_| rng.normal(0.0, 1.0)).collect();
    let init_w2: Vec<f64> = (0..8).map(|_| rng.normal(0.0, 1.0)).collect();

    let w1 = Var::from_tensor(&Tensor::from_vec(init_w1, (4, 2), &device)?)?;
    let b1 = Var::from_tensor(&Tensor::from_vec(vec![0.0f64; 4], 4, &device)?)?;
    let w2 = Var::from_tensor(&Tensor::from_vec(init_w2, (2, 4), &device)?)?;
    let b2 = Var::from_tensor(&Tensor::from_vec(vec![0.0f64; 2], 2, &device)?)?;

    let alpha = 0.5f64;
    let epochs = 2000;
    let t0 = Instant::now();
    for _ in 0..epochs {
        for (xd, yd) in &datos {
            let x = Tensor::from_vec(xd.clone(), (2, 1), &device)?;
            let y = Tensor::from_vec(yd.clone(), 2, &device)?;
            let z1 = w1.as_tensor().matmul(&x)?.flatten_all()?.broadcast_add(b1.as_tensor())?;
            let a1 = (&z1.neg()?.exp()? + 1.0f64)?.recip()?;
            let z2 = w2.as_tensor().matmul(&a1.unsqueeze(1)?)?.flatten_all()?.broadcast_add(b2.as_tensor())?;
            let p = softmax_candle(&z2)?;
            let l = entropia_cruzada_candle(&p, &y)?;
            let grads = l.backward()?;
            for v in [&w1, &b1, &w2, &b2] {
                let g = grads.get(v.as_tensor()).unwrap();
                v.set(&v.as_tensor().sub(&(g * alpha)?)?)?;
            }
        }
    }
    println!("Candle: {epochs} epochs en {:?}", t0.elapsed());

    // Evaluacion
    let mut aciertos = 0;
    let mut costo = 0.0;
    for (xd, yd) in &datos {
        let x = Tensor::from_vec(xd.clone(), (2, 1), &device)?;
        let z1 = w1.as_tensor().matmul(&x)?.flatten_all()?.broadcast_add(b1.as_tensor())?;
        let a1 = (&z1.neg()?.exp()? + 1.0f64)?.recip()?;
        let z2 = w2.as_tensor().matmul(&a1.unsqueeze(1)?)?.flatten_all()?.broadcast_add(b2.as_tensor())?;
        let p = softmax_candle(&z2)?.to_vec1::<f64>()?;
        let pred = if p[0] > p[1] { 0 } else { 1 };
        let real = if yd[0] > yd[1] { 0 } else { 1 };
        if pred == real {
            aciertos += 1;
        }
        costo -= yd[0] * p[0].ln() + yd[1] * p[1].ln();
    }
    costo /= datos.len() as f64;
    println!("exactitud candle: {aciertos}/{}   costo medio: {costo:.6}", datos.len());
    assert!(aciertos >= 99);
    println!("con_candle (m5): verificaciones OK ✔");
    Ok(())
}
