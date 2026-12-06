// Mismo experimento que bench_gd, pero delegando el gradiente en
// candle (autodiff) en vez de derivar a mano. CPU, modo release.
use candle_core::{Device, Tensor, Var};
use m2_regresion::Lcg;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    // Mismo dataset que bench_gd: LCG, semilla 12345
    let mut rng = Lcg::nuevo(12345);
    let n = 1000;
    let (mut xd, mut yd) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let x = rng.uniforme() * 10.0;
        xd.push(x);
        yd.push(2.0 * x + 1.0 + rng.normal(0.0, 0.5));
    }

    let device = Device::Cpu;
    let xs = Tensor::from_vec(xd, n, &device)?;
    let ys = Tensor::from_vec(yd, n, &device)?;
    let w = Var::new(&[0f64], &device)?;
    let b = Var::new(&[0f64], &device)?;
    let alpha = 0.01f64;

    // Un paso: forward + loss. El gradiente lo calcula candle.
    let paso = |w: &Var, b: &Var| -> anyhow::Result<Tensor> {
        let r = ys.broadcast_sub(&xs.broadcast_mul(w.as_tensor())?)?.broadcast_sub(b.as_tensor())?;
        Ok(r.mul(&r)?.mean_all()?)
    };

    for _ in 0..100 {
        let loss = paso(&w, &b)?;
        let grads = loss.backward()?;               // autodiff
        let gw = grads.get(w.as_tensor()).unwrap();
        let gb = grads.get(b.as_tensor()).unwrap();
        w.set(&w.as_tensor().sub(&(gw * alpha)?)?)?;
        b.set(&b.as_tensor().sub(&(gb * alpha)?)?)?;
    }

    let t0 = Instant::now();
    for _ in 0..2000 {
        let loss = paso(&w, &b)?;
        let grads = loss.backward()?;
        let gw = grads.get(w.as_tensor()).unwrap();
        let gb = grads.get(b.as_tensor()).unwrap();
        w.set(&w.as_tensor().sub(&(gw * alpha)?)?)?;
        b.set(&b.as_tensor().sub(&(gb * alpha)?)?)?;
    }
    println!("Candle: 2000 pasos en {:?}  (w = {:.4}, b = {:.4})",
             t0.elapsed(), w.as_tensor().to_vec1::<f64>()?[0], b.as_tensor().to_vec1::<f64>()?[0]);
    Ok(())
}
