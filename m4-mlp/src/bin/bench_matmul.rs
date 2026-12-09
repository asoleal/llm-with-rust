//! Benchmark de matmul escalando el tamano: la matriz de m1 (triple
//! ciclo a mano) contra candle, n = 2..512. Siempre release.
//! Responde: en que tamano el overhead del framework deja de dominar?
use candle_core::{Device, Tensor};
use m1_algebra::Matrix;
use std::hint::black_box;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let device = Device::Cpu;
    println!("{:>5} {:>14} {:>10} {:>14} {:>10}", "n", "mano (s)", "GFLOPS", "candle (s)", "GFLOPS");
    for n in [2usize, 8, 32, 128, 512] {
        // Matriz deterministica, sin RNG: A_k = (k mod 7)/7.
        let data: Vec<f64> = (0..n * n).map(|k| (k % 7) as f64 / 7.0).collect();
        let a = Matrix::new(n, n, data.clone());
        let b = Matrix::new(n, n, data.clone());
        let reps = ((512 / n).pow(3)).max(1).min(200_000);

        let t0 = Instant::now();
        for _ in 0..reps {
            black_box(a.matmul(&b));
        }
        let t_mano = t0.elapsed().as_secs_f64() / reps as f64;

        let ta = Tensor::from_vec(data.clone(), (n, n), &device)?;
        let tb = Tensor::from_vec(data.clone(), (n, n), &device)?;
        // calentamiento
        black_box(ta.matmul(&tb)?);
        let t0 = Instant::now();
        for _ in 0..reps {
            black_box(ta.matmul(&tb)?);
        }
        let t_candle = t0.elapsed().as_secs_f64() / reps as f64;

        let flops = 2.0 * (n as f64).powi(3);
        println!(
            "{n:>5} {t_mano:>14.3e} {:>10.3} {t_candle:>14.3e} {:>10.3}",
            flops / t_mano / 1e9,
            flops / t_candle / 1e9
        );
    }
    Ok(())
}
