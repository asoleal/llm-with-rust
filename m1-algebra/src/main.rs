// Las estructuras viven en lib.rs; este binario solo verifica.
use m1_algebra::{Matrix, Vector};

fn main() {
    let x = Vector::new(vec![1.0, 2.0, 3.0]);
    let y = Vector::new(vec![4.0, 5.0, 6.0]);
    assert!((x.dot(&y) - 32.0).abs() < 1e-12);

    let a = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
    let b = Matrix::new(2, 2, vec![5.0, 6.0, 7.0, 8.0]);
    let ab = a.matmul(&b);
    assert!((ab.get(1, 1) - 50.0).abs() < 1e-12);

    println!("m1-algebra: verificaciones OK ✔");
}
