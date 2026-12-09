//! m4: la red 2-2-1 con backpropagation.
//! Forward: z1 = W1 x + b1, a1 = sigmoide(z1); z2 = w2·a1 + b2,
//! a2 = sigmoide(z2). Costo por dato: J = (a2 - y)^2.
//! Backward (libro, sec. 2.5): delta2 = 2(a2-y) a2 (1-a2);
//! delta1 = delta2 * w2 . a1(1-a1); dW1 = delta1 x^T; dw2 = delta2 a1.

use m1_algebra::{Matrix, Vector};
use m3_neurona::sigmoide;

/// La red 2-2-1: capa oculta (W1, b1) y capa de salida (w2, b2).
pub struct Mlp {
    pub w1: Matrix,
    pub b1: Vector,
    pub w2: Vector,
    pub b2: f64,
}

/// Los nueve gradientes: cuatro de W1, dos de b1, dos de w2, uno de b2.
pub struct Grads {
    pub w1: Matrix,
    pub b1: Vector,
    pub w2: Vector,
    pub b2: f64,
}

impl Mlp {
    pub fn new(w1: Matrix, b1: Vector, w2: Vector, b2: f64) -> Self {
        Mlp { w1, b1, w2, b2 }
    }

    /// Pasada forward: devuelve (z1, a1, z2, a2).
    pub fn forward(&self, x: &Vector) -> (Vector, Vector, f64, f64) {
        let z1 = self.w1.matvec(x).add(&self.b1);
        let a1 = Vector::new((0..z1.len()).map(|i| sigmoide(z1.get(i))).collect());
        let z2 = self.w2.dot(&a1) + self.b2;
        (z1, a1, z2, sigmoide(z2))
    }

    /// Pasada backward: devuelve (costo, gradientes).
    pub fn backward(&self, x: &Vector, y: f64) -> (f64, Grads) {
        let (_z1, a1, _z2, a2) = self.forward(x);
        let j = (a2 - y) * (a2 - y);

        // Capa de salida
        let delta2 = 2.0 * (a2 - y) * a2 * (1.0 - a2);
        let g_w2 = a1.scale(delta2);

        // Propagacion a la capa oculta
        let delta1 = Vector::new(
            (0..a1.len())
                .map(|i| delta2 * self.w2.get(i) * a1.get(i) * (1.0 - a1.get(i)))
                .collect(),
        );

        // dW1 = delta1 x^T (producto externo)
        let mut g_w1 = Vec::with_capacity(4);
        for i in 0..2 {
            for j in 0..2 {
                g_w1.push(delta1.get(i) * x.get(j));
            }
        }
        let g_w1 = Matrix::new(2, 2, g_w1);

        (j, Grads { w1: g_w1, b1: delta1, w2: g_w2, b2: delta2 })
    }

    /// Un paso de descenso por gradiente sobre un dato; devuelve el
    /// costo antes de actualizar.
    pub fn paso(&mut self, x: &Vector, y: f64, alpha: f64) -> f64 {
        let (j, g) = self.backward(x, y);
        let mut w1_nuevo = Vec::with_capacity(4);
        for i in 0..2 {
            for j in 0..2 {
                w1_nuevo.push(self.w1.get(i, j) - alpha * g.w1.get(i, j));
            }
        }
        self.w1 = Matrix::new(2, 2, w1_nuevo);
        self.b1 = self.b1.add(&g.b1.scale(-alpha));
        self.w2 = self.w2.add(&g.w2.scale(-alpha));
        self.b2 -= alpha * g.b2;
        j
    }
}
