//! m5: MLP general (capas de tamano arbitrario).
//! Capas ocultas con sigmoide; salida softmax con entropia cruzada.
//! Backprop (libro, sec. 2.5): delta^L = p - y (la pareja
//! softmax + entropia cruzada); capas ocultas:
//! delta^l = (W^{l+1})^T delta^{l+1} . a^l (1 - a^l).

use m1_algebra::{Matrix, Vector};
use m3_neurona::sigmoide;

/// Softmax estable: p_i = e^{z_i - max z} / sum_j e^{z_j - max z}.
/// Restar el maximo no cambia el resultado y evita desbordes de exp.
pub fn softmax(z: &Vector) -> Vector {
    let max = (0..z.len())
        .map(|i| z.get(i))
        .fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = (0..z.len()).map(|i| (z.get(i) - max).exp()).collect();
    let s: f64 = exps.iter().sum();
    Vector::new(exps.iter().map(|e| e / s).collect())
}

/// Entropia cruzada: L = -sum_i y_i ln p_i.
pub fn entropia_cruzada(p: &Vector, y: &Vector) -> f64 {
    -(0..p.len()).map(|i| y.get(i) * p.get(i).ln()).sum::<f64>()
}

/// MLP general: pesos[l] es W^l de (n_{l+1} x n_l), sesgos[l] es b^l.
/// La ultima capa usa softmax; las demas, sigmoide.
pub struct Mlp {
    pub pesos: Vec<Matrix>,
    pub sesgos: Vec<Vector>,
}

/// Los gradientes de todas las capas, en el mismo orden.
pub struct Grads {
    pub pesos: Vec<Matrix>,
    pub sesgos: Vec<Vector>,
}

impl Mlp {
    pub fn new(pesos: Vec<Matrix>, sesgos: Vec<Vector>) -> Self {
        Mlp { pesos, sesgos }
    }

    /// Forward: devuelve (z de cada capa, a de cada capa).
    /// acts[0] es la entrada x.
    pub fn forward(&self, x: &Vector) -> (Vec<Vector>, Vec<Vector>) {
        let mut zs = Vec::new();
        let mut acts = vec![x.clone()];
        let n = self.pesos.len();
        for l in 0..n {
            let z = self.pesos[l].matvec(acts.last().unwrap()).add(&self.sesgos[l]);
            let a = if l == n - 1 {
                softmax(&z)
            } else {
                Vector::new((0..z.len()).map(|i| sigmoide(z.get(i))).collect())
            };
            zs.push(z);
            acts.push(a);
        }
        (zs, acts)
    }

    /// Backward: devuelve (costo, gradientes).
    pub fn backward(&self, x: &Vector, y: &Vector) -> (f64, Grads) {
        let (_zs, acts) = self.forward(x);
        let n = self.pesos.len();
        let p = acts.last().unwrap();
        let j = entropia_cruzada(p, y);

        // Salida softmax + entropia cruzada: delta^L = p - y.
        let mut delta =
            Vector::new((0..p.len()).map(|i| p.get(i) - y.get(i)).collect());

        let mut g_pesos = Vec::new();
        let mut g_sesgos = Vec::new();
        for l in (0..n).rev() {
            // dW^l = delta (a^{l-1})^T (producto externo)
            let a_prev = &acts[l];
            let mut data = Vec::with_capacity(delta.len() * a_prev.len());
            for i in 0..delta.len() {
                for jj in 0..a_prev.len() {
                    data.push(delta.get(i) * a_prev.get(jj));
                }
            }
            g_pesos.push(Matrix::new(delta.len(), a_prev.len(), data));
            g_sesgos.push(delta.clone());

            // Propagar a la capa anterior:
            // delta^{l} = (W^{l+1})^T delta^{l+1} . a^l (1 - a^l)
            if l > 0 {
                let back = self.pesos[l].transpose().matvec(&delta);
                let a = &acts[l];
                delta = Vector::new(
                    (0..a.len())
                        .map(|i| back.get(i) * a.get(i) * (1.0 - a.get(i)))
                        .collect(),
                );
            }
        }
        g_pesos.reverse();
        g_sesgos.reverse();
        (j, Grads { pesos: g_pesos, sesgos: g_sesgos })
    }

    /// Un paso de descenso sobre un dato; devuelve el costo antes de
    /// actualizar.
    pub fn paso(&mut self, x: &Vector, y: &Vector, alpha: f64) -> f64 {
        let (j, g) = self.backward(x, y);
        for l in 0..self.pesos.len() {
            let (r, c) = (self.pesos[l].rows(), self.pesos[l].cols());
            let mut data = Vec::with_capacity(r * c);
            for i in 0..r {
                for jj in 0..c {
                    data.push(self.pesos[l].get(i, jj) - alpha * g.pesos[l].get(i, jj));
                }
            }
            self.pesos[l] = Matrix::new(r, c, data);
            self.sesgos[l] = self.sesgos[l].add(&g.sesgos[l].scale(-alpha));
        }
        j
    }
}
