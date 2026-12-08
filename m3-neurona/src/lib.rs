//! m3: la neurona artificial.
//! z = w·x + b (el dot de m1), a = sigmoide(z), a' = a(1-a).
//! La derivada se calcula desde la salida ya computada, sin
//! recalcular exponenciales (identidad verificada a mano en el libro).

use m1_algebra::Vector;

/// Sigmoide: sigma(z) = 1 / (1 + e^{-z}).
pub fn sigmoide(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// Derivada de la sigmoide desde la salida a = sigma(z): a' = a(1-a).
pub fn sigmoide_derivada(a: f64) -> f64 {
    a * (1.0 - a)
}

/// Una neurona: pesos w, sesgo b, activacion sigmoide.
pub struct Neuron {
    pub w: Vector,
    pub b: f64,
}

impl Neuron {
    pub fn new(w: Vector, b: f64) -> Self {
        Neuron { w, b }
    }

    /// Suma ponderada z = w·x + b.
    pub fn z(&self, x: &Vector) -> f64 {
        self.w.dot(x) + self.b
    }

    /// Salida a = sigma(z).
    pub fn activacion(&self, x: &Vector) -> f64 {
        sigmoide(self.z(x))
    }
}
