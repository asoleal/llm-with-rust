//! m2-regresion: utilidades de numeros aleatorios y regresion.
//!
//! rng: generador congruencial lineal (LCG), implementado a mano.
//! La formula: s_{n+1} = (a * s_n + c) mod 2^32.
//! Constantes de "Numerical Recipes" (a=1664525, c=1013904223):
//! periodo completo 2^32 y buena calidad estadistica para simulacion
//! basica. NO es criptografico.

/// Generador congruencial lineal de 32 bits.
pub struct Lcg {
    estado: u64, // u64 para evitar desborde en a*s + c
}

impl Lcg {
    const A: u64 = 1664525;
    const C: u64 = 1013904223;
    const M: u64 = 1 << 32;

    /// Nuevo generador con semilla fija (reproducibilidad).
    pub fn nuevo(semilla: u64) -> Self {
        Lcg { estado: semilla }
    }

    /// Siguiente entero de 32 bits.
    fn siguiente_u32(&mut self) -> u32 {
        self.estado = (Self::A * self.estado + Self::C) % Self::M;
        self.estado as u32
    }

    /// Uniforme en [0, 1): divide entre 2^32.
    pub fn uniforme(&mut self) -> f64 {
        self.siguiente_u32() as f64 / Self::M as f64
    }

    /// Gaussiana N(0,1) por Box-Muller: si u1,u2 ~ U(0,1),
    /// z = sqrt(-2 ln u1) cos(2 pi u2) ~ N(0,1).
    pub fn gaussiana(&mut self) -> f64 {
        let u1 = self.uniforme().max(1e-12); // evita ln(0)
        let u2 = self.uniforme();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Gaussiana N(mu, sigma^2): escala y traslada.
    pub fn normal(&mut self, mu: f64, sigma: f64) -> f64 {
        mu + sigma * self.gaussiana()
    }
}
