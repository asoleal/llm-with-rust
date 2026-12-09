# El clasificador 2-4-2 de m5 en TensorFlow.
# Mismos datos y mismo init que Rust: LCG portado (semilla 12345),
# primero las 200 normales de los datos, luego 8+8 de pesos.
# Entrenamiento: paso a paso con tf.function (modo grafo), un dato
# por llamada, como clasificador.rs.
import math
import time
import numpy as np
import tensorflow as tf


class Lcg:
    """Replica exacta del LCG de m2-regresion (Numerical Recipes)."""
    A = 1664525
    C = 1013904223
    M = 2 ** 32

    def __init__(self, semilla):
        self.estado = semilla

    def uniforme(self):
        self.estado = (self.A * self.estado + self.C) % self.M
        return self.estado / self.M

    def gaussiana(self):
        u1 = max(self.uniforme(), 1e-12)
        u2 = self.uniforme()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    def normal(self, mu, sigma):
        return mu + sigma * self.gaussiana()


rng = Lcg(12345)
datos = [((rng.normal(0.0, 0.3), rng.normal(0.0, 0.3)), (1.0, 0.0))
         for _ in range(50)]
datos += [((rng.normal(1.5, 0.3), rng.normal(1.5, 0.3)), (0.0, 1.0))
          for _ in range(50)]
w1 = np.array([rng.normal(0.0, 1.0) for _ in range(8)]).reshape(4, 2)
w2 = np.array([rng.normal(0.0, 1.0) for _ in range(8)]).reshape(2, 4)

# Parametros como Variables: matvec(W, x) = W x, mismo orden que Rust.
W1 = tf.Variable(w1, dtype=tf.float64)
b1 = tf.Variable(np.zeros(4), dtype=tf.float64)
W2 = tf.Variable(w2, dtype=tf.float64)
b2 = tf.Variable(np.zeros(2), dtype=tf.float64)
params = [W1, b1, W2, b2]
opt = tf.keras.optimizers.SGD(learning_rate=0.5)


@tf.function
def train_step(x, y):
    with tf.GradientTape() as tape:
        z1 = tf.linalg.matvec(W1, x) + b1
        a1 = tf.sigmoid(z1)
        z2 = tf.linalg.matvec(W2, a1) + b2
        p = tf.nn.softmax(z2)
        loss = -tf.reduce_sum(y * tf.math.log(p))
    grads = tape.gradient(loss, params)
    opt.apply_gradients(zip(grads, params))
    return loss


alpha_epochs = 2000
train_step(tf.constant([0.0, 0.0], dtype=tf.float64), tf.constant([1.0, 0.0], dtype=tf.float64))  # trazado
t0 = time.perf_counter()
for _ in range(alpha_epochs):
    for (xd, yd) in datos:
        train_step(tf.constant(xd, dtype=tf.float64), tf.constant(yd, dtype=tf.float64))
dt = time.perf_counter() - t0
print(f"TF grafo: {alpha_epochs} epochs en {dt:.2f} s")

aciertos = 0
costo = 0.0
for (xd, yd) in datos:
    x = tf.constant(xd, dtype=tf.float64)
    z1 = tf.linalg.matvec(W1, x) + b1
    a1 = tf.sigmoid(z1)
    p = tf.nn.softmax(tf.linalg.matvec(W2, a1) + b2).numpy()
    pred = 0 if p[0] > p[1] else 1
    real = 0 if yd[0] > yd[1] else 1
    if pred == real:
        aciertos += 1
    costo -= yd[0] * math.log(p[0]) + yd[1] * math.log(p[1])
costo /= len(datos)
print(f"exactitud tf: {aciertos}/{len(datos)}   costo medio: {costo:.6f}")
assert aciertos >= 99
print("tf_clasificador: verificaciones OK")
