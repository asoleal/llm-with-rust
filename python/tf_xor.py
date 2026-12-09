# La red 2-2-1 aprende XOR en TensorFlow/Keras.
# El init es IDENTICO al de Rust: mismo LCG (Numerical Recipes),
# misma semilla 12345, mismo orden de sorteos (4 para W1, 2 para w2).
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
w1 = np.array([rng.normal(0.0, 1.0) for _ in range(4)]).reshape(2, 2)
w2 = np.array([rng.normal(0.0, 1.0) for _ in range(2)])

X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
Y = np.array([[0.0], [1.0], [1.0], [0.0]])

model = tf.keras.Sequential([
    tf.keras.layers.Dense(2, activation="sigmoid", input_shape=(2,),
                          dtype="float64"),
    tf.keras.layers.Dense(1, activation="sigmoid", dtype="float64"),
])
# Keras guarda kernel (entrada, unidad) = transpuesta de nuestra W1.
model.set_weights([w1.T, np.zeros(2), w2.reshape(2, 1), np.zeros(1)])

model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=1.0),
              loss="mse")

t0 = time.perf_counter()
# batch_size=1 y shuffle=False: mismo orden de datos que xor.rs.
model.fit(X, Y, epochs=20_000, batch_size=1, shuffle=False, verbose=0)
dt = time.perf_counter() - t0

preds = model.predict(X, verbose=0).flatten()
print(f"TF: 20000 epochs en {dt:.2f} s")
costo = float(np.mean((preds - Y.flatten()) ** 2))
for (x1, x2), y, p in zip(X, Y.flatten(), preds):
    correcto = (p > 0.5) if y == 1 else (p < 0.5)
    print(f"x = ({x1:.0f}, {x2:.0f})  y = {y:.0f}  prediccion = {p:.4f}"
          f"  {'OK' if correcto else 'FALLA'}")
    assert correcto
print(f"costo medio final: {costo:.6f}")
assert costo < 0.01
print("tf_xor: verificaciones OK")
