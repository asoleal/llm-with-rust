# Misma medida en TensorFlow: n = 1000, 2000 pasos.
# Dos modos: eager (interprete paso a paso) y grafo (@tf.function).
import time
import numpy as np
import tensorflow as tf

tf.random.set_seed(12345)
n = 1000
xs = tf.constant(np.random.rand(n) * 10.0, dtype=tf.float64)
ys = tf.constant(2.0 * xs.numpy() + 1.0 + np.random.normal(0, 0.5, n), dtype=tf.float64)

def experimento(modo):
    w = tf.Variable(0.0, dtype=tf.float64)
    b = tf.Variable(0.0, dtype=tf.float64)

    def costo():
        r = ys - w * xs - b
        return tf.reduce_mean(r * r)

    if modo == "grafo":
        @tf.function
        def paso():
            with tf.GradientTape() as cinta:
                J = costo()
            gw, gb = cinta.gradient(J, [w, b])
            w.assign_sub(0.01 * gw)
            b.assign_sub(0.01 * gb)
    else:
        def paso():
            with tf.GradientTape() as cinta:
                J = costo()
            gw, gb = cinta.gradient(J, [w, b])
            w.assign_sub(0.01 * gw)
            b.assign_sub(0.01 * gb)

    for _ in range(100):  # calentamiento (en grafo: tambien compila)
        paso()
    t0 = time.perf_counter()
    for _ in range(2000):
        paso()
    dt = time.perf_counter() - t0
    print(f"TF {modo:6}: 2000 pasos en {dt*1000:8.3f} ms  (w = {w.numpy():.4f}, b = {b.numpy():.4f})")

experimento("eager")
experimento("grafo")
