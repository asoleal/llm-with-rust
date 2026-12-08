# Neurona en TensorFlow: misma matematica que m3 (Rust a mano) y que
# con_candle. Debe reproducir los valores exactos.
import tensorflow as tf

# Mismos pesos: w = (1, 2), b = -3.
w = tf.constant([1.0, 2.0], dtype=tf.float64)
b = tf.constant(-3.0, dtype=tf.float64)

# z = w·x + b, a = sigmoide(z), con x = (1, 1) -> z = 0.
x = tf.constant([1.0, 1.0], dtype=tf.float64)
z = tf.reduce_sum(w * x) + b
a = tf.sigmoid(z)
print("tf     :", float(a))
assert float(a) == 0.5

# Punto sobre la frontera (3, 0): z = 0 -> a = 1/2.
x2 = tf.constant([3.0, 0.0], dtype=tf.float64)
z2 = tf.reduce_sum(w * x2) + b
a2 = tf.sigmoid(z2)
assert float(a2) == 0.5

print("tf_neurona: verificaciones OK")

# Benchmark: 10.000 evaluaciones forward, igual que con_candle.
import time

reps = 10_000
xs = [(i % 1000) / 1000.0 for i in range(reps)]

# Eager: una eval por llamada, como haria un script ingenuo.
t0 = time.perf_counter()
acc = 0.0
for x1 in xs:
    acc += float(tf.sigmoid(tf.reduce_sum(w * tf.constant([x1, 1.0 - x1],
                                                         dtype=tf.float64)) + b))
print(f"TF eager : {reps} evals en {time.perf_counter() - t0:.3f} s"
      f"  (suma = {acc:.2f})")

# Grafo: tf.function sobre el lote completo, vectorizado.
batch = tf.constant([[x1, 1.0 - x1] for x1 in xs], dtype=tf.float64)

@tf.function
def eval_lote(bx):
    return tf.sigmoid(tf.reduce_sum(bx * w, axis=1) + b)

eval_lote(batch)  # warm-up: trazado del grafo fuera de la medicion
t0 = time.perf_counter()
s = eval_lote(batch)
dt = time.perf_counter() - t0
print(f"TF grafo : {reps} evals en {dt * 1000:.3f} ms"
      f"  (suma = {float(tf.reduce_sum(s)):.2f})")
