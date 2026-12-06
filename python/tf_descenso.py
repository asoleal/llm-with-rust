# El ejemplo del libro (sec. 1.10) con TensorFlow.
# Mismo ejemplo, mismo alpha: la trayectoria debe coincidir con Rust.
import tensorflow as tf

tf.random.set_seed(0)

xs = tf.constant([1.0, 2.0, 3.0], dtype=tf.float64)
ys = tf.constant([1.0, 2.0, 2.0], dtype=tf.float64)

w = tf.Variable(0.0, dtype=tf.float64)
b = tf.Variable(0.0, dtype=tf.float64)
alpha = 0.1

def costo():
    r = ys - w * xs - b
    return tf.reduce_mean(r * r)

for paso in range(300):
    with tf.GradientTape() as cinta:
        J = costo()
    gw, gb = cinta.gradient(J, [w, b])  # gradiente automatico: aqui no derivamos a mano
    w.assign_sub(alpha * gw)
    b.assign_sub(alpha * gb)
    if paso in (0, 1, 299):
        print(f"paso {paso+1:3}: w = {w.numpy():.6f}, b = {b.numpy():.6f}, J = {J.numpy():.6f}")

print(f"TensorFlow: w = {w.numpy():.6f}, b = {b.numpy():.6f}")
assert abs(w.numpy() - 0.5) < 1e-3 and abs(b.numpy() - 2/3) < 1e-3
print("tf_descenso: verificaciones OK")
