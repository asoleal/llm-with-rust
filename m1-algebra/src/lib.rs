// m1-algebra: vectores y matrices implementados a mano.
// Sin librerías externas: solo std.

// ============================================================
// VECTOR
// Un vector es una lista ordenada de números reales: x = (x1, x2, ..., xn)
// En IA representa datos (mediciones) o una fila/columna de pesos.
// ============================================================

/// Envolvemos Vec<f64> en un struct propio para darle
/// significado matemático: "esto ES un vector", no solo una lista.
/// Debug: imprimible. PartialEq: comparable con == (para los tests).
#[derive(Debug, Clone, PartialEq)]
pub struct Vector(Vec<f64>);

impl Vector {
    /// Constructor: recibe los datos y los envuelve.
    /// Uso: Vector::new(vec![1.0, 2.0, 3.0])
    pub fn new(data: Vec<f64>) -> Self {
        Vector(data)
    }

    /// Dimensión del vector: cuántos números contiene (n en R^n).
    /// La necesitamos para validar que dos vectores son compatibles.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// SUMA DE VECTORES: (x + y)_i = x_i + y_i
    /// Se suma componente a componente. Solo definida si tienen
    /// la misma dimensión (por eso el assert).
    /// zip empareja el elemento i de x con el i de y y los suma.
    pub fn add(&self, other: &Vector) -> Vector {
        assert_eq!(self.len(), other.len(), "dimensiones distintas");
        Vector(self.0.iter().zip(&other.0).map(|(a, b)| a + b).collect())
    }

    /// PRODUCTO ESCALAR (dot product): x · y = sum_i x_i * y_i
    /// Multiplica componente a componente y acumula en una sola
    /// suma. Geometrícamente mide alineación entre vectores;
    /// es la operación central de toda red neuronal.
    pub fn dot(&self, other: &Vector) -> f64 {
        assert_eq!(self.len(), other.len(), "dimensiones distintas");
        // iter() recorre x, zip empareja con y, map multiplica, sum acumula
        self.0.iter().zip(&other.0).map(|(a, b)| a * b).sum()
    }

    /// MULTIPLICACIÓN POR ESCALAR: (alpha * x)_i = alpha * x_i
    /// Estira o encoge el vector, cambiando su longitud sin
    /// cambiar su dirección. En el aprendizaje, alpha es la tasa
    /// con la que se ajustan los pesos (learning rate).
    pub fn scale(&self, alpha: f64) -> Vector {
        Vector(self.0.iter().map(|a| alpha * a).collect())
    }
}

// ============================================================
// MATRIZ
// Una matriz A de m x n es una tabla de números. Vista por filas,
// representa m vectores de dimensión n. Como transformación,
// mapea vectores de R^n a vectores de R^m: y = Ax.
// ============================================================

/// Almacenamos la matriz como un solo Vec<f64> en orden de filas
/// (row-major): la fila 0 primero, luego la fila 1, etc.
/// Guardamos filas y cols por separado para saber dónde cortar.
#[derive(Debug)]
pub struct Matrix {
    rows: usize,   // número de filas (m)
    cols: usize,   // número de columnas (n)
    data: Vec<f64>, // m*n números, fila a fila
}

impl Matrix {
    /// Constructor: verifica que la cantidad de datos coincida
    /// con m*n. Si no, el programa se detiene (assert).
    pub fn new(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(rows * cols, data.len(), "datos no coinciden con dimensiones");
        Matrix { rows, cols, data }
    }

    /// Acceso al elemento (i, j) con la fórmula row-major:
    /// el elemento está en la posición i*cols + j del vector plano.
    /// Ej: en una matriz de 3 columnas, el elemento (1, 2) está en 1*3+2 = 5.
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.cols + j]
    }

    /// Número de filas (m).
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Número de columnas (n).
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// MULTIPLICACIÓN MATRIZ-VECTOR: (Ax)_i = sum_j A_ij * x_j
    /// Para cada fila i de A, hacemos el producto escalar de esa
    /// fila contra x. Es exactamente "n dot products apilados".
    /// Regla de compatibilidad: A.cols debe ser igual a x.len().
    pub fn matvec(&self, x: &Vector) -> Vector {
        assert_eq!(self.cols, x.len(), "A.cols != x.len");
        // Para cada fila i: extraer la fila como Vector y hacer dot con x
        let out = (0..self.rows)
            .map(|i| {
                let row: Vec<f64> = (0..self.cols).map(|j| self.get(i, j)).collect();
                Vector(row).dot(x) // producto escalar fila i contra x
            })
            .collect();
        Vector(out)
    }

    /// MULTIPLICACIÓN MATRIZ-MATRIZ: C = AB, con C_ij = sum_k A_ik * B_kj
    /// Cada elemento de C es un producto escalar entre la fila i de A
    /// y la columna j de B. Triple ciclo: i (filas de A), j (cols de B),
    /// k (cols de A = filas de B). Regla: A.cols debe ser B.rows.
    pub fn matmul(&self, other: &Matrix) -> Matrix {
        assert_eq!(self.cols, other.rows, "A.cols != B.rows");
        let mut out = vec![0.0; self.rows * other.cols]; // C, inicializada en ceros
        for i in 0..self.rows {
            for j in 0..other.cols {
                let mut sum = 0.0;
                for k in 0..self.cols {
                    // C_ij acumula A_ik * B_kj
                    sum += self.get(i, k) * other.get(k, j);
                }
                out[i * other.cols + j] = sum; // guardar en posición row-major
            }
        }
        Matrix::new(self.rows, other.cols, out)
    }
}


impl Matrix {
    /// Transpuesta: (A^T)_ij = A_ji. Intercambia filas y columnas.
    pub fn transpose(&self) -> Matrix {
        let mut data = vec![0.0; self.rows * self.cols];
        for i in 0..self.rows {
            for j in 0..self.cols {
                data[j * self.rows + i] = self.get(i, j);
            }
        }
        Matrix::new(self.cols, self.rows, data)
    }
}

impl Vector {
    /// Acceso de solo lectura al componente i.
    pub fn get(&self, i: usize) -> f64 {
        self.0[i]
    }
}
