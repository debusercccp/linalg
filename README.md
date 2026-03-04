# linalg

Libreria di algebra lineare scritta in **Rust puro**, senza dipendenze esterne.

```
cargo test          # esegue i 17 test
cargo doc --open    # genera la documentazione HTML
cargo run --bin esempio  # esegue l'esempio d'uso
```

---

## Struttura del progetto

```
linalg/
├── Cargo.toml
└── src/
    ├── lib.rs            # radice: macro vec_n! e matrix!
    ├── error.rs          # LinAlgError
    ├── vector.rs         # VecN
    ├── matrix.rs         # Matrix
    ├── decomposition.rs  # LU, QR, Cholesky, metodo delle potenze
    └── bin/
        └── esempio.rs    # esempio d'uso completo
```

---

## Tipi principali

### `VecN` — vettore n-dimensionale

```rust
use linalg::vec_n;

let u = vec_n![1, 2, 3];
let v = vec_n![4, 5, 6];

u.dot(&v)?             // prodotto scalare  → 32.0
u.norm()               // norma L2          → 3.742
u.norm_l1()            // norma L1          → 6.0
u.norm_linf()          // norma L∞          → 3.0
u.normalize()?         // versore           → [0.267, 0.535, 0.802]
u.angle(&v)?           // angolo in rad
u.cross(&v)?           // prodotto vettoriale 3D
u.project_onto(&v)?    // proiezione di u su v
u.distance(&v)?        // distanza euclidea
(&u + &v)?             // somma element-wise
(&u - &v)?             // differenza
u.scale(2.0)           // moltiplicazione per scalare
u.sum() / u.mean()     // somma e media dei componenti
```

### `Matrix` — matrice m×n

```rust
use linalg::matrix;

let a = matrix![
    [1, 2, 3],
    [4, 5, 6]
];

a.transpose()          // trasposta
a.trace()?             // traccia (solo matrici quadrate)
a.frobenius_norm()     // norma di Frobenius
a.norm_inf()           // norma infinita (max somma righe)
a.det()?               // determinante (solo quadrate)
a.inverse()?           // inversa (Gauss-Jordan)
a.solve(&b)?           // risolve Ax = b
a.mul_mat(&b)?         // prodotto matriciale A·B
a.mul_vec(&x)?         // prodotto matrice-vettore A·x
a.is_symmetric(1e-9)   // verifica simmetria
a.row(i)               // riga i come VecN
a.col(j)               // colonna j come VecN
a.minor(i, j)          // sottomatrice senza riga i e colonna j
(&a + &b)?             // somma
(&a - &b)?             // differenza
a.scale(3.0)           // moltiplicazione per scalare
```

---

## Decomposizioni

Tutte in `src/decomposition.rs`, importabili con:

```rust
use linalg::decomposition::{lu, qr, cholesky, power_iteration};
```

### LU — fattorizzazione con pivot parziale

Restituisce **(P, L, U, segno)** tale che **P·A = L·U**.

- `P` — matrice di permutazione
- `L` — triangolare inferiore con 1 sulla diagonale
- `U` — triangolare superiore
- `segno` — +1 o −1 (utile per `det`)

```rust
let a = matrix![[2,1,1],[4,3,3],[8,7,9]];
let (p, l, u, sign) = lu(&a)?;

// verifica
let pa = p.mul_mat(&a)?;
let lu_prod = l.mul_mat(&u)?;
// pa ≈ lu_prod
```

> Il determinante è calcolato internamente via LU:
> `det = segno × u[0,0] × u[1,1] × … × u[n,n]`

### QR — Gram-Schmidt modificato

Restituisce **(Q, R)** tale che **A = Q·R**,
con `Q` a colonne ortonormali e `R` triangolare superiore.

```rust
let a = matrix![[1,2],[3,4],[5,6]];
let (q, r) = qr(&a)?;

// verifica ricostruzione
let a_reco = q.mul_mat(&r)?;    // ≈ A

// verifica ortogonalità
let qtq = q.transpose().mul_mat(&q)?;  // ≈ I
```

### Cholesky

Per matrici **simmetriche definite positive**.
Restituisce `L` triangolare inferiore tale che **A = L·Lᵀ**.

```rust
let a = matrix![[25,15,-5],[15,18,0],[-5,0,11]];
let l = cholesky(&a)?;

let recomp = l.mul_mat(&l.transpose())?;  // ≈ A
```

### Metodo delle potenze

Calcola l'**autovalore dominante** e il relativo autovettore.

```rust
let a = matrix![[4,1,0],[1,3,1],[0,1,2]];
let (lambda, v) = power_iteration(&a, 1000, 1e-10)?;

// verifica: A·v ≈ λ·v
let av = a.mul_vec(&v)?;
let lv = v.scale(lambda);
```

---

## Gestione degli errori

Tutte le operazioni che possono fallire restituiscono `Result<_, LinAlgError>`.

```rust
pub enum LinAlgError {
    DimensionMismatch { expected: (usize, usize), got: (usize, usize) },
    NotSquare,        // operazione richiede matrice quadrata
    SingularMatrix,   // matrice non invertibile (o non s.d.p. per Cholesky)
    EmptyInput,       // input vuoto
    ConvergenceFailure, // metodo delle potenze non convergente
}
```

Esempio di gestione:

```rust
match a.solve(&b) {
    Ok(x)                              => println!("soluzione: {x}"),
    Err(LinAlgError::SingularMatrix)   => println!("sistema impossibile"),
    Err(LinAlgError::DimensionMismatch { expected, got }) =>
        println!("dimensioni errate: attesa {expected:?}, ottenuta {got:?}"),
    Err(e)                             => println!("errore: {e}"),
}
```

---

## Macro

| Macro | Esempio | Risultato |
|---|---|---|
| `vec_n!` | `vec_n![1, 2, 3]` | `VecN` con valori `[1.0, 2.0, 3.0]` |
| `matrix!` | `matrix![[1,2],[3,4]]` | `Matrix` 2×2 |

I valori sono convertiti automaticamente in `f64`.

---

## Licenza

MIT
