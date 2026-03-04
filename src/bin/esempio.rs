//! Esempio d'uso della libreria `linalg`
//! Aggiungilo al progetto come `src/bin/esempio.rs`,
//! poi esegui con: cargo run --bin esempio

use linalg::{matrix, vec_n};
use linalg::decomposition::{lu, qr, cholesky, power_iteration};

fn sep(titolo: &str) {
    println!("\n{}", "─".repeat(50));
    println!("  {titolo}");
    println!("{}", "─".repeat(50));
}

fn main() {

    // ── 1. Vettori ────────────────────────────────────────
    sep("1. Operazioni sui vettori");

    let u = vec_n![1, 2, 3];
    let v = vec_n![4, 5, 6];

    println!("u = {u}");
    println!("v = {v}");
    println!("u + v      = {}", (&u + &v).unwrap());
    println!("u · v      = {:.4}", u.dot(&v).unwrap());
    println!("||u||      = {:.4}", u.norm());
    println!("û (norm.)  = {}", u.normalize().unwrap());
    println!("angolo     = {:.4} rad", u.angle(&v).unwrap());

    let a3 = vec_n![1, 0, 0];
    let b3 = vec_n![0, 1, 0];
    println!("x × y      = {}", a3.cross(&b3).unwrap());

    // ── 2. Matrici: aritmetica base ───────────────────────
    sep("2. Aritmetica matriciale");

    let a = matrix![
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ];
    let b = matrix![
        [9, 8, 7],
        [6, 5, 4],
        [3, 2, 1]
    ];

    println!("A =\n{a}");
    println!("B =\n{b}");
    println!("A + B =\n{}", (&a + &b).unwrap());
    println!("A · B =\n{}", a.mul_mat(&b).unwrap());
    println!("Aᵀ    =\n{}", a.transpose());
    println!("tr(A) = {:.4}", a.trace().unwrap());
    println!("||A||F = {:.4}", a.frobenius_norm());

    // ── 3. Determinante e inversa ─────────────────────────
    sep("3. Determinante e inversa");

    let m = matrix![
        [4,  3,  2],
        [1,  5,  3],
        [2,  1,  6]
    ];

    println!("M =\n{m}");
    println!("det(M)    = {:.4}", m.det().unwrap());
    let inv = m.inverse().unwrap();
    println!("M⁻¹ =\n{inv}");
    println!("M · M⁻¹ =\n{}", m.mul_mat(&inv).unwrap());   // deve essere ≈ I

    // ── 4. Sistema lineare Ax = b ─────────────────────────
    sep("4. Sistema lineare  Ax = b");

    //   3x + 2y -  z = 1
    //   2x - 2y + 4z = -2
    //  -x + ½y -  z = 0
    let mat_a = matrix![
        [ 3,  2, -1],
        [ 2, -2,  4],
        [-1,  0, -1]
    ];
    let rhs = vec_n![1, -2, 0];

    println!("A =\n{mat_a}");
    println!("b = {rhs}");
    let x = mat_a.solve(&rhs).unwrap();
    println!("x = {x}");
    // Verifica: A·x deve essere ≈ b
    let check = mat_a.mul_vec(&x).unwrap();
    println!("A·x = {check}  (deve essere ≈ b)");

    // ── 5. Fattorizzazione LU ─────────────────────────────
    sep("5. Fattorizzazione LU  (P·A = L·U)");

    let lu_mat = matrix![
        [2, 1, 1],
        [4, 3, 3],
        [8, 7, 9]
    ];
    let (p, l, u, sign) = lu(&lu_mat).unwrap();
    println!("A =\n{lu_mat}");
    println!("P =\n{p}");
    println!("L =\n{l}");
    println!("U =\n{u}");
    println!("segno permutazione = {sign}");
    println!("L·U =\n{}", l.mul_mat(&u).unwrap());   // deve essere ≈ P·A
    println!("det via LU = {:.4}", lu_mat.det().unwrap());

    // ── 6. Fattorizzazione QR ─────────────────────────────
    sep("6. Fattorizzazione QR  (A = Q·R)");

    let qr_mat = matrix![
        [1, 2],
        [3, 4],
        [5, 6]
    ];
    let (q, r) = qr(&qr_mat).unwrap();
    println!("A =\n{qr_mat}");
    println!("Q =\n{q}");
    println!("R =\n{r}");
    println!("Q·R =\n{}", q.mul_mat(&r).unwrap());   // deve essere ≈ A
    println!("Qᵀ·Q =\n{}", q.transpose().mul_mat(&q).unwrap()); // deve essere ≈ I

    // ── 7. Cholesky ───────────────────────────────────────
    sep("7. Cholesky  (A = L·Lᵀ, A simmetrica definita positiva)");

    let spd = matrix![
        [25, 15, -5],
        [15, 18,  0],
        [-5,  0, 11]
    ];
    let l_chol = cholesky(&spd).unwrap();
    println!("A =\n{spd}");
    println!("L =\n{l_chol}");
    println!("L·Lᵀ =\n{}", l_chol.mul_mat(&l_chol.transpose()).unwrap());

    // ── 8. Autovalore dominante ───────────────────────────
    sep("8. Metodo delle potenze (autovalore dominante)");

    let eig_mat = matrix![
        [4, 1, 0],
        [1, 3, 1],
        [0, 1, 2]
    ];
    let (eigenvalue, eigenvec) = power_iteration(&eig_mat, 1000, 1e-10).unwrap();
    println!("A =\n{eig_mat}");
    println!("λ₁ = {eigenvalue:.8}");
    println!("v₁ = {eigenvec}");
    // Verifica: A·v ≈ λ·v
    let av  = eig_mat.mul_vec(&eigenvec).unwrap();
    let lv  = eigenvec.scale(eigenvalue);
    let res = (&av - &lv).unwrap().norm();
    println!("||A·v - λ·v|| = {res:.2e}  (deve essere ≈ 0)");
}
