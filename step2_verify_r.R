###############################################################################
# 第2回課題 設問2検証用Rスクリプト:
# コレスキー分解・固有値分解(MASS::mvrnorm相当)・SVD・条件付き逐次生成の比較
###############################################################################

set.seed(202602)

n <- 10000
Sigma_ii <- c(0.10, 0.02, 0.05)
Rho <- matrix(c(1.0,  0.5, -0.2,
                0.5,  1.0,  0.7,
               -0.2,  0.7,  1.0), 3, 3)
Sigma <- diag(Sigma_ii) %*% Rho %*% diag(Sigma_ii)

# 1. コレスキー分解: A_chol = t(chol(Sigma))
A_chol <- t(chol(Sigma))

# 2. 固有値分解 (MASS::mvrnorm と同じ原理): Sigma = Q %*% diag(lam) %*% t(Q)
ev <- eigen(Sigma, symmetric = TRUE)
A_evd <- ev$vectors %*% diag(sqrt(pmax(ev$values, 0)))
A_sym <- ev$vectors %*% diag(sqrt(pmax(ev$values, 0))) %*% t(ev$vectors) # 対称平方根

# 3. 特異値分解 (SVD): Sigma = U %*% diag(d) %*% t(V)
sv <- svd(Sigma)
A_svd <- sv$u %*% diag(sqrt(pmax(sv$d, 0)))

cat("Max reconstruction errors |A %*% t(A) - Sigma|:\n")
cat("  Cholesky :", max(abs(A_chol %*% t(A_chol) - Sigma)), "\n")
cat("  EVD      :", max(abs(A_evd  %*% t(A_evd)  - Sigma)), "\n")
cat("  SymSqrt  :", max(abs(A_sym  %*% t(A_sym)  - Sigma)), "\n")
cat("  SVD      :", max(abs(A_svd  %*% t(A_svd)  - Sigma)), "\n\n")

# 4. 条件付き正規分布の連鎖 p(x1) p(x2|x1) p(x3|x1,x2) の係数が A_chol と一致することの確認
sd1 <- sqrt(Sigma[1, 1])
b21 <- Sigma[2, 1] / Sigma[1, 1]
sd2_given_1 <- sqrt(Sigma[2, 2] - Sigma[2, 1] * b21)

b3_12 <- as.vector(Sigma[3, 1:2] %*% solve(Sigma[1:2, 1:2]))
sd3_given_12 <- sqrt(Sigma[3, 3] - sum(Sigma[3, 1:2] * b3_12))

cat("Sequential conditional SDs vs diag(A_chol):\n")
cat("  Conditional SDs :", round(c(sd1, sd2_given_1, sd3_given_12), 8), "\n")
cat("  diag(A_chol)    :", round(diag(A_chol), 8), "\n\n")

# 5. 半正定値（ランク落ち、det = 0）ケースでの挙動比較
rho23_singular <- -0.1 + sqrt(0.72) # det(Rho) = 0 となる境界値 (約 0.7485281)
Rho_sing <- matrix(c(1.0, 0.5, -0.2,
                     0.5, 1.0, rho23_singular,
                    -0.2, rho23_singular, 1.0), 3, 3)
Sigma_sing <- diag(Sigma_ii) %*% Rho_sing %*% diag(Sigma_ii)

cat("Singular covariance test (det =", det(Rho_sing), "):\n")
chol_try <- tryCatch({
  chol(Sigma_sing)
  "SUCCESS"
}, error = function(e) paste("ERROR:", conditionMessage(e)))
cat("  Standard chol(Sigma_sing):", chol_try, "\n")

U_piv <- suppressWarnings(chol(Sigma_sing, pivot = TRUE))
rk <- attr(U_piv, "rank")
oo <- order(attr(U_piv, "pivot"))
U_piv_clean <- U_piv
if (rk < 3) U_piv_clean[(rk + 1):3, ] <- 0
A_piv <- t(U_piv_clean[, oo])
cat("  Pivoted chol rank =", rk, ", reconstruction error =",
    max(abs(A_piv %*% t(A_piv) - Sigma_sing)), "\n")

ev_sing <- eigen(Sigma_sing, symmetric = TRUE)
A_evd_sing <- ev_sing$vectors %*% diag(sqrt(pmax(ev_sing$values, 0)))
cat("  EVD (MASS::mvrnorm) reconstruction error =",
    max(abs(A_evd_sing %*% t(A_evd_sing) - Sigma_sing)), "\n")
if (requireNamespace("MASS", quietly = TRUE)) {
  X_mass <- MASS::mvrnorm(n = 5000, mu = c(0, 0, 0), Sigma = Sigma_sing)
  cat("  MASS::mvrnorm sample cor on singular matrix:\n")
  print(round(cor(X_mass), 4))
}
