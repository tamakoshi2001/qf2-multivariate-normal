###############################################################################
# 第2回課題 設問1検証用Rスクリプト: MVN_random.r の構造確認・精度検証・ベクトル化比較
###############################################################################

set.seed(202602)

n <- 10000
N <- 3
Mu <- matrix(c(0, 0, 0), 3, 1)
Sigma_ii <- matrix(c(0.10, 0.02, 0.05), 3, 1) # 各資産のリスク（標準偏差）

cases <- list(
  slide_p3 = matrix(c(1, 0.5, -0.2,
                      0.5, 1, 0.3,
                      -0.2, 0.3, 1), 3, 3),
  code_r   = matrix(c(1, 0.5, -0.2,
                      0.5, 1, 0.7,
                      -0.2, 0.7, 1), 3, 3)
)

for (nm in names(cases)) {
  cat("============================================================\n")
  cat("Case:", nm, "\n")
  Rho <- cases[[nm]]
  Sigma <- diag(c(Sigma_ii)) %*% Rho %*% diag(c(Sigma_ii))

  U <- chol(Sigma)      # Rのchol()は上三角行列 U (t(U) %*% U = Sigma)
  L <- t(U)             # 下三角行列 L (L %*% t(L) = Sigma)

  cat("det(Rho) =", det(Rho), "\n")
  cat("Reconstruction max error |L %*% t(L) - Sigma| =", max(abs(L %*% t(L) - Sigma)), "\n")
  cat("Upper triangular chol(Sigma) = U:\n")
  print(round(U, 6))
  cat("Lower triangular t(chol(Sigma)) = L:\n")
  print(round(L, 6))

  # 1) 配布コードと同じforループ実装
  t_loop <- system.time({
    R_loop <- matrix(0, n, N)
    for (i in 1:n) {
      R_loop[i, ] <- Mu + t(chol(Sigma)) %*% matrix(rnorm(N), N, 1)
    }
  })["elapsed"]

  # 2) 行列積による一括生成 (Z %*% U + rep(Mu))
  # 行ベクトル表記では x_i^T = mu^T + z_i^T L^T = mu^T + z_i^T U
  t_vec <- system.time({
    Z <- matrix(rnorm(n * N), n, N)
    R_vec <- sweep(Z %*% U, 2, c(Mu), "+")
  })["elapsed"]

  cat(sprintf("Elapsed (n=%d): for-loop = %.4f sec, vectorized = %.4f sec\n", n, t_loop, t_vec))
  cat("Sample SD (R_loop):", round(apply(R_loop, 2, sd), 5),
      " / True:", c(Sigma_ii), "\n")
  cat("Sample Cor (R_loop):\n")
  print(round(cor(R_loop), 4))
}
