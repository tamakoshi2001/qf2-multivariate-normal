###############################################################################
# 第2回課題 設問3検証用Rスクリプト:
# MVN_random.r のパラメータにおける正定値境界・破綻ケース・修復手法の確認
###############################################################################

Sigma_ii <- c(0.10, 0.02, 0.05)
rho12 <- 0.5
rho13 <- -0.2

# シルベスター条件 det(Rho) > 0 から導かれる rho23 の許容範囲
center <- rho12 * rho13
radius <- sqrt((1 - rho12^2) * (1 - rho13^2))
cat(sprintf("Valid open interval for rho23 given (rho12=%.1f, rho13=%.1f): (%.6f, %.6f)\n\n",
            rho12, rho13, center - radius, center + radius))

test_r23 <- c(0.30, 0.70, center + radius, 0.80)
labels   <- c("Slide p.3 (0.30)", "MVN_random.r (0.70)", "Boundary (~0.7485)", "Invalid stress (0.80)")

for (k in seq_along(test_r23)) {
  r23 <- test_r23[k]
  Rho <- matrix(c(1, rho12, rho13,
                  rho12, 1, r23,
                  rho13, r23, 1), 3, 3)
  Sigma <- diag(Sigma_ii) %*% Rho %*% diag(Sigma_ii)
  eigs <- eigen(Rho, symmetric = TRUE, only.values = TRUE)$values
  chol_status <- tryCatch({
    U <- chol(Sigma)
    sprintf("OK (L_33 = %.6f)", U[3, 3])
  }, error = function(e) paste("ERROR:", conditionMessage(e)))

  cat(sprintf("%-22s | det(Rho) = %9.6f | min_eig(Rho) = %9.6f | chol: %s\n",
              labels[k], det(Rho), min(eigs), chol_status))
}

# 破綻した相関行列 (rho23 = 0.80) において「負のポートフォリオ分散」が生じる具体例
Rho_bad <- matrix(c(1, 0.5, -0.2,
                    0.5, 1, 0.8,
                   -0.2, 0.8, 1), 3, 3)
Sigma_bad <- diag(Sigma_ii) %*% Rho_bad %*% diag(Sigma_ii)
ev_bad <- eigen(Sigma_bad, symmetric = TRUE)
w_neg <- ev_bad$vectors[, 3] # 最小固有値に対応する固有ベクトル
w_neg <- w_neg / sum(abs(w_neg))
cat("\nPortfolio weight w producing negative variance under rho23 = 0.80:\n")
cat("  w =", round(w_neg, 5), "\n")
cat("  w^T Sigma_bad w =", as.numeric(t(w_neg) %*% Sigma_bad %*% w_neg), "(< 0: impossible!)\n")
