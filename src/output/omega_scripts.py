"""Replay a one-factor ML coefficient and row-bootstrap intervals in Python and R."""


def omega_lines(count, seed):
    py = [f"result = reliability.mcdonald_omega(x, items, n_bootstrap={count},",
          f"    random_state={seed}, confidence=level)",
          "print('omega', result.estimate, result.ci_lower, result.ci_upper, result.bootstrap_valid)",
          "# 如需在 R 中核对完全相同的重抽样，按次输出从 1 开始的行号，传给 replay_draws。",
          "def resample_positions():", f"    rng = np.random.default_rng({seed})",
          f"    for _ in range({count}):", "        yield rng.integers(0,len(x),size=len(x)) + 1"]
    r = ["# R 和 NumPy 随机数流不同。精确对照请把 Python 生成的行号矩阵传入 replay_draws。",
         "# 每行代表一次重抽，各列为最终完整样本中从 1 开始的行号。", f"B <- {count}"]
    if seed > 2147483647:
        r.append(f"# 原种子 {seed} 超出 R 整数范围，R 独立重抽时对 2^31 取余。")
    r += [f"set.seed({seed % 2147483648})", _OMEGA_R, "answer <- replay_draws()", "print(answer,digits=16)"]
    return py, r


_OMEGA_R = r"""
stopifnot(n>=50,k>=3)
omega <- function(d) {
  if (any(!is.finite(d)) || any(apply(d,2,sd)==0)) stop("invalid item")
  R <- cor(d)
  if (min(eigen(R,symmetric=TRUE,only.values=TRUE)$values)<=ncol(d)*.Machine$double.eps)
    stop("singular correlation matrix")
  # A feasible three-indicator solution fits all three correlations exactly.
  # Preserve the signs of reversed items. Fit by bounded ML otherwise.
  loading <- NULL
  if (ncol(R)==3 && all(abs(R[lower.tri(R)])>0)) {
    a <- R[1,2]*R[1,3]/R[2,3]
    if (is.finite(a) && a>0) {
      candidate <- c(sqrt(a),R[1,2]/sqrt(a),R[1,3]/sqrt(a))
      if (all(is.finite(candidate)) && all(1-candidate^2>=.005)) loading <- candidate
    }
  }
  if (is.null(loading)) {
    control <- list(lower=.005,opt=list(factr=1000))
    m <- tryCatch(factanal(d,1,rotation="none",control=control),
                  error=function(e) factanal(d,1,rotation="none",control=control,
                    start=cbind(rep(.4,ncol(d)),rep(.7,ncol(d)))))
    loading <- as.numeric(m$loadings)
  }
  residual <- 1-loading^2
  common <- sum(loading)^2
  if (any(residual<0) || !is.finite(common) || common+sum(residual)<=0) stop("invalid solution")
  common/(common+sum(residual))
}
point <- omega(x)
replay_draws <- function(positions=NULL) {
  if (!is.null(positions)) {
    positions <- as.matrix(positions)
    stopifnot(is.numeric(positions), nrow(positions)==B, ncol(positions)==n,
              all(is.finite(positions)), all(positions==floor(positions)),
              all(positions>=1 & positions<=n))
  }
  boot <- vapply(seq_len(B),function(i) {
    at <- if (is.null(positions)) sample.int(n,n,replace=TRUE) else positions[i,]
    tryCatch(omega(x[at,,drop=FALSE]),error=function(e) NA_real_)
  },0.0)
  boot <- boot[is.finite(boot)]
  ci <- c(NA_real_,NA_real_)
  if (length(boot)>=max(2,ceiling(.9*B))) {
    candidate <- quantile(boot,c(q,1-q),type=7,names=FALSE)
    if (candidate[1]<candidate[2]) ci <- candidate
  }
  c(N=n,omega=point,lower=ci[1],upper=ci[2],valid=length(boot),requested=B)
}
"""
