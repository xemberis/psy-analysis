"""Fitted EFA settings and a base R cross-check of the common variance."""
from math import isfinite
from numbers import Real


def fitted_settings(fit):
    if (not hasattr(getattr(fit, "loadings", None), "columns") or not all(
            hasattr(fit, key) for key in ("n_factors", "rotation", "extraction_method", "parallel_seed",
                                          "parallel_reference", "min_loading_threshold"))):
        raise ValueError("缺少因素载荷或原题项顺序。")
    spec = dict(items=list(fit.loadings.index), count=int(fit.n_factors),
                rotation=fit.rotation, method=fit.extraction_method,
                seed=fit.parallel_seed, reference=fit.parallel_reference,
                threshold=float(fit.min_loading_threshold))
    validate(spec)
    if fit.loadings.shape[1] != spec["count"]:
        raise ValueError("保留的因素数与载荷列数不符。")
    return spec


def validate(cfg):
    names = cfg.get("items") if isinstance(cfg, dict) else None
    if (not isinstance(names, list) or len(names) < 3 or not all(isinstance(v, str) and v for v in names)
            or len(set(names)) != len(names)):
        raise ValueError("因素分析需要至少三个不同的题项。")
    if (type(cfg.get("count")) is not int or not 1 <= cfg["count"] <= len(names)
            or cfg.get("method") not in ("minres", "ml", "principal")
            or "rotation" not in cfg or cfg["rotation"] not in ("varimax", "promax", None)
            or "seed" not in cfg or "reference" not in cfg
            or type(cfg.get("threshold")) not in (int, float) or not isfinite(cfg["threshold"])):
        raise ValueError("无法复算原分析的因素提取或旋转方式。")
    seed, ref = cfg["seed"], cfg["reference"]
    if seed is not None or ref is not None:
        if (type(seed) is not int or not 0 <= seed < 2**32 or not isinstance(ref, list)
                or len(ref) != len(names) or any(isinstance(x, bool) or not isinstance(x, Real)
                or not isfinite(x) or x < 0 for x in ref)):
            raise ValueError("平行分析参照或种子无效。")
    return names


def efa_lines(cfg):
    """Recompute the decision in both languages, using the same null spectrum."""
    if cfg is None:
        cfg = dict(count=None, method="minres", rotation="varimax", seed=42, reference=None, threshold=.40)
    count, seed, ref = cfg["count"], cfg["seed"], cfg["reference"]
    method, rot = cfg["method"], cfg["rotation"]
    auto = seed is not None
    py = ["# 自动选择使用 50 组正态随机矩阵逐位均值，首次未超过参照时停止。" if auto else "# 指定因素数",
          "result = exploratory_factor_analysis(x, items,",
          f"    n_factors={None if auto else count!r}, method={method!r}, rotation={rot!r},",
          f"    seed={seed if auto else 42}, min_loading_threshold={cfg['threshold']!r})"]
    r = ["stopifnot(k>=3, n>=max(100,5*k))", "R <- cor(x)",
         "roots <- eigen(R,symmetric=TRUE,only.values=TRUE)$values",
         f'extraction <- "{method}"', f'rotation <- "{rot or "none"}"']
    if not auto:
        r.append(f"m <- {count}")
    elif ref is not None:
        r += [f"# NumPy RandomState({seed}) 的 50 组正态随机矩阵逐位特征值均值，按原样本量计算。",
              "reference <- c(" + ",".join(repr(float(v)) for v in ref) + ")"]
        py += [f"if not np.allclose(result.parallel_reference, {ref!r}, rtol=1e-10, atol=1e-12):",
               "    raise ValueError('平行分析的随机参照不一致')"]
    else:
        r += ["# 未提供原拟合结果。这里单独模拟，R 的随机数流与 NumPy 不同。",
              f"set.seed({seed})",
              "reference <- rowMeans(replicate(50,eigen(cor(matrix(rnorm(n*k),n,k)),",
              "                         symmetric=TRUE,only.values=TRUE)$values))"]
    if auto:
        r += ["m <- sum(cumprod(roots > reference))", "stopifnot(m>=1)"]
    if count is not None:
        py += [f"if result.n_factors != {count}: raise ValueError('保留的因素数与原分析不同')"]
        r.append(f"stopifnot(m == {count})")
    py += ["print('因素数',result.n_factors,'KMO',result.kmo,'Bartlett',result.bartlett_chi2,result.bartlett_p)",
           "print(result.loadings, result.communalities, result.variance_explained, sep='\\n')",
           "print(result.warning)"]
    if method == "principal":
        r.append("# 主成分法在此用精确特征分解核对。高维数据与 Python 随机截断分解可能有差异。")
    return py, r + [_REFERENCE]


_REFERENCE = r"""
# R 与 Python 的迭代精度、因素顺序和方向可能不同。优先比较共同度与总解释比例。
stopifnot(all(is.finite(R)), all(roots>0))
P <- solve(R)
a <- sum(R[lower.tri(R)]^2)
kmo <- a/(a + sum(cov2cor(P)[lower.tri(R)]^2))
bartlett <- -(n-1-(2*k+5)/6)*sum(log(roots))
df_b <- k*(k-1)/2
print(c(factors=m, KMO=kmo, Bartlett=bartlett,df=df_b,p=pchisq(bartlett,df_b,lower.tail=FALSE)))
basis <- function(A) {
  e <- eigen(A,symmetric=TRUE)
  j <- seq_len(m)
  sweep(e$vectors[,j,drop=FALSE],2,sqrt(pmax(e$values[j],0)),"*")
}
if (extraction=="minres") {
  # 对相关矩阵的对角独特性作有界最小残差拟合。
  objective <- function(u) {
    reduced <- R-diag(u)
    sum((reduced-tcrossprod(basis(reduced)))^2)
  }
  initial <- pmin(1,pmax(.005,1/diag(P)))
  fit <- optim(initial,objective,method="L-BFGS-B",lower=.005,upper=1,
               control=list(maxit=1000,ndeps=rep(1e-6,k),factr=100))
  if (fit$convergence!=0) stop("minimum residual fit did not converge")
  L <- basis(R-diag(fit$par))
} else if (extraction=="ml") {
  L <- unclass(factanal(x,m,rotation="none",control=list(lower=.005,opt=list(factr=100)))$loadings)
} else L <- basis(R)
pattern <- structure_matrix <- L
if (m>1 && rotation!="none") {
  V <- unclass(varimax(L,eps=1e-6)$loadings)
  pattern <- structure_matrix <- V
  if (rotation=="promax") {
    U <- V/sqrt(rowSums(V^2))
    B <- qr.solve(U,U*abs(U)^3)
    B <- sweep(B,2,sqrt(diag(solve(crossprod(B)))),"*")
    pattern <- V %*% B
    structure_matrix <- pattern %*% solve(crossprod(B))
  }
}
rownames(pattern) <- items
communality <- rowSums(pattern*structure_matrix)
contribution <- colSums(pattern*structure_matrix)/k
j <- order(colSums(pattern^2),decreasing=TRUE)
if (extraction=="principal") j <- seq_len(m)
pattern <- pattern[,j,drop=FALSE]
contribution <- contribution[j]
cumulative <- cumsum(contribution)
print(cbind(pattern,communality))
print(cbind(contribution,cumulative))
"""
