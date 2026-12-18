args <- commandArgs(trailingOnly=TRUE)

getarg <- function(name, default=NULL) {
  key <- paste0("--", name)
  i <- match(key, args)
  if (is.na(i)) return(default)
  args[[i+1]]
}

relerr <- function(y, pred) {
  sqrt(sum((y - pred)^2) / (sum(y^2) + 1e-30))
}

f1_sets <- function(pred, truth) {
  pred <- unique(as.integer(pred))
  truth <- unique(as.integer(truth))
  tp <- length(intersect(pred, truth))
  fp <- length(setdiff(pred, truth))
  fn <- length(setdiff(truth, pred))
  prec <- ifelse(tp + fp > 0, tp/(tp+fp), 0)
  rec <- ifelse(tp + fn > 0, tp/(tp+fn), 0)
  f1 <- ifelse(prec + rec > 0, 2*prec*rec/(prec+rec), 0)
  c(tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f1=f1)
}

collapse_int <- function(x) {
  if (length(x) == 0) return("")
  paste(as.integer(x), collapse=",")
}

collapse_num <- function(x) {
  if (length(x) == 0) return("")
  paste(format(as.numeric(x), digits=10, scientific=TRUE, trim=TRUE), collapse=",")
}

support_metrics <- function(beta, active_idx0, block_id0, tol=1e-8) {
  nz0 <- which(abs(beta) > tol) - 1L
  if (length(nz0) > 0) {
    ord <- order(abs(beta[nz0 + 1L]), decreasing=TRUE)
    support0 <- nz0[ord]
  } else {
    support0 <- integer(0)
  }

  coef_support <- if (length(support0) > 0) beta[support0 + 1L] else numeric(0)
  abs_support <- abs(coef_support)

  exact <- f1_sets(support0, active_idx0)

  if (length(support0) > 0) {
    support_blocks <- sort(unique(block_id0[support0 + 1L]))
  } else {
    support_blocks <- integer(0)
  }

  active_blocks <- sort(unique(block_id0[active_idx0 + 1L]))
  block <- f1_sets(support_blocks, active_blocks)

  list(
    K=length(support0),
    support_idx=collapse_int(support0),
    support_coef=collapse_num(coef_support),
    support_abs_coef=collapse_num(abs_support),
    support_blocks=collapse_int(support_blocks),
    true_active_idx=collapse_int(active_idx0),
    true_active_blocks=collapse_int(active_blocks),
    exact_tp=exact[["tp"]],
    exact_fp=exact[["fp"]],
    exact_fn=exact[["fn"]],
    exact_precision=exact[["precision"]],
    exact_recall=exact[["recall"]],
    exact_f1=exact[["f1"]],
    block_tp=block[["tp"]],
    block_fp=block[["fp"]],
    block_fn=block[["fn"]],
    block_precision=block[["precision"]],
    block_recall=block[["recall"]],
    block_f1=block[["f1"]]
  )
}

add_top_targetK <- function(row, targetK, active_idx0, block_id0) {
  idx_str <- as.character(row$support_idx)
  coef_str <- as.character(row$support_coef)

  if (is.na(idx_str) || idx_str == "") {
    idx <- integer(0)
    coef <- numeric(0)
  } else {
    idx <- as.integer(strsplit(idx_str, ",")[[1]])
    coef <- as.numeric(strsplit(coef_str, ",")[[1]])
  }

  if (length(idx) != length(coef)) {
    idx <- integer(0)
    coef <- numeric(0)
  }

  if (length(idx) > 0) {
    ord <- order(abs(coef), decreasing=TRUE)
    ord <- ord[seq_len(min(targetK, length(ord)))]
    idx_top <- idx[ord]
    coef_top <- coef[ord]
  } else {
    idx_top <- integer(0)
    coef_top <- numeric(0)
  }

  exact <- f1_sets(idx_top, active_idx0)

  if (length(idx_top) > 0) {
    top_blocks <- sort(unique(block_id0[idx_top + 1L]))
  } else {
    top_blocks <- integer(0)
  }
  active_blocks <- sort(unique(block_id0[active_idx0 + 1L]))
  block <- f1_sets(top_blocks, active_blocks)

  row$targetK_top_idx <- collapse_int(idx_top)
  row$targetK_top_coef <- collapse_num(coef_top)
  row$targetK_top_abs_coef <- collapse_num(abs(coef_top))
  row$targetK_top_blocks <- collapse_int(top_blocks)
  row$targetK_top_n <- length(idx_top)

  row$exact_f1_topTargetK <- exact[["f1"]]
  row$exact_precision_topTargetK <- exact[["precision"]]
  row$exact_recall_topTargetK <- exact[["recall"]]
  row$block_f1_topTargetK <- block[["f1"]]
  row$block_precision_topTargetK <- block[["precision"]]
  row$block_recall_topTargetK <- block[["recall"]]
  row
}

suppressPackageStartupMessages(library(ncvreg))

dataset <- getarg("dataset")
penalty <- getarg("penalty")
M <- as.integer(getarg("M"))
repeat_index <- as.integer(getarg("repeat"))
targetK_max <- as.integer(getarg("targetK-max", "50"))
nlambda <- as.integer(getarg("nlambda", "120"))
outdir <- getarg("outdir")
data_npz <- getarg("data-npz")

Xtr <- as.matrix(read.csv(getarg("Xtr"), header=FALSE))
ytr <- as.numeric(read.csv(getarg("ytr"), header=FALSE)[,1])
Xva <- as.matrix(read.csv(getarg("Xva"), header=FALSE))
yva <- as.numeric(read.csv(getarg("yva"), header=FALSE)[,1])
Xte <- as.matrix(read.csv(getarg("Xte"), header=FALSE))
yte <- as.numeric(read.csv(getarg("yte"), header=FALSE)[,1])

active_idx0 <- as.integer(strsplit(getarg("active-idx"), ",")[[1]])
block_id0 <- as.integer(strsplit(getarg("block-id"), ",")[[1]])

if (penalty == "MCP") {
  gamma_grid <- c(1.5, 2, 3, 5, 8, 10, 15, 20)
} else if (penalty == "SCAD") {
  gamma_grid <- c(3.7, 4, 5, 6, 8, 10, 15, 20)
} else {
  stop("penalty must be MCP or SCAD")
}

outdir2 <- file.path(outdir, penalty, dataset, paste0("M", M))
dir.create(outdir2, recursive=TRUE, showWarnings=FALSE)

raw_path <- file.path(outdir2, sprintf("%s_%s_M%d_repeat%03d_raw_path.csv", penalty, dataset, M, repeat_index))
near_path <- file.path(outdir2, sprintf("%s_%s_M%d_repeat%03d_nearestK.csv", penalty, dataset, M, repeat_index))

if (file.exists(raw_path) && file.exists(near_path) && file.info(raw_path)$size > 0 && file.info(near_path)$size > 0) {
  cat("SKIP existing", penalty, dataset, "M", M, "repeat", repeat_index, "\n")
  quit(save="no", status=0)
}

rows <- list()
ri <- 1L

for (gam in gamma_grid) {
  fit <- tryCatch({
    ncvreg(Xtr, ytr, penalty=penalty, gamma=gam, nlambda=nlambda, standardize=FALSE, intercept=FALSE)
  }, error=function(e) {
    cat("FIT_FAILED", penalty, "gamma", gam, ":", conditionMessage(e), "\n")
    NULL
  })

  if (is.null(fit)) next

  B <- coef(fit)
  if (nrow(B) == ncol(Xtr) + 1L) {
    B <- B[-1, , drop=FALSE]
  }

  lambdas <- fit$lambda

  for (j in seq_len(ncol(B))) {
    beta <- as.numeric(B[, j])

    pred_tr <- as.numeric(Xtr %*% beta)
    pred_va <- as.numeric(Xva %*% beta)
    pred_te <- as.numeric(Xte %*% beta)

    sm <- support_metrics(beta, active_idx0, block_id0)

    rows[[ri]] <- data.frame(
      dataset=dataset,
      method=penalty,
      penalty=penalty,
      M=M,
      repeat_index=repeat_index,
      gamma=gam,
      lambda_index=j,
      lambda=lambdas[j],
      train_err=relerr(ytr, pred_tr),
      val_err=relerr(yva, pred_va),
      test_err=relerr(yte, pred_te),
      K=sm$K,
      support_idx=sm$support_idx,
      support_coef=sm$support_coef,
      support_abs_coef=sm$support_abs_coef,
      support_blocks=sm$support_blocks,
      true_active_idx=sm$true_active_idx,
      true_active_blocks=sm$true_active_blocks,
      exact_tp=sm$exact_tp,
      exact_fp=sm$exact_fp,
      exact_fn=sm$exact_fn,
      exact_precision=sm$exact_precision,
      exact_recall=sm$exact_recall,
      exact_f1=sm$exact_f1,
      block_tp=sm$block_tp,
      block_fp=sm$block_fp,
      block_fn=sm$block_fn,
      block_precision=sm$block_precision,
      block_recall=sm$block_recall,
      block_f1=sm$block_f1,
      data_npz=data_npz,
      stringsAsFactors=FALSE
    )
    ri <- ri + 1L
  }
}

raw <- if (length(rows) > 0) do.call(rbind, rows) else data.frame()
write.csv(raw, raw_path, row.names=FALSE)

target_rows <- list()
ti <- 1L
if (nrow(raw) > 0) {
  for (targetK in seq_len(targetK_max)) {
    tmp <- raw
    tmp$targetK <- targetK
    tmp$K_dist <- abs(tmp$K - targetK)
    tmp <- tmp[tmp$K_dist <= 1, , drop=FALSE]
    if (nrow(tmp) == 0) next
    tmp <- tmp[order(tmp$K_dist, tmp$val_err, tmp$train_err, tmp$gamma, tmp$lambda), , drop=FALSE]
    row <- tmp[1, , drop=FALSE]
    row <- add_top_targetK(row, targetK, active_idx0, block_id0)
    target_rows[[ti]] <- row
    ti <- ti + 1L
  }
}
near <- if (length(target_rows) > 0) do.call(rbind, target_rows) else data.frame()
write.csv(near, near_path, row.names=FALSE)

cat("DONE", penalty, dataset, "M", M, "repeat", repeat_index,
    "raw rows", nrow(raw), "nearest rows", nrow(near), "\n")
cat("raw:", raw_path, "\n")
cat("nearest:", near_path, "\n")
