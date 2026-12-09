# Original functions are untouched; only extend their formal argument capacity.
source('specialized_baseline/upstream/Dirichlet.R')
extend_dirichlet <- function(K) {
  if (K > 9L) {
    extra <- setNames(rep(list(NULL),K-9L),paste0('a',10:K))
    for (name in c('Dirichlet','DirichletAlpha')) {
      fun <- get(name,envir=.GlobalEnv)
      form <- as.list(formals(fun))
      for (key in names(extra)) form[key] <- extra[key]
      formals(fun) <- as.pairlist(form)
      assign(name,fun,envir=.GlobalEnv)
    }
  }
  Dirichlet(K=K)
}
# gamboostLSS 2.2-0 uses substring matching, so a1 also selects a10/a11.
# Correct exact selection in this R process only; installed package is unchanged.
assignInNamespace('extract_parameter',function(x,parameter) {
  index <- match(parameter,names(x))
  if (anyNA(index)) stop('Unknown distribution parameter')
  index
},ns='gamboostLSS')
