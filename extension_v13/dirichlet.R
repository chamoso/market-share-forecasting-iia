suppressPackageStartupMessages(library(gamboostLSS))
suppressPackageStartupMessages(library(jsonlite))
source('specialized_baseline/compatibility.R')
args <- commandArgs(trailingOnly=TRUE); dataset <- args[1]; fold <- as.integer(args[2])
smoke <- length(args) > 2 && args[3] == 'smoke'
folder <- file.path('specialized_baseline/data',paste0(dataset,'_f',fold))
dir.create(file.path('extension_v13',if (smoke) 'smoke' else 'dirichlet'),showWarnings=FALSE)
out <- file.path('extension_v13',if (smoke) 'smoke' else 'dirichlet',paste0(dataset,'_f',fold))
x <- read.csv(file.path(folder,'X_train.csv')); xv <- read.csv(file.path(folder,'X_valid.csv')); xt <- read.csv(file.path(folder,'X_test.csv'))
y <- as.matrix(read.csv(file.path(folder,'y_train.csv'))); yv <- as.matrix(read.csv(file.path(folder,'y_valid.csv')))
y <- pmax(y,1e-5); y <- y/rowSums(y)
steps <- if (smoke) c(5L,10L) else c(100L,300L,1000L,3000L)
rates <- c(.03,.1,.3)
probability <- function(model,data) {
  a <- do.call(cbind,predict(model,newdata=data,type='response',parameter=seq_len(ncol(y))))
  if (!all(is.finite(a)) || !all(a>0)) stop('non-finite prediction')
  a/rowSums(a)
}
tv <- function(p,target) mean(rowSums(abs(target-p))/2)
start <- proc.time()[['elapsed']]
tuning <- list(); best <- Inf; chosen <- NULL; prediction <- NULL
for (nu in rates) {
  set.seed(0)
  model <- tryCatch(glmboostLSS(y~.,data=x,families=extend_dirichlet(ncol(y)),method='noncyclic',control=boost_control(mstop=max(steps),nu=nu)),error=function(e) NULL)
  for (m in steps) {
    score <- if (is.null(model)) NA else tryCatch({model[m]; tv(probability(model,xv),yv)},error=function(e) NA)
    tuning[[length(tuning)+1]] <- list(nu=nu,mstop=m,validation_tv=score)
    if (!is.na(score) && score < best) {
      best <- score; chosen <- list(nu=nu,mstop=m); prediction <- probability(model,xt)
    }
  }
}
stopifnot(!is.null(chosen))
write.csv(prediction,paste0(out,'_prediction.csv'),row.names=FALSE)
write_json(list(dataset=dataset,fold=fold,model='balzer_dirichlet_boost',chosen=chosen,validation_tv=best,tuning=tuning,epsilon=1e-5,fit_seconds=proc.time()[['elapsed']]-start,slurm_job_id=Sys.getenv('SLURM_JOB_ID'),R=R.version.string,packages=list(gamboostLSS=as.character(packageVersion('gamboostLSS')),mboost=as.character(packageVersion('mboost')))),paste0(out,'.json'),auto_unbox=TRUE,pretty=TRUE,na='null')
cat(dataset,fold,'selected nu',chosen$nu,'mstop',chosen$mstop,'validation',best,'\n')
