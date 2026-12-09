suppressPackageStartupMessages(library(gamboostLSS))
suppressPackageStartupMessages(library(jsonlite))
source('specialized_baseline/compatibility.R')
args <- commandArgs(trailingOnly=TRUE); dataset <- args[1]; fold <- as.integer(args[2])
folder <- file.path('specialized_baseline/data',paste0(dataset,'_f',fold))
out <- file.path('specialized_baseline/results',paste0(dataset,'_f',fold))
x <- read.csv(file.path(folder,'X_train.csv')); xv <- read.csv(file.path(folder,'X_valid.csv')); xt <- read.csv(file.path(folder,'X_test.csv'))
y <- as.matrix(read.csv(file.path(folder,'y_train.csv'))); yv <- as.matrix(read.csv(file.path(folder,'y_valid.csv')))
y <- pmax(y,1e-5); y <- y/rowSums(y)
set.seed(0)
start <- proc.time()[['elapsed']]
model <- glmboostLSS(y~.,data=x,families=extend_dirichlet(ncol(y)),method='noncyclic',control=boost_control(mstop=1000,nu=.1))
score <- c(); grid <- c(100L,300L,1000L)
probability <- function(model,data) {
  a <- do.call(cbind,predict(model,newdata=data,type='response',parameter=seq_len(ncol(y))))
  stopifnot(all(is.finite(a)),all(a>0))
  a/rowSums(a)
}
for (steps in grid) {
  model[steps]
  p <- probability(model,xv)
  score <- c(score,mean(rowSums(abs(yv-p))/2))
}
best <- grid[which.min(score)]; model[best]
fit_time <- proc.time()[['elapsed']]-start
p <- probability(model,xt)
write.csv(p,paste0(out,'_prediction.csv'),row.names=FALSE)
saveRDS(model,paste0(out,'.rds'))
write_json(list(dataset=dataset,fold=fold,model='balzer_dirichlet_boost',selected_mstop=best,candidates=grid,validation_tv=score,nu=.1,epsilon=1e-5,fit_seconds=fit_time,slurm_job_id=Sys.getenv('SLURM_JOB_ID'),R=R.version.string,packages=list(gamboostLSS=as.character(packageVersion('gamboostLSS')),mboost=as.character(packageVersion('mboost')))),paste0(out,'.json'),auto_unbox=TRUE,pretty=TRUE)
cat(dataset,fold,'selected',best,'validation',min(score),'seconds',fit_time,'\n')
