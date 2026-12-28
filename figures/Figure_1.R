# Recreate Figure 1 from the adjacent CSVs in RStudio or with Rscript.
draw_figure_1 <- function() {
  f <- tryCatch(sys.frame(1)$ofile, error=function(e) NULL)
  arg <- grep("^--file=",commandArgs(),value=TRUE)
  if (length(arg)) f <- sub("^--file=","",arg[1])
  if (!length(f) && requireNamespace("rstudioapi",quietly=TRUE) && rstudioapi::isAvailable())
    f <- rstudioapi::getSourceEditorContext()$path
  if (!length(f) || !file.exists(f)) f <- if(file.exists("forest_split.csv")) "Figure_1.R" else "figures/Figure_1.R"
  folder <- dirname(normalizePath(f))
  read <- function(n) read.csv(file.path(folder,paste0(n,".csv")),stringsAsFactors=FALSE)
  tr <- read("forest_trees"); s <- read("forest_split"); probe <- read("forest_probe")
  a <- read("agreement"); if(file.exists(file.path(folder,"switched.csv"))) {
    w <- read("switched")
    w$added <- w$q>.5
  } else {
    cells <- read("crossings")
    w <- cells[rep(seq_len(nrow(cells)), cells$count),]
    w$added <- as.logical(w$added)
  }
  flag <- tr$changed==1
  stopifnot(nrow(tr)==100, sum(flag)==18, sum(tr$delta>0)==18,
            abs(sum(tr$native_contribution)-s$native_score)<1e-12,
            abs(sum(tr$pmml_contribution)-s$pmml_score)<1e-12,
            nrow(w)==1096, nrow(probe)==5)
  ink <- "#101216"; blue <- "#2253DB"; orange <- "#FF7F02"; grey <- "#77797E"; rule <- "#D7D3D2"
  outfile <- file.path(folder,"Figure1.pdf")
  cairo_pdf(outfile,width=7.14,height=3.94,pointsize=8.5,family="Helvetica")
  on.exit(dev.off())
  par(mar=rep(0,4),xaxs="i",yaxs="i",las=1,mgp=c(1.42,.24,0),tcl=-.18,lwd=.78,col=ink,fg=ink,col.lab=ink,col.axis=ink)
  plot.new();plot.window(c(0,1),c(0,1))
  addpanel <- function(dim,x,y) {
    par(fig=dim,new=TRUE,mar=rep(0,4))
    plot.new();plot.window(x,y)
  }
  label <- function(x,y,txt) text(x,y,txt,font=2,cex=1.045,adj=c(.5,.5))
  label(.228,.96,"A   Prior inpatient visits at a shared split")
  label(.746,.96,"B   Contributions of the 18 trees that changed")
  label(.185,.476,"C   Random forest")
  label(.512,.476,"D   Gradient boosting")
  label(.839,.476,"E   Histogram gradient boosting")
  legend(.516,.556,c("Same alert status   ","Added alert","Lost alert"),xjust=.5,yjust=.5,
         pch=c(15,24,25),pt.bg=c(grey,blue,orange),col=c(grey,ink,ink),pt.cex=c(.9,.96,.96),
         horiz=TRUE,bty="n",x.intersp=.65,y.intersp=1.0,cex=.98)
  frame <- function(){
    u <- par("usr");lines(c(u[1],u[1],u[2]),c(u[4],u[3],u[3]))
  }
  # Distances are fractions of one binary32 spacing at the original split.
  addpanel(c(.099,.447,.708,.908),c(-.028,.466),c(.15,3.59))
  offset <- function(z) (z-s$s)/s$spacing
  h <- offset(s$exported_s); y <- offset(s$w)
  segments(0,.19,0,3.47,col=grey,lty=3)
  for(i in c(.6,1.8,3))segments(-.024,i,.456,i,col=rule)
  axis(1,seq(0,.4,.1),sprintf("%.1f",seq(0,.4,.1)))
  axis(2,c(.6,1.8,3),c("JPMML","PyPMML","Source"),tick=FALSE,cex.axis=.95)
  points(c(0,h,0),c(3,1.8,.6),pch=22,bg="white",cex=1.35,lwd=1.08)
  points(c(0,y,0),c(3,1.8,.6),pch=21,bg=blue,col=blue,cex=.73)
  segments(h+.019,1.8,y-.018,1.8,col=blue,lwd=1.3)
  text(.037,c(3,.6),"Input = split",adj=0,cex=.96)
  text(c(h,y),c(2.25,2.25),c("Split","Input"),cex=.90)
  text(.23,2.04,sprintf("+%.3f",y-h),col=blue,cex=.95)
  mtext("Offset from source split in binary32 spacings",1,1.39,cex=.92)
  # Cumulative substitution is an accounting identity, not a partial forest refit.
  addpanel(c(.579,.98,.742,.907),c(0,100),c(.346,.545))
  abline(h=.5,col=ink,lty=2,lwd=.85)
  path <- s$native_score+c(0,cumsum(tr$delta))
  lines(0:100,path,type="s",col=blue,lwd=1.55)
  points(tr$tree[flag],path[tr$tree[flag]+1],bg=blue,col=blue,pch=21,cex=.41)
  frame()
  axis(2,c(.36,.43,.5),c("0.36","0.43","0.50"))
  mtext("Probability",2,1.95,las=0,cex=.94)
  text(2,.524,"Alert cutoff",adj=0,cex=.93)
  text(98,.406,sprintf("%.3f to %.3f",s$native_score,s$pmml_score),adj=1,cex=.95)
  addpanel(c(.579,.98,.673,.731),c(0,100),c(0,.0106))
  segments(tr$tree,0,tr$tree,tr$delta,col=ink,lwd=1.12)
  points(tr$tree[flag],tr$delta[flag],pch=21,bg=orange,cex=.52,lwd=.57)
  frame()
  axis(2,c(0,.01),c("0","0.01"),cex.axis=.89)
  mtext(expression(Delta),2,1.93,las=1,cex=.96)
  axis(1,c(1,20,40,60,80,100))
  mtext("Tree index",1,1.26,cex=.96)
  for (j in 1:3) {
    k <- c("RF","GB","HB")[j]; b <- a[a$model==k,]; z <- w[w$model==k,]
    stopifnot(sum(b$count)+nrow(z)==978000, nrow(z)==c(123,28,945)[j])
    from <- c(.30,0,.10)[j]; to <- c(.60,1,.90)[j]
    tick <- list(seq(.30,.60,.10),seq(0,1,.25),seq(.10,.90,.20))[[j]]
    l <- .067+(j-1)*.329
    addpanel(c(l,l+.246,.112,.426),c(from,to),c(from,to))
    stopifnot(min(z$p,z$q)>from, max(z$p,z$q)<to)
    fills <- colorRampPalette(c("#E7E6E4","#4B515B"))(101)
    tone <- 1+round(100*log10(b$count)/log10(max(b$count)))
    rect(b$p0,b$q0,b$p0+b$width,b$q0+b$width,col=fills[tone],border=NA)
    abline(a=0,b=1,col="#50545C",lwd=.55)
    abline(v=.50,h=.50,col=ink,lty=2,lwd=.8)
    frame()
    axis(1,tick,sprintf("%.2f",tick),cex.axis=.92)
    axis(2,tick,sprintf("%.2f",tick),cex.axis=.92)
    for (added in c(FALSE,TRUE)){
      zz <- z[z$added==added,]
      points(zz$p,zz$q,pch=if(added)24 else 25,col=adjustcolor(ink,.68),
             bg=adjustcolor(if(added)blue else orange,.83),cex=if(j==3).50 else .64,lwd=.48)
    }
    text(from+.027*(to-from),to-.054*(to-from),paste(sum(z$added),"added"),adj=0,cex=.95)
    text(to-.03*(to-from),from+.065*(to-from),paste(sum(!z$added),"lost"),adj=1,cex=.95)
    mtext("Original probability",1,1.44,cex=.97)
    if(j==1)mtext("PyPMML probability",2,1.92,las=0,cex=.96)
  }
  message(outfile)
}
draw_figure_1()
