# Requires base R and the three CSVs next to this script.
draw_figure_2 <- function() {
  f <- tryCatch(sys.frame(1)$ofile, error=function(e) NULL)
  arg <- grep("^--file=", commandArgs(), value=TRUE)
  if (!length(f) && length(arg)) f <- sub("^--file=", "", arg[1])
  if (!length(f) && requireNamespace("rstudioapi", quietly=TRUE) && rstudioapi::isAvailable())
    f <- rstudioapi::getSourceEditorContext()$path
  if (!length(f) || !file.exists(f))
    f <- if (file.exists("runtime.csv")) "Figure_2.R" else "figures/Figure_2.R"
  folder <- dirname(normalizePath(f, mustWork=TRUE))
  read <- function(n) read.csv(file.path(folder, paste0(n,".csv")), stringsAsFactors=FALSE)
  a <- read("onnx_paths")
  d <- read("replay_summary")
  cost <- read("runtime")
  names_wire <- c(d10="PyPMML", binary32="ONNX", stress="Stress", jp10="JPMML",
                  tl64="GTIL 64", tl32="GTIL 32", tl16="GTIL 16", hummingbird="Hummingbird")
  labels <- unname(names_wire[d$wire])
  stopifnot(nrow(a)==2, nrow(cost)==60, !anyNA(labels), all(d$D>=d$affected),
            all(d$affected>0), all(table(cost$N)==15), all(cost$all_batch_ms>0),
            all(cost$all_serial_ms>0))
  ink <- "#111317"; blue <- "#2253DB"; orange <- "#FF7F02"
  grey <- "#525860"; grid <- "#D2D5DA"; pale <- "#EBEDF0"
  colour <- c(blue,orange)
  stroke <- c("#163EAD","#A94F00")
  fmt <- function(x) format(x, big.mark=",", trim=TRUE, scientific=FALSE)
  outfile <- file.path(folder, "Figure2.pdf")
  w <- 7.14; h <- 4.04
  cairo_pdf(outfile, width=w, height=h, pointsize=8, family="Helvetica")
  on.exit(dev.off())
  par(mar=rep(0,4), xaxs="i", yaxs="i", fg=ink, col=ink, xpd=NA)
  plot.new()
  plot.window(c(0,72*w), c(0,72*h))
  txt <- function(x,y,s,size=8,align=.5,face=1,col=ink,...)
    text(x,y,s,adj=c(align,.5),cex=size/8,font=face,col=col,...)
  key <- function(x,y,s,col,pch=21)
    { points(x,y,pch=pch,col=ink,bg=col,cex=1.07,lwd=.72); txt(x+6,y,s,align=0) }
  scale <- function(x,min,max,lo,hi) lo+(hi-lo)*(x-min)/(max-min)
  rule <- function(x,y,z,t,col=ink,lwd=.8,lty=1)
    segments(x,y,z,t,col=col,lwd=lwd,lty=lty)
  ticks <- function(xs,y,labs) {
    rule(xs,y,xs,y-2.7)
    txt(xs,y-8.7,labs)
  }
  txt(125,285,"A   Two alerts after ONNX export",9,.5,2)
  txt(389,285,"B   Detection with five tests",9,.5,2)
  txt(125,138,"C   Recovery of changed alerts",9,.5,2)
  txt(389,138,"D   Time for five tests vs. a full comparison",9,.5,2)

  # A. For each counterfactual replay, plot each record's score against the cutoff.
  key(45,271,paste(a$changed_leaves[1],"trees"),blue)
  key(98,271,paste(a$changed_leaves[2],"trees"),orange,24)
  rule(161,271,175,271,lty="42")
  txt(179,271,"Alert cutoff",align=0)
  x <- function(v) scale(v,.23,.60,37,249)
  y <- seq(253,185,length.out=5)
  p <- as.matrix(a[,c("native","input_replay","rounded_splits_only","joint","onnx")])
  names_stage <- c("Source","Input","Split","Joint","ONNX")
  txt(33,y,names_stage,align=1)
  rule(37,176,37,262)
  rect(x(.5),176,249,262,col="#F1F3F6",border=NA)
  rule(37,y,39,y)
  rule(37,176,249,176)
  rule(x(.5),176,x(.5),262,lty="42")
  ticks(x(seq(.25,.55,.05)),176,sprintf("%.2f",seq(.25,.55,.05)))
  txt(143,155,"Predicted probability")
  for (i in 1:2) {
    v <- p[i,]
    pts <- x(v)
    side <- ifelse(v>p[3-i,],1,-1)
    points(pts,y,pch=c(21,24)[i],bg=colour[i],col=ink,cex=1.15,lwd=.75)
    for (j in 1:5)
      txt(pts[j]+side[j]*5,y[j],sprintf("%.4f",v[j]),7.65,(1-side[j])/2,col=stroke[i])
  }
  # B. Bars in each cell have a common 0-100% scale. The values are counts.
  n <- nrow(d)
  rowpos <- function(top,bottom) top-(seq_len(n)-.5)*(top-bottom)/n
  y <- rowpos(259,163)
  counts <- as.matrix(d[,c("closest_5_P","source_5_P","split_5_P","joint_5_P")])
  stopifnot(all(counts>=0),all(counts<=d$affected))
  txt(265,269,"Setting",8,0,2)
  txt(329,269,"n",8,1,3)
  txt(265,y,labels,align=0); txt(329,y,fmt(d$affected),align=1)
  rule(265,261,513,261); rule(265,162,513,162)
  for (i in 1:4) {
    left <- 336+(i-1)*45.5
    txt(left+20,269,c("Closest","Input","Split","Joint")[i],8,.5,2)
    rect(left,y-3,left+23,y+3,border=NA,col=pale)
    rect(left,y-3,left+23*counts[,i]/d$affected,y+3,border=NA,col=c(grey,orange,stroke[2],blue)[i])
    txt(left+40,y,fmt(counts[,i]),8,1)
  }
  txt(389,154,expression("Affected comparisons with "~italic(P)[5] >= 0.95))

  # C. Five and 50 tests use the same rule. A superimposed endpoint means
  # both budgets have the same expected recovery.
  txt(2,124,"Setting",8,0,2)
  txt(63,124,"D",8,1,3)
  key(74,124,"One first",blue)
  key(120,124,"All first",orange,24)
  key(164,124,"5 tests","white")
  key(207,124,"50 tests",ink)
  y <- rowpos(113,28)
  rowgap <- 85/n
  txt(2,y,labels,8,0)
  txt(63,y,fmt(d$D),7.8,1,col=grey)
  x <- function(v) scale(v,0,100,69,246)
  rule(69,28,69,113); rule(69,28,249,28)
  rule(x(seq(25,100,25)),28,x(seq(25,100,25)),113,grid,.63)
  ticks(x(seq(0,100,25)),28,seq(0,100,25))
  txt(158,6,"Expected recovery (%)")
  for (i in 1:2) {
    prefix <- c("joint","joint_all")[i]
    s <- d[[paste0(prefix,"_5")]]
    t <- d[[paste0(prefix,"_50")]]
    stopifnot(all(s>=0),all(t<=100+1e-7),all(s<=t+1e-7))
    ypos <- y+c(.219,-.219)[i]*rowgap
    rule(x(s),ypos,x(t),ypos,colour[i],1.6)
    points(x(s),ypos,pch=c(21,24)[i],col=stroke[i],bg="white",cex=.83,lwd=.9)
    points(x(t),ypos,pch=c(21,24)[i],col=ink,bg=colour[i],cex=.89,lwd=.57)
  }

  # D. Keep all 15 fits per group. Move markers only horizontally.
  key(328,124,"Batch",blue)
  key(394,124,"Sequential",orange,24)
  sizes <- sort(unique(cost$N))
  ratios <- cbind(cost$batch_ms/cost$all_batch_ms,cost$serial_ms/cost$all_serial_ms)
  bounds <- range(log2(ratios)) + c(-.18,.24)
  y <- function(z) scale(log2(z),bounds[1],bounds[2],28,113)
  steps <- 2^seq(ceiling(bounds[1]),floor(bounds[2]))
  x <- seq(328,484,length.out=length(sizes))
  rule(302,28,302,113); rule(302,28,510,28)
  rule(302,y(steps),510,y(steps),grid,.6)
  rule(302,y(1),510,y(1),ink,.81,"42")
  rule(299,y(steps),302,y(steps))
  txt(296,y(steps),as.character(steps),align=1)
  txt(271,70,"Time ratio",srt=90)
  ticks(x,28,fmt(sizes))
  txt(406,6,"Records in the test set")
  # Position neighbouring observations on either side of each group centre.
  spread <- function(v, gap=3.05) {
    dx <- numeric(length(v))
    for (k in seq_along(v)) {
      j <- which(abs(v-v[k]) < gap & seq_along(v) < k)
      if (!length(j)) next
      free <- sqrt(gap^2 - (v[j]-v[k])^2)
      trial <- c(0,dx[j]+free,dx[j]-free)
      for (t in trial[order(abs(trial))]) {
        if (all(abs(dx[j]-t) >= free-1e-6)) {
          dx[k] <- t
          break
        }
      }
    }
    dx/max(1,max(abs(dx))/9)
  }
  for (j in seq_along(sizes)) for(i in 1:2) {
    r <- sort(ratios[cost$N==sizes[j],i])
    cx <- x[j]+c(-11,11)[i]
    jitter <- spread(y(r),c(3.07,3.28)[i])
    points(cx+jitter,y(r),pch=c(21,24)[i],bg=colour[i],col=ink,cex=.67,lwd=.48)
    rule(cx-9,y(median(r)),cx+9,y(median(r)),ink,1.52)
  }
  message(outfile)
}
draw_figure_2()
