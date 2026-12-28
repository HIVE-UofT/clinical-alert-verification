#include <cstdint>
// Traverse the source path once per record. Only rewalk if a tested
// comparison changed direction at a node visited by the original path.
extern "C" void routes(int n,int d,int k,const double *x,const double *w,
    const double *lo,const double *hi,const std::int64_t *l,const std::int64_t *r,
    const std::int64_t *f,const double *s,const double *t,const double *mins,
    const double *maxs,const double *value,double *sum,std::uint8_t *changed) {
  for(int i=0;i<n;++i) {
    std::int64_t j=0;
    unsigned long long mask=0;
    while(l[j]>=0){
      const auto m=i*d+f[j];
      const bool left=x[m]<=s[j];
      if(left ? hi[m]>mins[j] : lo[m]<=maxs[j]) {
        for(int b=0;b<k;b++)
          if((w[m*k+b]<=t[j*k+b])!=left) mask|=(1ULL<<b);
      }
      j=left?l[j]:r[j];
    }
    sum[i*(k+1)]+=value[j];
    for(int b=0;b<k;b++){
      auto a=j;
      if(mask&(1ULL<<b)){
        a=0;
        while(l[a]>=0) a=w[(i*d+f[a])*k+b]<=t[a*k+b]?l[a]:r[a];
        if(a!=j) changed[i*k+b]=1;
      }
      sum[i*(k+1)+1+b]+=value[a];
    }
  }
}
