// supporting examples of a hidden entry x: ordered pairs (a,d) of listed entries for which a+d-x is also listed
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef uint64_t u64;
void count_examples(const u64*h,int64_t n,const u64*x,int64_t m,double*all,double*same){
  int b=1; while((1LL<<b)<n*8) b++; u64 M=(1ULL<<b)-1; u64*t=calloc(M+1,8); int fb=b+4; u64 F=(1ULL<<fb)-1; uint8_t*f=calloc((F>>3)+1,1);
  #define S(v) (((v)*0x9E3779B97F4A7C15ULL))
  for(int64_t i=0;i<n;i++){ u64 s=S(h[i]); u64 p=s>>(64-b); while(t[p]) p=(p+1)&M; t[p]=h[i]; u64 q=s>>(64-fb); f[q>>3]|=1<<(q&7); }
  for(int64_t k=0;k<m;k++){ double c=0,e=0; for(int64_t i=0;i<n;i++){ u64 g=h[i]-x[k]; for(int64_t j=i;j<n;j++){ u64 v=g+h[j],s=S(v),q=s>>(64-fb); if(f[q>>3]>>(q&7)&1){ u64 p=s>>(64-b); while(t[p]&&t[p]!=v) p=(p+1)&M; if(t[p]==v){ if(i==j) e++; else c+=2; } } } } all[k]=c+e; same[k]=e; }
  free(t); free(f);
}
