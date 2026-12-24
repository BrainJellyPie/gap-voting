/* Core routines for gap voting. An entry is a vector of counts with a linear 64-bit hash h(x) = sum_j x_j r_j,
   and the hash of a difference is the difference of the hashes. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
typedef uint64_t u64; typedef int64_t i64;
static inline u64 mix(u64 k){ k^=k>>31; k*=0x9E3779B97F4A7C15ULL; k^=k>>29; return k; }

/* radix sort of 64-bit keys */
static void rsort(u64*k,u64*v,u64*k2,u64*v2,size_t n){
  for(int s=0;s<64;s+=11){ size_t c[2049]; memset(c,0,sizeof c); for(size_t i=0;i<n;i++) c[((k[i]>>s)&2047)+1]++;
    for(int i=0;i<2048;i++) c[i+1]+=c[i];
    for(size_t i=0;i<n;i++){ size_t p=c[(k[i]>>s)&2047]++; k2[p]=k[i]; v2[p]=v[i]; }
    u64*t=k;k=k2;k2=t; t=v;v=v2;v2=t; }
}
/* recurring differences of all pairs a<b, with the number of pairs and one pair for each difference */
i64 recurring_differences(const u64*h,i64 n,int cmin,int parts,u64*ok,int32_t*oc,int32_t*oa,int32_t*ob,i64 cap){
  i64 found=0;
  #pragma omp parallel for schedule(dynamic,1)
  for(int p=0;p<parts;p++){
    size_t m=0,c=(size_t)((double)n*n/2/parts*1.3)+65536; u64*k=malloc(c*8),*v=malloc(c*8);
    for(i64 a=0;a<n;a++) for(i64 b=a+1;b<n;b++){ u64 d=h[b]-h[a],e=0-d; int fl=e<d; u64 q=fl?e:d; if((int)(mix(q)>>40)%parts!=p) continue;
      if(m==c){ c=c*3/2; k=realloc(k,c*8); v=realloc(v,c*8);} k[m]=q; v[m]=fl?((u64)b<<32|(u64)a):((u64)a<<32|(u64)b); m++; }
    u64*k2=malloc(m*8+8),*v2=malloc(m*8+8); rsort(k,v,k2,v2,m);
    for(size_t i=0;i<m;){ size_t j=i; while(j<m&&k[j]==k[i]) j++;
      if((i64)(j-i)>=cmin&&k[i]!=0){ i64 t;
        #pragma omp atomic capture
        t=found++;
        if(t<cap){ ok[t]=k[i]; oc[t]=(int32_t)(j-i); oa[t]=(int32_t)(v[i]>>32); ob[t]=(int32_t)(v[i]&0xffffffffu);} }
      i=j; }
    free(k);free(v);free(k2);free(v2);
  }
  return found;
}
/* hash map */
typedef struct {u64*k; float*w; u64 mask; uint8_t*bf; u64 bm;} map_t;
void* map_new(const u64*k,const float*w,i64 n){ map_t*m=malloc(sizeof(map_t)); u64 s=1024; while(s<(u64)n*2+16) s<<=1; m->mask=s-1; m->k=calloc(s,8); m->w=calloc(s,4);
  u64 b=1<<16; while(b<(u64)n*8&&b<(1ULL<<28)) b<<=1; m->bm=b*8-1; m->bf=calloc(b,1);
  for(i64 i=0;i<n;i++){ if(!k[i]) continue; u64 q=mix(k[i]),p=q&m->mask; while(m->k[p]&&m->k[p]!=k[i]) p=(p+1)&m->mask; m->k[p]=k[i]; m->w[p]=w[i]; u64 t=(q>>20)&m->bm; m->bf[t>>3]|=1<<(t&7);} return m; }
void map_free(void*v){ map_t*m=v; free(m->k);free(m->w);free(m->bf);free(m); }
static inline float mget(const map_t*m,u64 k){ u64 q=mix(k),t=(q>>20)&m->bm; if(!(m->bf[t>>3]>>(t&7)&1)) return 0; u64 p=q&m->mask; while(m->k[p]){ if(m->k[p]==k) return m->w[p]; p=(p+1)&m->mask;} return 0; }
void map_get(void*v,const u64*k,i64 n,float*o){ map_t*m=v;
  #pragma omp parallel for
  for(i64 i=0;i<n;i++) o[i]=mget(m,k[i]); }
/* total vote of every candidate, number of votes and largest single vote */
void total_votes(void*v,const u64*hz,i64 nz,const u64*hs,const float*sw,i64 n,float*V,int32_t*C,float*M){ map_t*m=v;
  #pragma omp parallel for schedule(dynamic,256)
  for(i64 i=0;i<nz;i++){ double s=0; int c=0; float mx=0; for(i64 a=0;a<n;a++){ float w=mget(m,hz[i]-hs[a]); if(w!=0){ if(sw) w*=sw[a]; s+=w;c++; if(w>mx) mx=w; } } V[i]=s;C[i]=c;M[i]=mx; } }
/* single votes as candidate, listed entry and difference */
i64 single_votes(void*idx,const u64*hz,i64 nz,const u64*hs,i64 n,int32_t*oz,int32_t*oa,int32_t*ol,i64 cap){ const map_t*m=idx; i64 c=0;
  #pragma omp parallel for schedule(dynamic,256)
  for(i64 i=0;i<nz;i++) for(i64 a=0;a<n;a++){ float q=mget(m,hz[i]-hs[a]); if(q==0) continue; i64 t;
      #pragma omp atomic capture
      t=c++;
      if(t<cap){ oz[t]=(int32_t)i;oa[t]=(int32_t)a;ol[t]=(int32_t)q-1; } }
  return c; }
/* listed entries that vote for one candidate */
i64 voting_entries(void*v,u64 hz,const u64*hs,i64 n,int32_t*src,float*w){ map_t*m=v; i64 c=0; for(i64 a=0;a<n;a++){ float q=mget(m,hz-hs[a]); if(q!=0){src[c]=a;w[c]=q;c++;} } return c; }
/* number of listed entries that contain each vector of counts */
static void subadd(u64*K,u64 mask,int32_t*C,const u64*r,const int32_t*idx,const int32_t*val,int k,int i,u64 h){
  if(i==k){ if(!h) return; u64 p=mix(h)&mask; while(K[p]){ if(K[p]==h){ C[p]++; return;} p=(p+1)&mask;} return; }
  for(int c=0;c<=val[i];c++) subadd(K,mask,C,r,idx,val,k,i+1,h+(u64)c*r[idx[i]]); }
void contain(const u64*y,i64 ny,const u64*r,const int64_t*ptr,const int32_t*idx,const int32_t*val,i64 n,int32_t*out){
  u64 s=1024; while(s<(u64)ny*2+16) s<<=1; u64*K=calloc(s,8); int32_t*C=calloc(s,4); u64 mask=s-1;
  for(i64 i=0;i<ny;i++){ if(!y[i]) continue; u64 p=mix(y[i])&mask; while(K[p]&&K[p]!=y[i]) p=(p+1)&mask; K[p]=y[i]; }
  for(i64 i=0;i<n;i++) subadd(K,mask,C,r,idx+ptr[i],val+ptr[i],(int)(ptr[i+1]-ptr[i]),0,0);
  for(i64 i=0;i<ny;i++){ if(!y[i]){ out[i]=(int32_t)n; continue;} u64 p=mix(y[i])&mask; while(K[p]!=y[i]) p=(p+1)&mask; out[i]=C[p]; }
  free(K);free(C); }
/* the same number by direct comparison, for entries with large counts */
void contain_direct(const int64_t*yp,const int32_t*yi,const int32_t*yv,i64 ny,const int16_t*X,i64 n,i64 d,int32_t*out){
  int16_t*T=malloc((size_t)n*d*2); for(i64 i=0;i<n;i++) for(i64 j=0;j<d;j++) T[j*n+i]=X[i*d+j];
  #pragma omp parallel
  { uint8_t*f=malloc(n);
    #pragma omp for schedule(dynamic,256)
    for(i64 q=0;q<ny;q++){ memset(f,1,n); for(int64_t t=yp[q];t<yp[q+1];t++){ const int16_t*c=T+(size_t)yi[t]*n; int16_t v=yv[t]; for(i64 i=0;i<n;i++) f[i]&=c[i]>=v; } int32_t s=0; for(i64 i=0;i<n;i++) s+=f[i]; out[q]=s; }
    free(f); }
  free(T); }
/* unlisted entries that differences connect with listed entries, with their number of votes */
i64 candidates(const int16_t*S,i64 n,i64 d,const u64*hs,const u64*lk,const int64_t*lp,const int32_t*li,const int32_t*lv,const float*lw,i64 L,void*has,u64*oz,int32_t*ol,int32_t*os,float*ov,i64 cap){
  u64 s=1ULL<<20; while(s<(u64)cap*2) s<<=1; u64 mask=s-1; u64*K=calloc(s,8); int32_t*A=malloc(s*4),*B=malloc(s*4); float*V=calloc(s,4); i64 cnt=0; const map_t*m=has;
  for(i64 l=0;l<L&&cnt<cap;l++) for(i64 i=0;i<n;i++){ const int16_t*x=S+i*d; int ok=1; for(int64_t t=lp[l];t<lp[l+1];t++) if(x[li[t]]+lv[t]<0){ok=0;break;} if(!ok) continue;
      u64 z=hs[i]+lk[l]; if(z==0||mget(m,z)!=0) continue;
      u64 p=mix(z)&mask; while(K[p]&&K[p]!=z) p=(p+1)&mask; if(!K[p]){ if(cnt>=cap) break; K[p]=z;A[p]=(int32_t)l;B[p]=(int32_t)i;cnt++; } V[p]+=lw[l]; }
  i64 c=0; for(u64 p=0;p<s;p++) if(K[p]){ oz[c]=K[p];ol[c]=A[p];os[c]=B[p];ov[c]=V[p];c++; }
  free(K);free(A);free(B);free(V); return c; }
/* pairs of listed entries that show a recurring difference, with the hash of the shared parts */
i64 supporting_pairs(const int16_t*S,i64 n,i64 d,const u64*h,const u64*r,void*idx,u64*oe,int32_t*oa,int32_t*ob,i64 cap){
  const map_t*m=idx; i64 c=0; 
  #pragma omp parallel for schedule(dynamic,16)
  for(i64 a=0;a<n;a++) for(i64 b=a+1;b<n;b++){ if(mget(m,h[b]-h[a])==0) continue; const int16_t*x=S+a*d,*y=S+b*d; u64 e=0; for(i64 j=0;j<d;j++){ int v=x[j]<y[j]?x[j]:y[j]; if(v) e+=(u64)v*r[j]; }
      i64 t; 
      #pragma omp atomic capture
      t=c++; 
      if(t<cap){ oe[t]=e; oa[t]=(int32_t)a; ob[t]=(int32_t)b; } }
  return c; }
