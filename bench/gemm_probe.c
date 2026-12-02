/* Paired GEMM timing probe; build with -O2 -Iinclude -ldl -lm. */
#define _GNU_SOURCE
#include "tkc.h"
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void (*gemm_fn)(char, char, int, int, int, float, const float *, int,
                        const float *, int, float, float *, int);
static uint32_t rng = 1;
static float random_f32(void) {
    rng = rng * 1664525u + 1013904223u;
    return (float)(int)(rng >> 8) * (2.f / 16777216.f) - 1.f;
}
static void *alloc_f32(size_t n) {
    void *p = malloc(n * sizeof(float));
    if (!p) { perror("malloc"); exit(2); }
    return p;
}
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static gemm_fn load_gemm(const char *path) {
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "%s\n", dlerror()); exit(2); }
    gemm_fn f = (gemm_fn)dlsym(h, "tkc_gemm");
    if (!f) { fprintf(stderr, "%s\n", dlerror()); exit(2); }
    return f;
}
static double measure(gemm_fn f, int m,int n,int k,int bt, const float *a,const float *b,float *c,int reps) {
    double start=now_s();
    for(int r=0;r<reps;r++) f('N',bt?'T':'N',m,n,k,1,a,k,b,bt?k:n,0,c,n);
    return (now_s()-start)/reps;
}
static void benchmark(gemm_fn baseline,gemm_fn candidate,int quick) {
    static const int shapes[][4]={
        {149,256,256,0},{149,256,256,1},{89,256,256,0},{89,256,256,1},
        {149,1024,256,1},{89,1024,256,1},{149,256,1024,1},{89,256,1024,1},
        {691,691,256,1},{88,256,256,0},{149,149,32,1},{149,32,149,0},
        {89,89,32,1},{89,32,89,0},{1024,1024,1024,0},{62190,256,256,1},{62190,1,256,1}
    };
    puts("shape transpose baseline_GFLOPS candidate_GFLOPS speedup baseline_ms candidate_ms max_abs_diff");
    for(size_t s=0;s<sizeof(shapes)/sizeof(shapes[0]);s++) {
        int m=shapes[s][0],n=shapes[s][1],k=shapes[s][2],bt=shapes[s][3];
        double ops=2.0*m*n*k;
        float *a=alloc_f32((size_t)m*k),*b=alloc_f32((size_t)k*n);
        float *c=alloc_f32((size_t)m*n),*ref=alloc_f32((size_t)m*n);
        for(size_t i=0;i<(size_t)m*k;i++) a[i]=random_f32();
        for(size_t i=0;i<(size_t)n*k;i++) b[i]=random_f32();
        measure(baseline,m,n,k,bt,a,b,ref,1); measure(candidate,m,n,k,bt,a,b,c,1);
        double maxdiff=0;
        for(size_t i=0;i<(size_t)m*n;i++) if(fabs(c[i]-ref[i])>maxdiff) maxdiff=fabs(c[i]-ref[i]);
        int reps=(int)((quick?0.01:0.04)*3e10/ops);
        if(reps<1) reps=1;
        double tb=1e30,tc=1e30;
        for(int pass=0;pass<(quick?2:5);pass++) {
            double x,y;
            if(pass%2) {y=measure(candidate,m,n,k,bt,a,b,c,reps);x=measure(baseline,m,n,k,bt,a,b,ref,reps);}
            else {x=measure(baseline,m,n,k,bt,a,b,ref,reps);y=measure(candidate,m,n,k,bt,a,b,c,reps);}
            if(x<tb)tb=x;
            if(y<tc)tc=y;
        }
        printf("%dx%dx%d N%c %.3f %.3f %.3fx %.6f %.6f %.9g\n",m,n,k,bt?'T':'N',ops/tb/1e9,ops/tc/1e9,tb/tc,tb*1e3,tc*1e3,maxdiff);
        fflush(stdout); free(a);free(b);free(c);free(ref);
    }
}
int main(int argc,char **argv) {
    if(argc<3) {fprintf(stderr,"usage: %s candidate.so baseline.so [quick]\n",argv[0]);return 2;}
    benchmark(load_gemm(argv[2]),load_gemm(argv[1]),argc>3);
    return 0;
}
