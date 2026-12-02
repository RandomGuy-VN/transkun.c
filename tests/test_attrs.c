/* Attribute-head regression with synthetic tensors and an independent MLP. */
#define _POSIX_C_SOURCE 200809L
#include "tkc.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int failures;
#define CHECK(test, message) do { if (!(test)) { fprintf(stderr, "FAIL: %s\n", message); failures++; } } while (0)
static uint32_t rng = 7;
static float random_f32(void) {
    rng = rng * 1664525u + 1013904223u;
    return (float)(int)(rng >> 8) * (2.f / 16777216.f) - 1.f;
}
static float *allocate(size_t n) {
    float *p = calloc(n, sizeof(float));
    if (!p) { perror("calloc"); exit(2); }
    return p;
}
static void tensor(tkc_tensor *t, const char *name, int rows, int cols) {
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndim = cols ? 2 : 1;
    t->dims[0] = rows;
    t->dims[1] = cols;
    t->nbytes = (uint64_t)rows * (cols ? cols : 1) * sizeof(float);
    t->data = allocate(t->nbytes / sizeof(float));
}
static void reference_mlp(const tkc_tensor *t, const float *x, float *y, int n) {
    const float *w = t[0].data, *b = t[1].data;
    float hidden[512];
    for (int j = 0; j < 512; j++) {
        double acc = b[j];
        for (int i = 0; i < TKC_ATTR_IN; i++) acc += (double)x[i] * w[(size_t)j*TKC_ATTR_IN+i];
        hidden[j] = tkc_gelu((float)acc);
    }
    w = t[2].data; b = t[3].data;
    for (int j = 0; j < n; j++) {
        double acc = b[j];
        for (int i = 0; i < 512; i++) acc += (double)hidden[i] * w[(size_t)j*512+i];
        y[j] = (float)acc;
    }
}
static float reference_offset(float logit) {
    float p = 1.f / (1.f + expf(-logit)), mean;
    if (p <= 0.499f || p > 0.501f)
        mean = p / (2.f*p-1.f) + 1.f / (log1pf(-p)-logf(p));
    else {
        float x = p-0.5f;
        mean = 0.5f + (1.f/3.f + 16.f/45.f*x*x)*x;
    }
    return fminf(0.5f, fmaxf(-0.5f, (mean-0.5f)/0.99f));
}
static int reference(const tkc_t *tk, const float *ctx, int frames, const int *iv,
                     const int *niv, int max_iv, int *vel, float *ofv, int8_t *ofp) {
    int idx = 0;
    for (int p = 0; p < TKC_NSYM; p++) for (int m = 0; m < niv[p]; m++, idx++) {
        const int *pair = iv + ((size_t)p*max_iv+m)*2;
        const float *a = ctx + ((size_t)p*frames+pair[0])*256;
        const float *b = ctx + ((size_t)p*frames+pair[1])*256;
        float x[TKC_ATTR_IN], v[128], o[4];
        for (int d = 0; d < 256; d++) { x[d]=a[d]; x[d+256]=b[d]; x[d+512]=a[d]*b[d]; }
        reference_mlp(tk->tensors, x, v, 128);
        reference_mlp(tk->tensors+4, x, o, 4);
        int best = 0;
        for (int j=1; j<128; j++) if(v[j]>v[best]) best=j;
        vel[idx]=best;
        ofv[2*idx]=reference_offset(o[0]); ofv[2*idx+1]=reference_offset(o[1]);
        ofp[2*idx]=o[2]>0; ofp[2*idx+1]=o[3]>0;
    }
    return idx;
}
static void intervals(int count, int frames, int max_iv, int *iv, int *niv) {
    memset(niv, 0, TKC_NSYM*sizeof(int));
    for (int j=0; j<count; j++) {
        /* Several empty symbols and enough repeats to cross tile boundaries. */
        int p=(j*17+7)%TKC_NSYM, m=niv[p]++;
        if(m>=max_iv) exit(2);
        int b=(j*3)%frames, e=b+(frames-b)/2;
        iv[((size_t)p*max_iv+m)*2]=b;
        iv[((size_t)p*max_iv+m)*2+1]=e;
    }
}
static void check_outputs(tkc_t *tk, const float *ctx, int frames, int *iv, int *niv, int max_iv, int count) {
    int *vel=calloc((size_t)count+1,sizeof(int)), *want=calloc((size_t)count+1,sizeof(int));
    float *ofv=allocate(2*((size_t)count+1)), *ref=allocate(2*((size_t)count+1));
    int8_t *ofp=calloc(2*((size_t)count+1),1), *rp=calloc(2*((size_t)count+1),1);
    if(!vel||!want||!ofp||!rp)exit(2);
    intervals(count,frames,max_iv,iv,niv);
    vel[count]=1777;ofv[2*count]=123;ofp[2*count]=99;
    CHECK(reference(tk,ctx,frames,iv,niv,max_iv,want,ref,rp)==count,"reference count");
    CHECK(tkc_attributes(tk,ctx,frames,iv,niv,max_iv,vel,ofv,ofp)==count,"attribute count");
    int badvel=0,badofv=0,badofp=0;
    for(int j=0;j<count;j++) {
        if(vel[j]!=want[j])badvel++;
        for(int i=0;i<2;i++) {
            if(!isfinite(ofv[2*j+i]) || fabsf(ofv[2*j+i]-ref[2*j+i])>2e-4f)badofv++;
            if(ofp[2*j+i]!=rp[2*j+i])badofp++;
        }
    }
    CHECK(!badvel,"velocity matches double MLP");
    CHECK(!badofv,"offsets match double MLP");
    CHECK(!badofp,"presence matches double MLP");
    CHECK(vel[count]==1777&&ofv[2*count]==123&&ofp[2*count]==99,"output guards");
    free(vel);free(want);free(ofv);free(ref);free(ofp);free(rp);
}
static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec+1e-9*ts.tv_nsec;
}
int main(int argc, char **argv) {
    tkc_tensor t[8]={0};
    tensor(t+0,"velocityPredictor.0.weight",512,768);
    tensor(t+1,"velocityPredictor.0.bias",512,0);
    tensor(t+2,"velocityPredictor.3.weight",128,512);
    tensor(t+3,"velocityPredictor.3.bias",128,0);
    tensor(t+4,"refinedOFPredictor.0.weight",512,768);
    tensor(t+5,"refinedOFPredictor.0.bias",512,0);
    tensor(t+6,"refinedOFPredictor.3.weight",4,512);
    tensor(t+7,"refinedOFPredictor.3.bias",4,0);
    for(int j=0;j<8;j++) {
        float *x=(float *)t[j].data;
        for(size_t i=0;i<t[j].nbytes/sizeof(float);i++) x[i]=random_f32()*(j%4==0?0.03f:0.05f);
    }
    float *ob=(float *)t[7].data;
    ob[0]=2;ob[1]=-1.7f;ob[2]=0.2f;ob[3]=-0.2f;
    tkc_t tk={0};tk.tensors=t;tk.n_tensors=8;tk.cfg.threads=1;
    enum { FRAMES=5, MAX_IV=8, CAP=TKC_NSYM*MAX_IV };
    float *ctx=allocate(TKC_NSYM*FRAMES*256);
    for(int i=0;i<TKC_NSYM*FRAMES*256;i++)ctx[i]=random_f32();
    int iv[CAP*2]={0},niv[TKC_NSYM]={0},vel[CAP]={0};
    float ofv[CAP*2]={0};int8_t ofp[CAP*2]={0};
    if(argc>1&&!strcmp(argv[1],"--bench")) {
        intervals(256,FRAMES,MAX_IV,iv,niv);
        double best=1e30;
        for(int r=0;r<4;r++) {
            double start=now_s();
            CHECK(tkc_attributes(&tk,ctx,FRAMES,iv,niv,MAX_IV,vel,ofv,ofp)==256,"benchmark count");
            double elapsed=now_s()-start;if(elapsed<best)best=elapsed;
        }
        printf("attributes 256 intervals: %.6f ms\n",best*1e3);
    } else {
        const int counts[]={0,1,31,32,33,65};
        for(size_t j=0;j<sizeof(counts)/sizeof(counts[0]);j++)
            check_outputs(&tk,ctx,FRAMES,iv,niv,MAX_IV,counts[j]);
        /* Exact ties retain the first class; presence uses strict > 0. */
        memset((void *)t[2].data,0,t[2].nbytes);
        memset((void *)t[3].data,0,t[3].nbytes);
        memset((void *)t[6].data,0,t[6].nbytes);
        memset((void *)t[7].data,0,t[7].nbytes);
        intervals(1,FRAMES,MAX_IV,iv,niv);
        CHECK(tkc_attributes(&tk,ctx,FRAMES,iv,niv,MAX_IV,vel,ofv,ofp)==1,"tie count");
        CHECK(vel[0]==0&&ofv[0]==0&&ofv[1]==0&&!ofp[0]&&!ofp[1],"tie and zero logits");
        ob[0]=100;ob[1]=-100;ob[2]=1;ob[3]=-1;
        CHECK(tkc_attributes(&tk,ctx,FRAMES,iv,niv,MAX_IV,vel,ofv,ofp)==1,"extreme count");
        CHECK(ofv[0]==0.5f&&ofv[1]==-0.5f&&ofp[0]&&!ofp[1],"extreme logits");
        niv[0]=-1;
        CHECK(tkc_attributes(&tk,ctx,FRAMES,iv,niv,MAX_IV,vel,ofv,ofp)==TKC_ERR_ARG,"negative interval count");
        niv[0]=MAX_IV+1;
        CHECK(tkc_attributes(&tk,ctx,FRAMES,iv,niv,MAX_IV,vel,ofv,ofp)==TKC_ERR_ARG,"over capacity count");
        memset(niv,0,sizeof(niv));niv[TKC_NSYM-1]=1;
        const int pairs[][2]={{-1,1},{3,2},{0,FRAMES}};
        for(size_t i=0;i<sizeof(pairs)/sizeof(pairs[0]);i++) {
            iv[(TKC_NSYM-1)*MAX_IV*2]=pairs[i][0];iv[(TKC_NSYM-1)*MAX_IV*2+1]=pairs[i][1];
            CHECK(tkc_attributes(&tk,ctx,FRAMES,iv,niv,MAX_IV,vel,ofv,ofp)==TKC_ERR_ARG,"invalid interval pair");
        }
        CHECK(tkc_attributes(NULL,ctx,FRAMES,iv,niv,MAX_IV,vel,ofv,ofp)==TKC_ERR_ARG,"null context");
        CHECK(tkc_attributes(&tk,ctx,0,iv,niv,MAX_IV,vel,ofv,ofp)==TKC_ERR_ARG,"invalid frame count");
        tk.n_tensors=7;
        CHECK(tkc_attributes(&tk,ctx,FRAMES,iv,niv,MAX_IV,vel,ofv,ofp)==TKC_ERR_WEIGHTS,"missing weights");
        printf("attributes: double-reference tiles, tails, decoding and validation: %s\n",failures?"FAIL":"PASS");
    }
    for(int i=0;i<8;i++)free((void *)t[i].data);
    free(ctx);
    return failures!=0;
}
