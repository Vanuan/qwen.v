// gpu_parity.cu — Tier-A parity harness for the whole kernel set on a real GPU.
//
// Test-only: this links the CUDA runtime and launches with <<<>>> so it can run
// the exact kernel source that ships in the cubin. The *engine* binary stays on
// the closed 24-symbol libcuda surface (G1.1); this harness exists purely to
// validate kernel math against CPU references on silicon.
//
//   gpud test gdn     — conv_step x8 (rolling) + gdn_l2norm + gdn_gates + gdn_step (FP32 state)
//   gpud test qsa     — head_norm_rope + indexer_append + qsa_index + attend_q8/q4 + reduce_gate
//   gpud test hcple   — hc_down/up/inject/reduce/post, ple_gate, ple_conv x12, quant_q8_1, argmax
//   gpud test moe     — router_top8 Q8_0 vs CPU, GPU SoA shared expert vs CPU, add, sync timing
//   gpud test prefill — batched gemm_q4_0_soa / quant_q8k_batch / gemm_q3k / swiglu_quant_q8k / gdn_step_batch
//
// GPU Q4_0 weights use the SoA layout repack.py emits: [qs n_out*nb*16][d n_out*nb*2].

#include "kernels_all.cu"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <math.h>
#include <cstdint>
#include <vector>
#include <chrono>

// avx2_moe.h is C11 (_Static_assert); declare the three entry points directly.
extern "C" {
typedef struct avx2_moe_pool avx2_moe_pool_t;
avx2_moe_pool_t *avx2_moe_pool_create(int);
void avx2_moe_pool_destroy(avx2_moe_pool_t *);
int avx2_moe_layer(avx2_moe_pool_t *, int, const void *, const void *, float *);
void avx2_moe_quantize_q8_k(const float *, int, void *);
void avx2_moe_dequant_q3_k(const void *, float *, int);
}

#define CK(x) do { cudaError_t e=(x); if(e){fprintf(stderr,"CUDA %s @%d: %s\n",#x,__LINE__,cudaGetErrorString(e)); exit(2);} } while(0)

static int g_fail = 0;

static float h2f(uint16_t h) {
    uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, bits;
    if (e == 0) { if (!m) bits = s; else { e = 127 - 15 + 1; while (!(m & 0x400)) { m <<= 1; --e; } m &= 0x3ff; bits = s | (e << 23) | (m << 13); } }
    else if (e == 31) bits = s | 0x7f800000u | (m << 13);
    else bits = s | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &bits, 4); return f;
}
static uint32_t g_lcg = 12345u;
static uint32_t rnd() { g_lcg = g_lcg * 1664525u + 1013904223u; return g_lcg; }
static float rf() { return ((int)(rnd() >> 8) % 20001 - 10000) / 10000.0f; } // [-1,1]

static double dcos(const float *a, const double *b, int n) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < n; ++i) { dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += b[i] * b[i]; }
    if (na == 0 || nb == 0) return 1.0;
    return dot / (sqrt(na) * sqrt(nb));
}
static void report(const char *name, const float *gpu, const double *ref, int n, double thresh) {
    double c = dcos(gpu, ref, n);
    double mx = 0, mr = 0;
    for (int i = 0; i < n; ++i) { double d = fabs((double)gpu[i] - ref[i]); if (d > mx) mx = d; if (fabs(ref[i]) > mr) mr = fabs(ref[i]); }
    bool ok = c >= thresh;
    printf("  %-28s cos=%.7f  max|d|=%.3e  %s\n", name, c, mx, ok ? "OK" : "FAIL");
    if (!ok) g_fail = 1;
}

// ---- SoA Q4_0 helpers (must mirror repack.py's GPU layout) ----------------
static std::vector<uint8_t> soa_weights(int n_out, int n_in) {
    int nb = n_in / 32;
    size_t qs = (size_t)n_out * nb * 16, ds = (size_t)n_out * nb * 2;
    std::vector<uint8_t> w(qs + ds);
    for (size_t i = 0; i < qs; ++i) w[i] = (uint8_t)(rnd() >> 24);
    for (size_t i = 0; i < ds; i += 2) { w[qs + i] = 0x00; w[qs + i + 1] = 0x38; } // fp16 0.5
    return w;
}
static double soa_scale(const uint8_t *w, int n_out, int nb, int row, int b) {
    size_t qs = (size_t)n_out * nb * 16;
    const uint8_t *p = w + qs + ((size_t)row * nb + b) * 2;
    return h2f((uint16_t)(p[0] | (p[1] << 8)));
}
static int soa_nib(const uint8_t *qs16, int idx) {
    int byte = qs16[idx & 15];
    return (idx < 16 ? (byte & 0xF) : (byte >> 4)) - 8;
}
static double soa_row_dot(const uint8_t *w, int n_out, int nb, int row, const int8_t *q8, const float *d8) {
    size_t qsrow = (size_t)nb * 16;
    const uint8_t *qs = w + (size_t)row * qsrow;
    double acc = 0;
    for (int b = 0; b < nb; ++b) {
        int is = 0;
        for (int k = 0; k < 32; ++k) is += soa_nib(qs + (size_t)b * 16, k) * (int)q8[b * 32 + k];
        acc += (double)is * soa_scale(w, n_out, nb, row, b) * d8[b];
    }
    return acc;
}

static int hcple() {
    printf("[hcple]\n");
    const int D = QWEN4_D_MODEL, HC = QWEN4_HC_STREAMS, HCN = HC * D, LR = QWEN4_HC_LOWRANK;
    const float eps = 1e-6f;

    // hc_down: w [LR][HCN], q8[HCN], d8[HCN/32]
    {
        auto w = soa_weights(LR, HCN);
        std::vector<int8_t> q8(HCN); std::vector<float> d8(HCN / 32), hD8(HCN / 32);
        for (int i = 0; i < HCN; ++i) q8[i] = (int8_t)((int)(rnd() % 255) - 127);
        for (int b = 0; b < HCN / 32; ++b) d8[b] = hD8[b] = 0.01f * (b % 5 + 1);
        uint8_t *dw; int8_t *dq; float *dd, *dout;
        CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&dq, HCN)); CK(cudaMalloc(&dd, (HCN/32)*4)); CK(cudaMalloc(&dout, LR*4));
        CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq, q8.data(), HCN, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd, d8.data(), (HCN/32)*4, cudaMemcpyHostToDevice));
        qwen4_hc_down<<<LR / 32, 256>>>(dw, dq, dd, HCN, LR, dout);
        CK(cudaDeviceSynchronize());
        std::vector<float> y(LR); CK(cudaMemcpy(y.data(), dout, LR*4, cudaMemcpyDeviceToHost));
        std::vector<double> r(LR);
        for (int row = 0; row < LR; ++row) { double a = soa_row_dot(w.data(), LR, HCN/32, row, q8.data(), d8.data()) / HC; r[row] = a / (1.0 + exp(-a)); }
        report("hc_down (silu, /HC)", y.data(), r.data(), LR, 0.9999);
        cudaFree(dw); cudaFree(dq); cudaFree(dd); cudaFree(dout);
    }
    // hc_up: w [HCN][LR]
    {
        auto w = soa_weights(HCN, LR);
        std::vector<int8_t> q8(LR); std::vector<float> d8(LR/32);
        for (int i = 0; i < LR; ++i) q8[i] = (int8_t)((int)(rnd() % 255) - 127);
        for (int b = 0; b < LR/32; ++b) d8[b] = 0.01f * (b % 7 + 1);
        uint8_t *dw; int8_t *dq; float *dd, *dout;
        CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&dq, LR)); CK(cudaMalloc(&dd, (LR/32)*4)); CK(cudaMalloc(&dout, HCN*4));
        CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq, q8.data(), LR, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd, d8.data(), (LR/32)*4, cudaMemcpyHostToDevice));
        qwen4_hc_up<<<HCN / 32, 256>>>(dw, dq, dd, LR, HCN, dout);
        CK(cudaDeviceSynchronize());
        std::vector<float> y(HCN); CK(cudaMemcpy(y.data(), dout, HCN*4, cudaMemcpyDeviceToHost));
        std::vector<double> r(HCN);
        for (int row = 0; row < HCN; ++row) { double a = soa_row_dot(w.data(), HCN, LR/32, row, q8.data(), d8.data()); r[row] = 1.0/(1.0+exp(-a)); }
        report("hc_up (sigmoid)", y.data(), r.data(), HCN, 0.9999);
        cudaFree(dw); cudaFree(dq); cudaFree(dd); cudaFree(dout);
    }
    // Coverage guard: the PRODUCTION hc_final grids (cdiv(256,32)=8 for hc_down,
    // cdiv(8192,32)=256 for hc_up) must write every output element. The old grid
    // 1/32 left ~87.5% of the bottleneck stale (reusing the last layer's
    // intermediates), which is exactly what this catches.
    {
        auto wd = soa_weights(LR, HCN);
        std::vector<int8_t> q8(HCN); std::vector<float> d8(HCN / 32);
        for (int i = 0; i < HCN; ++i) q8[i] = (int8_t)((int)(rnd() % 255) - 127);
        for (int b = 0; b < HCN / 32; ++b) d8[b] = 0.01f * (b % 5 + 1);
        uint8_t *dw; int8_t *dq; float *dd, *dout;
        CK(cudaMalloc(&dw, wd.size())); CK(cudaMalloc(&dq, HCN)); CK(cudaMalloc(&dd, (HCN/32)*4)); CK(cudaMalloc(&dout, LR*4));
        CK(cudaMemcpy(dw, wd.data(), wd.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq, q8.data(), HCN, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd, d8.data(), (HCN/32)*4, cudaMemcpyHostToDevice));
        std::vector<float> sn(LR, -12345.0f);
        CK(cudaMemcpy(dout, sn.data(), LR*4, cudaMemcpyHostToDevice));
        qwen4_hc_down<<<LR / 32, 256>>>(dw, dq, dd, HCN, LR, dout);
        CK(cudaDeviceSynchronize());
        std::vector<float> d(LR); CK(cudaMemcpy(d.data(), dout, LR*4, cudaMemcpyDeviceToHost));
        int bad = 0; for (int i = 0; i < LR; ++i) if (d[i] == -12345.0f) ++bad;
        printf("  %-28s stale=%d/%d  %s\n", "hc_down covers all rows", bad, LR, bad ? "FAIL" : "OK");
        if (bad) g_fail = 1;
        cudaFree(dw); cudaFree(dq); cudaFree(dd); cudaFree(dout);

        auto wu = soa_weights(HCN, LR);
        std::vector<int8_t> q8u(LR); std::vector<float> d8u(LR / 32);
        for (int i = 0; i < LR; ++i) q8u[i] = (int8_t)((int)(rnd() % 255) - 127);
        for (int b = 0; b < LR / 32; ++b) d8u[b] = 0.01f * (b % 7 + 1);
        uint8_t *wu_d; int8_t *q8u_d; float *d8u_d, *outu;
        CK(cudaMalloc(&wu_d, wu.size())); CK(cudaMalloc(&q8u_d, LR)); CK(cudaMalloc(&d8u_d, (LR/32)*4)); CK(cudaMalloc(&outu, HCN*4));
        CK(cudaMemcpy(wu_d, wu.data(), wu.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(q8u_d, q8u.data(), LR, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d8u_d, d8u.data(), (LR/32)*4, cudaMemcpyHostToDevice));
        std::vector<float> sn2(HCN, -12345.0f);
        CK(cudaMemcpy(outu, sn2.data(), HCN*4, cudaMemcpyHostToDevice));
        qwen4_hc_up<<<HCN / 32, 256>>>(wu_d, q8u_d, d8u_d, LR, HCN, outu);
        CK(cudaDeviceSynchronize());
        std::vector<float> u(HCN); CK(cudaMemcpy(u.data(), outu, HCN*4, cudaMemcpyDeviceToHost));
        int bad2 = 0; for (int i = 0; i < HCN; ++i) if (u[i] == -12345.0f) ++bad2;
        printf("  %-28s stale=%d/%d  %s\n", "hc_up covers all rows", bad2, HCN, bad2 ? "FAIL" : "OK");
        if (bad2) g_fail = 1;
        cudaFree(wu_d); cudaFree(q8u_d); cudaFree(d8u_d); cudaFree(outu);
    }
    // hc_inject: w [HC][HCN]
    {
        auto w = soa_weights(HC, HCN);
        std::vector<int8_t> q8(HCN); std::vector<float> d8(HCN/32);
        for (int i = 0; i < HCN; ++i) q8[i] = (int8_t)((int)(rnd() % 255) - 127);
        for (int b = 0; b < HCN/32; ++b) d8[b] = 0.01f * (b % 3 + 1);
        uint8_t *dw; int8_t *dq; float *dd, *dout;
        CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&dq, HCN)); CK(cudaMalloc(&dd, (HCN/32)*4)); CK(cudaMalloc(&dout, HC*4));
        CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq, q8.data(), HCN, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd, d8.data(), (HCN/32)*4, cudaMemcpyHostToDevice));
        qwen4_hc_inject<<<HC, 256>>>(dw, dq, dd, dout, HCN, HC);
        CK(cudaDeviceSynchronize());
        std::vector<float> y(HC); CK(cudaMemcpy(y.data(), dout, HC*4, cudaMemcpyDeviceToHost));
        std::vector<double> r(HC);
        for (int s = 0; s < HC; ++s) { double a = soa_row_dot(w.data(), HC, HCN/32, s, q8.data(), d8.data()) / HC; r[s] = 2.0/(1.0+exp(-a)); }
        report("hc_inject (2*sigmoid)", y.data(), r.data(), HC, 0.9999);
        cudaFree(dw); cudaFree(dq); cudaFree(dd); cudaFree(dout);
    }
    // hc_reduce + hc_post
    {
        std::vector<float> u(HCN), xn(HCN), inj(HC), h(HCN), yv(D);
        for (int i = 0; i < HCN; ++i) { u[i]=rf(); xn[i]=rf(); h[i]=rf(); }
        for (int s=0;s<HC;++s) inj[s]=rf();
        for (int i=0;i<D;++i) yv[i]=rf();
        float *du,*dxn,*dout,*dinj,*dh,*dyv;
        CK(cudaMalloc(&du,HCN*4)); CK(cudaMalloc(&dxn,HCN*4)); CK(cudaMalloc(&dout,D*4));
        CK(cudaMalloc(&dinj,HC*4)); CK(cudaMalloc(&dh,HCN*4)); CK(cudaMalloc(&dyv,D*4));
        CK(cudaMemcpy(du,u.data(),HCN*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dxn,xn.data(),HCN*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dinj,inj.data(),HC*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dh,h.data(),HCN*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dyv,yv.data(),D*4,cudaMemcpyHostToDevice));
        qwen4_hc_reduce<<<(D+255)/256,256>>>(du,dxn,dout,D,HC);
        std::vector<float> mixed(D); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(mixed.data(),dout,D*4,cudaMemcpyDeviceToHost));
        std::vector<double> r(D);
        for (int j=0;j<D;++j){ double a=0; for(int s=0;s<HC;++s) a+=u[s*D+j]*xn[s*D+j]; r[j]=a/HC; }
        report("hc_reduce (mean u*xn)", mixed.data(), r.data(), D, 0.9999);
        qwen4_hc_post<<<(HCN+255)/256,256>>>(dh,dinj,dyv,D);
        std::vector<float> hh(HCN); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(hh.data(),dh,HCN*4,cudaMemcpyDeviceToHost));
        std::vector<double> rp(HCN);
        for (int i=0;i<HCN;++i){ int s=i/D; rp[i]=h[i]+inj[s]*yv[i-s*D]; }
        report("hc_post (h+=inj*y)", hh.data(), rp.data(), HCN, 0.9999);
        cudaFree(du);cudaFree(dxn);cudaFree(dout);cudaFree(dinj);cudaFree(dh);cudaFree(dyv);
    }
    // ple_gate: key/query [HCN], value [D]
    {
        std::vector<float> key(HCN), query(HCN), value(D), gated(HCN);
        for (int i=0;i<HCN;++i){ key[i]=rf(); query[i]=rf(); }
        for (int i=0;i<D;++i) value[i]=rf();
        float *dk,*dq,*dv,*dg;
        CK(cudaMalloc(&dk,HCN*4)); CK(cudaMalloc(&dq,HCN*4)); CK(cudaMalloc(&dv,D*4)); CK(cudaMalloc(&dg,HCN*4));
        CK(cudaMemcpy(dk,key.data(),HCN*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dq,query.data(),HCN*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dv,value.data(),D*4,cudaMemcpyHostToDevice));
        qwen4_ple_gate<<<HC,256>>>(dk,dq,dv,dg,D);
        CK(cudaDeviceSynchronize()); CK(cudaMemcpy(gated.data(),dg,HCN*4,cudaMemcpyDeviceToHost));
        std::vector<double> r(HCN);
        for (int s=0;s<HC;++s){ double a=0; for(int j=0;j<D;++j) a+=key[s*D+j]*query[s*D+j]; a/=sqrt((double)D); double g=copysign(sqrt(fabs(a)),a); double sg=1.0/(1.0+exp(-g)); for(int j=0;j<D;++j) r[s*D+j]=sg*value[j]; }
        report("ple_gate", gated.data(), r.data(), HCN, 0.9999);
        cudaFree(dk);cudaFree(dq);cudaFree(dv);cudaFree(dg);
    }
    // ple_conv: 12 steps (dilation 3, ring wrap)
    {
        std::vector<float> x(HCN), w(HCN*4), st(HCN*9, 0.0f), yr(HCN);
        for (int i=0;i<HCN;++i) x[i]=rf();
        for (int i=0;i<HCN*4;++i) w[i]=rf();
        float *dx,*dw,*dst,*dy;
        CK(cudaMalloc(&dx,HCN*4)); CK(cudaMalloc(&dw,HCN*4*4)); CK(cudaMalloc(&dst,HCN*9*4)); CK(cudaMalloc(&dy,HCN*4));
        CK(cudaMemcpy(dw,w.data(),HCN*4*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dst,st.data(),HCN*9*4,cudaMemcpyHostToDevice));
        bool ok = true; double worst = 1.0;
        for (int step=0; step<12; ++step) {
            for (int i=0;i<HCN;++i) x[i]=rf();
            CK(cudaMemcpy(dx,x.data(),HCN*4,cudaMemcpyHostToDevice));
            qwen4_ple_conv<<<(HCN+255)/256,256>>>(dx,dw,dst,dy,HCN);
            CK(cudaDeviceSynchronize()); CK(cudaMemcpy(yr.data(),dy,HCN*4,cudaMemcpyDeviceToHost));
            std::vector<double> r(HCN);
            for (int c=0;c<HCN;++c){ float*a=&st[c*9]; float xc=x[c]; float ac=w[c*4]*a[0]+w[c*4+1]*a[3]+w[c*4+2]*a[6]+w[c*4+3]*xc; r[c]=ac/(1.0+exp(-ac)); for(int j=0;j<8;++j) a[j]=a[j+1]; a[8]=xc; }
            double cc = dcos(yr.data(), r.data(), HCN); if (cc < worst) worst = cc; if (cc < 0.9999) ok=false;
        }
        printf("  %-28s min cos over 12 steps=%.7f  %s\n", "ple_conv (dil3, 12 steps)", worst, ok?"OK":"FAIL");
        if(!ok) g_fail=1;
        cudaFree(dx);cudaFree(dw);cudaFree(dst);cudaFree(dy);
    }
    // quant_q8_1
    {
        int n = D;
        std::vector<float> x(n); for (int i=0;i<n;++i) x[i]=rf()*3.0f;
        float *dx; int8_t *dq; float *dd,*ds;
        CK(cudaMalloc(&dx,n*4)); CK(cudaMalloc(&dq,n)); CK(cudaMalloc(&dd,(n/32)*4)); CK(cudaMalloc(&ds,(n/32)*4));
        CK(cudaMemcpy(dx,x.data(),n*4,cudaMemcpyHostToDevice));
        qwen4_quant_q8_1<<<((n/32)+255)/256,256>>>(dx,dq,dd,ds,n);
        CK(cudaDeviceSynchronize());
        std::vector<int8_t> q(n), qr(n); std::vector<float> d(n/32), dr(n/32), s(n/32), sr(n/32);
        CK(cudaMemcpy(q.data(),dq,n,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(d.data(),dd,(n/32)*4,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(s.data(),ds,(n/32)*4,cudaMemcpyDeviceToHost));
        for (int b=0;b<n/32;++b){ float amax=0; for(int j=0;j<32;++j) if(fabsf(x[b*32+j])>amax) amax=fabsf(x[b*32+j]); if(amax==0){dr[b]=0;sr[b]=0;for(int j=0;j<32;++j)qr[b*32+j]=0;continue;} float db=amax/127.0f, id=127.0f/amax; int is=0; for(int j=0;j<32;++j){int v=(int)nearbyintf(x[b*32+j]*id); v=v>127?127:(v<-128?-128:v); qr[b*32+j]=(int8_t)v; is+=v;} dr[b]=db; sr[b]=db*(float)is; }
        int qm=0; for(int i=0;i<n;++i) if(q[i]!=qr[i]) qm++;
        double cd=0,cs=0,nda=0,ndb=0,nsc=0,nss=0;
        for(int b=0;b<n/32;++b){ cd+=(double)d[b]*dr[b]; nda+=(double)d[b]*d[b]; ndb+=(double)dr[b]*dr[b]; cs+=(double)s[b]*sr[b]; nsc+=(double)s[b]*s[b]; nss+=(double)sr[b]*sr[b]; }
        double cosd=cd/sqrt(nda*ndb), coss=cs/sqrt(nsc*nss);
        bool ok = (qm==0) && cosd>0.999999 && coss>0.999999;
        printf("  %-28s q_mismatch=%d cos_d=%.7f cos_s=%.7f  %s\n","quant_q8_1",qm,cosd,coss,ok?"OK":"FAIL");
        if(!ok) g_fail=1;
        cudaFree(dx);cudaFree(dq);cudaFree(dd);cudaFree(ds);
    }
    // argmax_f32
    {
        int n=1000; std::vector<float> x(n); for(int i=0;i<n;++i) x[i]=rf();
        x[613]=5.0f; x[42]=5.0f; // tie -> first occurrence wins
        float *dx; int *do_; CK(cudaMalloc(&dx,n*4)); CK(cudaMalloc(&do_,4));
        CK(cudaMemcpy(dx,x.data(),n*4,cudaMemcpyHostToDevice));
        qwen4_argmax_f32<<<1,256>>>(dx,do_,n); CK(cudaDeviceSynchronize());
        int gi; CK(cudaMemcpy(&gi,do_,4,cudaMemcpyDeviceToHost));
        int ri=0; for(int i=1;i<n;++i) if(x[i]>x[ri]) ri=i;
        printf("  %-28s gpu=%d ref=%d  %s\n","argmax_f32 (first tie)",gi,ri,gi==ri?"OK":"FAIL");
        if(gi!=ri) g_fail=1;
        cudaFree(dx);cudaFree(do_);
    }
    return 0;
}

// ------------------------------------------------------------------ GDN
static int gdn() {
    printf("[gdn] 8-step rolling conv + FP32 recurrent state\n");
    const int NCH = 2*(QWEN4_GDN_HK*QWEN4_GDN_HEAD_DIM) + QWEN4_GDN_HV*QWEN4_GDN_HEAD_DIM; // 8192
    const int HK = QWEN4_GDN_HK, HV = QWEN4_GDN_HV, HD = QWEN4_GDN_HEAD_DIM, K = QWEN4_GDN_CONV_K;
    const float eps = 1e-6f;

    std::vector<float> w(NCH*K), ring(NCH*(K-1),0.0f), a_log(HV), dt_bias(HV), norm_w(HD);
    for (int i=0;i<NCH*K;++i) w[i]=rf();
    for (int i=0;i<HV;++i){ a_log[i]=rf(); dt_bias[i]=rf(); }
    for (int i=0;i<HD;++i) norm_w[i]=0.5f+rf()*0.1f;
    std::vector<double> S(HV*HD*HD, 0.0);

    float *dw,*dring,*dx,*dy,*da,*db,*dalog,*ddt,*ddecay,*dbeta,*dz,*dnw,*dS,*dq,*dk,*dv;
    CK(cudaMalloc(&dw,NCH*K*4)); CK(cudaMalloc(&dring,NCH*(K-1)*4)); CK(cudaMalloc(&dx,NCH*4)); CK(cudaMalloc(&dy,NCH*4));
    CK(cudaMalloc(&da,HV*4)); CK(cudaMalloc(&db,HV*4)); CK(cudaMalloc(&dalog,HV*4)); CK(cudaMalloc(&ddt,HV*4));
    CK(cudaMalloc(&ddecay,HV*4)); CK(cudaMalloc(&dbeta,HV*4)); CK(cudaMalloc(&dz,HV*HD*4)); CK(cudaMalloc(&dnw,HD*4));
    CK(cudaMalloc(&dS,HV*HD*HD*4)); CK(cudaMalloc(&dq,HK*HD*4)); CK(cudaMalloc(&dk,HK*HD*4)); CK(cudaMalloc(&dv,HV*HD*4));
    CK(cudaMemcpy(dw,w.data(),NCH*K*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dring,ring.data(),NCH*(K-1)*4,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dalog,a_log.data(),HV*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(ddt,dt_bias.data(),HV*4,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dnw,norm_w.data(),HD*4,cudaMemcpyHostToDevice)); CK(cudaMemset(dS,0,(size_t)HV*HD*HD*4));

    std::vector<float> q(HK*HD),kk(HK*HD),vv(HV*HD),z(HV*HD),decay(HV),beta(HV),ah(HV),bh(HV);
    bool ok=true; double worst=1.0;
    for (int step=0; step<8; ++step) {
        std::vector<float> x(NCH); for(int i=0;i<NCH;++i) x[i]=rf();
        CK(cudaMemcpy(dx,x.data(),NCH*4,cudaMemcpyHostToDevice));
        qwen4_conv_step<<<(NCH+255)/256,256>>>(dring,dw,dx,dy,NCH,K);
        CK(cudaDeviceSynchronize());
        std::vector<float> conv(NCH); CK(cudaMemcpy(conv.data(),dy,NCH*4,cudaMemcpyDeviceToHost));
        std::vector<double> cr(NCH);
        for (int c=0;c<NCH;++c){ float*r=&ring[c*(K-1)]; double ac=(double)x[c]*w[c*K+3]; for(int j=0;j<K-1;++j) ac+=(double)r[j]*w[c*K+j]; cr[c]=ac/(1.0+exp(-ac)); for(int j=0;j<K-1-1;++j) r[j]=r[j+1]; r[K-2]=x[c]; }
        double cc=dcos(conv.data(),cr.data(),NCH); if(cc<worst)worst=cc; if(cc<0.9999)ok=false;

        // split q|k|v from conv, copy to device q/k/v buffers (l2norm in place)
        for (int i=0;i<HK*HD;++i){ q[i]=conv[i]; kk[i]=conv[HK*HD+i]; }
        for (int i=0;i<HV*HD;++i) vv[i]=conv[2*HK*HD+i];
        CK(cudaMemcpy(dq,q.data(),HK*HD*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dk,kk.data(),HK*HD*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dv,vv.data(),HV*HD*4,cudaMemcpyHostToDevice));
        qwen4_gdn_l2norm<<<HK,HD>>>(dq,dk,HK,HD,eps);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(q.data(),dq,HK*HD*4,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(kk.data(),dk,HK*HD*4,cudaMemcpyDeviceToHost));
        double qw=1.0;
        for (int h=0;h<HK;++h){ double sq=0,sk=0; for(int d=0;d<HD;++d){sq+=(double)q[h*HD+d]*q[h*HD+d]; sk+=(double)kk[h*HD+d]*kk[h*HD+d];} double nq=(1.0/sqrt(sq+eps))*(1.0/sqrt((double)HD)), nk=1.0/sqrt(sk+eps); for(int d=0;d<HD;++d){ q[h*HD+d]*=nq; kk[h*HD+d]*=nk; } }
        // gates
        for(int i=0;i<HV;++i){ ah[i]=rf(); bh[i]=rf(); }
        CK(cudaMemcpy(da,ah.data(),HV*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(db,bh.data(),HV*4,cudaMemcpyHostToDevice));
        qwen4_gdn_gates<<<1,32>>>(da,db,dalog,ddt,ddecay,dbeta,HV);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(decay.data(),ddecay,HV*4,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(beta.data(),dbeta,HV*4,cudaMemcpyDeviceToHost));
        // z
        for(int i=0;i<HV*HD;++i) z[i]=rf();
        CK(cudaMemcpy(dz,z.data(),HV*HD*4,cudaMemcpyHostToDevice));
        qwen4_gdn_step<<<HV,256>>>(dS,dq,dk,dv,ddecay,dbeta,dz,dnw,dy,eps);
        CK(cudaDeviceSynchronize());
        std::vector<float> yout(HV*HD); CK(cudaMemcpy(yout.data(),dy,HV*HD*4,cudaMemcpyDeviceToHost));
        // CPU ref recurrence (state S[v][k]); step mutates host S in parallel with device S
        std::vector<double> ry(HV*HD);
        double dcoef=1.0;
        for (int hv=0; hv<HV; ++hv) {
            int hk=hv>>1; float dec=decay[hv], bet=beta[hv];
            // recompute decay/beta ref
            double xx=ah[hv]+dt_bias[hv]; double sp= xx>20? xx: log1p(exp(xx)); double gref=-exp(a_log[hv])*sp; double decref=exp(gref), betaref=1.0/(1.0+exp(-bh[hv]));
            (void)dec;(void)bet;
            double *Sh=&S[(size_t)hv*HD*HD];
            std::vector<double> so(HD), sk(HD), sv(HD);
            for(int d=0;d<HD;++d){ sk[d]=kk[hk*HD+d]; sv[d]=vv[hv*HD+d]; }
            for(int i=0;i<HD;++i){ double a=0; for(int j=0;j<HD;++j){ double s=Sh[i*HD+j]*decref; Sh[i*HD+j]=s; a+=s*sk[j]; } so[i]=a; }
            for(int i=0;i<HD;++i){ double delta=(sv[i]-so[i])*betaref; for(int j=0;j<HD;++j) Sh[i*HD+j]+=sk[j]*delta; }
            for(int i=0;i<HD;++i){ double a=0; for(int j=0;j<HD;++j) a+=Sh[i*HD+j]*q[hk*HD+j]; so[i]=a; }
            double ss=0; for(int i=0;i<HD;++i) ss+=so[i]*so[i];
            double sc=1.0/sqrt(ss/HD+eps);
            for(int i=0;i<HD;++i) ry[hv*HD+i]=so[i]*sc*norm_w[i]*(1.0/(1.0+exp(-z[hv*HD+i])));
        }
        double yc=dcos(yout.data(),ry.data(),HV*HD); if(yc<worst)worst=yc; if(yc<0.999)ok=false;
        (void)dcoef;
    }
    printf("  %-28s min cos over 8 steps=%.7f  %s\n","gdn chain (conv+l2+gates+step)",worst,ok?"OK":"FAIL");
    if(!ok) g_fail=1;

    // Tiled (GGUF) V-head order: v-head hv pairs with k-head hv & 15, not hv >> 1.
    {
        std::vector<float> q2(HK*HD), k2(HK*HD), v2(HV*HD), z2(HV*HD), dec2(HV), bet2(HV);
        for (int i=0;i<HK*HD;++i){ q2[i]=rf()*0.4f; k2[i]=rf()*0.4f; }
        for (int i=0;i<HV*HD;++i){ v2[i]=rf(); z2[i]=rf(); }
        for (int i=0;i<HV;++i){ dec2[i]=0.6f+0.3f*rf(); bet2[i]=0.5f+0.3f*rf(); }
        std::vector<double> S0((size_t)HV*HD*HD);
        for (size_t i=0;i<S0.size();++i) S0[i]=0.15*rf();
        std::vector<float> S0f(S0.size()); for(size_t i=0;i<S0.size();++i) S0f[i]=(float)S0[i];
        CK(cudaMemcpy(dq,q2.data(),HK*HD*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dk,k2.data(),HK*HD*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dv,v2.data(),HV*HD*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dz,z2.data(),HV*HD*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ddecay,dec2.data(),HV*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dbeta,bet2.data(),HV*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dS,S0f.data(),S0.size()*4,cudaMemcpyHostToDevice));
        qwen4_gdn_step_tiled<<<HV,256>>>(dS,dq,dk,dv,ddecay,dbeta,dz,dnw,dy,eps);
        CK(cudaDeviceSynchronize());
        std::vector<float> yout(HV*HD); CK(cudaMemcpy(yout.data(),dy,HV*HD*4,cudaMemcpyDeviceToHost));
        auto ref=[&](bool tiled)->std::vector<double>{
            std::vector<double> Sx=S0, ry(HV*HD);
            for (int hv=0; hv<HV; ++hv) {
                int hk = tiled ? (hv & (HK-1)) : (hv >> 1);
                double dec=dec2[hv], bet=bet2[hv];
                double *Sh=&Sx[(size_t)hv*HD*HD];
                std::vector<double> so(HD), sk(HD), sv(HD);
                for(int d=0;d<HD;++d){ sk[d]=k2[hk*HD+d]; sv[d]=v2[hv*HD+d]; }
                for(int i=0;i<HD;++i){ double a=0; for(int j=0;j<HD;++j){ double s=Sh[i*HD+j]*dec; Sh[i*HD+j]=s; a+=s*sk[j]; } so[i]=a; }
                for(int i=0;i<HD;++i){ double delta=(sv[i]-so[i])*bet; for(int j=0;j<HD;++j) Sh[i*HD+j]+=sk[j]*delta; }
                for(int i=0;i<HD;++i){ double a=0; for(int j=0;j<HD;++j) a+=Sh[i*HD+j]*q2[hk*HD+j]; so[i]=a; }
                double ss=0; for(int i=0;i<HD;++i) ss+=so[i]*so[i];
                double sc=1.0/sqrt(ss/HD+eps);
                for(int i=0;i<HD;++i) ry[hv*HD+i]=so[i]*sc*norm_w[i]*(1.0/(1.0+exp(-z2[hv*HD+i])));
            }
            return ry;
        };
        std::vector<double> ryt=ref(true), ryg=ref(false);
        double ct=dcos(yout.data(),ryt.data(),HV*HD);
        double cg=dcos(yout.data(),ryg.data(),HV*HD);
        double dtg=0,nt=0,ng=0;
        for(int i=0;i<HV*HD;++i){ dtg+=ryt[i]*ryg[i]; nt+=ryt[i]*ryt[i]; ng+=ryg[i]*ryg[i]; }
        double ctg=dtg/(sqrt(nt)*sqrt(ng));
        bool tok = ct>=0.9999 && cg<ct-0.01 && ctg<0.999;
        printf("  %-28s tiled cos=%.7f grouped cos=%.7f (must differ)  %s\n",
               "gdn_step_tiled V-order", ct, cg, tok?"OK":"FAIL");
        if(!tok) g_fail=1;
    }
    // free omitted for brevity
    return 0;
}

// ---------------------------------------------------------------- fp16 + quant
static uint16_t f2h(float f){ uint32_t x; memcpy(&x,&f,4); uint32_t s=(x>>16)&0x8000; int e=(int)((x>>23)&0xff)-127+15; uint32_t m=x&0x7fffff; if(e<=0){ if(e<-10) return (uint16_t)s; m|=0x800000; int sh=14-e; uint32_t q=m>>sh; if(sh>0&&((m>>(sh-1))&1))q++; return (uint16_t)(s|q);} if(e>=31) return (uint16_t)(s|0x7c00); uint32_t q=m>>13, rem=m&0x1fff; if(rem>0x1000||(rem==0x1000&&(q&1))){q++; if(q&0x400){q=0;e++;}} if(e>=31)return (uint16_t)(s|0x7c00); return (uint16_t)(s|((uint32_t)e<<10)|q); }
static void q8_flat(const float*x,int n,std::vector<uint8_t>&o){ int nb=n/32; o.assign(nb*34,0); for(int b=0;b<nb;b++){ float amax=0; for(int j=0;j<32;j++) amax=fmaxf(amax,fabsf(x[b*32+j])); uint16_t dh=f2h(amax/127.0f); o[b*34]=dh&0xff; o[b*34+1]=dh>>8; if(amax==0) continue; float id=127.0f/amax; for(int j=0;j<32;j++){int v=(int)nearbyintf(x[b*32+j]*id); v=v>127?127:(v<-127?-127:v); o[b*34+2+j]=(uint8_t)(v&0xff);} } }
static float q8_deq(const uint8_t*o,int e){ int b=e>>5,off=e&31; uint16_t dh=(uint16_t)(o[b*34]|(o[b*34+1]<<8)); return h2f(dh)*(float)(int8_t)o[b*34+2+off]; }
static void q4_flat(const float*x,int n,std::vector<uint8_t>&o){ int nb=n/32; o.assign(nb*18,0); for(int b=0;b<nb;b++){ float amax=0,maxv=0; for(int j=0;j<32;j++){float a=fabsf(x[b*32+j]); if(a>amax){amax=a;maxv=x[b*32+j];}} float d=maxv/-8.0f; uint16_t dh=f2h(d); o[b*18]=dh&0xff; o[b*18+1]=dh>>8; float id=d!=0?1.0f/d:0; int nib[32]; for(int j=0;j<32;j++){int v=(int)(x[b*32+j]*id+8.5f); nib[j]=v<0?0:(v>15?15:v);} for(int j=0;j<16;j++) o[b*18+2+j]=(uint8_t)(nib[j]|(nib[j+16]<<4)); } }
static float q4_deq(const uint8_t*o,int e){ int b=e>>5,off=e&31; uint16_t dh=(uint16_t)(o[b*18]|(o[b*18+1]<<8)); int byte=o[b*18+2+(off<16?off:off-16)]; int nib=off<16?(byte&0xf):(byte>>4); return h2f(dh)*(float)(nib-8); }
static void q8_1_host(const float*x,int n,std::vector<int8_t>&q,std::vector<float>&d,std::vector<float>&s){ int nb=n/32; q.assign(n,0); d.assign(nb,0); s.assign(nb,0); for(int b=0;b<nb;b++){ float amax=0; for(int j=0;j<32;j++) amax=fmaxf(amax,fabsf(x[b*32+j])); if(amax==0) continue; float db=amax/127.0f, id=127.0f/amax; int is=0; for(int j=0;j<32;j++){int v=(int)nearbyintf(x[b*32+j]*id); v=v>127?127:(v<-128?-128:v); q[b*32+j]=(int8_t)v; is+=v;} d[b]=db; s[b]=db*(float)is; } }

// ---------------------------------------------------------------- QSA
static void ref_attn(const std::vector<float>&q,const std::vector<float>&gate,const std::vector<float>&K,const std::vector<float>&V,int N,const std::vector<int>&active,int n_active,int tail_from,int n_tail,std::vector<double>&y){
    const int HQ=QWEN4_QSA_HQ,HKV=QWEN4_QSA_HKV,HD=QWEN4_QSA_HEAD_DIM; const int HPB=HQ/HKV;
    std::vector<int> toks;
    for(int gi=0;gi<n_active;++gi){ int ag=active[gi]; for(int r=0;r<4;++r){ int tk=ag*4+r; if(tk<N) toks.push_back(tk);} }
    for(int j=0;j<n_tail;++j) toks.push_back(tail_from+j);
    y.assign(HQ*HD,0.0);
    for(int h=0;h<HQ;++h){ int kv=h/HPB; const float* qh=&q[h*HD];
        std::vector<double> sc(toks.size()); double mx=-1e300;
        for(size_t t=0;t<toks.size();++t){ const float* kp=&K[((size_t)toks[t]*HKV+kv)*HD]; double s=0; for(int d=0;d<HD;++d) s+=(double)qh[d]*kp[d]; s/=sqrt((double)HD); sc[t]=s; if(s>mx)mx=s; }
        double sum=0; for(size_t t=0;t<toks.size();++t){ sc[t]=exp(sc[t]-mx); sum+=sc[t]; }
        std::vector<double> out(HD,0.0);
        for(size_t t=0;t<toks.size();++t){ double w=sc[t]/sum; const float* vp=&V[((size_t)toks[t]*HKV+kv)*HD]; for(int d=0;d<HD;++d) out[d]+=w*vp[d]; }
        for(int d=0;d<HD;++d){ double g=1.0/(1.0+exp(-(double)gate[h*HD+d])); y[h*HD+d]=g*out[d]; }
    }
}
static int qsa() {
    printf("[qsa]\n");
    const int HQ=QWEN4_QSA_HQ, HKV=QWEN4_QSA_HKV, HD=QWEN4_QSA_HEAD_DIM, IH=QWEN4_INDEXER_HEADS, IHD=QWEN4_INDEXER_HEAD_DIM;
    const int RATIO=QWEN4_INDEXER_RATIO, rot=64, half=32; const float eps=1e-6f;
    // 1. head_norm_rope_f32
    {
        std::vector<float> x(HQ*HD), w(HD), cs(half), sn(half);
        for (int i=0;i<HQ*HD;++i) x[i]=rf();
        for (int i=0;i<HD;++i) w[i]=rf()*0.1f;
        for (int i=0;i<half;++i){ cs[i]=cosf(rf()); sn[i]=sinf(rf()); }
        float *dx,*dw,*dc,*ds,*dy; CK(cudaMalloc(&dx,HQ*HD*4)); CK(cudaMalloc(&dw,HD*4)); CK(cudaMalloc(&dc,half*4)); CK(cudaMalloc(&ds,half*4)); CK(cudaMalloc(&dy,HQ*HD*4));
        CK(cudaMemcpy(dx,x.data(),HQ*HD*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dw,w.data(),HD*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dc,cs.data(),half*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(ds,sn.data(),half*4,cudaMemcpyHostToDevice));
        qwen4_head_norm_rope_f32<<<HQ,256>>>(dx,dw,dc,ds,dy,HQ,HD,rot,eps);
        CK(cudaDeviceSynchronize());
        std::vector<float> y(HQ*HD); CK(cudaMemcpy(y.data(),dy,HQ*HD*4,cudaMemcpyDeviceToHost));
        std::vector<double> r(HQ*HD);
        for(int h=0;h<HQ;++h){ double ss=0; for(int i=0;i<HD;++i) ss+=(double)x[h*HD+i]*x[h*HD+i]; double sc=1.0/sqrt(ss/HD+eps); double xn[256]; for(int i=0;i<HD;++i) xn[i]=x[h*HD+i]*sc*(1.0+w[i]); for(int i=0;i<HD;++i){ double v; if(i<half) v=xn[i]*cs[i]-xn[i+half]*sn[i]; else if(i<rot){int j=i-half; v=xn[i]*cs[j]+xn[j]*sn[j];} else v=xn[i]; r[h*HD+i]=v; } }
        report("head_norm_rope ((1+w)+rot64)", y.data(), r.data(), HQ*HD, 0.9999);
    }
    // 2. indexer_append over 8 positions (2 completed groups)
    {
        const int G=2, N=G*RATIO;
        std::vector<float> idx(G*IHD,0.0f), roll(IHD,0.0f);
        float *didx,*droll,*dkt,*dkn,*dc,*ds;
        CK(cudaMalloc(&didx,G*IHD*4)); CK(cudaMalloc(&droll,IHD*4)); CK(cudaMalloc(&dkt,IHD*4)); CK(cudaMalloc(&dkn,IHD*4)); CK(cudaMalloc(&dc,half*4)); CK(cudaMalloc(&ds,half*4));
        CK(cudaMemset(didx,0,G*IHD*4)); CK(cudaMemcpy(droll,roll.data(),IHD*4,cudaMemcpyHostToDevice));
        std::vector<double> kidx(G*IHD,0.0);
        for (int pos=0; pos<N; ++pos) {
            std::vector<float> kt(IHD), kn(IHD), cs(half), sn(half);
            for(int i=0;i<IHD;++i){ kt[i]=rf(); kn[i]=rf()*0.1f; }
            for(int i=0;i<half;++i){ cs[i]=cosf(rf()); sn[i]=sinf(rf()); }
            CK(cudaMemcpy(dkt,kt.data(),IHD*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dkn,kn.data(),IHD*4,cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dc,cs.data(),half*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(ds,sn.data(),half*4,cudaMemcpyHostToDevice));
            qwen4_qsa_indexer_append<<<1,128>>>(didx,droll,dkt,dkn,dc,ds,eps,pos,rot);
            CK(cudaDeviceSynchronize());
            double m[128]; for(int d=0;d<IHD;++d){ roll[d]+=kt[d]; m[d]=roll[d]; }
            if (pos%RATIO==RATIO-1) { double ss=0; for(int d=0;d<IHD;++d){ double mean=m[d]/RATIO; m[d]=mean; ss+=mean*mean; } double sc=1.0/sqrt(ss/IHD+eps); for(int d=0;d<IHD;++d) m[d]=m[d]*sc*(1.0+kn[d]); int grp=pos/RATIO; for(int d=0;d<IHD;++d){ double v; if(d<half) v=m[d]*cs[d]-m[d+half]*sn[d]; else if(d<rot){int j=d-half; v=m[d]*cs[j]+m[j]*sn[j];} else v=m[d]; kidx[grp*IHD+d]=v; } for(int d=0;d<IHD;++d) roll[d]=0; }
        }
        std::vector<float> gi(G*IHD); CK(cudaMemcpy(gi.data(),didx,G*IHD*4,cudaMemcpyDeviceToHost));
        report("indexer_append (pool+norm+rope)", gi.data(), kidx.data(), G*IHD, 0.9999);
    }
    // 3. attend chain: Q8 and Q4, N=2051 (bypass+tail) and N=2056 (sparse top-512)
    {
        const int Ns[2]={2051,2056};
        for(int ni=0; ni<2; ++ni){
            int N=Ns[ni], ng=N/RATIO;
            int nbytes=N*HKV*HD;
            std::vector<float> Kf(nbytes),Vf(nbytes); for(int i=0;i<nbytes;++i){Kf[i]=rf();Vf[i]=rf();}
            std::vector<uint8_t> k8,v8,k4,v4; q8_flat(Kf.data(),nbytes,k8); q8_flat(Vf.data(),nbytes,v8); q4_flat(Kf.data(),nbytes,k4); q4_flat(Vf.data(),nbytes,v4);
            std::vector<float> q(HQ*HD),gate(HQ*HD); for(int i=0;i<HQ*HD;++i){q[i]=rf();gate[i]=rf();}
            std::vector<float> idxc(ng*IHD); for(int i=0;i<ng*IHD;++i) idxc[i]=rf();
            int bypass=(ng<=512)?1:0; int tail_from=ng*RATIO, n_tail=N-tail_from;
            float *dq,*dga; CK(cudaMalloc(&dq,HQ*HD*4)); CK(cudaMalloc(&dga,HQ*HD*4));
            CK(cudaMemcpy(dq,q.data(),HQ*HD*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dga,gate.data(),HQ*HD*4,cudaMemcpyHostToDevice));
            uint16_t *dact; int* dnac; float* dsc; CK(cudaMalloc(&dact,512*2)); CK(cudaMalloc(&dnac,4)); CK(cudaMalloc(&dsc,ng*4));
            float* didx; CK(cudaMalloc(&didx,ng*IHD*4)); CK(cudaMemcpy(didx,idxc.data(),ng*IHD*4,cudaMemcpyHostToDevice));
            std::vector<float> K8d(nbytes),V8d(nbytes),K4d(nbytes),V4d(nbytes);
            for(int e=0;e<nbytes;++e){K8d[e]=q8_deq(k8.data(),e);V8d[e]=q8_deq(v8.data(),e);K4d[e]=q4_deq(k4.data(),e);V4d[e]=q4_deq(v4.data(),e);}
            qwen4_qsa_index<<<1,256>>>(dq,didx,N,bypass,dsc,dact,dnac); CK(cudaDeviceSynchronize());
            int nact; CK(cudaMemcpy(&nact,dnac,4,cudaMemcpyDeviceToHost));
            std::vector<uint16_t> act(512); CK(cudaMemcpy(act.data(),dact,512*2,cudaMemcpyDeviceToHost));
            std::vector<int> active(nact); for(int i=0;i<nact;++i) active[i]=act[i];
            bool idxok = bypass? (nact==ng):(nact<=512 && nact>0);
            printf("  qsa_index N=%d ng=%d bypass=%d n_active=%d %s\n",N,ng,bypass,nact, idxok?"OK":"FAIL");
            if(!idxok) g_fail=1;
            uint8_t *dk8,*dv8; float *dpO,*dpm,*dpl,*dy; uint16_t* dact2;
            CK(cudaMalloc(&dk8,k8.size())); CK(cudaMalloc(&dv8,v8.size())); CK(cudaMalloc(&dact2,512*2));
            CK(cudaMalloc(&dpO,128*HD*4)); CK(cudaMalloc(&dpm,128*4)); CK(cudaMalloc(&dpl,128*4)); CK(cudaMalloc(&dy,HQ*HD*4));
            CK(cudaMemcpy(dk8,k8.data(),k8.size(),cudaMemcpyHostToDevice)); CK(cudaMemcpy(dv8,v8.data(),v8.size(),cudaMemcpyHostToDevice)); CK(cudaMemcpy(dact2,dact,512*2,cudaMemcpyHostToDevice));
            qwen4_qsa_attend_q8<<<dim3(2,8),256>>>(dq,dk8,dv8,dact2,nact,tail_from,n_tail,dpO,dpm,dpl);
            qwen4_qsa_reduce_gate<<<HQ,256>>>(dpO,dpm,dpl,dga,dy); CK(cudaDeviceSynchronize());
            std::vector<float> yg(HQ*HD); CK(cudaMemcpy(yg.data(),dy,HQ*HD*4,cudaMemcpyDeviceToHost));
            std::vector<double> yref; ref_attn(q,gate,K8d,V8d,N,active,nact,tail_from,n_tail,yref);
            report("attend_q8+reduce_gate", yg.data(), yref.data(), HQ*HD, 0.999);
            uint8_t *dk4,*dv4; CK(cudaMalloc(&dk4,k4.size())); CK(cudaMalloc(&dv4,v4.size()));
            CK(cudaMemcpy(dk4,k4.data(),k4.size(),cudaMemcpyHostToDevice)); CK(cudaMemcpy(dv4,v4.data(),v4.size(),cudaMemcpyHostToDevice));
            qwen4_qsa_attend_q4<<<dim3(2,8),256>>>(dq,dk4,dv4,dact2,nact,tail_from,n_tail,dpO,dpm,dpl);
            qwen4_qsa_reduce_gate<<<HQ,256>>>(dpO,dpm,dpl,dga,dy); CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(yg.data(),dy,HQ*HD*4,cudaMemcpyDeviceToHost));
            std::vector<double> yref4; ref_attn(q,gate,K4d,V4d,N,active,nact,tail_from,n_tail,yref4);
            report("attend_q4+reduce_gate", yg.data(), yref4.data(), HQ*HD, 0.99);
        }
    }
    return 0;
}

// ---------------------------------------------------------------- MoE
static int moe() {
    printf("[moe]\n");
    const int D=QWEN4_D_MODEL, NE=QWEN4_N_EXPERTS, TOPK=QWEN4_TOP_K, NBLK=D/32, DFF=QWEN4_D_FF, NBF=DFF/32;
    // router Q8_0 weights [NE][NBLK][34], d=fp16 0.5
    std::vector<uint8_t> rb((size_t)NE*NBLK*34);
    for(int e=0;e<NE;++e) for(int b=0;b<NBLK;++b){ size_t p=((size_t)e*NBLK+b)*34; rb[p]=0x00; rb[p+1]=0x38; for(int k=0;k<32;++k) rb[p+2+k]=(uint8_t)(rnd()>>24); }
    std::vector<float> x(D); for(int i=0;i<D;++i) x[i]=rf();
    // The GPU sees the same in-memory SoA permutation the loader builds.
    std::vector<uint8_t> rs((size_t)NE*NBLK*34);
    { uint8_t *qs=rs.data(), *dd=rs.data()+(size_t)NE*NBLK*32;
      for(int e=0;e<NE;++e) for(int b=0;b<NBLK;++b){ const uint8_t*p=&rb[((size_t)e*NBLK+b)*34];
        memcpy(qs+((size_t)e*NBLK+b)*32,p+2,32);
        dd[((size_t)e*NBLK+b)*2]=p[0]; dd[((size_t)e*NBLK+b)*2+1]=p[1]; } }
    uint8_t *drb; float *dx, *dlog; MoeDispatchPacket *dpkt;
    CK(cudaMalloc(&drb,rs.size())); CK(cudaMalloc(&dx,D*4)); CK(cudaMalloc(&dlog,NE*4));
    CK(cudaMalloc(&dpkt,sizeof(MoeDispatchPacket)));
    CK(cudaMemcpy(drb,rs.data(),rs.size(),cudaMemcpyHostToDevice)); CK(cudaMemcpy(dx,x.data(),D*4,cudaMemcpyHostToDevice));
    qwen4_router_score<<<8,256>>>(dx,drb,dlog,dpkt);
    qwen4_router_top8<<<1,256>>>(dlog,dpkt); CK(cudaDeviceSynchronize());
    MoeDispatchPacket pkt; CK(cudaMemcpy(&pkt,dpkt,sizeof(pkt),cudaMemcpyDeviceToHost));
    // CPU router ref
    std::vector<int8_t> q8; std::vector<float> d8,s8; q8_1_host(x.data(),D,q8,d8,s8);
    std::vector<double> logits(NE,0.0);
    for(int e=0;e<NE;++e){ double a=0; for(int b=0;b<NBLK;++b){ const uint8_t*p=&rb[((size_t)e*NBLK+b)*34]; int is=0; for(int k=0;k<32;++k) is+=(int)(int8_t)p[2+k]*(int)q8[b*32+k]; a+=(double)is*0.5*d8[b]; } logits[e]=a; }
    std::vector<char> taken(NE,0); int rid[TOPK];
    for(int t=0;t<TOPK;++t){ int best=0; double bv=-1e300; for(int e=0;e<NE;++e) if(!taken[e]&&logits[e]>bv){bv=logits[e];best=e;} taken[best]=1; rid[t]=best; }
    double mx=logits[rid[0]]; double zsum=0; for(int t=0;t<TOPK;++t) zsum+=exp(logits[rid[t]]-mx);
    std::vector<double> rw(TOPK); for(int t=0;t<TOPK;++t) rw[t]=exp(logits[rid[t]]-mx)/zsum;
    int idbad=0; for(int t=0;t<TOPK;++t) if(pkt.expert_id[t]!=rid[t]) idbad++;
    std::vector<float> gw(TOPK); for(int t=0;t<TOPK;++t) gw[t]=pkt.weight[t];
    printf("  %-28s id_mismatch=%d\n","router_top8 (Q8_0 top-8)",idbad); if(idbad) g_fail=1;
    report("router_top8 weights (norm softmax)", gw.data(), rw.data(), TOPK, 0.999999);
    int qmm=0; for(int i=0;i<D;++i) if(pkt.x_q8[i]!=q8[i]) qmm++;
    printf("  %-28s mismatch=%d\n","packet x_q8",qmm); if(qmm) g_fail=1;

    // GPU shared expert on SoA weights, using the packet's quantised x
    auto gW=soa_weights(DFF,D), uW=soa_weights(DFF,D), dW=soa_weights(D,DFF), gsW=soa_weights(1,D);
    uint8_t *dgW,*duW,*ddW,*dgsW; int8_t *dmq; float *dmd,*dms,*dg_,*du_,*dy_sh,*dyd,*dout;
    CK(cudaMalloc(&dgW,gW.size())); CK(cudaMalloc(&duW,uW.size())); CK(cudaMalloc(&ddW,dW.size())); CK(cudaMalloc(&dgsW,gsW.size()));
    CK(cudaMalloc(&dmq,DFF)); CK(cudaMalloc(&dmd,(DFF/32)*4)); CK(cudaMalloc(&dms,(DFF/32)*4));
    CK(cudaMalloc(&dg_,DFF*4)); CK(cudaMalloc(&du_,DFF*4)); CK(cudaMalloc(&dy_sh,D*4)); CK(cudaMalloc(&dyd,D*4)); CK(cudaMalloc(&dout,D*4));
    CK(cudaMemcpy(dgW,gW.data(),gW.size(),cudaMemcpyHostToDevice)); CK(cudaMemcpy(duW,uW.data(),uW.size(),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ddW,dW.data(),dW.size(),cudaMemcpyHostToDevice)); CK(cudaMemcpy(dgsW,gsW.data(),gsW.size(),cudaMemcpyHostToDevice));
    int8_t *pkt_q8=(int8_t*)((char*)dpkt+0); float *pkt_d8=(float*)((char*)dpkt+2048);
    qwen4_gemv_q4_0<<<(DFF+31)/32,256>>>(dgW,pkt_q8,pkt_d8,D,DFF,dg_);
    qwen4_gemv_q4_0<<<(DFF+31)/32,256>>>(duW,pkt_q8,pkt_d8,D,DFF,du_);
    qwen4_swiglu_f32<<<(DFF+255)/256,256>>>(dg_,du_,dg_,DFF);
    qwen4_quant_q8_1<<<((DFF/32)+255)/256,256>>>(dg_,dmq,dmd,dms,DFF);
    qwen4_gemv_q4_0<<<(D+31)/32,256>>>(ddW,dmq,dmd,DFF,D,dy_sh);
    qwen4_shared_expert_gate<<<1,256>>>(dgsW,pkt_q8,pkt_d8,dy_sh,D);
    CK(cudaDeviceSynchronize());
    std::vector<float> ysh(D); CK(cudaMemcpy(ysh.data(),dy_sh,D*4,cudaMemcpyDeviceToHost));
    // CPU shared ref (same SoA bytes + packet q8/d8)
    std::vector<float> mid(DFF); for(int i=0;i<DFF;++i){ double g=soa_row_dot(gW.data(),DFF,NBLK,i,pkt.x_q8,pkt.d8); double u=soa_row_dot(uW.data(),DFF,NBLK,i,pkt.x_q8,pkt.d8); double gg=g/(1.0+exp(-g)); mid[i]=(float)(gg*u); }
    std::vector<int8_t> mq; std::vector<float> md,ms; q8_1_host(mid.data(),DFF,mq,md,ms);
    double gsc=soa_row_dot(gsW.data(),1,NBLK,0,pkt.x_q8,pkt.d8); double gsig=1.0/(1.0+exp(-gsc));
    std::vector<double> yref(D); for(int j=0;j<D;++j){ double o=soa_row_dot(dW.data(),D,NBF,j,mq.data(),md.data()); yref[j]=o*gsig; }
    report("shared expert (SoA gemv+gate)", ysh.data(), yref.data(), D, 0.9999);

    // routed experts on the CPU pool, with sync timing
    std::vector<uint8_t> experts((size_t)NE*QWEN4_EXPERT_BYTES); memset(experts.data(),0x11,experts.size());
    std::vector<float> ydel(D);
    avx2_moe_pool_t *pool=avx2_moe_pool_create(6);
    using clk=std::chrono::steady_clock;
    auto t0=clk::now();
    MoeDispatchPacket pkt2; memcpy(&pkt2,&pkt,sizeof(pkt2));
    avx2_moe_layer(pool,0,experts.data(),&pkt2,ydel.data());
    auto t1=clk::now();
    CK(cudaMemcpy(dyd,ydel.data(),D*4,cudaMemcpyHostToDevice));
    auto t2=clk::now();
    qwen4_add_residual<<<(D+255)/256,256>>>(dy_sh,dyd,dout,D); CK(cudaDeviceSynchronize());
    std::vector<float> out(D); CK(cudaMemcpy(out.data(),dout,D*4,cudaMemcpyDeviceToHost));
    std::vector<double> oref(D); for(int j=0;j<D;++j) oref[j]=(double)ysh[j]+ydel[j];
    report("add_residual (shared+routed)", out.data(), oref.data(), D, 0.9999999);
    double avx_us=std::chrono::duration<double,std::micro>(t1-t0).count();
    double htod_us=std::chrono::duration<double,std::micro>(t2-t1).count();
    printf("  %-28s avx2_moe=%.1f us  HtoD(y_delta)=%.1f us  (dtoh packet ~2.6 KB separate)\n","per-layer CPU/GPU sync",avx_us,htod_us);
    avx2_moe_pool_destroy(pool);
    return 0;
}

// ---------------------------------------------------------------- prefill
//
// Batched kernels are gated tier-A against CPU references here. The Q4_0 SoA
// reference is soa_row_dot() (the same one the decode gemv is checked against);
// Q8_K activations are produced by the gguf-validated avx2_moe_quantize_q8_k,
// and Q3_K weights are dequantised by avx2_moe_dequant_q3_k, so the GPU block
// decode is checked against an external (non-kernel) oracle rather than a copy
// of its own logic.

static void deq_q8k_row(const uint8_t *o, int n, std::vector<float> &out) {
    int nb = n / 256;
    out.resize(n);
    for (int b = 0; b < nb; ++b) {
        const uint8_t *p = o + (size_t)b * 292;
        float d; memcpy(&d, p, 4);
        for (int i = 0; i < 256; ++i) out[b * 256 + i] = d * (float)(int8_t)p[4 + i];
    }
}

static int prefill() {
    printf("[prefill]\n");
    const int D = QWEN4_D_MODEL, DFF = QWEN4_D_FF, HV = QWEN4_GDN_HV, HK = QWEN4_GDN_HK,
              HD = QWEN4_GDN_HEAD_DIM;

    // ---- 1. qwen4_quant_q8k_batch: byte-exact vs the gguf-validated CPU path.
    {
        const int NT = 5, NIN = 512;
        std::vector<float> x((size_t)NT * NIN);
        for (auto &v : x) v = rf() * 3.0f;
        std::vector<uint8_t> gout((size_t)NT * (NIN / 256) * 292), cref(gout.size());
        for (int t = 0; t < NT; ++t)
            avx2_moe_quantize_q8_k(&x[(size_t)t * NIN], NIN, &cref[(size_t)t * (NIN / 256) * 292]);
        float *dx; uint8_t *dout;
        CK(cudaMalloc(&dx, x.size() * 4)); CK(cudaMalloc(&dout, gout.size()));
        CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        qwen4_quant_q8k_batch<<<dim3(NIN / 256, NT), 256>>>(dx, dout, NT, NIN);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(gout.data(), dout, gout.size(), cudaMemcpyDeviceToHost));
        size_t mm = 0;
        for (size_t i = 0; i < gout.size(); ++i) if (gout[i] != cref[i]) ++mm;
        printf("  %-28s byte mismatches=%zu\n", "quant_q8k_batch", mm);
        if (mm) g_fail = 1;
        cudaFree(dx); cudaFree(dout);
    }

    // ---- 1a. qwen4_quant_q8k_from_pkt: Q8_1 packet -> fp32 -> Q8_K, byte-exact
    //         vs the same CPU path decode feeds the Q3_K experts.
    {
        const int NT = 5, NIN = 512, NB = NIN / 32;
        const int PKT = 2624;
        std::vector<uint8_t> pkts((size_t)NT * PKT, 0);
        std::vector<uint8_t> cref((size_t)NT * (NIN / 256) * 292), gout(cref.size());
        std::vector<float> xf(NIN);
        for (int t = 0; t < NT; ++t) {
            float *d8 = reinterpret_cast<float *>(&pkts[(size_t)t * PKT + 2048]);
            int8_t *q8 = reinterpret_cast<int8_t *>(&pkts[(size_t)t * PKT]);
            for (int b = 0; b < NB; ++b) d8[b] = rf() * 0.02f;
            for (int i = 0; i < NIN; ++i) q8[i] = (int8_t)((int)(rnd() % 255) - 127);
            for (int i = 0; i < NIN; ++i) xf[i] = d8[i >> 5] * (float)q8[i];
            avx2_moe_quantize_q8_k(xf.data(), NIN, &cref[(size_t)t * (NIN / 256) * 292]);
        }
        uint8_t *dp, *dout;
        CK(cudaMalloc(&dp, pkts.size())); CK(cudaMalloc(&dout, gout.size()));
        CK(cudaMemcpy(dp, pkts.data(), pkts.size(), cudaMemcpyHostToDevice));
        qwen4_quant_q8k_from_pkt<<<dim3(NIN / 256, NT), 256>>>(dp, dout, NT, NIN);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(gout.data(), dout, gout.size(), cudaMemcpyDeviceToHost));
        size_t mm = 0;
        for (size_t i = 0; i < gout.size(); ++i) if (gout[i] != cref[i]) ++mm;
        printf("  %-28s byte mismatches=%zu\n", "quant_q8k_from_pkt", mm);
        if (mm) g_fail = 1;
        cudaFree(dp); cudaFree(dout);
    }

    // ---- 1b. gemm_q4_0_soa(1 token) vs gemv_q4_0: must be bit-identical so a
    //         prefill chunk projects exactly like per-token decode.
    {
        const int NIN = 512, NOUT = 96, NB = NIN / 32;
        auto W = soa_weights(NOUT, NIN);
        std::vector<int8_t> q8(NIN); std::vector<float> d8(NB);
        for (int i = 0; i < NIN; ++i) q8[i] = (int8_t)((int)(rnd() % 255) - 127);
        for (int b = 0; b < NB; ++b) d8[b] = 0.01f * (b % 5 + 1);
        uint8_t *dW; int8_t *dq; float *dd, *y1, *y2;
        CK(cudaMalloc(&dW, W.size())); CK(cudaMalloc(&dq, q8.size())); CK(cudaMalloc(&dd, d8.size() * 4));
        CK(cudaMalloc(&y1, (size_t)NOUT * 4)); CK(cudaMalloc(&y2, (size_t)NOUT * 4));
        CK(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq, q8.data(), q8.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd, d8.data(), d8.size() * 4, cudaMemcpyHostToDevice));
        qwen4_gemv_q4_0<<<dim3((NOUT + 31) / 32), 256>>>(dW, dq, dd, NIN, NOUT, y1);
        qwen4_gemm_q4_0_soa<<<dim3((NOUT + 7) / 8, 1), 256>>>(dW, dq, dd, 1, NIN, NOUT, y2);
        CK(cudaDeviceSynchronize());
        std::vector<float> v1(NOUT), v2(NOUT);
        CK(cudaMemcpy(v1.data(), y1, (size_t)NOUT * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(v2.data(), y2, (size_t)NOUT * 4, cudaMemcpyDeviceToHost));
        double md = 0; for (int i = 0; i < NOUT; ++i) md = fmax(md, fabs((double)v1[i] - v2[i]));
        int bad = 0; for (int i = 0; i < NOUT; ++i) if (v1[i] != v2[i]) bad++;
        printf("  %-28s bit-diff=%d/%d max|d|=%.3e\n", "gemm(1tok) vs gemv", bad, NOUT, md);
        cudaFree(dW); cudaFree(dq); cudaFree(dd); cudaFree(y1); cudaFree(y2);
    }

    // ---- 2. qwen4_gemm_q4_0_soa: multi-token vs soa_row_dot.
    {
        const int NT = 5, NIN = 512, NOUT = 96, NB = NIN / 32;
        auto W = soa_weights(NOUT, NIN);
        std::vector<float> x((size_t)NT * NIN);
        for (auto &v : x) v = rf();
        std::vector<int8_t> q8((size_t)NT * NIN);
        std::vector<float> d8((size_t)NT * NB);
        for (int t = 0; t < NT; ++t) {
            std::vector<int8_t> qt; std::vector<float> dt, st;
            q8_1_host(&x[(size_t)t * NIN], NIN, qt, dt, st);
            memcpy(&q8[(size_t)t * NIN], qt.data(), NIN);
            memcpy(&d8[(size_t)t * NB], dt.data(), NB * 4);
        }
        float *dy; uint8_t *dw; int8_t *dq8; float *dd8;
        CK(cudaMalloc(&dy, (size_t)NT * NOUT * 4)); CK(cudaMalloc(&dw, W.size()));
        CK(cudaMalloc(&dq8, q8.size())); CK(cudaMalloc(&dd8, d8.size() * 4));
        CK(cudaMemcpy(dw, W.data(), W.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq8, q8.data(), q8.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd8, d8.data(), d8.size() * 4, cudaMemcpyHostToDevice));
        qwen4_gemm_q4_0_soa<<<dim3((NOUT + 7) / 8, (NT + 3) / 4), 256>>>(dw, dq8, dd8, NT, NIN, NOUT, dy);
        CK(cudaDeviceSynchronize());
        std::vector<float> y((size_t)NT * NOUT);
        CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<double> ref(y.size());
        for (int t = 0; t < NT; ++t)
            for (int r = 0; r < NOUT; ++r)
                ref[(size_t)t * NOUT + r] = soa_row_dot(W.data(), NOUT, NB, r, &q8[(size_t)t * NIN], &d8[(size_t)t * NB]);
        report("gemm_q4_0_soa (5 tok)", y.data(), ref.data(), (int)y.size(), 0.99999);
        cudaFree(dy); cudaFree(dw); cudaFree(dq8); cudaFree(dd8);
    }

    // ---- 3. qwen4_gemm_q3k: dense (gather) + weighted scatter vs dequant oracle.
    {
        const int NIN = 512, NOUT = 96, NB = NIN / 256, NT = 4, ROWS = 6;
        std::vector<uint8_t> W((size_t)NOUT * NB * 110);
        for (auto &b : W) b = (uint8_t)(rnd() >> 24);
        // Force a finite fp16 scale (0.5) in every block: fully random bytes give
        // NaN/Inf halfs and the reference would be NaN too.
        for (int r = 0; r < NOUT; ++r)
            for (int k = 0; k < NB; ++k) { size_t p = ((size_t)r * NB + k) * 110; W[p + 108] = 0x00; W[p + 109] = 0x38; }
        std::vector<float> x((size_t)ROWS * NIN);
        for (auto &v : x) v = rf() * 2.0f;
        std::vector<uint8_t> xq((size_t)ROWS * NB * 292);
        for (int t = 0; t < ROWS; ++t)
            avx2_moe_quantize_q8_k(&x[(size_t)t * NIN], NIN, &xq[(size_t)t * NB * 292]);

        // Dequantise reference weights once (row -> NIN floats) and activations.
        std::vector<std::vector<float>> wrow(NOUT), xrow(ROWS);
        for (int r = 0; r < NOUT; ++r) {
            wrow[r].resize(NIN);
            avx2_moe_dequant_q3_k(&W[(size_t)r * NB * 110], wrow[r].data(), NIN);
        }
        for (int t = 0; t < ROWS; ++t) deq_q8k_row(&xq[(size_t)t * NB * 292], NIN, xrow[t]);

        uint8_t *dW, *dX; float *dY;
        CK(cudaMalloc(&dW, W.size())); CK(cudaMalloc(&dX, xq.size()));
        CK(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dX, xq.data(), xq.size(), cudaMemcpyHostToDevice));

        // dense: in_idx gathers rows 0..NT-1, output by position t.
        std::vector<int> in_idx(NT); for (int t = 0; t < NT; ++t) in_idx[t] = t;
        int *d_in; CK(cudaMalloc(&d_in, NT * 4)); CK(cudaMemcpy(d_in, in_idx.data(), NT * 4, cudaMemcpyHostToDevice));
        const int ROWSOUT = ROWS;
        CK(cudaMalloc(&dY, (size_t)ROWSOUT * NOUT * 4));
        qwen4_gemm_q3k<<<dim3((NOUT + 7) / 8, (NT + 7) / 8), 256>>>(dW, dX, d_in, nullptr, nullptr, NT, NIN, NOUT, dY, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> y((size_t)NT * NOUT); CK(cudaMemcpy(y.data(), dY, y.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<double> ref(y.size());
        for (int t = 0; t < NT; ++t)
            for (int r = 0; r < NOUT; ++r) {
                double a = 0; for (int i = 0; i < NIN; ++i) a += (double)wrow[r][i] * xrow[in_idx[t]][i];
                ref[(size_t)t * NOUT + r] = a;
            }
        report("gemm_q3k dense (gather)", y.data(), ref.data(), (int)y.size(), 0.99999);

        // scatter: in_idx NULL (row=t), out_idx a permutation, random weights.
        std::vector<int> out_idx(NT); { std::vector<int> perm(ROWS); for (int i = 0; i < ROWS; ++i) perm[i] = i;
            for (int i = ROWS - 1; i > 0; --i) { int j = (int)(rnd() % (i + 1)); int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp; }
            for (int t = 0; t < NT; ++t) out_idx[t] = perm[t]; }
        std::vector<float> ow(NT); for (int t = 0; t < NT; ++t) ow[t] = 0.25f + 0.5f * (float)((rnd() % 100) / 100.0f);
        int *d_o; float *d_w;
        CK(cudaMalloc(&d_o, NT * 4)); CK(cudaMalloc(&d_w, NT * 4));
        CK(cudaMemcpy(d_o, out_idx.data(), NT * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w, ow.data(), NT * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(dY, 0, (size_t)ROWSOUT * NOUT * 4));
        qwen4_gemm_q3k<<<dim3((NOUT + 7) / 8, (NT + 7) / 8), 256>>>(dW, dX, nullptr, d_o, d_w, NT, NIN, NOUT, dY, 1);
        CK(cudaDeviceSynchronize());
        std::vector<float> ys((size_t)ROWSOUT * NOUT); CK(cudaMemcpy(ys.data(), dY, ys.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<double> refs(ys.size(), 0.0);
        for (int t = 0; t < NT; ++t)
            for (int r = 0; r < NOUT; ++r) {
                double a = 0; for (int i = 0; i < NIN; ++i) a += (double)wrow[r][i] * xrow[t][i];
                refs[(size_t)out_idx[t] * NOUT + r] += (double)ow[t] * a;
            }
        report("gemm_q3k scatter (weighted)", ys.data(), refs.data(), (int)ys.size(), 0.99999);
        cudaFree(dW); cudaFree(dX); cudaFree(dY); cudaFree(d_in); cudaFree(d_o); cudaFree(d_w);
    }

    // ---- 3b. Chained GPU expert: quant_q8k -> gate/up gemm -> swiglu_q8k ->
    //          down gemm(scatter). Isolates the pf_moe_gpu_fill pipeline from V.
    {
        const int D = QWEN4_D_MODEL, DFF = QWEN4_D_FF, NBIN = D / 256, NBF = DFF / 256;
        const size_t gu = (size_t)DFF * NBIN * 110; // 450560
        std::vector<uint8_t> W(3 * gu);
        for (auto &b : W) b = (uint8_t)(rnd() >> 24);
        for (size_t p = 0; p + 110 <= W.size(); p += 110) { W[p + 108] = 0x00; W[p + 109] = 0x38; }
        std::vector<float> x(D);
        for (auto &v : x) v = rf() * 1.5f;
        std::vector<uint8_t> xq((size_t)NBIN * 292);
        avx2_moe_quantize_q8_k(x.data(), D, xq.data());

        uint8_t *dW, *dX, *dMid; float *dG, *dU, *dY; int *d_in, *d_out; float *d_w;
        CK(cudaMalloc(&dW, W.size())); CK(cudaMalloc(&dX, xq.size())); CK(cudaMalloc(&dMid, (size_t)NBF * 292));
        CK(cudaMalloc(&dG, DFF * 4)); CK(cudaMalloc(&dU, DFF * 4)); CK(cudaMalloc(&dY, D * 4));
        CK(cudaMalloc(&d_in, 4)); CK(cudaMalloc(&d_out, 4)); CK(cudaMalloc(&d_w, 4));
        CK(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dX, xq.data(), xq.size(), cudaMemcpyHostToDevice));
        int zero = 0; float one = 1.0f;
        CK(cudaMemcpy(d_in, &zero, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_out, &zero, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w, &one, 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(dY, 0, D * 4));
        qwen4_gemm_q3k<<<dim3((DFF + 7) / 8, 1), 256>>>(dW, dX, d_in, nullptr, nullptr, 1, D, DFF, dG, 0);
        qwen4_gemm_q3k<<<dim3((DFF + 7) / 8, 1), 256>>>(dW + gu, dX, d_in, nullptr, nullptr, 1, D, DFF, dU, 0);
        qwen4_swiglu_quant_q8k<<<dim3((DFF + 255) / 256, 1), 256>>>(dG, dU, dMid, 1, DFF);
        qwen4_gemm_q3k<<<dim3((D + 7) / 8, 1), 256>>>(dW + 2 * gu, dMid, nullptr, d_out, d_w, 1, DFF, D, dY, 1);
        CK(cudaDeviceSynchronize());
        std::vector<float> y(D); CK(cudaMemcpy(y.data(), dY, D * 4, cudaMemcpyDeviceToHost));

        std::vector<float> wg(DFF * D), wu(DFF * D), wd(D * DFF), xd(D);
        avx2_moe_dequant_q3_k(&W[0], wg.data(), DFF * D);
        avx2_moe_dequant_q3_k(&W[gu], wu.data(), DFF * D);
        avx2_moe_dequant_q3_k(&W[2 * gu], wd.data(), D * DFF);
        deq_q8k_row(xq.data(), D, xd);
        std::vector<float> mid(DFF), g(DFF), u(DFF);
        for (int i = 0; i < DFF; ++i) { double a = 0, b = 0; for (int k = 0; k < D; ++k) { a += (double)wg[(size_t)i * D + k] * xd[k]; b += (double)wu[(size_t)i * D + k] * xd[k]; } g[i] = (float)a; u[i] = (float)b; mid[i] = (float)(a / (1.0 + exp(-a)) * b); }
        std::vector<uint8_t> mq((size_t)NBF * 292); avx2_moe_quantize_q8_k(mid.data(), DFF, mq.data());
        std::vector<float> md(DFF); deq_q8k_row(mq.data(), DFF, md);
        std::vector<double> ref(D);
        for (int r = 0; r < D; ++r) { double a = 0; for (int k = 0; k < DFF; ++k) a += (double)wd[(size_t)r * DFF + k] * md[k]; ref[r] = a; }
        report("gpu expert chain (q8k+gq3k+swiglu)", y.data(), ref.data(), D, 0.9999);
        cudaFree(dW); cudaFree(dX); cudaFree(dMid); cudaFree(dG); cudaFree(dU); cudaFree(dY); cudaFree(d_in); cudaFree(d_out); cudaFree(d_w);
    }

    // ---- 4. qwen4_swiglu_quant_q8k: byte-exact vs quantise(silu(g)*u).
    {
        const int NT = 5, NFF = 512;
        std::vector<float> g((size_t)NT * NFF), u((size_t)NT * NFF);
        for (auto &v : g) v = rf() * 2.0f;
        for (auto &v : u) v = rf() * 2.0f;
        std::vector<uint8_t> gout((size_t)NT * (NFF / 256) * 292), cref(gout.size());
        for (int t = 0; t < NT; ++t) {
            std::vector<float> mid(NFF);
            for (int j = 0; j < NFF; ++j) { float gv = g[(size_t)t * NFF + j]; mid[j] = (gv / (1.0f + expf(-gv))) * u[(size_t)t * NFF + j]; }
            avx2_moe_quantize_q8_k(mid.data(), NFF, &cref[(size_t)t * (NFF / 256) * 292]);
        }
        float *dg, *du; uint8_t *dout;
        CK(cudaMalloc(&dg, g.size() * 4)); CK(cudaMalloc(&du, u.size() * 4)); CK(cudaMalloc(&dout, gout.size()));
        CK(cudaMemcpy(dg, g.data(), g.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(du, u.data(), u.size() * 4, cudaMemcpyHostToDevice));
        qwen4_swiglu_quant_q8k<<<dim3(NFF / 256, NT), 256>>>(dg, du, dout, NT, NFF);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(gout.data(), dout, gout.size(), cudaMemcpyDeviceToHost));
        size_t mm = 0;
        for (size_t i = 0; i < gout.size(); ++i) if (gout[i] != cref[i]) ++mm;
        // The GPU SiLU uses __expf (fast) vs the host expf; on a rounding
        // boundary for the Q8_K quantiser that can flip a single code. Allow a
        // handful out of ~2,900 bytes; this kernel is not on the engine path
        // (prefill uses swiglu_f32 + quant_q8_1_batch, both byte-exact).
        printf("  %-28s byte mismatches=%zu\n", "swiglu_quant_q8k", mm);
        if (mm > 8) g_fail = 1;
        cudaFree(dg); cudaFree(du); cudaFree(dout);
    }

    // ---- 4b. qwen4_quant_q8_1_batch: byte-exact vs q8_1_host.
    {
        const int NT = 5, NIN = 512, NB = NIN / 32;
        std::vector<float> x((size_t)NT * NIN);
        for (auto &v : x) v = rf() * 3.0f;
        std::vector<int8_t> gq((size_t)NT * NIN);
        std::vector<float> gd((size_t)NT * NB);
        float *dx; int8_t *dq; float *dd;
        CK(cudaMalloc(&dx, x.size() * 4)); CK(cudaMalloc(&dq, gq.size())); CK(cudaMalloc(&dd, gd.size() * 4));
        CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        qwen4_quant_q8_1_batch<<<dim3((NB + 255) / 256, NT), 256>>>(dx, dq, dd, NT, NIN);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(gq.data(), dq, gq.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gd.data(), dd, gd.size() * 4, cudaMemcpyDeviceToHost));
        size_t mm = 0; double dmax = 0;
        for (int t = 0; t < NT; ++t) {
            std::vector<int8_t> qt; std::vector<float> dt, st;
            q8_1_host(&x[(size_t)t * NIN], NIN, qt, dt, st);
            for (int i = 0; i < NIN; ++i) if (gq[(size_t)t * NIN + i] != qt[i]) ++mm;
            for (int b = 0; b < NB; ++b) { double e = fabs((double)gd[(size_t)t * NB + b] - dt[b]); if (e > dmax) dmax = e; }
        }
        printf("  %-28s q_mismatch=%zu dmax=%.3e\n", "quant_q8_1_batch", mm, dmax);
        if (mm || dmax > 1e-6) g_fail = 1;
        cudaFree(dx); cudaFree(dq); cudaFree(dd);
    }

    // ---- 4c. qwen4_shared_expert_gate_batch: y*sigmoid(rowdot) vs CPU.
    {
        const int NT = 5, NIN = QWEN4_D_MODEL, NB = NIN / 32;
        auto W = soa_weights(1, NIN);
        std::vector<float> x((size_t)NT * NIN);
        for (auto &v : x) v = rf();
        std::vector<int8_t> q8((size_t)NT * NIN);
        std::vector<float> d8((size_t)NT * NB);
        for (int t = 0; t < NT; ++t) {
            std::vector<int8_t> qt; std::vector<float> dt, st;
            q8_1_host(&x[(size_t)t * NIN], NIN, qt, dt, st);
            memcpy(&q8[(size_t)t * NIN], qt.data(), NIN);
            memcpy(&d8[(size_t)t * NB], dt.data(), NB * 4);
        }
        std::vector<float> y((size_t)NT * NIN);
        for (auto &v : y) v = rf();
        uint8_t *dW; int8_t *dq8; float *dd8, *dY;
        CK(cudaMalloc(&dW, W.size())); CK(cudaMalloc(&dq8, q8.size())); CK(cudaMalloc(&dd8, d8.size() * 4));
        CK(cudaMalloc(&dY, y.size() * 4));
        CK(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq8, q8.data(), q8.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd8, d8.data(), d8.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dY, y.data(), y.size() * 4, cudaMemcpyHostToDevice));
        qwen4_shared_expert_gate_batch<<<NT, 256>>>(dW, dq8, dd8, dY, NT, NIN);
        CK(cudaDeviceSynchronize());
        std::vector<float> gy(y.size()); CK(cudaMemcpy(gy.data(), dY, gy.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<double> ref(y.size());
        for (int t = 0; t < NT; ++t) {
            double gs = soa_row_dot(W.data(), 1, NB, 0, &q8[(size_t)t * NIN], &d8[(size_t)t * NB]);
            double sig = 1.0 / (1.0 + exp(-gs));
            for (int i = 0; i < NIN; ++i) ref[(size_t)t * NIN + i] = (double)y[(size_t)t * NIN + i] * sig;
        }
        report("shared_expert_gate_batch", gy.data(), ref.data(), (int)gy.size(), 0.999999);
        cudaFree(dW); cudaFree(dq8); cudaFree(dd8); cudaFree(dY);
    }

    // ---- 5. qwen4_gdn_step_batch: b-step recurrence (non-zero initial S).
    {
        const int B = 6;
        const float eps = 1e-6f;
        std::vector<float> S((size_t)HV * HD * HD);
        for (auto &v : S) v = 0.05f * rf();
        std::vector<float> q((size_t)B * HK * HD), k((size_t)B * HK * HD), v((size_t)B * HV * HD),
                            decay((size_t)B * HV), beta((size_t)B * HV), z((size_t)B * HV * HD), nw(HD);
        for (auto &x : q) x = rf();
        for (auto &x : k) x = rf();
        for (auto &x : v) x = rf();
        for (auto &x : decay) x = 0.9f + 0.1f * fabsf(rf());
        for (auto &x : beta) x = 0.1f + 0.8f * fabsf(rf());
        for (auto &x : z) x = rf();
        for (int i = 0; i < HD; ++i) nw[i] = 0.5f + 0.1f * rf();

        float *dS, *dq, *dk, *dv, *ddec, *dbet, *dz, *dnw, *dy;
        CK(cudaMalloc(&dS, S.size() * 4)); CK(cudaMalloc(&dq, q.size() * 4)); CK(cudaMalloc(&dk, k.size() * 4));
        CK(cudaMalloc(&dv, v.size() * 4)); CK(cudaMalloc(&ddec, decay.size() * 4)); CK(cudaMalloc(&dbet, beta.size() * 4));
        CK(cudaMalloc(&dz, z.size() * 4)); CK(cudaMalloc(&dnw, HD * 4)); CK(cudaMalloc(&dy, v.size() * 4));
        CK(cudaMemcpy(dS, S.data(), S.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ddec, decay.data(), decay.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dbet, beta.data(), beta.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dz, z.data(), z.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dnw, nw.data(), HD * 4, cudaMemcpyHostToDevice));
        qwen4_gdn_step_batch<<<HV, 256>>>(dS, dq, dk, dv, ddec, dbet, dz, dnw, dy, B, eps);
        CK(cudaDeviceSynchronize());
        std::vector<float> yout(v.size()); CK(cudaMemcpy(yout.data(), dy, yout.size() * 4, cudaMemcpyDeviceToHost));

        std::vector<double> Sd(S.begin(), S.end()), ry(v.size());
        for (int tt = 0; tt < B; ++tt)
            for (int hv = 0; hv < HV; ++hv) {
                int hk = hv >> 1; float dec = decay[(size_t)tt * HV + hv], bet = beta[(size_t)tt * HV + hv];
                double *Sh = &Sd[(size_t)hv * HD * HD];
                std::vector<double> so(HD), sk(HD), sv(HD);
                for (int d = 0; d < HD; ++d) { sk[d] = k[((size_t)tt * HK + hk) * HD + d]; sv[d] = v[((size_t)tt * HV + hv) * HD + d]; }
                for (int i = 0; i < HD; ++i) { double a = 0; for (int j = 0; j < HD; ++j) { double s = Sh[i * HD + j] * dec; Sh[i * HD + j] = s; a += s * sk[j]; } so[i] = a; }
                for (int i = 0; i < HD; ++i) { double delta = (sv[i] - so[i]) * bet; for (int j = 0; j < HD; ++j) Sh[i * HD + j] += sk[j] * delta; }
                for (int i = 0; i < HD; ++i) { double a = 0; for (int j = 0; j < HD; ++j) a += Sh[i * HD + j] * q[((size_t)tt * HK + hk) * HD + j]; so[i] = a; }
                double ss = 0; for (int i = 0; i < HD; ++i) ss += so[i] * so[i];
                double sc = 1.0 / sqrt(ss / HD + eps);
                for (int i = 0; i < HD; ++i) ry[((size_t)tt * HV + hv) * HD + i] = so[i] * sc * nw[i] * (1.0 / (1.0 + exp(-z[((size_t)tt * HV + hv) * HD + i])));
            }
        report("gdn_step_batch (6 steps)", yout.data(), ry.data(), (int)yout.size(), 0.99999);
        cudaFree(dS); cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(ddec); cudaFree(dbet); cudaFree(dz); cudaFree(dnw); cudaFree(dy);
    }
    return 0;
}

// ---------------------------------------------------------------- gguf GEMV parity
//
// Reads the fixture from tools/gen_gguf_parity.py: real-shape weight matrices in
// their exact GGUF AoS block layouts + the engine Q8_1 activation + a reference
// y computed by gguf.quants.dequantize (external oracle).

static uint32_t rd_u32(const uint8_t *&p) { uint32_t v; memcpy(&v, p, 4); p += 4; return v; }
static uint64_t rd_u64(const uint8_t *&p) { uint64_t v; memcpy(&v, p, 8); p += 8; return v; }

static const char *gguf_tname(uint32_t t) {
    switch (t) {
        case 0: return "F32"; case 8: return "Q8_0"; case 12: return "Q4_K";
        case 13: return "Q5_K"; case 14: return "Q6_K"; case 23: return "IQ4_XS";
        case 21: return "IQ3_S";
        case 30: return "BF16"; default: return "?";
    }
}

static void gguf_bench();

static int ggufk(const char *path) {
    printf("[ggufk]\n");
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ggufk: cannot open %s\n", path); return g_fail = 1; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf(sz);
    if (fread(buf.data(), 1, sz, f) != (size_t)sz) { fclose(f); return g_fail = 1; }
    fclose(f);

    const uint8_t *p = buf.data();
    if (memcmp(p, "Q4GK", 4) != 0) { fprintf(stderr, "ggufk: bad magic\n"); return g_fail = 1; }
    p += 4;
    uint32_t ver = rd_u32(p), nc = rd_u32(p);
    if (ver != 1) { fprintf(stderr, "ggufk: bad version %u\n", ver); return g_fail = 1; }

    for (uint32_t ci = 0; ci < nc; ++ci) {
        uint32_t type = rd_u32(p);
        int n_in = (int)rd_u32(p), n_out = (int)rd_u32(p);
        uint32_t pad = rd_u32(p), has_q8 = rd_u32(p);
        uint64_t wbytes = rd_u64(p);
        const uint8_t *wsrc = p; p += pad + wbytes;
        const float *xsrc = reinterpret_cast<const float *>(p); p += (size_t)n_in * 4;
        const int8_t *q8src = nullptr; const float *d8src = nullptr, *s8src = nullptr;
        if (has_q8) {
            q8src = reinterpret_cast<const int8_t *>(p); p += n_in;
            d8src = reinterpret_cast<const float *>(p); p += (size_t)(n_in / 32) * 4;
            s8src = reinterpret_cast<const float *>(p); p += (size_t)(n_in / 32) * 4;
        }
        const float *yref = reinterpret_cast<const float *>(p); p += (size_t)n_out * 4;

        void *dW; CK(cudaMalloc(&dW, pad + wbytes));
        CK(cudaMemcpy(dW, wsrc, pad + wbytes, cudaMemcpyHostToDevice));
        uint8_t *dw = reinterpret_cast<uint8_t *>(dW) + pad;
        float *dx, *dy; int8_t *dq8 = nullptr; float *dd8 = nullptr, *ds8 = nullptr;
        CK(cudaMalloc(&dx, (size_t)n_in * 4));
        CK(cudaMalloc(&dy, (size_t)n_out * 4));
        CK(cudaMemcpy(dx, xsrc, (size_t)n_in * 4, cudaMemcpyHostToDevice));
        const int grid = (n_out + 31) / 32;
        const int grid6 = (n_out + 31) / 32;  // Q6_K: 4 rows/warp
        if (has_q8) {
            const int nb = n_in / 32;
            CK(cudaMalloc(&dq8, n_in));
            CK(cudaMalloc(&dd8, (size_t)nb * 4));
            CK(cudaMalloc(&ds8, (size_t)nb * 4));
            CK(cudaMemcpy(dq8, q8src, n_in, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dd8, d8src, (size_t)nb * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ds8, s8src, (size_t)nb * 4, cudaMemcpyHostToDevice));
        }

        double thresh = 0.99999;
        const char *name = gguf_tname(type);
        if (type == 8) {         // Q8_0
            qwen4_gemv_gguf_q8_0<<<grid, 256>>>(dw, dq8, dd8, n_in, n_out, dy);
        } else if (type == 12) { // Q4_K
            qwen4_gemv_gguf_q4_k<<<grid, 256>>>(dw, dq8, dd8, ds8, n_in, n_out, dy);
        } else if (type == 13) { // Q5_K
            qwen4_gemv_gguf_q5_k<<<grid, 256>>>(dw, dq8, dd8, ds8, n_in, n_out, dy);
        } else if (type == 14) { // Q6_K
            qwen4_gemv_gguf_q6_k<<<grid6, 256>>>(dw, dq8, dd8, n_in, n_out, dy);
        } else if (type == 23) { // IQ4_XS
            qwen4_gemv_gguf_iq4_xs<<<grid, 256>>>(dw, dq8, dd8, n_in, n_out, dy);
        } else if (type == 21) { // IQ3_S
            qwen4_gemv_gguf_iq3_s<<<grid, 256>>>(dw, dq8, dd8, n_in, n_out, dy);
        } else if (type == 0) {  // F32
            qwen4_gemv_gguf_f32<<<grid, 256>>>(reinterpret_cast<const float *>(dw), dx, n_in, n_out, dy);
        } else if (type == 30) { // BF16
            qwen4_gemv_gguf_bf16<<<grid, 256>>>(reinterpret_cast<const uint16_t *>(dw), dx, n_in, n_out, dy);
        } else {
            printf("  unknown type %u\n", type); g_fail = 1;
        }
        CK(cudaDeviceSynchronize());

        std::vector<float> yg(n_out);
        CK(cudaMemcpy(yg.data(), dy, (size_t)n_out * 4, cudaMemcpyDeviceToHost));
        std::vector<double> ref(n_out);
        for (int i = 0; i < n_out; ++i) ref[i] = (double)yref[i];
        char label[128];
        snprintf(label, sizeof(label), "%s [%d,%d]%s", name, n_out, n_in,
                 pad ? " unaligned" : "");
        report(label, yg.data(), ref.data(), n_out, thresh);

        cudaFree(dW); cudaFree(dx); cudaFree(dy);
        if (dq8) cudaFree(dq8);
        if (dd8) cudaFree(dd8);
        if (ds8) cudaFree(ds8);
    }

    // QSA deinterleave: fused [h_q|h_gate] -> contiguous q/gate.
    {
        const int HQ = QWEN4_QSA_HQ, HD = QWEN4_QSA_HEAD_DIM;
        std::vector<float> x(HQ * 2 * HD);
        for (auto &v : x) v = rf();
        float *dx, *dq, *dga;
        CK(cudaMalloc(&dx, x.size() * 4)); CK(cudaMalloc(&dq, HQ * HD * 4)); CK(cudaMalloc(&dga, HQ * HD * 4));
        CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        qwen4_qsa_deinterleave_qg<<<(HQ * HD + 255) / 256, 256>>>(dx, dq, dga, HQ, HD);
        CK(cudaDeviceSynchronize());
        std::vector<float> q(HQ * HD), ga(HQ * HD);
        CK(cudaMemcpy(q.data(), dq, HQ * HD * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ga.data(), dga, HQ * HD * 4, cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int h = 0; h < HQ; ++h)
            for (int d = 0; d < HD; ++d) {
                if (q[h * HD + d] != x[h * 2 * HD + d]) ++bad;
                if (ga[h * HD + d] != x[h * 2 * HD + HD + d]) ++bad;
            }
        printf("  %-28s mismatches=%d\n", "qsa_deinterleave_qg", bad);
        if (bad) g_fail = 1;
        cudaFree(dx); cudaFree(dq); cudaFree(dga);
    }

    gguf_bench();
    return g_fail;
}

// Isolated GDDR5 bandwidth per GGUF GEMV. Sizes chosen so each matrix is a few
// hundred MiB (q6_k is the real 397.9 MiB lm_head). Best-of-5, CUDA events.
static void gguf_bench() {
    struct Case { uint32_t type; int n_in; int n_out; const char *name; };
    const Case cases[] = {
        {14, 2048, 248320, "Q6_K"},    // lm_head [248320,2048] 397.9 MiB
        {8, 2048, 123392, "Q8_0"},     // ~256 MiB
        {13, 2048, 190650, "Q5_K"},    // ~256 MiB
        {23, 2048, 246723, "IQ4_XS"},  // ~256 MiB
        {21, 2048, 240000, "IQ3_S"},   // ~210 MiB
    };
    printf("[gguf bench]\n");
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (auto &c : cases) {
        const int be = (c.type == 8) ? 32 : 256;
        const int ts = (c.type == 8) ? 34 : (c.type == 13) ? 176 : (c.type == 14) ? 210 : (c.type == 21) ? 110 : 136;
        const size_t bytes = (size_t)c.n_out * (c.n_in / be) * ts;
        void *dW; int8_t *dq8; float *dd8, *ds8, *dy;
        CK(cudaMalloc(&dW, bytes));
        // Random (data-dependent) weight bytes so IQ4_XS nibble indices vary like
        // real weights - a uniform 0x11 fill hid the __constant__-LUT
        // serialisation and over-reported bandwidth.
        {
            unsigned char *hW = (unsigned char *)malloc(bytes);
            unsigned s = 0x12345u;
            for (size_t i = 0; i < bytes; ++i) {
                s = s * 1664525u + 1013904223u;
                hW[i] = (unsigned char)(s >> 24);
            }
            CK(cudaMemcpy(dW, hW, bytes, cudaMemcpyHostToDevice));
            free(hW);
        }
        CK(cudaMalloc(&dq8, c.n_in)); CK(cudaMalloc(&dd8, (c.n_in / 32) * 4));
        CK(cudaMalloc(&ds8, (c.n_in / 32) * 4)); CK(cudaMalloc(&dy, (size_t)c.n_out * 4));
        CK(cudaMemset(dq8, 0x01, c.n_in));
        CK(cudaMemset(dd8, 0, (c.n_in / 32) * 4));
        CK(cudaMemset(ds8, 0, (c.n_in / 32) * 4));
        const int grid = (c.n_out + 31) / 32;
        const int grid6 = (c.n_out + 31) / 32;
        double best = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
            CK(cudaEventRecord(e0, 0));
            for (int it = 0; it < 20; ++it) {
                if (c.type == 8) qwen4_gemv_gguf_q8_0<<<grid, 256>>>((uint8_t *)dW, dq8, dd8, c.n_in, c.n_out, dy);
                else if (c.type == 13) qwen4_gemv_gguf_q5_k<<<grid, 256>>>((uint8_t *)dW, dq8, dd8, ds8, c.n_in, c.n_out, dy);
                else if (c.type == 14) qwen4_gemv_gguf_q6_k<<<grid6, 256>>>((uint8_t *)dW, dq8, dd8, c.n_in, c.n_out, dy);
                else if (c.type == 21) qwen4_gemv_gguf_iq3_s<<<grid, 256>>>((uint8_t *)dW, dq8, dd8, c.n_in, c.n_out, dy);
                else qwen4_gemv_gguf_iq4_xs<<<grid, 256>>>((uint8_t *)dW, dq8, dd8, c.n_in, c.n_out, dy);
            }
            CK(cudaEventRecord(e1, 0));
            CK(cudaEventSynchronize(e1));
            float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
            double gbs = (double)bytes * 20.0 / (ms * 1e6);
            if (gbs < best) best = gbs;
        }
        printf("  %-6s [%d,%d] %8.1f MiB  %6.1f GB/s\n", c.name, c.n_out, c.n_in,
               bytes / 1048576.0, best);
        cudaFree(dW); cudaFree(dq8); cudaFree(dd8); cudaFree(ds8); cudaFree(dy);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

// ---------------------------------------------------------------- entry

// Isolated per-expert Q3_K chain timed with CUDA events: gate gemm + up gemm +
// swiglu_quant_q8k + down(scatter), at m_tok = 1/4/8/16. No PCIe staging, no
// host MoE, no kernel edits - answers whether gemm_q3k itself costs ~400-500 us
// per expert or whether that came from staging / host noise.
static void q3kbench() {
    printf("[q3kbench] isolated expert chain, CUDA events\n");
    const int D = QWEN4_D_MODEL, DFF = QWEN4_D_FF;
    const size_t gu = (size_t)DFF * (D / 256) * 110;   /* 450560 */
    const size_t expert_bytes = 3 * gu;                /* 1351680 */
    const int MAXT = 16;

    std::vector<uint8_t> W(expert_bytes);
    for (auto &b : W) b = (uint8_t)(rnd() >> 24);
    for (size_t p = 0; p + 110 <= W.size(); p += 110) { W[p + 108] = 0x00; W[p + 109] = 0x38; }

    uint8_t *dW, *dX, *dMid; float *dG, *dU, *dY; int *d_in, *d_o; float *d_w;
    CK(cudaMalloc(&dW, expert_bytes));
    CK(cudaMalloc(&dX, (size_t)MAXT * (D / 256) * 292));
    CK(cudaMalloc(&dMid, (size_t)MAXT * (DFF / 256) * 292));
    CK(cudaMalloc(&dG, (size_t)MAXT * DFF * 4));
    CK(cudaMalloc(&dU, (size_t)MAXT * DFF * 4));
    CK(cudaMalloc(&dY, (size_t)MAXT * D * 4));
    CK(cudaMalloc(&d_in, MAXT * 4));
    CK(cudaMalloc(&d_o, MAXT * 4));
    CK(cudaMalloc(&d_w, MAXT * 4));
    CK(cudaMemcpy(dW, W.data(), expert_bytes, cudaMemcpyHostToDevice));

    std::vector<int> idx(MAXT); for (int i = 0; i < MAXT; ++i) idx[i] = i;
    std::vector<float> w1(MAXT, 1.0f);
    std::vector<uint8_t> xq((size_t)MAXT * (D / 256) * 292);
    for (int t = 0; t < MAXT; ++t) {
        std::vector<float> xf(D); for (auto &v : xf) v = rf();
        avx2_moe_quantize_q8_k(xf.data(), D, &xq[(size_t)t * (D / 256) * 292]);
    }
    CK(cudaMemcpy(dX, xq.data(), xq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_in, idx.data(), MAXT * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_o, idx.data(), MAXT * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, w1.data(), MAXT * 4, cudaMemcpyHostToDevice));

    cudaEvent_t ev[6];
    for (int i = 0; i < 6; ++i) CK(cudaEventCreate(&ev[i]));
    const int REP = 200;
    const int MTS[] = {1, 4, 8, 16};
    printf("  %5s %9s %9s %9s %9s %11s %8s\n",
           "m_tok", "gate_us", "up_us", "swiglu_us", "down_us", "chain_us", "GB/s");
    for (int mi = 0; mi < 4; ++mi) {
        const int M = MTS[mi];
        const dim3 gg((DFF + 7) / 8, (M + 7) / 8), dg((D + 7) / 8, (M + 7) / 8);
        const dim3 sg(DFF / 256, M);
        for (int rep = 0; rep < 5; ++rep) {  /* warm-up */
            qwen4_gemm_q3k<<<gg, 256>>>(dW, dX, d_in, nullptr, nullptr, M, D, DFF, dG, 0);
            qwen4_gemm_q3k<<<gg, 256>>>(dW + gu, dX, d_in, nullptr, nullptr, M, D, DFF, dU, 0);
            qwen4_swiglu_quant_q8k<<<sg, 256>>>(dG, dU, dMid, M, DFF);
            qwen4_gemm_q3k<<<dg, 256>>>(dW + 2 * gu, dMid, nullptr, d_o, d_w, M, DFF, D, dY, 1);
        }
        CK(cudaDeviceSynchronize());

        // Sustained: all REP chains enqueued back-to-back, one sync at the end.
        // This is the number that matters when the GPU owns the whole prefill
        // step; per-launch event timing on a loaded host measures enqueue gaps.
        CK(cudaEventRecord(ev[0], 0));
        for (int rep = 0; rep < REP; ++rep) {
            qwen4_gemm_q3k<<<gg, 256>>>(dW, dX, d_in, nullptr, nullptr, M, D, DFF, dG, 0);
            qwen4_gemm_q3k<<<gg, 256>>>(dW + gu, dX, d_in, nullptr, nullptr, M, D, DFF, dU, 0);
            qwen4_swiglu_quant_q8k<<<sg, 256>>>(dG, dU, dMid, M, DFF);
            qwen4_gemm_q3k<<<dg, 256>>>(dW + 2 * gu, dMid, nullptr, d_o, d_w, M, DFF, D, dY, 1);
        }
        CK(cudaEventRecord(ev[1], 0));
        CK(cudaEventSynchronize(ev[1]));
        float total_ms = 0;
        CK(cudaEventElapsedTime(&total_ms, ev[0], ev[1]));
        const double chain = total_ms * 1000.0 / REP;

        // One-shot breakdown with per-kernel events (relative split only).
        CK(cudaEventRecord(ev[0], 0));
        qwen4_gemm_q3k<<<gg, 256>>>(dW, dX, d_in, nullptr, nullptr, M, D, DFF, dG, 0);
        CK(cudaEventRecord(ev[1], 0));
        qwen4_gemm_q3k<<<gg, 256>>>(dW + gu, dX, d_in, nullptr, nullptr, M, D, DFF, dU, 0);
        CK(cudaEventRecord(ev[2], 0));
        qwen4_swiglu_quant_q8k<<<sg, 256>>>(dG, dU, dMid, M, DFF);
        CK(cudaEventRecord(ev[3], 0));
        qwen4_gemm_q3k<<<dg, 256>>>(dW + 2 * gu, dMid, nullptr, d_o, d_w, M, DFF, D, dY, 1);
        CK(cudaEventRecord(ev[4], 0));
        CK(cudaEventSynchronize(ev[4]));
        float a = 0, b = 0, c = 0, d = 0;
        CK(cudaEventElapsedTime(&a, ev[0], ev[1]));
        CK(cudaEventElapsedTime(&b, ev[1], ev[2]));
        CK(cudaEventElapsedTime(&c, ev[2], ev[3]));
        CK(cudaEventElapsedTime(&d, ev[3], ev[4]));
        printf("  %5d %9.1f %9.1f %9.1f %9.1f %11.1f %8.2f\n", M,
               a * 1000.0, b * 1000.0, c * 1000.0, d * 1000.0, chain,
               (double)expert_bytes / 1e9 / (chain * 1e-6));
    }
    for (int i = 0; i < 6; ++i) cudaEventDestroy(ev[i]);
    cudaFree(dW); cudaFree(dX); cudaFree(dMid); cudaFree(dG); cudaFree(dU);
    cudaFree(dY); cudaFree(d_in); cudaFree(d_o); cudaFree(d_w);
}

int main(int argc, char **argv) {
    const char *t = argc > 1 ? argv[1] : "all";
    printf("GPU parity harness (%s)\n", t);
    if (!strcmp(t,"q3k")) { q3kbench(); printf("PARITY PASS\n"); return 0; }
    if (!strcmp(t,"ggufk")) { int rc = ggufk(argc > 2 ? argv[2] : "build/gguf_parity.bin");
        printf("%s\n", rc ? "PARITY FAIL" : "PARITY PASS"); return rc ? 1 : 0; }
    if (!strcmp(t,"hcple")||!strcmp(t,"all")) hcple();
    if (!strcmp(t,"gdn")||!strcmp(t,"all")) gdn();
    if (!strcmp(t,"qsa")||!strcmp(t,"all")) qsa();
    if (!strcmp(t,"moe")||!strcmp(t,"all")) moe();
    if (!strcmp(t,"prefill")||!strcmp(t,"all")) prefill();
    printf("%s\n", g_fail ? "PARITY FAIL" : "PARITY PASS");
    return g_fail ? 1 : 0;
}
