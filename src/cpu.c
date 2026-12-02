/* cpu.c - runtime ISA dispatch (x86-64 cpuid + OS XSAVE state; ARM64 hwcap). */
#include "tkc.h"
#include <stdint.h>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
#include <cpuid.h>

static uint64_t xgetbv0(void) {
    uint32_t eax, edx;
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0"   /* xgetbv */
                         : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
}
#elif defined(__aarch64__)
#include <sys/auxv.h>
#endif

void tkc_cpu_detect(tkc_cpuinfo *ci) {
    if (!ci) return;
    ci->avx2 = ci->fma = ci->f16c = ci->avx512f = ci->neon = 0;
    ci->has_threads = 1;
#ifdef TKC_NO_THREADS
    ci->has_threads = 0;
#endif
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return;
    int osxsave = (int)((c >> 27) & 1);
    int avx     = (int)((c >> 28) & 1);
    ci->fma  = (int)((c >> 12) & 1);
    ci->f16c = (int)((c >> 29) & 1);

    uint64_t xcr0 = 0;
    if (osxsave && avx) xcr0 = xgetbv0();
    int ymm = ((xcr0 & 0x6) == 0x6);   /* XMM + YMM state enabled by the OS */
    if (!ymm) { ci->fma = 0; ci->f16c = 0; }

    if (__get_cpuid_max(0, NULL) >= 7) {
        if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
            ci->avx2    = (int)((b >> 5) & 1);
            ci->avx512f = (int)((b >> 16) & 1);
        }
    }
    if (!ymm) ci->avx2 = 0;
    if ((xcr0 & 0xE6) != 0xE6) ci->avx512f = 0;   /* opmask/ZMM state */
#elif defined(__aarch64__)
    unsigned long h = getauxval(AT_HWCAP);
    ci->neon = (int)((h >> 1) & 1);             /* HWCAP_ASIMD */
#endif
}
