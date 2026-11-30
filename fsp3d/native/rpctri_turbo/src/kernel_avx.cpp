// Vector instantiation. Built with /arch:AVX (or -mavx); selected at runtime
// only when the CPU and the OS both support AVX state.
#define RPCTRI_TURBO_KERNEL kernel_avx
#include "kernel.inl"
