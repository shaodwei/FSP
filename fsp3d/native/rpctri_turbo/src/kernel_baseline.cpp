// Portable instantiation, built without any vector ISA flag so the module keeps
// running on machines without AVX.
#define RPCTRI_TURBO_KERNEL kernel_baseline
#include "kernel.inl"
