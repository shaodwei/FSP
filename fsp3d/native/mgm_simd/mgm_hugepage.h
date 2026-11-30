/* Ask the kernel to back a large buffer with huge pages.
 *
 * A quarter-resolution cost volume is already ~100 MB, and the column-major
 * MGM passes walk it with a full image row of stride: with 4 KB pages the
 * second level TLB (a few thousand entries) covers only a few MB of it, so
 * nearly every pixel misses. Transparent huge pages are usually configured in
 * "madvise" mode, which means nothing happens unless we ask.
 *
 * This is advisory only: when the platform or the kernel configuration does
 * not support it the call is a no-op and everything still works.
 */
#ifndef MGM_HUGEPAGE_H_
#define MGM_HUGEPAGE_H_

#include <cstddef>
#include <cstdint>

#if defined(__unix__) || defined(__APPLE__)
#  include <sys/mman.h>
#endif

namespace mgm_hugepage {

static const size_t kHugeSize = size_t(2)*1024*1024;

inline void advise(void *pointer, size_t bytes)
{
#if defined(MADV_HUGEPAGE)
   if (!pointer || bytes < kHugeSize) return;
   const uintptr_t base = reinterpret_cast<uintptr_t>(pointer);
   const uintptr_t start = (base + kHugeSize - 1) & ~static_cast<uintptr_t>(kHugeSize - 1);
   const uintptr_t end = (base + bytes) & ~static_cast<uintptr_t>(kHugeSize - 1);
   if (end > start)
      madvise(reinterpret_cast<void*>(start), static_cast<size_t>(end - start),
              MADV_HUGEPAGE);
#else
   (void)pointer; (void)bytes;
#endif
}

} // namespace mgm_hugepage

#endif // MGM_HUGEPAGE_H_
