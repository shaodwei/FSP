#ifndef MGM_PROFILE_H_
#define MGM_PROFILE_H_

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace mgm_profile {

typedef std::chrono::steady_clock clock_type;
typedef clock_type::time_point time_point;

inline bool enabled()
{
   static const bool value = []() {
      const char *setting = std::getenv("MGM_PROFILE");
      return setting && setting[0] != '\0' && setting[0] != '0';
   }();
   return value;
}

inline time_point now()
{
   return clock_type::now();
}

inline double elapsed_seconds(const time_point &start)
{
   return std::chrono::duration<double>(clock_type::now() - start).count();
}

inline void emit(const char *stage, const time_point &start,
                 long long pixels, long long labels,
                 int call = -1, int direction = -1)
{
   if (!enabled()) return;
   std::fprintf(stderr,
      "MGM_PROFILE stage=%s seconds=%.9f pixels=%lld labels=%lld call=%d direction=%d\n",
      stage, elapsed_seconds(start), pixels, labels, call, direction);
}

inline int next_cost_call()
{
   static int value = 0;
   return value++;
}

inline int next_aggregate_call()
{
   static int value = 0;
   return value++;
}

} // namespace mgm_profile

#endif // MGM_PROFILE_H_
