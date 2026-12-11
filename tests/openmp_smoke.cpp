#include <omp.h>

#include <cstdio>

int main() {
    int sum = 0;
#pragma omp parallel
    {
#pragma omp critical
        sum += omp_get_thread_num();
    }

    const int threads = omp_get_max_threads();
    if (threads < 1 || sum < 0) {
        std::fprintf(stderr, "OpenMP smoke: FAIL\n");
        return 1;
    }
    std::printf("OpenMP smoke: PASS (%d thread(s), sum=%d)\n", threads, sum);
    return 0;
}
