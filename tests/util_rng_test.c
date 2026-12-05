#include "util.h"

#include <limits.h>
#include <stdio.h>

int main(void) {
    Rng rng;
    rng_seed(&rng, UINT64_C(0x123456789abcdef0));
    for (int i = 0; i < 100000; ++i) {
        const int full_range = rng_int(&rng, INT_MIN, INT_MAX);
        if (full_range < INT_MIN || full_range > INT_MAX) {
            fprintf(stderr, "full-range rng_int result escaped int bounds\\n");
            return 1;
        }
        const int narrow_range = rng_int(&rng, -17, 23);
        if (narrow_range < -17 || narrow_range > 23) {
            fprintf(stderr, "bounded rng_int result escaped requested bounds\\n");
            return 1;
        }
    }
    if (rng_int(&rng, 7, 7) != 7 || rng_int(&rng, 9, 3) != 9) {
        fprintf(stderr, "rng_int degenerate-range behavior changed\\n");
        return 1;
    }
    puts("rng_int full-range overflow regression: PASS");
    return 0;
}
