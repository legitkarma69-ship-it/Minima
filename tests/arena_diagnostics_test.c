#include "arena.h"
#include <stdio.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "Failed: %s\n", #expr); return 1; } } while (0)

int main(int argc, char** argv) {
    Arena a;
    ArenaBudget budget;
    arena_budget_init(&budget, 4096);
    CHECK(arena_init_with_budget(&a, 8192, &budget));
    unsigned char* p = arena_alloc_zero(&a, 17);
    CHECK(p && (uintptr_t)p % 64 == 0 && !p[0] && !p[16]);
    p[16] = 42;
    size_t mark = a.used;
    unsigned char* q = arena_alloc(&a, 64);
    CHECK(q && (uintptr_t)q % 64 == 0 && arena_check(&a));
    q[63] = 1;
    size_t peak = a.peak;
    CHECK(!arena_alloc(&a, SIZE_MAX) && !arena_alloc(&a, 0));
    CHECK(!arena_alloc(&a, 4096) && budget.failed == 1 && a.used == peak);
    CHECK(!arena_alloc(&a, a.size - a.used) && arena_check(&a));

    /* Simulate damage inside committed pages, invisible to ordinary ASan. */
    p[17] ^= 1;
    if (argc == 2) {
        if (!strcmp(argv[1], "reset")) arena_reset(&a);
        if (!strcmp(argv[1], "free")) arena_free(&a);
        if (!strcmp(argv[1], "rewind")) arena_rewind(&a, mark);
        return 2; /* Must abort before reaching this line. */
    }
    CHECK(!arena_check(&a));
    p[17] ^= 1;
    q[-1] ^= 1;
    CHECK(!arena_check(&a));
    q[-1] ^= 1;
    a.base[0] ^= 1;
    CHECK(!arena_check(&a));
    a.base[0] ^= 1;
    CHECK(arena_check(&a));
    arena_rewind(&a, mark);
    CHECK(a.used == mark && p[16] == 42 && arena_alloc(&a, 64) == q);
    arena_reset(&a);
    CHECK(!a.used && a.peak == peak && arena_alloc(&a, 17) == p);
    arena_free(&a);
    CHECK(!arena_budget_total_committed(&budget));
    puts("Arena diagnostics passed");
    return 0;
}
