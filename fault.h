#ifndef MINIMA_FAULT_H
#define MINIMA_FAULT_H
#ifdef MINIMA_FAULT_TESTS
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
static inline int inject_fault(const char* name) {
    const char* selected = getenv("MINIMA_TEST_FAULT");
    if (!selected || strcmp(name, selected)) return 0;
    fprintf(stderr, "INJECTED %s\n", name);
    fflush(stderr);
    return 1;
}
#else
#define inject_fault(name) 0
#endif
#endif
