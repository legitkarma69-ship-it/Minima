#include "platform.h"
#include "fault.h"
#include "arena.h"
#include <string.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>


typedef union {
    struct { uint64_t magic; ArenaBudget* budget; size_t size; } fields;
    uint64_t alignment[4]; /* 32-byte header preserves malloc's x64 alignment. */
} BudgetAllocationHeader;
#define BUDGET_ALLOCATION_MAGIC UINT64_C(0x4D494E494D414D45)

static void budget_lock(ArenaBudget* budget) {
#ifdef _WIN32
    while (InterlockedCompareExchange((volatile LONG*)&budget->lock, 1, 0) != 0)
        Sleep(0);
#else
    while (__atomic_exchange_n(&budget->lock,1,__ATOMIC_ACQUIRE)) sched_yield();
#endif
}
static void budget_unlock(ArenaBudget* budget) {
#ifdef _WIN32
    InterlockedExchange((volatile LONG*)&budget->lock, 0);
#else
    __atomic_store_n(&budget->lock,0,__ATOMIC_RELEASE);
#endif
}
static bool budget_reserve(ArenaBudget* budget, size_t bytes, bool external) {
    if (!budget || bytes == 0) return true;
    budget_lock(budget);
    const size_t current = budget->committed + budget->external_committed;
    const bool overflow = current < budget->committed || bytes > SIZE_MAX - current;
    if (overflow || (budget->limit > 0 &&
        (current > budget->limit || bytes > budget->limit - current))) {
        budget->failed++;
        budget_unlock(budget);
        return false;
    }
    if (external) budget->external_committed += bytes;
    else budget->committed += bytes;
    const size_t total = budget->committed + budget->external_committed;
    if (total > budget->peak) budget->peak = total;
    budget_unlock(budget);
    return true;
}
static void budget_release(ArenaBudget* budget, size_t bytes, bool external) {
    if (!budget || bytes == 0) return;
    budget_lock(budget);
    size_t* current = external ? &budget->external_committed : &budget->committed;
    *current = *current >= bytes ? *current - bytes : 0;
    budget_unlock(budget);
}
void arena_budget_init(ArenaBudget* budget, size_t limit) {
    if (!budget) return;
    memset(budget, 0, sizeof(*budget));
    budget->limit = limit;
}
size_t arena_budget_total_committed(const ArenaBudget* budget) {
    if (!budget) return 0;
    if (budget->committed > SIZE_MAX - budget->external_committed) return SIZE_MAX;
    return budget->committed + budget->external_committed;
}
void* arena_budget_malloc(ArenaBudget* budget, size_t size) {
    if (size == 0) size = 1;
    if (size > SIZE_MAX - sizeof(BudgetAllocationHeader)) return NULL;
    if (!budget_reserve(budget, size, true)) {
        fprintf(stderr, "Engine memory budget reached: tracked heap request needs %.2f MiB. Increase --memory-budget-gb or reduce the model/tokenizer workload.\n",
            (double)size / (1024.0 * 1024.0));
        return NULL;
    }
    BudgetAllocationHeader* header =
        (BudgetAllocationHeader*)malloc(sizeof(BudgetAllocationHeader) + size);
    if (inject_fault("heap")) { free(header); header = NULL; }
    if (!header) { budget_release(budget, size, true); return NULL; }
    header->fields.magic = BUDGET_ALLOCATION_MAGIC;
    header->fields.budget = budget;
    header->fields.size = size;
    return (void*)(header + 1);
}
void* arena_budget_calloc(ArenaBudget* budget, size_t count, size_t size) {
    if (count != 0 && size > SIZE_MAX / count) return NULL;
    const size_t bytes = count * size;
    void* allocation = arena_budget_malloc(budget, bytes);
    if (allocation) memset(allocation, 0, bytes);
    return allocation;
}
void arena_budget_free(void* allocation) {
    if (!allocation) return;
    BudgetAllocationHeader* header = ((BudgetAllocationHeader*)allocation) - 1;
    if (header->fields.magic != BUDGET_ALLOCATION_MAGIC) return;
    ArenaBudget* budget = header->fields.budget;
    const size_t size = header->fields.size;
    header->fields.magic = 0;
    budget_release(budget, size, true);
    free(header);
}

bool arena_init_with_budget(Arena* a, size_t size, ArenaBudget* budget) {
    if (!a || size == 0) return false;

    memset(a, 0, sizeof(*a));

#ifdef _WIN32
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    if (info.dwPageSize == 0) return false;

    a->base = (uint8_t*)VirtualAlloc(NULL, size,
        MEM_RESERVE, PAGE_NOACCESS);
    if (!a->base) return false;

    a->page_size = (size_t)info.dwPageSize;
#else
    long page=sysconf(_SC_PAGESIZE);
    if (page<=0) return false;
    a->page_size=(size_t)page;
    void* base=mmap(NULL,size,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if (base==MAP_FAILED) return false;
    a->base=base;
#endif
    a->committed = 0;
    a->budget = budget;

    a->size = size;
    a->used = 0;
    a->peak = 0;
    return true;
}

bool arena_init(Arena* a, size_t size) {
    return arena_init_with_budget(a, size, NULL);
}

#ifdef MINIMA_ARENA_DIAGNOSTICS
/* One aligned header per payload, with independent length validation.
   Walk only committed bytes, even if a length or cursor was overwritten. */
enum { PREFIX = 64, TRAILER = 16, FENCE = 0xA5 };

static bool check_guards(const Arena* a, size_t mark) {
    if (!a || !a->base || mark > a->used || a->used > a->committed ||
        a->committed > a->size) return false;
    size_t cursor = 0;
    bool boundary = mark == 0;
    while (cursor < a->used) {
        const size_t padding = (64 - cursor % 64) % 64;
        if (a->used - cursor < padding + PREFIX + TRAILER) return false;
        const size_t start = cursor + padding;
        const uint8_t* header = a->base + start;
        size_t lengths[2];
        memcpy(lengths, header, sizeof lengths);
        const size_t n = lengths[0];
        if (!n || lengths[1] != ~n || n > a->used - start - PREFIX - TRAILER) {
            fprintf(stderr, "Arena damaged header at offset %zu\n", start);
            return false;
        }
        for (size_t i = sizeof lengths; i < PREFIX; ++i) {
            if (header[i] != FENCE) {
                fprintf(stderr, "Arena underrun at payload %zu (%zu bytes)\n", start + PREFIX, n);
                return false;
            }
        }
        for (size_t i = 0; i < TRAILER; ++i) {
            if (header[PREFIX + n + i] != FENCE) {
                fprintf(stderr, "Arena overrun at payload %zu (%zu bytes)\n", start + PREFIX, n);
                return false;
            }
        }
        cursor = start + PREFIX + n + TRAILER;
        if (cursor == mark) boundary = true;
    }
    return boundary;
}

bool arena_check(const Arena* a) {
    return check_guards(a, 0);
}

void arena_rewind(Arena* a, size_t mark) {
    if (!check_guards(a, mark)) {
        fprintf(stderr, "Arena integrity failure before rewind to %zu\n", mark);
        abort();
    }
    a->used = mark;
}
#endif

void arena_free(Arena* a) {
    if (!a || !a->base) return;

#ifdef MINIMA_ARENA_DIAGNOSTICS
    arena_rewind(a, 0);
#endif
#ifdef _WIN32
    VirtualFree(a->base, 0, MEM_RELEASE);
#else
    munmap(a->base,a->size);
#endif
    budget_release(a->budget, a->committed, false);
    memset(a, 0, sizeof(*a));
}

void* arena_alloc(Arena* a, size_t n) {
    if (!a || !a->base || n == 0) return NULL;

    const size_t align = 64;
    if (a->used > SIZE_MAX - (align - 1)) return NULL;
    const size_t offset = (a->used + (align - 1)) & ~(align - 1);
    if (offset > a->size || n > a->size - offset) return NULL;

#ifdef MINIMA_ARENA_DIAGNOSTICS
    if (a->size - offset - n < PREFIX + TRAILER) return NULL;
    const size_t end = offset + PREFIX + n + TRAILER;
#else
    const size_t end = offset + n;
#endif

    if (end > a->committed) {
        const size_t page = a->page_size;
        if (page == 0 || end > SIZE_MAX - (page - 1)) return NULL;
        const size_t commit_end = ((end + page - 1) / page) * page;
        if (commit_end > a->size) return NULL;

        const size_t commit_bytes = commit_end - a->committed;
        if (commit_bytes > 0) {
            if (!budget_reserve(a->budget, commit_bytes, false)) {
                fprintf(stderr,
                    "Engine memory budget reached: arena request needs another %.2f MiB. Increase --memory-budget-gb or reduce the model/batch/corpus workload.\n",
                    (double)commit_bytes / (1024.0 * 1024.0));
                return NULL;
            }
#ifdef _WIN32
            void* committed = inject_fault("commit") ? NULL : VirtualAlloc(a->base + a->committed,
                commit_bytes, MEM_COMMIT, PAGE_READWRITE);
#else
            void* committed = inject_fault("commit") ||
                mprotect(a->base+a->committed,commit_bytes,PROT_READ|PROT_WRITE)
                ? NULL : a->base+a->committed;
#endif
            if (!committed) {
                budget_release(a->budget, commit_bytes, false);
                fprintf(stderr, "Arena page commitment failed (OS error %lu).\n",
                    (unsigned long)GetLastError());
                return NULL;
            }
            a->committed = commit_end;
        }
    }

    uint8_t* ptr = a->base + offset;
#ifdef MINIMA_ARENA_DIAGNOSTICS
    const size_t lengths[2] = { n, ~n };
    memcpy(ptr, lengths, sizeof lengths);
    memset(ptr + sizeof lengths, FENCE, PREFIX - sizeof lengths);
    ptr += PREFIX;
    memset(ptr + n, FENCE, TRAILER);
#endif
    a->used = end;
    if (a->used > a->peak) a->peak = a->used;
    return ptr;
}

void* arena_alloc_zero(Arena* a, size_t n) {
    void* p = arena_alloc(a, n);
    if (p) memset(p, 0, n);
    return p;
}

void arena_reset(Arena* a) {
    if (a && a->base) arena_rewind(a, 0);
}

size_t arena_remaining(const Arena* a) {
    if (!a || a->used > a->size) return 0;
    return a->size - a->used;
}
