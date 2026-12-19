#include "platform.h"
#include "mapped_buffer.h"

bool mapped_buffer_create(MappedBuffer* b,size_t n) {
    if (!b || !n || n>INT64_MAX) return false;
    *b=(MappedBuffer){0};
    FILE* f=tmpfile();
    if (!f) return false;
    int fd=fileno(f);
    if (posix_fallocate(fd,0,(off_t)n)) { fclose(f); return false; }
    void* data=mmap(NULL,n,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
    fclose(f);
    if (data==MAP_FAILED) return false;
    b->data=data;
    b->size=n;
    return true;
}
void mapped_buffer_destroy(MappedBuffer* b) {
    if (!b) return;
    if (b->data) munmap(b->data,b->size);
    *b=(MappedBuffer){0};
}
