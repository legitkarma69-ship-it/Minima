#ifndef MINIMA_PLATFORM_H
#define MINIMA_PLATFORM_H
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#include <share.h>
#include <direct.h>
#else
#include <stdint.h>
#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/statvfs.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <unistd.h>
#include <dirent.h>
#include <fcntl.h>
#include <time.h>
#include <sched.h>
#define MAX_PATH 4096
#define Sleep(ms) usleep((ms)*1000u)
#define _access access
#define _mkdir(p) mkdir(p,0700)
#define _fseeki64 fseeko
#define _ftelli64 ftello
#define _fileno fileno
#define _commit fsync
#define _TRUNCATE 0
#define GetCurrentProcessId() ((unsigned long)getpid())
#define SetEnvironmentVariableA(k,v) (setenv(k,v,1)==0)
#define GetActiveProcessorCount(x) sysconf(_SC_NPROCESSORS_ONLN)
#define ERROR_FILE_NOT_FOUND ENOENT
#define ERROR_PATH_NOT_FOUND ENOTDIR
#define GetLastError() errno
#define FILE_ATTRIBUTE_DIRECTORY 1
#define INVALID_FILE_ATTRIBUTES ((unsigned)-1)
#define MOVEFILE_REPLACE_EXISTING 1
#define MOVEFILE_WRITE_THROUGH 2
#define DeleteFileA(p) (unlink(p)==0)
typedef unsigned DWORD;
static inline unsigned GetFileAttributesA(const char* path) {
    struct stat st;
    if (stat(path,&st)) return INVALID_FILE_ATTRIBUTES;
    return S_ISDIR(st.st_mode) ? FILE_ATTRIBUTE_DIRECTORY : 0;
}
static inline int fopen_s(FILE** fp,const char* path,const char* mode) {
    *fp=fopen(path,mode);
    return *fp ? 0 : errno;
}
static inline int _snprintf_s(char* dst,size_t size,int unused,const char* fmt,...) {
    (void)unused;
    va_list ap;
    va_start(ap,fmt);
    int n=vsnprintf(dst,size,fmt,ap);
    va_end(ap);
    return n<0 || (size_t)n>=size ? -1 : n;
}
static inline FILE* platform_stage(const char* path) {
    int fd=open(path,O_CREAT|O_RDWR|O_NOFOLLOW,0600);
    if (fd<0) return NULL;
    if (!flock(fd,LOCK_EX|LOCK_NB) && !ftruncate(fd,0)) {
        FILE* f=fdopen(fd,"w+b");
        if (f) return f;
    }
    close(fd);
    return NULL;
}
#define _fsopen(path,mode,share) platform_stage(path)
static inline int MoveFileExA(const char* src,const char* dst,int flags) {
    if (flags & MOVEFILE_REPLACE_EXISTING) return rename(src,dst)==0;
    if (link(src,dst)) return 0;
    return unlink(src)==0;
}
static inline int platform_copy(const char* src,const char* dst) {
    FILE* in=fopen(src,"rb");
    if (!in) return 0;
    FILE* out=platform_stage(dst);
    int ok=out!=NULL;
    unsigned char buffer[16384];
    size_t n;
    while (ok && (n=fread(buffer,1,sizeof buffer,in))) ok=fwrite(buffer,1,n,out)==n;
    if (ferror(in)) ok=0;
    fclose(in);
    if (out) {
        if (fflush(out) || fsync(fileno(out))) ok=0;
        if (fclose(out)) ok=0;
    }
    return ok;
}
#define CopyFileA(src,dst,fail) platform_copy(src,dst)
static inline int platform_space(const char* path,uint64_t* bytes) {
    struct statvfs st;
    if (statvfs(path,&st)) return 0;
    *bytes=(uint64_t)st.f_bavail*st.f_frsize;
    return 1;
}
#endif
#endif
