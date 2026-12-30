/* directio.cpp -- see directio.h for why the page cache is not wanted here. */
#include "directio.h"
#include "../rad_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#if defined(_WIN32)
#include "brt/rank_backing.h"
#endif

namespace rad {
namespace {

/* Bounce buffer size; allocated on first misaligned use only. */
constexpr int64_t kBounceBytes = 1 << 20;

int64_t align_down(int64_t v, int64_t a) { return v / a * a; }

void credit_progress(int64_t bytes) {
    if (bytes <= 0) return;
    dio_progress.fetch_add((uint64_t)bytes, std::memory_order_relaxed);
    const int o = rad::engine_owner();
    if (o > 0)
        dio_progress_owner[(unsigned)o % kDioOwnerSlots].fetch_add((uint64_t)bytes,
                                                                   std::memory_order_relaxed);
}

#if defined(_WIN32)
/* Brilliance: the same three primitives over an os::File, ReadFile/WriteFile at 64-bit offsets.
 * EINTR does not exist there, and os::File already moves any length in pieces. */
int64_t pread_some(const os::File& f, void* dst, int64_t bytes, int64_t off) {
    const int64_t got = f.read_at(dst, bytes, off);
    return got < 0 ? (int64_t)RAD_E_IO : got;
}
/* Radiance 2.12.0's one-transfer read of an aligned extent. os::File has no EINTR and returns a
 * short count at end of file, so it is pread_some here. */
static int64_t pread_block(const os::File& f, void* dst, int64_t bytes, int64_t off) {
    return pread_some(f, dst, bytes, off);
}
int pread_exact(const os::File& f, void* dst, int64_t bytes, int64_t off) {
    if (f.read_exact(dst, bytes, off) != 0) return RAD_E_IO;
    credit_progress(bytes);
    return RAD_OK;
}
int pwrite_exact(const os::File& f, const void* src, int64_t bytes, int64_t off) {
    return f.write_exact(src, bytes, off) == 0 ? RAD_OK : RAD_E_IO;
}
#else

/* Reads up to `bytes`, stopping at end of file. Returns the byte count, or a negative error. */
int64_t pread_some(int fd, void* dst, int64_t bytes, int64_t off) {
    int64_t done = 0;
    while (done < bytes) {
        ssize_t r = ::pread(fd, (uint8_t*)dst + done, (size_t)(bytes - done), (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return RAD_E_IO;
        }
        if (r == 0) break;
        done += r;
    }
    return done;
}

/* One pread of an aligned extent, retried only for EINTR. A short transfer is returned as-is:
 * the caller knows how many bytes it actually needs, and a second pread from an unaligned offset
 * past EOF would be rejected by O_DIRECT. */
int64_t pread_block(int fd, void* dst, int64_t bytes, int64_t off) {
    for (;;) {
        const ssize_t r = ::pread(fd, dst, (size_t)bytes, (off_t)off);
        if (r < 0 && errno == EINTR) continue;
        return r < 0 ? (int64_t)RAD_E_IO : r;
    }
}

/* Fill `bytes` exactly. A short pread inside the file is a torn read, not a smaller one: end of
 * file inside a range the caller said was there is an error. */
int pread_exact(int fd, void* dst, int64_t bytes, int64_t off) {
    const int64_t got = pread_some(fd, dst, bytes, off);
    if (got < 0) return (int)got;
    if (got != bytes) return RAD_E_IO;
    credit_progress(bytes);
    return RAD_OK;
}

int pwrite_exact(int fd, const void* src, int64_t bytes, int64_t off) {
    int64_t done = 0;
    while (done < bytes) {
        ssize_t w = ::pwrite(fd, (const uint8_t*)src + done, (size_t)(bytes - done),
                             (off_t)(off + done));
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return RAD_E_IO;
        }
        done += w;
    }
    return RAD_OK;
}
#endif  /* !_WIN32 */

}  /* namespace */

DirectFile::~DirectFile() {
    close();
#if defined(_WIN32)
    if (backing_) {
        backing_->detach_file();
        backing_ = nullptr;
    }
#endif
}

int DirectFile::open(const char* path, int flags) {
    if (!path || !*path) return RAD_E_INVAL;
#if defined(_WIN32)
    // A bound reader owes its original handle to close_mover(), even on refusal.
    if (backing_ && (flags != RAD_DIO_READ || is_open() || f_.valid())) {
        backing_->refuse_untracked();
        return RAD_E_STATE;
    }
#endif
    close();

#if defined(_WIN32)
    /* Brilliance: FILE_FLAG_NO_BUFFERING is O_DIRECT's Windows twin, with the same rules --
     * sector-aligned offset, length and buffer -- which alignment() (4096) meets for every sector
     * size in use. Opened read-write whenever writing, for the read-modify-write in write_at. The
     * 0600 of the POSIX open is an owner-only DACL: the tiers hold other clients' prompts. */
    unsigned of = os::File::Read | os::File::Private;
    if (flags & RAD_DIO_WRITE)  of |= os::File::Write;
    if (flags & RAD_DIO_CREATE) of |= os::File::Create;
    if (flags & RAD_DIO_TRUNC)  of |= os::File::Trunc | os::File::Create;
    if (flags & RAD_DIO_NOFOLLOW) of |= os::File::NoFollow;
    f_ = os::File::open(path, of | os::File::Direct);
    direct_ = f_.valid();
    if (!f_.valid() && (errno == EINVAL || errno == ENOTSUP)) {
        if (flags & RAD_DIO_ALLOW_BUFFERED) {
            f_ = os::File::open(path, of);
            direct_ = false;
            if (f_.valid())
                RAD_WARN("directio: %s does not support unbuffered I/O; opened buffered. Reads will "
                         "go through the file cache, which is a second copy of every byte.", path);
        } else {
            RAD_ERR("directio: cannot open %s unbuffered: %s. The tier directory must be on a "
                    "volume that supports it.", path, std::strerror(errno));
            return RAD_E_IO;
        }
    }
    if (!f_.valid()) {
        RAD_ERR("directio: cannot open %s: %s", path, std::strerror(errno));
        return RAD_E_IO;
    }
    fd_ = 0;
    return RAD_OK;
#else
    const bool want_write = (flags & RAD_DIO_WRITE) != 0;
    const bool want_direct = (flags & RAD_DIO_BUFFERED) == 0;
    /* O_RDWR whenever writing: a partial-block write reads the block first (see write_at). */
    int oflags = (want_write ? O_RDWR : O_RDONLY) | O_CLOEXEC;
    if (flags & RAD_DIO_CREATE)   oflags |= O_CREAT;
    if (flags & RAD_DIO_TRUNC)    oflags |= O_TRUNC;
    if (flags & RAD_DIO_NOFOLLOW) oflags |= O_NOFOLLOW;

    fd_ = ::open(path, want_direct ? (oflags | O_DIRECT) : oflags, 0600);
    direct_ = want_direct && fd_ >= 0;

    if (want_direct && fd_ < 0 && (errno == EINVAL || errno == ENOTSUP || errno == EOPNOTSUPP)) {
        /* tmpfs and some network mounts refuse O_DIRECT outright. */
        if (flags & RAD_DIO_ALLOW_BUFFERED) {
            fd_ = ::open(path, oflags, 0600);
            direct_ = false;
            if (fd_ >= 0)
                RAD_WARN("directio: %s does not support O_DIRECT; opened buffered. Reads will go "
                         "through the page cache, which is a second copy of every byte and evicts "
                         "the weight pool's own pages.", path);
        } else {
            RAD_ERR("directio: cannot open %s with O_DIRECT: %s. The tier directory must be on a "
                    "filesystem that supports it.", path, std::strerror(errno));
            return RAD_E_IO;
        }
    }
    if (fd_ < 0) {
        RAD_ERR("directio: cannot open %s: %s", path, std::strerror(errno));
        return RAD_E_IO;
    }
    return RAD_OK;
#endif  /* !_WIN32 */
}

int DirectFile::open_named(const char* path, int flags) {
#if defined(_WIN32)
    if (backing_) {
        backing_->refuse_untracked();
        return RAD_E_STATE;
    }
#endif
    if (!path || !*path) return RAD_E_INVAL;
    close();

#if defined(_WIN32)
    /* Brilliance: CREATE_NEW (Create | Excl) is O_CREAT | O_EXCL; FILE_FLAG_NO_BUFFERING stands in
     * for O_DIRECT, as in open(). An existing name keeps errno == EEXIST, unlogged, for the
     * caller's retry with a new name. */
    const unsigned of = os::File::Read | os::File::Write | os::File::Create | os::File::Excl |
                        os::File::Private | os::File::NoFollow;
    const bool want_direct = (flags & RAD_DIO_BUFFERED) == 0;
    f_ = os::File::open(path, want_direct ? (of | os::File::Direct) : of);
    direct_ = want_direct && f_.valid();
    if (want_direct && !f_.valid() && (errno == EINVAL || errno == ENOTSUP)) {
        const int err = errno;
        (void)os::remove_file(path);
        if (flags & RAD_DIO_ALLOW_BUFFERED) {
            f_ = os::File::open(path, of);
            if (f_.valid())
                RAD_WARN("directio: %s does not support unbuffered I/O; opened buffered. Checkpoint "
                         "I/O will go through the file cache.", path);
        } else {
            RAD_ERR("directio: cannot create %s unbuffered: %s. The checkpoint directory must be "
                    "on a volume that supports it.", path, std::strerror(err));
            errno = err;
            return RAD_E_IO;
        }
    }
    if (!f_.valid()) {
        const int err = errno;
        if (err != EEXIST) RAD_ERR("directio: cannot create %s: %s", path, std::strerror(err));
        errno = err;
        return RAD_E_IO;
    }
    fd_ = 0;
    return RAD_OK;
#else
    const int base = O_CREAT | O_EXCL | O_RDWR | O_NOFOLLOW | O_CLOEXEC;
    const bool want_direct = (flags & RAD_DIO_BUFFERED) == 0;
    fd_ = ::open(path, want_direct ? (base | O_DIRECT) : base, 0600);
    direct_ = want_direct && fd_ >= 0;

    if (want_direct && fd_ < 0 &&
        (errno == EINVAL || errno == ENOTSUP || errno == EOPNOTSUPP)) {
        const int err = errno;
        /* Some filesystems (e.g. tmpfs) create the inode before rejecting O_DIRECT. */
        ::unlink(path);
        if (flags & RAD_DIO_ALLOW_BUFFERED) {
            fd_ = ::open(path, base, 0600);
            if (fd_ >= 0)
                RAD_WARN("directio: %s does not support O_DIRECT; opened buffered. Checkpoint I/O "
                         "will go through the page cache.", path);
        } else {
            RAD_ERR("directio: cannot create %s with O_DIRECT: %s. The checkpoint directory must "
                    "be on a filesystem that supports O_DIRECT.", path, std::strerror(err));
            errno = err;
            return RAD_E_IO;
        }
    }
    if (fd_ < 0) {
        const int err = errno;
        if (err != EEXIST) RAD_ERR("directio: cannot create %s: %s", path, std::strerror(err));
        errno = err;
        return RAD_E_IO;
    }
    return RAD_OK;
#endif  /* !_WIN32 */
}

#if defined(_WIN32)
bool DirectFile::close_mover() noexcept {
    const bool closed = f_.close_checked();
    close();  // empty wrapper, clear fd/direct state and release the bounce
    return closed;
}
#endif

void DirectFile::close() {
#if defined(_WIN32)
    /* Brilliance: the handle, and a bounce from os::aligned_alloc, which free() cannot take. */
    f_.close();
    fd_ = -1;
    direct_ = false;
    if (backing_) {
        backing_->free_bounce(bounce_, bounce_bytes_);
    } else {
        os::aligned_free(bounce_);
        bounce_ = nullptr;
        bounce_bytes_ = 0;
    }
#else
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    direct_ = false;
    std::free(bounce_);
    bounce_ = nullptr;
    bounce_bytes_ = 0;
#endif
}

int64_t DirectFile::size() const {
    if (fd_ < 0) return -1;
#if defined(_WIN32)
    return f_.size();   /* Brilliance */
#endif
    struct stat st{};
    if (::fstat(fd_, &st) != 0) return -1;
    return (int64_t)st.st_size;
}

bool DirectFile::is_owned_regular(uint64_t* dev, uint64_t* ino) const {
    if (fd_ < 0) return false;
#if defined(_WIN32)
    /* Brilliance: fd_ is no descriptor here (directio.h); the handle answers all of it. */
    return f_.owned_regular(dev, ino);
#else
    struct stat st{};
    if (::fstat(fd_, &st) != 0) return false;
    if (!S_ISREG(st.st_mode)) return false;
    if (st.st_uid != ::geteuid()) return false;
    if ((st.st_mode & (S_IWGRP | S_IWOTH)) != 0) return false;
    if (dev) *dev = (uint64_t)st.st_dev;
    if (ino) *ino = (uint64_t)st.st_ino;
    return true;
#endif
}

int DirectFile::bounce_ready() {
#if defined(_WIN32)
    if (backing_) return backing_->ensure_bounce(bounce_, bounce_bytes_, kBounceBytes);
#endif
    if (bounce_) return RAD_OK;
    void* p = nullptr;
#if defined(_WIN32)
    p = os::aligned_alloc((size_t)alignment(), (size_t)kBounceBytes);   /* Brilliance */
    if (!p) return RAD_E_NOMEM;
#else
    if (posix_memalign(&p, (size_t)alignment(), (size_t)kBounceBytes) != 0 || !p)
        return RAD_E_NOMEM;
#endif
    bounce_ = (uint8_t*)p;
    bounce_bytes_ = kBounceBytes;
    return RAD_OK;
}

/* ------------------------------------------------------------------ read */

int DirectFile::read_at(void* dst, int64_t off, int64_t bytes) {
    if (fd_ < 0) return RAD_E_STATE;
    if (!dst || off < 0 || bytes < 0) return RAD_E_INVAL;
    if (bytes == 0) return RAD_OK;

    const int64_t A = alignment();
    if (off > INT64_MAX - A || bytes > INT64_MAX - off - A) return RAD_E_INVAL;
    const bool aligned = (off % A) == 0 && (bytes % A) == 0 &&
                         ((uintptr_t)dst % (uintptr_t)A) == 0;

    /* Fast path: one pread straight into the caller's pinned buffer. Every .rad extent lands here
     * (movement units and rad_dev_alloc pools are both RAD_ALIGN_UNIT-aligned). */
    if (aligned) return pread_exact(io(), dst, bytes, off);

    /* O_DIRECT rejects unaligned transfers with EINVAL, so read an aligned superset through the
     * bounce and copy out. This serves file tails and header/footer reads, never the mover; a
     * step-path read landing here indicates a layout bug. */
    RAD_TRY(bounce_ready());

    const int64_t lo = align_down(off, A);
    const int64_t hi = align_up(off + bytes, A);
    for (int64_t base = lo; base < hi; base += bounce_bytes_) {
        const int64_t span = std::min(bounce_bytes_, hi - base);
        const int64_t s = std::max(off, base);
        const int64_t e = std::min(off + bytes, base + span);
        if (e <= s) continue;

        const int64_t got = pread_block(io(), bounce_, span, base);
        if (got < 0) return (int)got;
        /* A short read is fine only if it still covers the requested slice. */
        if (got < e - base) return RAD_E_IO;
        credit_progress(got);
        std::memcpy((uint8_t*)dst + (s - off), bounce_ + (s - base), (size_t)(e - s));
    }
    return RAD_OK;
}

int DirectFile::read_covering(void* dst, int64_t off, int64_t bytes, int64_t need) {
    if (fd_ < 0) return RAD_E_STATE;
    if (!dst || off < 0 || bytes < 0 || need < 0 || need > bytes) return RAD_E_INVAL;
    const int64_t A = alignment();
    if (off > INT64_MAX - A || bytes > INT64_MAX - off - A) return RAD_E_INVAL;
    if (need == 0) return RAD_OK;
    const bool aligned = (off % A) == 0 && (bytes % A) == 0 &&
                         ((uintptr_t)dst % (uintptr_t)A) == 0;
    if (!aligned) return read_at(dst, off, need);
    int64_t done = 0;
    while (done < need) {
        const int64_t got = pread_block(io(), (uint8_t*)dst + done, bytes - done, off + done);
        if (got < 0) return (int)got;
        if (got == 0) break;
        done += got;
        credit_progress(got);
        /* O_DIRECT only returns a non-block-aligned count at EOF; a follow-up pread at an
         * unaligned offset would be rejected with EINVAL. */
        if (direct_ && (done % A) != 0) break;
    }
    return done >= need ? RAD_OK : RAD_E_IO;
}

/* ------------------------------------------------------------------ write */

/* Aligned writes go straight through; anything else is a read-modify-write of whole blocks. */
int DirectFile::write_at(const void* src, int64_t off, int64_t bytes) {
#if defined(_WIN32)
    if (backing_) {
        backing_->refuse_untracked();
        return RAD_E_STATE;
    }
#endif
    if (fd_ < 0) return RAD_E_STATE;
    if (!src || off < 0 || bytes < 0) return RAD_E_INVAL;
    if (bytes == 0) return RAD_OK;

    const int64_t A = alignment();
    if (off > INT64_MAX - A || bytes > INT64_MAX - off - A) return RAD_E_INVAL;
    const bool aligned = (off % A) == 0 && (bytes % A) == 0 &&
                         ((uintptr_t)src % (uintptr_t)A) == 0;
    if (aligned) return pwrite_exact(io(), src, bytes, off);

    RAD_TRY(bounce_ready());
    const int64_t old_size = size();
    if (old_size < 0) return RAD_E_IO;

    const int64_t lo = align_down(off, A);
    const int64_t hi = align_up(off + bytes, A);
    for (int64_t base = lo; base < hi; base += bounce_bytes_) {
        const int64_t span = std::min(bounce_bytes_, hi - base);
        /* Read-modify-write the whole chunk, including fully covered interior blocks. The extra
         * reads are deliberate: this path is for correctness at boundaries, not throughput. */
        const int64_t got = pread_block(io(), bounce_, span, base);
        if (got < 0) return (int)got;
        if (got < span) std::memset(bounce_ + got, 0, (size_t)(span - got));

        const int64_t s = std::max(off, base);
        const int64_t e = std::min(off + bytes, base + span);
        if (e > s)
            std::memcpy(bounce_ + (s - base), (const uint8_t*)src + (s - off), (size_t)(e - s));
        RAD_TRY(pwrite_exact(io(), bounce_, span, base));
    }

    /* The last chunk padded the file to a block boundary; truncate back to the real end. */
    const int64_t want = std::max(old_size, off + bytes);
#if defined(_WIN32)
    if (size() > want && f_.set_size(want) != 0) return RAD_E_IO;   /* Brilliance: the handle's own */
#else
    if (size() > want && ::ftruncate(fd_, (off_t)want) != 0) return RAD_E_IO;
#endif
    return RAD_OK;
}

}  /* namespace rad */
