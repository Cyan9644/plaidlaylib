// writer.h -- the asynchronous write side of the library.  Internal: programs
// built on the primitives never need to include this directly.
//
//   SimpleQueue            bounded blocking queue used by every I/O pipeline
//   UnorderedFileWriter    push buffers from any thread; a pool of io_uring
//                          threads writes them
//   BucketWriter           scatters many small per-bucket buffers into one
//                          file per bucket, coalesced into large writev()s

#ifndef PLAID_INTERNAL_WRITER_H
#define PLAID_INTERNAL_WRITER_H

#include <fcntl.h>
#include <liburing.h>
#include <parlay/alloc.h>
#include <parlay/parallel.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "configs.h"
#include "utils/file_utils.h"

// SimpleQueue and UnorderedFileWriter were written by Peter.

enum class QueueCode { FINISH = 0, TIMEOUT = 1, SUCCESS = 2 };

template <typename T>
class SimpleQueue {
 public:
  explicit SimpleQueue(size_t size_limit = 0) : size_limit(size_limit) {}

  void Push(T data) {
    std::unique_lock<std::mutex> lock(mutex);
    while (size_limit && queue.size() >= size_limit) {
      writer_cond.wait(lock);
    }
    queue.push(data);
    reader_cond.notify_one();
  }

  std::pair<T, QueueCode> Poll(T default_result = nullptr,
                               int64_t timeout = -1) {
    std::unique_lock<std::mutex> lock(mutex);
    while (queue.empty()) {
      if (!open) {
        return {default_result, QueueCode::FINISH};
      }
      if (timeout == -1) {
        reader_cond.wait(lock);
      } else if (timeout == 0) {
        return {default_result, QueueCode::TIMEOUT};
      } else {
        auto result = reader_cond.wait_for(
            lock, std::chrono::duration(std::chrono::microseconds(timeout)));
        if (result == std::cv_status::timeout) {
          return {default_result, QueueCode::TIMEOUT};
        }
      }
    }
    T ret = queue.front();
    queue.pop();
    if (size_limit) {
      writer_cond.notify_one();
    }
    return {ret, QueueCode::SUCCESS};
  }

  void Close() {
    std::lock_guard<std::mutex> lock(mutex);
    open = false;
    reader_cond.notify_all();
  }

  // Re-open a queue that was previously Close()d so it can be reused.
  // Caller must ensure the queue is drained before calling.
  void Reopen() {
    std::lock_guard<std::mutex> lock(mutex);
    CHECK(queue.empty()) << "Reopen called with non-empty queue";
    open = true;
  }

  bool IsEmptyUnsafe() { return queue.empty(); }

  void SetSizeLimit(size_t new_limit) { size_limit = new_limit; }

  void Log(const std::string& message = "Queue size: ") {
    mutex.lock();
    size_t size = queue.size();
    mutex.unlock();
    LOG(INFO) << message << size;
  }

 private:
  std::queue<T> queue;
  std::mutex mutex;
  size_t size_limit;
  std::condition_variable reader_cond, writer_cond;
  bool open = true;
};

// ============================================================================
// UnorderedFileWriter<T>
// ============================================================================

struct UnorderedWriterConfig {
  size_t io_uring_size = IO_URING_BUFFER_SIZE;
  size_t queue_size = 1000;
  size_t num_threads = 1;
  // Needed if only a file prefix is provided.
  // If the list of file names is supplied, this is ignored.
  size_t num_files = SSD_COUNT;
  bool allow_expand = false;

  UnorderedWriterConfig() = default;

  UnorderedWriterConfig(size_t io_uring_size, size_t queue_size,
                        size_t num_threads, size_t num_files)
      : io_uring_size(io_uring_size),
        queue_size(queue_size),
        num_threads(num_threads),
        num_files(num_files) {}
};

template <typename T>
class UnorderedFileWriter {
 private:
  struct WriteRequest;
  struct OpenedFile;

 public:
  UnorderedFileWriter() = default;

  explicit UnorderedFileWriter(
      const std::string& prefix,
      const UnorderedWriterConfig& config = UnorderedWriterConfig()) {
    Start(prefix, config);
  }

  void Start(const std::string& prefix,
             const UnorderedWriterConfig& config = UnorderedWriterConfig()) {
    file_name_prefix = prefix;
    std::vector<std::string> file_names;
    for (size_t i = 0; i < config.num_files; i++) {
      file_names.push_back(GetFileName(prefix, i));
    }
    Start(file_names, config);
  }

  void Start(const std::vector<std::string>& file_names,
             const UnorderedWriterConfig& config) {
    wait_queue.SetSizeLimit(config.queue_size);
    num_files = file_names.size();
    allow_expand = config.allow_expand;
    CHECK(num_files > 0);
    if (num_files < config.num_threads) {
      [[unlikely]] LOG(WARNING) << "Writing to " << num_files << " files with "
                                << config.num_threads << " threads. "
                                << "Some threads will not get a file.";
    }
    for (size_t i = 0; i < num_files; i++) {
      auto file = new OpenedFile(file_names[i]);
      global_files.push_back(file);
    }
    CHECK(config.num_threads > 0);
    for (size_t t = 0; t < config.num_threads; t++) {
      std::vector<OpenedFile*> file_list;
      for (size_t file_index = t; file_index < num_files;
           file_index += config.num_threads) {
        file_list.push_back(global_files[file_index]);
      }
      if (file_list.empty()) {
        continue;
      }
      worker_threads.push_back(std::make_unique<std::thread>(
          RunFileWriterWorker, this, file_list, config.io_uring_size));
    }
  }

  ~UnorderedFileWriter() { Wait(); }

  void Push(std::shared_ptr<T> data, size_t size, size_t file_index = -1,
            size_t file_offset = -1) {
    // FIXME: need to align writes to 512 byte blocks, otherwise we won't be
    // able to use O_DIRECT
    //   short term solution is to force multiples of 512 and throw an error
    //   otherwise; alternatively, use ftruncate to change the size of the file
    //   long term solution is to store the size of the last section in the end
    //   of the file (i.e. last 8 bytes)
    CHECK(size * sizeof(T) % O_DIRECT_MULTIPLE == 0)
        << "Size (in bytes) must be aligned to the size of a page in O_DIRECT "
           "mode. "
        << "Actual size: " << size * sizeof(T);
    CHECK((size_t)data.get() % O_DIRECT_MULTIPLE == 0)
        << "Buffers used by the UnorderedFileWriter must be aligned.";
    auto request =
        new WriteRequest(std::move(data), size, file_index, file_offset);
    wait_queue.Push(request);
  }

  WriteRequest* Poll() {
    static WriteRequest empty_request({nullptr}, 0);
    auto [result, _] = wait_queue.Poll(&empty_request);
    return result;
  }

  void Close() { wait_queue.Close(); }

  bool cleanup_done = false;

  /**
   * Block until file intermediate_writer finishes and return the number of
   * files
   * @return
   */
  size_t Wait() {
    if (cleanup_done) {
      return num_files;
    }
    cleanup_done = true;
    Close();
    for (auto& thread : worker_threads) {
      if (thread->joinable()) {
        thread->join();
      }
    }
    for (auto& f : global_files) {
      delete f;
    }
    return num_files;
  }

  bool AllowExpand() { return allow_expand; }

  void ExpandFiles(size_t new_num_files) {
    CHECK(this->num_files < new_num_files);
    while (this->global_files.size() < new_num_files) {
      global_files.push_back(
          new OpenedFile(GetFileName(file_name_prefix, global_files.size())));
    }
    num_files = global_files.size();
  }

 private:
  bool allow_expand = false;
  size_t num_files = 0;
  std::vector<std::unique_ptr<std::thread>> worker_threads;
  SimpleQueue<WriteRequest*> wait_queue;
  std::vector<OpenedFile*> global_files;
  std::string file_name_prefix;

  struct WriteRequest {
    std::shared_ptr<T> data;
    size_t size;
    size_t file_index = -1;
    size_t file_offset = -1;
    OpenedFile* file = nullptr;

    WriteRequest()
        : data(nullptr),
          size(0),
          file(nullptr),
          file_index(-1),
          file_offset(-1) {}

    WriteRequest(std::shared_ptr<T> data, size_t size)
        : data(std::move(data)), size(size) {}

    WriteRequest(std::shared_ptr<T> data, size_t size, size_t file_index,
                 size_t file_offset)
        : data(std::move(data)),
          size(size),
          file_index(file_index),
          file_offset(file_offset) {}
  };

  struct OpenedFile {
    int fd;
    size_t bytes_issued = 0;
    size_t bytes_written = 0;

    explicit OpenedFile(const std::string& name) {
      fd = open(name.c_str(), O_DIRECT | O_WRONLY | O_CREAT, 0644);
      SYSCALL(fd);
    }

    ~OpenedFile() { SYSCALL(close(fd)); }
  };

  enum Phase { NORMAL = 0, WAITING_FOR_COMPLETION = 1, ALL_DONE = 2 };

  static void RunFileWriterWorker(UnorderedFileWriter* writer,
                                  const std::vector<OpenedFile*> files,
                                  const size_t io_uring_size) {
    CHECK(!files.empty());
    struct io_uring ring;
    SYSCALL(
        InitIoUringWithRetry(io_uring_size, &ring, IORING_SETUP_SINGLE_ISSUER));

    size_t current_file = 0;
    size_t outstanding_request = 0;
    size_t sqe_unavailable_count = 0;
    size_t max_outstanding_requests = io_uring_size * 2;

    // FIXME: do we need to acquire a mutex for the second check?
    Phase phase = NORMAL;
    while (phase != ALL_DONE) {
      // reap io_uring result
      while (outstanding_request > 0) {
        struct io_uring_cqe* cqe;
        int wait_result = io_uring_peek_cqe(&ring, &cqe);
        if (wait_result != 0) {
          if (outstanding_request >= max_outstanding_requests ||
              phase == WAITING_FOR_COMPLETION) {
            wait_result = io_uring_wait_cqe(&ring, &cqe);
          }
        }
        if (wait_result == 0) {
          SYSCALL(cqe->res);
          auto* request = (WriteRequest*)io_uring_cqe_get_data(cqe);
          auto* file = request->file;
          file->bytes_written += request->size * sizeof(T);

          io_uring_cqe_seen(&ring, cqe);
          outstanding_request--;
          delete request;
        } else {
          break;
        }
      }
      if (phase >= WAITING_FOR_COMPLETION) {
        if (outstanding_request == 0) {
          phase = ALL_DONE;
        }
        continue;
      }
      bool submit_write = false;
      size_t requests_in_queue = 0;
      while (outstanding_request < max_outstanding_requests &&
             requests_in_queue < io_uring_size) {
        auto* request = writer->Poll();
        if (request->size == 0) {
          phase = WAITING_FOR_COMPLETION;
          break;
        }
        // submit this IO request to ring
        struct io_uring_sqe* sqe;
        while (true) {
          sqe = io_uring_get_sqe(&ring);
          if (sqe == nullptr) {
            [[unlikely]];
            sqe_unavailable_count++;
          } else {
            break;
          }
        }
        OpenedFile* file;
        if (request->file_index != (size_t)-1) {
          if (request->file_index >= writer->num_files) {
            [[unlikely]]
            if (writer->allow_expand) {
              writer->ExpandFiles(request->file_index + 1);
            } else {
              CHECK(request->file_index < writer->num_files);
            }
          }
          file = writer->global_files[request->file_index];
        } else {
          file = files[current_file];
          current_file = (current_file + 1) % files.size();
        }
        request->file = file;

        size_t num_bytes = request->size * sizeof(T);

        size_t offset = file->bytes_issued;
        if (request->file_offset != (size_t)-1) {
          offset = request->file_offset;
        }
        io_uring_prep_write(sqe, file->fd, request->data.get(), num_bytes,
                            offset);
        file->bytes_issued += num_bytes;
        io_uring_sqe_set_data(sqe, request);
        submit_write = true;
        outstanding_request++;
        requests_in_queue++;
      }
      if (submit_write) {
        SYSCALL(io_uring_submit(&ring));
      }
      requests_in_queue = 0;
    }
    if (sqe_unavailable_count > 0) {
      [[unlikely]];
      LOG(WARNING) << "io_uring sqe entires were unavailable "
                   << sqe_unavailable_count << " times. "
                   << "Consider expanding the ring buffer.";
    }
    io_uring_queue_exit(&ring);
  }
};

// ============================================================================
// BucketWriter<T> -- from Peter's OrderedFileWriter
// ============================================================================

namespace plaid {

constexpr size_t kFlushThresholdBytes = 1UL
                                        << 20;  // Initialize("spfx_", n, 1<<20)
constexpr size_t kWriterRingDepth = 128;  // OrderedFileWriter::RunIOThread
constexpr size_t kRequestsPerBucket =
    10;  // Initialize: pool = 10 * num_buckets

// Scatter-buffer allocator (Peter's utils/type_allocator.h): parlay's block
// allocator with an alignment override, so a scatter buffer can go straight
// into an O_DIRECT iovec.  Per-worker free lists: handing a filled buffer to
// the writer and taking a fresh one costs no lock.
template <size_t Size>
struct AllocatorData {
  char data[Size];
};

template <typename T, size_t Align>
class AlignedTypeAllocator {
  static parlay::internal::block_allocator& allocator() {
    return parlay::internal::get_block_allocator<sizeof(T), Align>();
  }

 public:
  static T* alloc() { return static_cast<T*>(allocator().alloc()); }
  static void free(T* p) { allocator().free(static_cast<void*>(p)); }
  static void finish() { allocator().clear(); }
};

using BucketData = AllocatorData<SAMPLE_SORT_BUCKET_SIZE>;
using bucket_allocator = AlignedTypeAllocator<BucketData, O_DIRECT_MULTIPLE>;

template <typename T>
class BucketWriter {
 public:
  struct Result {
    std::string filename;
    size_t true_bytes = 0;  // bytes of live data
    size_t file_bytes = 0;  // bytes on disk (true_bytes rounded up)
  };

  BucketWriter(const std::string& prefix, size_t num_buckets,
               size_t disk_span = 1)
      : num_buckets_(num_buckets),
        disk_span_(disk_span),
        buckets_(num_buckets * disk_span),
        results_(num_buckets * disk_span) {
    // One accumulating request is permanently held per (bucket,shard), so the
    // pool must exceed num_buckets*disk_span for a flush to make progress;
    // the surplus caps how many requests can be in flight
    requests_.resize(num_buckets * disk_span * kRequestsPerBucket);
    for (Request& r : requests_) free_requests_.Push(&r);

    for (size_t b = 0; b < num_buckets; b++) {
      for (size_t s = 0; s < disk_span; s++) {
        const size_t i = b * disk_span_ + s;
        Bucket& bk = buckets_[i];
        results_[i].filename = GetFileName(prefix, i);
        bk.fd = open(results_[i].filename.c_str(),
                     O_WRONLY | O_DIRECT | O_CREAT | O_TRUNC, 0644);

        CHECK(bk.fd >= 0) << "BucketWriter: open(" << results_[i].filename
                          << ") failed for bucket " << b << " of "
                          << num_buckets << " (shard " << s << " of "
                          << disk_span_ << "): " << std::strerror(errno)
                          << "; soft RLIMIT_NOFILE=" << SoftFdLimit();
        bk.cur = NewRequest(bk.fd, 0);
      }
    }
  }

  ~BucketWriter() {
    for (Bucket& bk : buckets_)
      if (bk.fd >= 0) close(bk.fd);
  }

  void RunIoThread() {
    struct io_uring ring;
    SYSCALL(InitIoUringWithRetry(kWriterRingDepth, &ring,
                                 IORING_SETUP_SINGLE_ISSUER));
    size_t in_ring = 0;
    bool more = true;

    while (more || in_ring > 0) {
      bool submitted = false;
      while (more && in_ring < kWriterRingDepth) {
        // Block for work only when there is nothing in flight to reap
        auto [r, code] =
            pending_.Poll(nullptr, (in_ring == 0 && !submitted) ? -1 : 0);
        if (r == nullptr) {
          if (code == QueueCode::FINISH) more = false;
          break;
        }
        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        CHECK(sqe != nullptr) << "BucketWriter: writer ring out of sqes";
        io_uring_prep_writev(sqe, r->fd, r->iov, r->n, r->offset);
        io_uring_sqe_set_data(sqe, r);
        in_ring++;
        submitted = true;
      }
      if (submitted) SYSCALL(io_uring_submit(&ring));

      bool must_reap =
          in_ring > 0 && (in_ring >= kWriterRingDepth || !more || !submitted);
      while (in_ring > 0) {
        struct io_uring_cqe* cqe;
        if (must_reap) {
          SYSCALL(io_uring_wait_cqe(&ring, &cqe));
        } else if (io_uring_peek_cqe(&ring, &cqe) != 0) {
          break;
        }
        SYSCALL(cqe->res);
        Request* r = (Request*)io_uring_cqe_get_data(cqe);
        CHECK((size_t)cqe->res == r->bytes)
            << "BucketWriter: short write (" << cqe->res << " of " << r->bytes
            << ")";
        io_uring_cqe_seen(&ring, cqe);
        in_ring--;
        must_reap = false;
        Recycle(r);
      }
    }
    io_uring_queue_exit(&ring);
  }

  // Takes ownership of `buf` (a bucket_allocator block); `count` is its live
  // element prefix.  `shard` selects which of bucket b's disk_span files this
  // block goes to -- the caller picks it (e.g. round-robin per (worker,bucket)
  // staging slot), the writer just routes by (b,shard)
  void Write(size_t b, T* buf, size_t count, size_t shard = 0) {
    Bucket& bk = buckets_[b * disk_span_ + shard];
    const size_t bytes = count * sizeof(T);
    if (bytes % O_DIRECT_MULTIPLE != 0) {
      std::lock_guard<std::mutex> l(bk.lock);
      bk.parked.emplace_back(buf, bytes);
      return;
    }
    std::unique_lock<std::mutex> l(bk.lock);
    Request* r = bk.cur;
    r->Add((char*)buf, bytes);
    if (r->bytes >= kFlushThresholdBytes || r->n == IO_VECTOR_SIZE) {
      // The next request appends where this one ends, so the file stays a
      // contiguous log even though the writes complete out of order
      bk.append_off += r->bytes;
      bk.cur = NewRequest(bk.fd, bk.append_off);
      l.unlock();
      pending_.Push(r);
    }
  }

  // Flush every (bucket,shard)'s partial request + parked buffers, close the
  // pending queue (which ends the I/O threads), and report each shard's
  // on-disk extent (results_[b*disk_span+s]).  Not concurrent with Write();
  // the caller joins the I/O threads.
  std::vector<Result> ReapResult() {
    parlay::parallel_for(
        0, num_buckets_ * disk_span_,
        [&](size_t b) {
          Bucket& bk = buckets_[b];
          Request* r = bk.cur;

          size_t parked_bytes = 0;
          for (auto& [p, sz] : bk.parked) parked_bytes += sz;

          const size_t aligned_bytes = bk.append_off + r->bytes;
          results_[b].true_bytes = aligned_bytes + parked_bytes;
          results_[b].file_bytes = aligned_bytes + AlignUp(parked_bytes);

          if (parked_bytes > 0) {
            // Concatenate the parked tails into one aligned buffer and append
            // it as the request's final iovec.  Its trailing padding is zeroed
            // so the block written past the live data is deterministic.
            const size_t tail_bytes = AlignUp(parked_bytes);
            char* tail = (char*)std::aligned_alloc(O_DIRECT_MEMORY_ALIGNMENT,
                                                   tail_bytes);
            CHECK(tail != nullptr) << "BucketWriter: tail alloc failed";
            size_t off = 0;
            for (auto& [p, sz] : bk.parked) {
              memcpy(tail + off, p, sz);
              off += sz;
            }
            memset(tail + parked_bytes, 0, tail_bytes - parked_bytes);
            for (auto& [p, sz] : bk.parked)
              bucket_allocator::free((BucketData*)p);
            CHECK(r->n < IO_VECTOR_SIZE)
                << "BucketWriter: no iovec left for tail";
            r->Add(tail, tail_bytes);
            r->owns_tail = true;  // aligned_alloc'd, not a scatter buffer
          }

          if (r->n > 0)
            pending_.Push(r);
          else
            free_requests_.Push(r);
          bk.cur = nullptr;
        },
        /*granularity=*/1);

    pending_.Close();
    return results_;
  }

  // Called after the I/O threads have joined
  void CloseFiles() {
    for (Bucket& bk : buckets_) {
      if (bk.fd >= 0) SYSCALL(close(bk.fd));
      bk.fd = -1;
    }
  }

 private:
  struct Request {
    int fd = -1;
    size_t offset = 0;
    size_t bytes = 0;
    unsigned n = 0;
    bool owns_tail =
        false;  // last iovec is an aligned_alloc, not a scatter buffer
    struct iovec iov[IO_VECTOR_SIZE];

    void Add(char* p, size_t sz) {
      iov[n].iov_base = p;
      iov[n].iov_len = sz;
      n++;
      bytes += sz;
    }

    void Reset() {
      n = 0;
      bytes = 0;
      owns_tail = false;
    }
  };

  struct Bucket {
    std::mutex lock;
    int fd = -1;
    size_t append_off = 0;   // bytes already assigned to flushed requests
    Request* cur = nullptr;  // accumulating request; cur->offset == append_off
    std::vector<std::pair<T*, size_t>> parked;
  };

  // Blocks until a request is free; callers may hold a bucket lock (the io
  // threads never take one, so this cannot deadlock).
  Request* NewRequest(int fd, size_t offset) {
    Request* r = free_requests_.Poll(nullptr).first;
    CHECK(r != nullptr) << "BucketWriter: request pool closed";
    r->fd = fd;
    r->offset = offset;
    return r;
  }

  void Recycle(Request* r) {
    const size_t n_bufs = r->n - (r->owns_tail ? 1 : 0);
    for (size_t i = 0; i < n_bufs; i++)
      bucket_allocator::free((BucketData*)r->iov[i].iov_base);
    if (r->owns_tail) free(r->iov[r->n - 1].iov_base);
    r->Reset();
    free_requests_.Push(r);
  }

  const size_t num_buckets_;
  const size_t disk_span_;
  std::vector<Bucket> buckets_;
  std::vector<Result> results_;
  std::vector<Request> requests_;
  SimpleQueue<Request*> free_requests_;
  SimpleQueue<Request*> pending_;
};

}  // namespace plaid

#endif  // PLAID_INTERNAL_WRITER_H
