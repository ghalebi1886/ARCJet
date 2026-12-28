#pragma once

#include <sys/types.h>
#include <unistd.h>

#include <cstdio>
#include <stdexcept>
#include <string>

namespace arcjet_test {

// Everything written to stderr while the object is alive; fd 2 is restored on destruction.
class StderrCapture {
 public:
  StderrCapture() {
    std::fflush(stderr);
    saved_ = ::dup(STDERR_FILENO);
    tmp_ = std::tmpfile();
    if (saved_ < 0 || tmp_ == nullptr) throw std::runtime_error("cannot open a file for stderr");
    fd_ = ::fileno(tmp_);
    if (::dup2(fd_, STDERR_FILENO) < 0) throw std::runtime_error("cannot redirect stderr");
  }
  ~StderrCapture() {
    std::fflush(stderr);
    ::dup2(saved_, STDERR_FILENO);
    ::close(saved_);
    if (tmp_ != nullptr) std::fclose(tmp_);
  }
  StderrCapture(const StderrCapture&) = delete;
  StderrCapture& operator=(const StderrCapture&) = delete;

  std::string text() const {
    std::fflush(stderr);
    const off_t size = ::lseek(fd_, 0, SEEK_END);
    std::string out(size > 0 ? static_cast<size_t>(size) : 0, '\0');
    ::lseek(fd_, 0, SEEK_SET);
    if (!out.empty()) {
      const ssize_t n = ::read(fd_, out.data(), out.size());
      out.resize(n > 0 ? static_cast<size_t>(n) : 0);
    }
    return out;
  }

 private:
  int saved_ = -1;
  std::FILE* tmp_ = nullptr;
  int fd_ = -1;
};

}  // namespace arcjet_test
