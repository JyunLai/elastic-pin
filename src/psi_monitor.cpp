#include "elastic_pin/psi_monitor.hpp"

#include <fcntl.h>
#include <sys/epoll.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>

namespace elastic_pin {

namespace {
uint64_t steady_now_ns() {
  using namespace std::chrono;
  return static_cast<uint64_t>(
      duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}
}  // namespace

PsiMonitor::PsiMonitor(std::string psi_path,
                       uint32_t stall_us,
                       uint32_t window_us,
                       double reclaim_watermark_mb,
                       double safe_watermark_mb,
                       double psi_some_threshold_pct)
    : psi_path_(std::move(psi_path)),
      reclaim_watermark_mb_(reclaim_watermark_mb),
      safe_watermark_mb_(safe_watermark_mb),
      psi_some_threshold_pct_(psi_some_threshold_pct) {
  // Attempt native Linux PSI EPOLLPRI trigger registration.
  // Note: /proc/pressure/memory writes require CAP_SYS_RESOURCE unless using a
  // delegated cgroup v2 memory.pressure file; gracefully fall back to polling on EPERM.
  psi_fd_ = ::open(psi_path_.c_str(), O_RDWR | O_NONBLOCK);
  if (psi_fd_ >= 0) {
    char trigger[64];
    int len = std::snprintf(trigger, sizeof(trigger), "some %u %u", stall_us, window_us);
    if (len > 0 && ::write(psi_fd_, trigger, static_cast<size_t>(len) + 1) >= 0) {
      epoll_fd_ = ::epoll_create1(EPOLL_CLOEXEC);
      if (epoll_fd_ >= 0) {
        epoll_event ev{};
        ev.events = EPOLLPRI;
        ev.data.fd = psi_fd_;
        if (::epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, psi_fd_, &ev) == 0) {
          epoll_active_ = true;
        }
      }
    }
  }

  if (!epoll_active_) {
    if (epoll_fd_ >= 0) { ::close(epoll_fd_); epoll_fd_ = -1; }
    if (psi_fd_ >= 0)   { ::close(psi_fd_);   psi_fd_ = -1; }
  }

  last_psi_us_ = read_psi_some_total_us();
  last_sample_ns_ = steady_now_ns();
}

PsiMonitor::~PsiMonitor() {
  if (epoll_fd_ >= 0) ::close(epoll_fd_);
  if (psi_fd_ >= 0)   ::close(psi_fd_);
}

double PsiMonitor::read_mem_available_mb() {
  std::ifstream f("/proc/meminfo");
  std::string key, unit;
  long long val_kb = 0;
  while (f >> key >> val_kb >> unit) {
    if (key == "MemAvailable:") {
      return static_cast<double>(val_kb) / 1024.0;
    }
  }
  return 0.0;
}

uint64_t PsiMonitor::read_psi_some_total_us() const {
  std::ifstream f(psi_path_);
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("some ", 0) == 0) {
      auto pos = line.find("total=");
      if (pos != std::string::npos) {
        return std::stoull(line.substr(pos + 6));
      }
    }
  }
  return last_psi_us_;
}

PressureSample PsiMonitor::wait_and_sample(int timeout_ms) {
  PressureSample sample{};

  if (epoll_active_) {
    epoll_event ev{};
    int n = ::epoll_wait(epoll_fd_, &ev, 1, timeout_ms);
    if (n > 0 && (ev.events & EPOLLPRI)) {
      sample.epoll_triggered = true;
    }
  } else if (timeout_ms > 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(timeout_ms));
  }

  uint64_t now_ns = steady_now_ns();
  uint64_t cur_psi_us = read_psi_some_total_us();
  double dt_us = static_cast<double>(now_ns - last_sample_ns_) / 1000.0;
  if (dt_us > 1.0 && cur_psi_us >= last_psi_us_) {
    sample.psi_some_pct =
        (static_cast<double>(cur_psi_us - last_psi_us_) / dt_us) * 100.0;
  }
  last_psi_us_ = cur_psi_us;
  last_sample_ns_ = now_ns;

  sample.mem_avail_mb = read_mem_available_mb();
  sample.under_pressure =
      sample.epoll_triggered ||
      (sample.mem_avail_mb > 0.0 && sample.mem_avail_mb < reclaim_watermark_mb_) ||
      (sample.psi_some_pct >= psi_some_threshold_pct_);
  sample.safe_to_prepin =
      !sample.under_pressure &&
      (sample.mem_avail_mb >= safe_watermark_mb_);

  return sample;
}

}  // namespace elastic_pin
