#pragma once

#include <cstdint>
#include <string>

namespace elastic_pin {

struct PressureSample {
  double mem_avail_mb = 0.0;
  double psi_some_pct = 0.0;
  bool epoll_triggered = false;
  bool under_pressure = false;
  bool safe_to_prepin = true;
};

class PsiMonitor {
 public:
  PsiMonitor(std::string psi_path,
             uint32_t stall_us,
             uint32_t window_us,
             double reclaim_watermark_mb,
             double safe_watermark_mb,
             double psi_some_threshold_pct);
  ~PsiMonitor();

  PsiMonitor(const PsiMonitor&) = delete;
  PsiMonitor& operator=(const PsiMonitor&) = delete;

  // Waits up to timeout_ms for a kernel PSI EPOLLPRI event, then samples memory state.
  PressureSample wait_and_sample(int timeout_ms);

  bool epoll_active() const { return epoll_active_; }
  static double read_mem_available_mb();

 private:
  uint64_t read_psi_some_total_us() const;

  std::string psi_path_;
  double reclaim_watermark_mb_;
  double safe_watermark_mb_;
  double psi_some_threshold_pct_;

  int psi_fd_ = -1;
  int epoll_fd_ = -1;
  bool epoll_active_ = false;
  uint64_t last_psi_us_ = 0;
  uint64_t last_sample_ns_ = 0;
};

}  // namespace elastic_pin
