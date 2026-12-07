#pragma once

#include <mutex>

#include "dynosam_common/Types.hpp"
#include "dynosam_common/utils/Diagnostics.hpp"
#include "dynosam_common/utils/Timing.hpp"

namespace dyno2 {

#include <cstddef>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

struct MemoryUsage {
  // All memory measurements are in kilobytes (KiB).

  // Total virtual address space currently allocated to the process.
  // Includes resident memory, shared libraries, memory-mapped files,
  // and allocated memory that may not currently reside in physical RAM.
  std::size_t virtual_memory_kb = 0;

  // Current Resident Set Size (RSS).
  // The amount of physical RAM currently occupied by the process.
  // This is generally the best metric for monitoring current memory usage.
  std::size_t resident_memory_kb = 0;

  // High Water Mark (HWM) of RSS.
  // The maximum physical RAM usage observed by the process since startup.
  // Useful for identifying the maximum memory footprint of an application.
  std::size_t peak_resident_memory_kb = 0;

  // Maximum virtual address space occupied by the process since startup.
  std::size_t peak_virtual_memory_kb = 0;

  // Current size of the process data segment.
  // Includes heap and initialized/uninitialized data segments.
  // Useful for investigating application allocations, but does not represent
  // total process memory usage.
  std::size_t data_memory_kb = 0;

  /// If the stored data is valid
  bool is_valid{false};

  explicit operator bool() const { return is_valid; }

  /**
   * Retrieve memory usage statistics for the current process.
   *
   * Uses /proc/self/status, which is available on Linux systems
   * across architectures (including ARM64 and x86_64).
   *
   * VmRSS and VmHWM are particularly useful for monitoring
   * current and peak physical memory consumption.
   */
  static MemoryUsage getCurrent();

  /**
   * Convert a memory measurement from KiB to MiB.
   */
  static constexpr double toMB(std::size_t kb) {
    return static_cast<double>(kb) / 1024.0;
  }

  /**
   * Return a human-readable summary of memory usage.
   */
  std::string toString() const {
    std::ostringstream ss;

    ss << "Process Memory Usage:\n"
       << "  Resident Memory (RSS):      " << toMB(resident_memory_kb)
       << " MiB\n"
       << "  Peak Resident Memory:       " << toMB(peak_resident_memory_kb)
       << " MiB\n"
       << "  Virtual Memory:             " << toMB(virtual_memory_kb)
       << " MiB\n"
       << "  Peak Virtual Memory:        " << toMB(peak_virtual_memory_kb)
       << " MiB\n"
       << "  Data Segment:               " << toMB(data_memory_kb) << " MiB";

    return ss.str();
  }
};

enum class SystemState {
  INITIALISING,
  WAITING_FOR_SENSORS,
  RUNNING,
  SHUTTING_DOWN
};

std::ostream& operator<<(std::ostream& os, SystemState state);

class LifecycleMonitor : public dyno::DiagnosticTaskRunner {
 public:
  LifecycleMonitor(SystemState starting_state = SystemState::INITIALISING);
  void setState(SystemState state);
  void setSensorMode(const std::string& sensor_mode);
  void recordHeartBeat();

 protected:
  bool run(dyno::DiagnosticsStatus& status) override;

 private:
  SystemState system_state_;
  // Some metadata about what the source of input is
  // If offline this will just be dataset
  std::string sensor_mode_;

  dyno::utils::Timer::TimePoint startup_time_;
  dyno::utils::Timer::TimePoint last_processing_time_;

  MemoryUsage previous_memory_usage_;
};

}  // namespace dyno2

template <>
std::string dyno::to_string(const dyno2::SystemState& state);
