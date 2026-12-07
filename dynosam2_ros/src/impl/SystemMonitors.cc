#include "dynosam2_ros/impl/SystemMonitors.hpp"

#include <chrono>
#include <iomanip>
#include <unordered_map>

template <>
inline std::string dyno::to_string(const dyno2::SystemState& state) {
  using namespace dyno2;
  static const std::unordered_map<dyno2::SystemState, std::string> map = {
      {SystemState::INITIALISING, "INITIALISING"},
      {SystemState::WAITING_FOR_SENSORS, "WAITING_FOR_SENSORS"},
      {SystemState::RUNNING, "RUNNING"},
      {SystemState::SHUTTING_DOWN, "SHUTTING_DOWN"},
  };
  return map.at(state);
}

namespace dyno2 {

MemoryUsage MemoryUsage::getCurrent() {
  std::ifstream file("/proc/self/status");

  MemoryUsage usage;
  if (!file.is_open()) {
    usage.is_valid = false;
    return usage;
  }

  usage.is_valid = true;
  std::string line;

  while (std::getline(file, line)) {
    std::istringstream stream(line);
    std::string key;
    std::size_t value = 0;

    if (!(stream >> key >> value)) {
      continue;
    }

    if (key == "VmSize:") {
      usage.virtual_memory_kb = value;
    } else if (key == "VmRSS:") {
      usage.resident_memory_kb = value;
    } else if (key == "VmHWM:") {
      usage.peak_resident_memory_kb = value;
    } else if (key == "VmPeak:") {
      usage.peak_virtual_memory_kb = value;
    } else if (key == "VmData:") {
      usage.data_memory_kb = value;
    }
  }
  return usage;
}

std::ostream& operator<<(std::ostream& os, SystemState state) {
  os << dyno::to_string(state);
  return os;
}

LifecycleMonitor::LifecycleMonitor(SystemState starting_state)
    : system_state_(starting_state),
      startup_time_(dyno::utils::Timer::tic()),
      last_processing_time_(dyno::utils::Timer::tic()) {}

void LifecycleMonitor::setState(SystemState state) { system_state_ = state; }
void LifecycleMonitor::setSensorMode(const std::string& sensor_mode) {
  sensor_mode_ = sensor_mode;
}
void LifecycleMonitor::recordHeartBeat() {
  last_processing_time_ = dyno::utils::Timer::tic();
}

bool LifecycleMonitor::run(dyno::DiagnosticsStatus& status) {
  status.name = "Lifecycle Monitor";
  status.add("Status", dyno::to_string(system_state_));

  const auto elapsed = last_processing_time_ - startup_time_;

  const auto hours = std::chrono::duration_cast<std::chrono::hours>(elapsed);
  const auto minutes =
      std::chrono::duration_cast<std::chrono::minutes>(elapsed) % 60;
  const auto seconds =
      std::chrono::duration_cast<std::chrono::seconds>(elapsed) % 60;
  std::stringstream ss;
  ss << std::setfill('0') << std::setw(2) << hours.count() << ":"
     << std::setw(2) << minutes.count() << ":" << std::setw(2)
     << seconds.count();

  status.add("Uptime", ss.str());
  status.add("Sensor Mode", sensor_mode_);

  std::ostringstream memory_stream;
  const MemoryUsage memory = MemoryUsage::getCurrent();
  const double current_rss = MemoryUsage::toMB(memory.resident_memory_kb);
  memory_stream << current_rss << " MiB";

  if (previous_memory_usage_) {
    const double previous_rss =
        MemoryUsage::toMB(previous_memory_usage_.resident_memory_kb);

    const double relative_change_percent =
        previous_rss > 0.0
            ? ((current_rss - previous_rss) / previous_rss) * 100.0
            : 0.0;
    std::ostringstream change_stream;
    change_stream << std::showpos << std::fixed << std::setprecision(2)
                  << relative_change_percent << "%";

    const std::string relative_change = change_stream.str();
    memory_stream << " (change: " << relative_change << ")";
  }
  previous_memory_usage_ = memory;
  status.add("RAM", memory_stream.str());

  status.level = dyno::DiagnosticsStatus::Level::Okay;
  return true;
}

}  // namespace dyno2
