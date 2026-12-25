#ifndef WOR236_PROFILE_HPP_
#define WOR236_PROFILE_HPP_

// Benchmark-only, rank-local, non-synchronizing timers for the timed steps.
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <string>
#include "../globals.hpp"

class Wor236Profile {
 public:
  enum Part {linear_driver, fgmres, preconditioner, matvec,
             reduction, count};
  static Wor236Profile &Get() {
    static Wor236Profile profile;
    return profile;
  }
  static double Now() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  void SetActive(bool value) { active_ = value; }
  bool Active() const { return active_; }
  void Add(Part part, double seconds) {
    elapsed_[part] += seconds;
    ++calls_[part];
  }
  void Write() const {
    const char *names[] = {"linear_driver", "fgmres", "preconditioner",
                           "matvec", "reduction"};
    std::ofstream out("wor236_profile_rank" +
                      std::to_string(Globals::my_rank) + ".json");
    out << std::setprecision(17) << "{\"rank\":" << Globals::my_rank
        << ",\"seconds\":{";
    for (int i = 0; i < count; ++i)
      out << (i ? "," : "") << '"' << names[i] << "\":" << elapsed_[i];
    out << "},\"calls\":{";
    for (int i = 0; i < count; ++i)
      out << (i ? "," : "") << '"' << names[i] << "\":" << calls_[i];
    out << "}}\n";
  }
 private:
  bool active_ = false;
  std::array<double, count> elapsed_{};
  std::array<unsigned long long, count> calls_{};
};

class Wor236Scope {
 public:
  explicit Wor236Scope(Wor236Profile::Part part)
      : part_(part), active_(Wor236Profile::Get().Active()),
        start_(active_ ? Wor236Profile::Now() : 0.0) {}
  ~Wor236Scope() {
    if (active_) Wor236Profile::Get().Add(part_, Wor236Profile::Now()-start_);
  }
 private:
  Wor236Profile::Part part_;
  bool active_;
  double start_;
};

#endif
