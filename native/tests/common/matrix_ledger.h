#pragma once

#include "common/test_support.h"

#include <cstdint>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::test {

enum class OracleKind : std::uint8_t {
  fp64_oracle,
  zero_ulp,
  state_conservation,
  roundtrip,
  golden_wire,
};

enum class RejectionKind : std::uint8_t {
  exception,
  http_status,
  exit_code,
  perf_note,
};

constexpr std::string_view name_of(OracleKind kind) noexcept {
  switch (kind) {
    case OracleKind::fp64_oracle: return "fp64_oracle";
    case OracleKind::zero_ulp: return "zero_ulp";
    case OracleKind::state_conservation: return "state_conservation";
    case OracleKind::roundtrip: return "roundtrip";
    case OracleKind::golden_wire: return "golden_wire";
  }
  return "state_conservation";
}

constexpr std::string_view name_of(RejectionKind kind) noexcept {
  switch (kind) {
    case RejectionKind::exception: return "exception";
    case RejectionKind::http_status: return "http_status";
    case RejectionKind::exit_code: return "exit_code";
    case RejectionKind::perf_note: return "perf_note";
  }
  return "exception";
}

class MatrixLedger {
 public:
  explicit MatrixLedger(std::string_view test_name) : test_name_(sanitize_ledger_name(test_name)) {
    const std::string raw = tela::os::env_var("TELA_MATRIX_LEDGER_DIR");
    if (!raw.empty()) {
      dir_ = tela::parse::path_from_utf8(raw);
      enabled_ = true;
    }
  }

  ~MatrixLedger() noexcept {
    try {
      flush();
    } catch (...) {
    }
  }

  MatrixLedger(const MatrixLedger&) = delete;
  MatrixLedger& operator=(const MatrixLedger&) = delete;

  bool enabled() const noexcept { return enabled_; }
  int recorded_count() const noexcept { return recorded_; }

  void record_positive(std::string_view axis, std::string_view item, std::string_view cell,
                       std::string_view oracle_kind, int assertions_passed = 1) {
    if (assertions_passed < 1) {
      throw std::invalid_argument("MatrixLedger::record_positive: assertions_passed must be >= 1");
    }
    record_line(axis, item, cell, true, oracle_kind, assertions_passed);
  }

  void record_positive(std::string_view axis, std::string_view item, std::string_view cell,
                       OracleKind oracle, int assertions_passed = 1) {
    record_positive(axis, item, cell, name_of(oracle), assertions_passed);
  }

  void record_negative(std::string_view axis, std::string_view item, std::string_view cell,
                       std::string_view rejection_kind, int assertions_passed = 1) {
    if (assertions_passed < 1) {
      throw std::invalid_argument("MatrixLedger::record_negative: assertions_passed must be >= 1");
    }
    record_line(axis, item, cell, false, rejection_kind, assertions_passed);
  }

  void record_negative(std::string_view axis, std::string_view item, std::string_view cell,
                       RejectionKind rejection, int assertions_passed = 1) {
    record_negative(axis, item, cell, name_of(rejection), assertions_passed);
  }

  void flush() {
    if (!enabled_) return;
    std::vector<std::string> pending;
    {
      std::lock_guard lock(mu_);
      if (lines_.empty()) return;
      pending.swap(lines_);
    }
    append_matrix_ledger_lines(dir_, test_name_, pending);
  }

 private:
  void record_line(std::string_view axis, std::string_view item, std::string_view cell,
                   bool is_positive, std::string_view proof_val, int assertions_passed) {
    std::lock_guard lock(mu_);
    ++recorded_;
    if (!enabled_) return;
    lines_.push_back(format_matrix_ledger_line(axis, item, cell, is_positive, proof_val, assertions_passed));
  }

  std::string test_name_;
  std::filesystem::path dir_;
  bool enabled_ = false;
  std::mutex mu_;
  std::vector<std::string> lines_;
  int recorded_ = 0;
};

}  // namespace tela::test
