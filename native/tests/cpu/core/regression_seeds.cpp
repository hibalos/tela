#include "common/matrix_ledger.h"
#include "common/test_support.h"

#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct SeedEntry {
  std::string runner;
  std::uint64_t seed = 0;
  std::string ticks_or_case;
  std::string issue_id;
};

bool is_runner_char(unsigned char ch) noexcept {
  return (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') ||
         ch == '_' || ch == '.' || ch == '-';
}

bool is_case_char(unsigned char ch) noexcept {
  return is_runner_char(ch) || ch == ':' || ch == '=';
}

bool is_issue_char(unsigned char ch) noexcept {
  return is_runner_char(ch) || ch == '#' || ch == ':' || ch == '/';
}

bool all_chars(std::string_view text, bool (*pred)(unsigned char) noexcept) noexcept {
  if (text.empty()) return false;
  for (char ch : text) {
    if (!pred(static_cast<unsigned char>(ch))) return false;
  }
  return true;
}

bool parse_seed_line(std::string_view raw_line, SeedEntry& out) {
  const std::string_view trimmed = tela::parse::trim(raw_line);
  if (trimmed.empty() || trimmed.front() == '#') return false;

  std::istringstream iss{std::string(trimmed)};
  std::string runner;
  std::string seed_hex;
  std::string ticks_or_case;
  std::string issue_id;
  std::string extra;
  if (!(iss >> runner >> seed_hex >> ticks_or_case >> issue_id) || (iss >> extra)) {
    throw std::runtime_error("malformed seed entry (expected 4 tokens): " + std::string(trimmed));
  }
  if (!all_chars(runner, is_runner_char)) {
    throw std::runtime_error("invalid runner token: " + runner);
  }
  if (seed_hex.size() < 3 || seed_hex[0] != '0' || seed_hex[1] != 'x') {
    throw std::runtime_error("invalid hex seed prefix: " + seed_hex);
  }
  std::uint64_t parsed_seed = 0;
  const char* hex_begin = seed_hex.data() + 2;
  const char* hex_end = seed_hex.data() + seed_hex.size();
  const auto [stop, ec] = std::from_chars(hex_begin, hex_end, parsed_seed, 16);
  if (ec != std::errc{} || stop != hex_end) {
    throw std::runtime_error("invalid hex seed value: " + seed_hex);
  }
  if (!all_chars(ticks_or_case, is_case_char)) {
    throw std::runtime_error("invalid ticks_or_case token: " + ticks_or_case);
  }
  if (!all_chars(issue_id, is_issue_char)) {
    throw std::runtime_error("invalid issue_id token: " + issue_id);
  }

  out = SeedEntry{std::move(runner), parsed_seed, std::move(ticks_or_case), std::move(issue_id)};
  return true;
}

std::filesystem::path locate_seeds_file() {
#ifdef TELA_SOURCE_DIR
  const std::filesystem::path from_src =
      tela::parse::path_from_utf8(TELA_SOURCE_DIR) / "tests" / "regressions" / "seeds.txt";
  if (std::filesystem::is_regular_file(from_src)) return from_src;
#endif
  return check::repo("native/tests/regressions/seeds.txt");
}

void test_seed_bank_file_valid() {
  const std::filesystem::path seeds_path = locate_seeds_file();
  TELA_TEST_CHECK(std::filesystem::is_regular_file(seeds_path));

  std::ifstream in(seeds_path);
  TELA_TEST_CHECK(in.good());

  std::vector<SeedEntry> entries;
  std::string line;
  while (std::getline(in, line)) {
    SeedEntry entry{};
    if (parse_seed_line(line, entry)) entries.push_back(std::move(entry));
  }
  TELA_TEST_CHECK(!entries.empty());
  for (const SeedEntry& entry : entries) {
    TELA_TEST_CHECK(!entry.runner.empty());
    TELA_TEST_CHECK(entry.seed != 0);
    TELA_TEST_CHECK(!entry.ticks_or_case.empty());
    TELA_TEST_CHECK(!entry.issue_id.empty());
  }
}

void test_seed_parser_rejects_malformed() {
  SeedEntry entry{};
  TELA_TEST_CHECK(!parse_seed_line("", entry));
  TELA_TEST_CHECK(!parse_seed_line("   # comment line", entry));

  TELA_TEST_THROWS(parse_seed_line("planner 0x1234 64", entry), std::runtime_error);
  TELA_TEST_THROWS(parse_seed_line("planner 0x1234 64 issue-1 extra", entry), std::runtime_error);
  TELA_TEST_THROWS(parse_seed_line("planner 1234 64 issue-1", entry), std::runtime_error);
  TELA_TEST_THROWS(parse_seed_line("planner 0xZZZZ 64 issue-1", entry), std::runtime_error);
  TELA_TEST_THROWS(parse_seed_line("planner 0x10000000000000000 64 issue-1", entry), std::runtime_error);
  TELA_TEST_THROWS(parse_seed_line("bad/runner 0x1234 64 issue-1", entry), std::runtime_error);
}

void test_harness_and_matrix_ledger() {
  TELA_TEST_EQ(tela::test::k_skip_code, 77);
  TELA_TEST_EQ(check::k_skip_code, 77);
  TELA_TEST_NEAR(1.0 + 2.0, 3.0, 1e-12);
  TELA_TEST_EQ(tela::test::name_of(tela::test::OracleKind::fp64_oracle), std::string_view("fp64_oracle"));
  TELA_TEST_EQ(tela::test::name_of(tela::test::OracleKind::zero_ulp), std::string_view("zero_ulp"));
  TELA_TEST_EQ(tela::test::name_of(tela::test::OracleKind::state_conservation),
               std::string_view("state_conservation"));
  TELA_TEST_EQ(tela::test::name_of(tela::test::OracleKind::roundtrip), std::string_view("roundtrip"));
  TELA_TEST_EQ(tela::test::name_of(tela::test::OracleKind::golden_wire), std::string_view("golden_wire"));
  TELA_TEST_EQ(tela::test::name_of(tela::test::RejectionKind::exception), std::string_view("exception"));
  TELA_TEST_EQ(tela::test::name_of(tela::test::RejectionKind::http_status), std::string_view("http_status"));
  TELA_TEST_EQ(tela::test::name_of(tela::test::RejectionKind::exit_code), std::string_view("exit_code"));
  TELA_TEST_EQ(tela::test::name_of(tela::test::RejectionKind::perf_note), std::string_view("perf_note"));

  tela::test::TempDir tmp("tela_matrix_ledger");
  const std::string dir_u8 = tela::parse::utf8_from_path(tmp.path());
  tela::test::ScopedEnv env("TELA_MATRIX_LEDGER_DIR", dir_u8.c_str());

  {
    tela::test::MatrixLedger ledger("regression/seeds");
    TELA_TEST_CHECK(ledger.enabled());
    ledger.record_positive("seed_bank", "seeds.txt", "parse\"ok", tela::test::OracleKind::roundtrip, 2);
    ledger.record_negative("seed_bank", "malformed", "bad_hex", tela::test::RejectionKind::exception, 1);
    TELA_TEST_THROWS(ledger.record_positive("a", "b", "c", tela::test::OracleKind::roundtrip, 0),
                     std::invalid_argument);
    TELA_TEST_THROWS(ledger.record_negative("a", "b", "c", tela::test::RejectionKind::exception, 0),
                     std::invalid_argument);
    TELA_TEST_EQ(ledger.recorded_count(), 2);
    ledger.flush();
  }

  tela::test::emit_matrix_ledger("regression/seeds", "seed_bank", "hook", "direct", true, "roundtrip", 1);

  const std::filesystem::path ledger_file =
      tmp.child("regression_seeds." + std::to_string(tela::os::process_id()) + ".jsonl");
  TELA_TEST_CHECK(std::filesystem::is_regular_file(ledger_file));
  std::ifstream in(ledger_file);
  std::vector<std::string> lines;
  for (std::string ln; std::getline(in, ln);) {
    if (!ln.empty()) lines.push_back(std::move(ln));
  }
  TELA_TEST_EQ(lines.size(), std::size_t{3});
  TELA_TEST_CHECK(lines[0].find("\"oracle_kind\":\"roundtrip\"") != std::string::npos);
  TELA_TEST_CHECK(lines[0].find("parse\\\"ok") != std::string::npos);
  TELA_TEST_CHECK(lines[1].find("\"rejection_kind\":\"exception\"") != std::string::npos);
  TELA_TEST_CHECK(lines[2].find("\"item\":\"hook\"") != std::string::npos);

  {
    tela::test::ScopedEnv unset_env("TELA_MATRIX_LEDGER_DIR", nullptr);
    TELA_TEST_EQ(tela::os::env_var("TELA_MATRIX_LEDGER_DIR"), std::string{});
    tela::test::MatrixLedger disabled("regression_seeds");
    TELA_TEST_CHECK(!disabled.enabled());
  }
  TELA_TEST_EQ(tela::os::env_var("TELA_MATRIX_LEDGER_DIR"), dir_u8);
}

}  // namespace

int main() {
  return tela::test::run("regression_seeds", [] {
    test_seed_bank_file_valid();
    test_seed_parser_rejects_malformed();
    test_harness_and_matrix_ledger();
  });
}
