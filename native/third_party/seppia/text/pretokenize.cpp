#include "text/pretokenize.h"

#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string_view>

namespace seppia::text {
namespace {

enum : std::uint16_t {
    k_cls_lu = 1u << 0,
    k_cls_ll = 1u << 1,
    k_cls_lt = 1u << 2,
    k_cls_lm = 1u << 3,
    k_cls_lo = 1u << 4,
    k_cls_m = 1u << 5,
    k_cls_n = 1u << 6,
    k_cls_space = 1u << 7,
    k_cls_crlf = 1u << 8,
    k_cls_blank = 1u << 9,
    k_cls_slash = 1u << 10,
    k_cls_punct_sym = 1u << 11,
    k_cls_ascii_punct = 1u << 12,
    k_cls_ascii_alpha = 1u << 13,
    k_cls_cjk_kana = 1u << 14,
};

constexpr std::uint16_t k_cls_letter = k_cls_lu | k_cls_ll | k_cls_lt | k_cls_lm | k_cls_lo;
constexpr std::uint16_t k_cls_upper = k_cls_lu | k_cls_lt | k_cls_lm | k_cls_lo | k_cls_m;
constexpr std::uint16_t k_cls_lower = k_cls_ll | k_cls_lm | k_cls_lo | k_cls_m;
constexpr std::uint16_t k_cls_letter_mark = k_cls_letter | k_cls_m;

constexpr bool is_ascii_punct_cp(std::int32_t cp) noexcept {
    return (cp >= 0x21 && cp <= 0x2F) || (cp >= 0x3A && cp <= 0x40) ||
           (cp >= 0x5B && cp <= 0x60) || (cp >= 0x7B && cp <= 0x7E);
}

constexpr bool is_cjk_or_kana(std::int32_t cp) noexcept {
    return (cp >= 0x4E00 && cp <= 0x9FA5) || (cp >= 0x3040 && cp <= 0x309F) ||
           (cp >= 0x30A0 && cp <= 0x30FF);
}

constexpr std::array<std::uint16_t, 128> make_ascii_class_table() noexcept {
    std::array<std::uint16_t, 128> table{};
    for (int cp = 0; cp < 128; ++cp) {
        std::uint16_t m = 0;
        if (cp >= 'A' && cp <= 'Z') m |= k_cls_lu | k_cls_ascii_alpha;
        if (cp >= 'a' && cp <= 'z') m |= k_cls_ll | k_cls_ascii_alpha;
        if (cp >= '0' && cp <= '9') m |= k_cls_n;
        if ((cp >= 0x09 && cp <= 0x0D) || cp == 0x20) m |= k_cls_space;
        if (cp == '\r' || cp == '\n') m |= k_cls_crlf;
        if (cp == ' ') m |= k_cls_blank;
        if (cp == '/') m |= k_cls_slash;
        if (is_ascii_punct_cp(cp)) m |= k_cls_punct_sym | k_cls_ascii_punct;
        table[static_cast<std::size_t>(cp)] = m;
    }
    return table;
}

constexpr std::array<std::uint16_t, 128> k_ascii_class = make_ascii_class_table();

std::uint16_t classify_utf8proc_category(std::int32_t cp) noexcept {
    switch (utf8proc_category(cp)) {
        case UTF8PROC_CATEGORY_LU: return k_cls_lu;
        case UTF8PROC_CATEGORY_LL: return k_cls_ll;
        case UTF8PROC_CATEGORY_LT: return k_cls_lt;
        case UTF8PROC_CATEGORY_LM: return k_cls_lm;
        case UTF8PROC_CATEGORY_LO: return k_cls_lo;
        case UTF8PROC_CATEGORY_MN:
        case UTF8PROC_CATEGORY_MC:
        case UTF8PROC_CATEGORY_ME: return k_cls_m;
        case UTF8PROC_CATEGORY_ND:
        case UTF8PROC_CATEGORY_NL:
        case UTF8PROC_CATEGORY_NO: return k_cls_n;
        case UTF8PROC_CATEGORY_PC:
        case UTF8PROC_CATEGORY_PD:
        case UTF8PROC_CATEGORY_PS:
        case UTF8PROC_CATEGORY_PE:
        case UTF8PROC_CATEGORY_PI:
        case UTF8PROC_CATEGORY_PF:
        case UTF8PROC_CATEGORY_PO:
        case UTF8PROC_CATEGORY_SM:
        case UTF8PROC_CATEGORY_SC:
        case UTF8PROC_CATEGORY_SK:
        case UTF8PROC_CATEGORY_SO: return k_cls_punct_sym;
        case UTF8PROC_CATEGORY_ZS:
        case UTF8PROC_CATEGORY_ZL:
        case UTF8PROC_CATEGORY_ZP: return k_cls_space;
        default: return 0u;
    }
}

std::uint16_t classify_non_ascii(std::int32_t cp) noexcept {
    std::uint16_t m = classify_utf8proc_category(cp);
    if (cp == 0x85) m |= k_cls_space;
    if (is_cjk_or_kana(cp)) m |= k_cls_cjk_kana;
    return m;
}

struct DecodedCp {
    std::int32_t value = 0;
    std::size_t len = 1;
    std::uint16_t cls = 0;
};

[[noreturn]] void throw_invalid_utf8() {
    throw std::invalid_argument("invalid UTF-8 in Tokenizer::encode input");
}

DecodedCp decode_non_ascii(const char* data, std::size_t len, std::size_t off) {
    const auto b0 = static_cast<unsigned char>(data[off]);
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (off + 2u > len) throw_invalid_utf8();
        const auto b1 = static_cast<unsigned char>(data[off + 1u]);
        if ((b1 & 0xC0u) != 0x80u) throw_invalid_utf8();
        const std::int32_t cp = (static_cast<std::int32_t>(b0 & 0x1Fu) << 6) |
                                static_cast<std::int32_t>(b1 & 0x3Fu);
        return DecodedCp{cp, 2u, classify_non_ascii(cp)};
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (off + 3u > len) throw_invalid_utf8();
        const auto b1 = static_cast<unsigned char>(data[off + 1u]);
        const auto b2 = static_cast<unsigned char>(data[off + 2u]);
        const unsigned char lo = (b0 == 0xE0u) ? 0xA0u : 0x80u;
        const unsigned char hi = (b0 == 0xEDu) ? 0x9Fu : 0xBFu;
        if (b1 < lo || b1 > hi || (b2 & 0xC0u) != 0x80u) throw_invalid_utf8();
        const std::int32_t cp = (static_cast<std::int32_t>(b0 & 0x0Fu) << 12) |
                                (static_cast<std::int32_t>(b1 & 0x3Fu) << 6) |
                                static_cast<std::int32_t>(b2 & 0x3Fu);
        return DecodedCp{cp, 3u, classify_non_ascii(cp)};
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (off + 4u > len) throw_invalid_utf8();
        const auto b1 = static_cast<unsigned char>(data[off + 1u]);
        const auto b2 = static_cast<unsigned char>(data[off + 2u]);
        const auto b3 = static_cast<unsigned char>(data[off + 3u]);
        const unsigned char lo = (b0 == 0xF0u) ? 0x90u : 0x80u;
        const unsigned char hi = (b0 == 0xF4u) ? 0x8Fu : 0xBFu;
        if (b1 < lo || b1 > hi || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
            throw_invalid_utf8();
        }
        const std::int32_t cp = (static_cast<std::int32_t>(b0 & 0x07u) << 18) |
                                (static_cast<std::int32_t>(b1 & 0x3Fu) << 12) |
                                (static_cast<std::int32_t>(b2 & 0x3Fu) << 6) |
                                static_cast<std::int32_t>(b3 & 0x3Fu);
        return DecodedCp{cp, 4u, classify_non_ascii(cp)};
    }
    throw_invalid_utf8();
}

inline DecodedCp next_cp(const char* data, std::size_t len, std::size_t off) {
    const auto b0 = static_cast<unsigned char>(data[off]);
    if (b0 < 0x80u) {
        return DecodedCp{static_cast<std::int32_t>(b0), 1u, k_ascii_class[b0]};
    }
    return decode_non_ascii(data, len, off);
}

inline bool is_prefix(std::uint16_t m) noexcept { return (m & (k_cls_crlf | k_cls_letter | k_cls_n)) == 0u; }
inline bool is_symbol(std::uint16_t m) noexcept { return (m & (k_cls_space | k_cls_letter | k_cls_n)) == 0u; }
inline bool is_symbol_no_mark(std::uint16_t m) noexcept {
    return (m & (k_cls_space | k_cls_letter | k_cls_m | k_cls_n)) == 0u;
}
inline bool is_non_crlf_l_p_s(std::uint16_t m) noexcept {
    return (m & (k_cls_crlf | k_cls_letter | k_cls_punct_sym)) == 0u;
}

class PieceBatch {
  public:
    PieceBatch(PieceCallback emit, void* ctx) noexcept : emit_(emit), ctx_(ctx) {}

    void push(const char* data, std::size_t begin, std::size_t end) {
        buf_[count_++] = std::string_view(data + begin, end - begin);
        if (count_ == buf_.size()) flush();
    }

    void flush() {
        if (count_ > 0u) {
            emit_(ctx_, std::span<const std::string_view>(buf_.data(), count_));
            count_ = 0u;
        }
    }

  private:
    PieceCallback emit_;
    void* ctx_;
    std::array<std::string_view, 64> buf_{};
    std::size_t count_ = 0u;
};

std::size_t match_contraction(const char* data, std::size_t len, std::size_t pos) noexcept {
    if (pos + 1u >= len || data[pos] != '\'') return pos;
    const auto b1 = static_cast<unsigned char>(data[pos + 1u]);
    if (b1 < 0x80u) {
        if (b1 == 's' || b1 == 'S' || b1 == 't' || b1 == 'T' || b1 == 'm' || b1 == 'M' ||
            b1 == 'd' || b1 == 'D') {
            return pos + 2u;
        }
        if (pos + 2u < len) {
            const auto b2 = static_cast<unsigned char>(data[pos + 2u]);
            if ((b1 == 'r' || b1 == 'R' || b1 == 'v' || b1 == 'V') && (b2 == 'e' || b2 == 'E')) {
                return pos + 3u;
            }
            if ((b1 == 'l' || b1 == 'L') && (b2 == 'l' || b2 == 'L')) {
                return pos + 3u;
            }
        }
        return pos;
    }
    if (b1 == 0xC5u && pos + 2u < len && static_cast<unsigned char>(data[pos + 2u]) == 0xBFu) {
        return pos + 3u;
    }
    return pos;
}

std::size_t scan_letter_mark_run(const char* data, std::size_t len, std::size_t cur) {
    while (cur < len) {
        const auto b = static_cast<unsigned char>(data[cur]);
        if (b < 0x80u) {
            if ((k_ascii_class[b] & k_cls_ascii_alpha) == 0u) break;
            ++cur;
        } else {
            const DecodedCp cp = decode_non_ascii(data, len, cur);
            if ((cp.cls & k_cls_letter_mark) == 0u) break;
            cur += cp.len;
        }
    }
    return cur;
}

std::size_t scan_whitespace_end(const char* data, std::size_t len, std::size_t pos,
                                std::size_t first_len, std::uint16_t first_cls) {
    std::size_t cur = pos + first_len;
    std::size_t last_crlf_end = (first_cls & k_cls_crlf) != 0u ? cur : pos;
    std::size_t prev_start = pos;
    while (cur < len) {
        const auto b = static_cast<unsigned char>(data[cur]);
        if (b < 0x80u) {
            const std::uint16_t m = k_ascii_class[b];
            if ((m & k_cls_space) == 0u) break;
            prev_start = cur;
            ++cur;
            if ((m & k_cls_crlf) != 0u) last_crlf_end = cur;
        } else {
            const DecodedCp cp = decode_non_ascii(data, len, cur);
            if ((cp.cls & k_cls_space) == 0u) break;
            prev_start = cur;
            cur += cp.len;
        }
    }
    if (last_crlf_end > pos) return last_crlf_end;
    if (cur < len && prev_start > pos) return prev_start;
    return cur;
}

void scan_contraction_rule(std::string_view text, PieceBatch& out) {
    const char* data = text.data();
    const std::size_t len = text.size();
    std::size_t pos = 0;
    while (pos < len) {
        if (data[pos] == '\'') {
            const std::size_t c_end = match_contraction(data, len, pos);
            if (c_end > pos) {
                out.push(data, pos, c_end);
                pos = c_end;
                continue;
            }
        }
        const DecodedCp cp0 = next_cp(data, len, pos);
        if ((cp0.cls & k_cls_letter_mark) != 0u) {
            const std::size_t end = scan_letter_mark_run(data, len, pos + cp0.len);
            out.push(data, pos, end);
            pos = end;
            continue;
        }
        bool has_cp1 = false;
        DecodedCp cp1{};
        if (is_prefix(cp0.cls) && pos + cp0.len < len) {
            cp1 = next_cp(data, len, pos + cp0.len);
            has_cp1 = true;
            if ((cp1.cls & k_cls_letter_mark) != 0u) {
                const std::size_t end = scan_letter_mark_run(data, len, pos + cp0.len + cp1.len);
                out.push(data, pos, end);
                pos = end;
                continue;
            }
        }
        if ((cp0.cls & k_cls_n) != 0u) {
            const std::size_t end = pos + cp0.len;
            out.push(data, pos, end);
            pos = end;
            continue;
        }
        if (is_symbol_no_mark(cp0.cls) || (cp0.value == ' ' && has_cp1 && is_symbol_no_mark(cp1.cls))) {
            std::size_t cur = is_symbol_no_mark(cp0.cls) ? (pos + cp0.len) : (pos + 1u + cp1.len);
            while (cur < len) {
                const DecodedCp cp = next_cp(data, len, cur);
                if (!is_symbol_no_mark(cp.cls)) break;
                cur += cp.len;
            }
            while (cur < len && (data[cur] == '\r' || data[cur] == '\n')) ++cur;
            out.push(data, pos, cur);
            pos = cur;
            continue;
        }
        if ((cp0.cls & k_cls_space) != 0u) {
            const std::size_t end = scan_whitespace_end(data, len, pos, cp0.len, cp0.cls);
            out.push(data, pos, end);
            pos = end;
            continue;
        }
        out.push(data, pos, pos + cp0.len);
        pos += cp0.len;
    }
}

struct CaseWordMatch {
    std::size_t arm1_end = 0;
    std::size_t arm2_end = 0;
};

CaseWordMatch match_case_word_from(const char* data, std::size_t len, std::size_t start) {
    std::size_t u = start;
    std::size_t last_both_end = start;
    while (u < len && data[u] >= 'A' && data[u] <= 'Z') ++u;
    if (u < len && static_cast<unsigned char>(data[u]) >= 0x80u) {
        while (u < len) {
            const DecodedCp cp = next_cp(data, len, u);
            if ((cp.cls & k_cls_upper) == 0u) break;
            u += cp.len;
            if ((cp.cls & k_cls_lower) != 0u) last_both_end = u;
        }
    }
    std::size_t e = u;
    while (e < len && data[e] >= 'a' && data[e] <= 'z') ++e;
    if (e < len && static_cast<unsigned char>(data[e]) >= 0x80u) {
        while (e < len) {
            const DecodedCp cp = next_cp(data, len, e);
            if ((cp.cls & k_cls_lower) == 0u) break;
            e += cp.len;
        }
    }
    const std::size_t arm1 = (e > u) ? e : (last_both_end > start ? last_both_end : start);
    const std::size_t arm2 = (u > start) ? e : start;
    return CaseWordMatch{arm1, arm2};
}

std::size_t emit_rtl_digits(const char* data, std::size_t len, std::size_t pos,
                            std::size_t first_len, PieceBatch& out) {
    std::size_t cur = pos + first_len;
    std::size_t count = 1u;
    bool all_ascii = (first_len == 1u);
    while (cur < len) {
        const auto b = static_cast<unsigned char>(data[cur]);
        if (b < 0x80u) {
            if (b < '0' || b > '9') break;
            ++cur;
            ++count;
        } else {
            const DecodedCp cp = decode_non_ascii(data, len, cur);
            if ((cp.cls & k_cls_n) == 0u) break;
            cur += cp.len;
            ++count;
            all_ascii = false;
        }
    }
    const std::size_t rem = count % 3u;
    std::size_t chunk_cps = (rem == 0u) ? 3u : rem;
    if (all_ascii) {
        std::size_t p = pos;
        while (p < cur) {
            out.push(data, p, p + chunk_cps);
            p += chunk_cps;
            chunk_cps = 3u;
        }
        return cur;
    }
    std::size_t p = pos;
    while (p < cur) {
        std::size_t end = p;
        for (std::size_t k = 0; k < chunk_cps && end < cur; ++k) {
            end += next_cp(data, cur, end).len;
        }
        out.push(data, p, end);
        p = end;
        chunk_cps = 3u;
    }
    return cur;
}

template <bool k_contractions, bool k_rtl_digits>
void scan_case_aware_rule(std::string_view text, PieceBatch& out) {
    const char* data = text.data();
    const std::size_t len = text.size();
    std::size_t pos = 0;
    while (pos < len) {
        const DecodedCp cp0 = next_cp(data, len, pos);
        const std::size_t after0 = pos + cp0.len;

        std::size_t word_end = pos;
        if (!is_prefix(cp0.cls)) {
            if ((cp0.cls & k_cls_letter) != 0u) {
                const CaseWordMatch m = match_case_word_from(data, len, pos);
                word_end = (m.arm1_end > pos) ? m.arm1_end : m.arm2_end;
            }
        } else if ((cp0.cls & k_cls_m) == 0u) {
            if (after0 < len) {
                const CaseWordMatch m = match_case_word_from(data, len, after0);
                if (m.arm1_end > after0) {
                    word_end = m.arm1_end;
                } else if (m.arm2_end > after0) {
                    word_end = m.arm2_end;
                }
            }
        } else {
            const CaseWordMatch p1 = after0 < len ? match_case_word_from(data, len, after0)
                                                  : CaseWordMatch{after0, after0};
            if (p1.arm1_end > after0) {
                word_end = p1.arm1_end;
            } else {
                const CaseWordMatch p0 = match_case_word_from(data, len, pos);
                word_end = (p0.arm1_end > pos) ? p0.arm1_end : p0.arm2_end;
            }
        }

        if (word_end > pos) {
            if constexpr (k_contractions) {
                word_end = match_contraction(data, len, word_end);
            }
            out.push(data, pos, word_end);
            pos = word_end;
            continue;
        }

        if ((cp0.cls & k_cls_n) != 0u) {
            if constexpr (k_rtl_digits) {
                pos = emit_rtl_digits(data, len, pos, cp0.len, out);
            } else {
                std::size_t end = after0;
                for (int k = 1; k < 3 && end < len; ++k) {
                    const DecodedCp cp = next_cp(data, len, end);
                    if ((cp.cls & k_cls_n) == 0u) break;
                    end += cp.len;
                }
                out.push(data, pos, end);
                pos = end;
            }
            continue;
        }

        const bool sym0 = is_symbol(cp0.cls);
        bool sym_after_blank = false;
        std::size_t sym_cur = after0;
        if (!sym0 && cp0.value == ' ' && after0 < len) {
            const DecodedCp cp1 = next_cp(data, len, after0);
            if (is_symbol(cp1.cls)) {
                sym_after_blank = true;
                sym_cur = after0 + cp1.len;
            }
        }
        if (sym0 || sym_after_blank) {
            while (sym_cur < len) {
                const DecodedCp cp = next_cp(data, len, sym_cur);
                if (!is_symbol(cp.cls)) break;
                sym_cur += cp.len;
            }
            while (sym_cur < len &&
                   (data[sym_cur] == '\r' || data[sym_cur] == '\n' || data[sym_cur] == '/')) {
                ++sym_cur;
            }
            out.push(data, pos, sym_cur);
            pos = sym_cur;
            continue;
        }

        if ((cp0.cls & k_cls_space) != 0u) {
            const std::size_t end = scan_whitespace_end(data, len, pos, cp0.len, cp0.cls);
            out.push(data, pos, end);
            pos = end;
            continue;
        }

        out.push(data, pos, after0);
        pos = after0;
    }
}

void scan_cjk_stage3(const char* data, std::size_t begin, std::size_t limit, PieceBatch& out) {
    std::size_t pos = begin;
    while (pos < limit) {
        const DecodedCp cp0 = next_cp(data, limit, pos);
        const std::size_t after0 = pos + cp0.len;

        if ((cp0.cls & k_cls_ascii_punct) != 0u && after0 < limit) {
            const auto b1 = static_cast<unsigned char>(data[after0]);
            if (b1 < 0x80u && (k_ascii_class[b1] & k_cls_ascii_alpha) != 0u) {
                std::size_t cur = after0 + 1u;
                while (cur < limit) {
                    const auto bc = static_cast<unsigned char>(data[cur]);
                    if (bc >= 0x80u || (k_ascii_class[bc] & k_cls_ascii_alpha) == 0u) break;
                    ++cur;
                }
                out.push(data, pos, cur);
                pos = cur;
                continue;
            }
        }

        if ((cp0.cls & k_cls_letter_mark) != 0u) {
            const std::size_t end = scan_letter_mark_run(data, limit, after0);
            out.push(data, pos, end);
            pos = end;
            continue;
        }

        bool has_cp1 = false;
        DecodedCp cp1{};
        if (is_non_crlf_l_p_s(cp0.cls) && after0 < limit) {
            cp1 = next_cp(data, limit, after0);
            has_cp1 = true;
            if ((cp1.cls & k_cls_letter_mark) != 0u) {
                const std::size_t end = scan_letter_mark_run(data, limit, after0 + cp1.len);
                out.push(data, pos, end);
                pos = end;
                continue;
            }
        }

        const bool ps0 = (cp0.cls & k_cls_punct_sym) != 0u;
        bool ps_after_blank = false;
        std::size_t ps_cur = after0;
        if (!ps0 && cp0.value == ' ' && after0 < limit) {
            if (!has_cp1) {
                cp1 = next_cp(data, limit, after0);
                has_cp1 = true;
            }
            if ((cp1.cls & k_cls_punct_sym) != 0u) {
                ps_after_blank = true;
                ps_cur = after0 + cp1.len;
            }
        }
        if (ps0 || ps_after_blank) {
            while (ps_cur < limit) {
                const DecodedCp cp = next_cp(data, limit, ps_cur);
                if ((cp.cls & k_cls_punct_sym) == 0u) break;
                ps_cur += cp.len;
            }
            while (ps_cur < limit && (data[ps_cur] == '\r' || data[ps_cur] == '\n')) ++ps_cur;
            out.push(data, pos, ps_cur);
            pos = ps_cur;
            continue;
        }

        if ((cp0.cls & k_cls_space) != 0u) {
            const std::size_t end = scan_whitespace_end(data, limit, pos, cp0.len, cp0.cls);
            out.push(data, pos, end);
            pos = end;
            continue;
        }

        out.push(data, pos, after0);
        pos = after0;
    }
}

void scan_cjk_stage2_3(const char* data, std::size_t seg_begin, std::size_t seg_end,
                       PieceBatch& out) {
    std::size_t cur = seg_begin;
    while (cur < seg_end) {
        const DecodedCp cp0 = next_cp(data, seg_end, cur);
        if ((cp0.cls & k_cls_cjk_kana) != 0u) {
            std::size_t end = cur + cp0.len;
            while (end < seg_end) {
                const auto b = static_cast<unsigned char>(data[end]);
                if (b < 0x80u) break;
                const DecodedCp cp = decode_non_ascii(data, seg_end, end);
                if ((cp.cls & k_cls_cjk_kana) == 0u) break;
                end += cp.len;
            }
            out.push(data, cur, end);
            cur = end;
            continue;
        }
        std::size_t gap_end = cur + cp0.len;
        while (gap_end < seg_end) {
            const auto b = static_cast<unsigned char>(data[gap_end]);
            if (b < 0x80u) {
                ++gap_end;
                continue;
            }
            const DecodedCp cp = decode_non_ascii(data, seg_end, gap_end);
            if ((cp.cls & k_cls_cjk_kana) != 0u) break;
            gap_end += cp.len;
        }
        scan_cjk_stage3(data, cur, gap_end, out);
        cur = gap_end;
    }
}

void scan_cjk_numeric_rule(std::string_view text, PieceBatch& out) {
    const char* data = text.data();
    const std::size_t len = text.size();
    std::size_t pos = 0;
    while (pos < len) {
        const DecodedCp cp0 = next_cp(data, len, pos);
        if ((cp0.cls & k_cls_n) != 0u) {
            std::size_t end = pos + cp0.len;
            for (int k = 1; k < 3 && end < len; ++k) {
                const DecodedCp cp = next_cp(data, len, end);
                if ((cp.cls & k_cls_n) == 0u) break;
                end += cp.len;
            }
            out.push(data, pos, end);
            pos = end;
            continue;
        }
        std::size_t gap_end = pos + cp0.len;
        while (gap_end < len) {
            const auto b = static_cast<unsigned char>(data[gap_end]);
            if (b < 0x80u) {
                if (b >= '0' && b <= '9') break;
                ++gap_end;
                continue;
            }
            const DecodedCp cp = decode_non_ascii(data, len, gap_end);
            if ((cp.cls & k_cls_n) != 0u) break;
            gap_end += cp.len;
        }
        scan_cjk_stage2_3(data, pos, gap_end, out);
        pos = gap_end;
    }
}

}  // namespace

const std::array<std::uint16_t, 128>& ascii_class_table() noexcept { return k_ascii_class; }

std::uint16_t classify_codepoint(std::int32_t cp) noexcept {
    if (cp >= 0 && cp < 128) {
        std::uint16_t m = classify_utf8proc_category(cp);
        if ((cp >= 0x09 && cp <= 0x0D) || cp == 0x20) m |= k_cls_space;
        if (cp == '\r' || cp == '\n') m |= k_cls_crlf;
        if (cp == ' ') m |= k_cls_blank;
        if (cp == '/') m |= k_cls_slash;
        if (is_ascii_punct_cp(cp)) m |= k_cls_ascii_punct;
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) m |= k_cls_ascii_alpha;
        return m;
    }
    return classify_non_ascii(cp);
}

void scan_pieces(std::string_view text, Tokenizer::SplitRule rule, PieceCallback emit, void* ctx) {
    if (text.empty()) return;
    PieceBatch batch(emit, ctx);
    switch (rule) {
        case Tokenizer::SplitRule::cl100k_digit1:
            scan_contraction_rule(text, batch);
            break;
        case Tokenizer::SplitRule::gpt4_o200k:
            scan_case_aware_rule<true, false>(text, batch);
            break;
        case Tokenizer::SplitRule::tekken_v15:
            scan_case_aware_rule<false, true>(text, batch);
            break;
        case Tokenizer::SplitRule::cjk_numeric_v1:
            scan_cjk_numeric_rule(text, batch);
            break;
    }
    batch.flush();
}

namespace {

inline bool is_ascii_alnum_byte(char c) noexcept {
    const auto b = static_cast<unsigned char>(c);
    return (b >= '0' && b <= '9') || (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z');
}

inline bool is_ascii_graphic_byte(char c) noexcept {
    const auto b = static_cast<unsigned char>(c);
    return b >= 0x21u && b <= 0x7Eu;
}

std::size_t find_chunk_split(const char* data, std::size_t len, std::size_t cur) noexcept {
    const std::size_t start = cur + k_stable_chunk_bytes;
    const std::size_t lim1 = std::min(len, cur + 32u * 1024u);
    std::size_t scan = start - 1u;
    while (scan + 1u < lim1) {
        const void* hit = std::memchr(data + scan, '\n', lim1 - 1u - scan);
        if (hit == nullptr) break;
        const auto nl = static_cast<std::size_t>(static_cast<const char*>(hit) - data);
        const std::size_t p = nl + 1u;
        if (p < lim1 && is_ascii_alnum_byte(data[p])) return p;
        scan = p;
    }

    const std::size_t lim2 = (len > 1u) ? std::min(len - 1u, cur + 48u * 1024u) : 0u;
    scan = start;
    while (scan < lim2) {
        const void* hit = std::memchr(data + scan, ' ', lim2 - scan);
        if (hit == nullptr) break;
        const auto p = static_cast<std::size_t>(static_cast<const char*>(hit) - data);
        if (is_ascii_alnum_byte(data[p - 1u]) && is_ascii_graphic_byte(data[p + 1u])) return p;
        scan = p + 1u;
    }

    const std::size_t lim3 = std::min(len, cur + 64u * 1024u);
    for (std::size_t p = start; p < lim3; ++p) {
        const char ch = data[p];
        if ((ch == ',' || ch == '}' || ch == ']') && is_ascii_alnum_byte(data[p - 1u])) return p;
    }
    return 0u;
}

}  // namespace

void split_ordinary_chunks(std::string_view seg, std::size_t base_offset, std::size_t seg_index,
                           Tokenizer::SplitRule rule, std::vector<WorkChunk>& out) {
    if (seg.empty()) return;
    switch (rule) {
        case Tokenizer::SplitRule::gpt4_o200k:
        case Tokenizer::SplitRule::cl100k_digit1:
        case Tokenizer::SplitRule::cjk_numeric_v1:
        case Tokenizer::SplitRule::tekken_v15:
            break;
        default:
            out.push_back(WorkChunk{base_offset, base_offset + seg.size(), seg_index});
            return;
    }
    const char* data = seg.data();
    const std::size_t len = seg.size();
    std::size_t cur = 0;
    while (cur < len) {
        if (len - cur <= k_stable_chunk_bytes) {
            out.push_back(WorkChunk{base_offset + cur, base_offset + len, seg_index});
            break;
        }
        const std::size_t split = find_chunk_split(data, len, cur);
        if (split == 0u) {
            out.push_back(WorkChunk{base_offset + cur, base_offset + len, seg_index});
            break;
        }
        out.push_back(WorkChunk{base_offset + cur, base_offset + split, seg_index});
        cur = split;
    }
}

}  // namespace seppia::text
