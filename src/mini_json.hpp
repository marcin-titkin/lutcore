// Copyright (c) 2026 Marcin Titkin
// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace nem {

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;

    bool is_null()   const { return type == Type::Null; }
    bool is_bool()   const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_array()  const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    const JsonValue *find(const std::string &k) const {
        if (type != Type::Object) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
};

// Escapes `s` into a valid RFC 8259 JSON string body, replacing any malformed UTF-8 bytes with U+FFFD.
inline std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 16);
    static constexpr char UTF8_REPL[3] = {'\xEF', '\xBF', '\xBD'};
    const std::size_t n = s.size();
    std::size_t i = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80u) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b";  break;
                case '\f': out += "\\f";  break;
                case '\n': out += "\\n";  break;
                case '\r': out += "\\r";  break;
                case '\t': out += "\\t";  break;
                default:
                    if (c < 0x20u) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
            ++i;
        } else {
            // Validate UTF-8 sequence (2..4 bytes, no overlong, no UTF-16 surrogates, <= U+10FFFF)
            std::size_t need = 0;
            uint32_t cp = 0;
            if ((c & 0xE0u) == 0xC0u) { need = 2; cp = c & 0x1Fu; }
            else if ((c & 0xF0u) == 0xE0u) { need = 3; cp = c & 0x0Fu; }
            else if ((c & 0xF8u) == 0xF0u) { need = 4; cp = c & 0x07u; }
            bool valid = (need >= 2 && i + need <= n);
            if (valid) {
                for (std::size_t k = 1; k < need; ++k) {
                    const unsigned char b = static_cast<unsigned char>(s[i + k]);
                    if ((b & 0xC0u) != 0x80u) { valid = false; break; }
                    cp = (cp << 6) | (b & 0x3Fu);
                }
                if (valid) {
                    if ((need == 2 && cp < 0x80u) ||
                        (need == 3 && cp < 0x800u) ||
                        (need == 4 && cp < 0x10000u) ||
                        (cp >= 0xD800u && cp <= 0xDFFFu) ||
                        cp > 0x10FFFFu) {
                        valid = false;
                    }
                }
            }
            if (valid) {
                out.append(s, i, need);
                i += need;
            } else {
                out.append(UTF8_REPL, 3);
                ++i;
            }
        }
    }
    return out;
}

// Returns the byte length of the longest complete UTF-8 prefix of `s`
// (never splits inside a trailing incomplete multi-byte UTF-8 sequence).
inline std::size_t utf8_complete_prefix_len(const std::string &s) noexcept {
    const std::size_t n = s.size();
    if (n == 0) return 0;
    std::size_t cut = n;
    const std::size_t lookback = std::min<std::size_t>(n, 3);
    for (std::size_t back = 1; back <= lookback; ++back) {
        const unsigned char b = static_cast<unsigned char>(s[n - back]);
        if ((b & 0xC0u) == 0x80u) continue; // continuation byte
        std::size_t expected = 1;
        if ((b & 0xE0u) == 0xC0u) expected = 2;
        else if ((b & 0xF0u) == 0xE0u) expected = 3;
        else if ((b & 0xF8u) == 0xF0u) expected = 4;
        if (back < expected) {
            cut = n - back;
        }
        break;
    }
    return cut;
}

// Splits `pending` into a valid UTF-8 prefix ready to emit and leaves any incomplete
// trailing multi-byte sequence (1..3 bytes) inside `pending` for the next BPE token.
inline std::string flush_complete_utf8(std::string &pending) {
    if (pending.empty()) return {};
    const std::size_t cut = utf8_complete_prefix_len(pending);
    std::string ready = pending.substr(0, cut);
    pending.erase(0, cut);
    return ready;
}

class JsonParser {
    const std::string &src_;
    std::size_t pos_ = 0;
    static constexpr int MAX_DEPTH = 32;

    void skip_ws() {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
            else break;
        }
    }

    static void append_utf8(std::string &out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    uint32_t parse_hex4() {
        if (pos_ + 4 > src_.size()) throw std::runtime_error("JSON: truncated \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = src_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("JSON: invalid hex in \\u escape");
        }
        return v;
    }

    std::string parse_string() {
        if (pos_ >= src_.size() || src_[pos_] != '"') throw std::runtime_error("JSON: expected '\"'");
        ++pos_;
        std::string out;
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20u) throw std::runtime_error("JSON: unescaped control char");
            if (c == '\\') {
                if (pos_ >= src_.size()) throw std::runtime_error("JSON: truncated escape");
                const char e = src_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                                pos_ += 2;
                                const uint32_t lo = parse_hex4();
                                if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                } else {
                                    throw std::runtime_error("JSON: invalid low surrogate in \\u escape");
                                }
                            } else {
                                throw std::runtime_error("JSON: unpaired high surrogate in \\u escape");
                            }
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            throw std::runtime_error("JSON: unpaired low surrogate in \\u escape");
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: throw std::runtime_error("JSON: invalid escape");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("JSON: unterminated string");
    }

    JsonValue parse_number() {
        const std::size_t start = pos_;
        if (pos_ < src_.size() && src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            throw std::runtime_error("JSON: invalid number");
        }
        if (src_[pos_] == '0') {
            ++pos_;
        } else {
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        if (pos_ < src_.size() && src_[pos_] == '.') {
            ++pos_;
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                throw std::runtime_error("JSON: invalid fraction");
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                throw std::runtime_error("JSON: invalid exponent");
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        const std::string slice = src_.substr(start, pos_ - start);
        char *end = nullptr;
        const double v = std::strtod(slice.c_str(), &end);
        if (end != slice.c_str() + slice.size() || !std::isfinite(v)) {
            throw std::runtime_error("JSON: number out of range");
        }
        JsonValue j;
        j.type = JsonValue::Type::Number;
        j.num = v;
        return j;
    }

    JsonValue parse_value(int depth) {
        if (depth > MAX_DEPTH) throw std::runtime_error("JSON: nesting too deep");
        skip_ws();
        if (pos_ >= src_.size()) throw std::runtime_error("JSON: unexpected EOF");
        const char c = src_[pos_];
        if (c == '"') {
            JsonValue j;
            j.type = JsonValue::Type::String;
            j.str = parse_string();
            return j;
        }
        if (c == '{') {
            ++pos_;
            JsonValue j;
            j.type = JsonValue::Type::Object;
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == '}') { ++pos_; return j; }
            while (true) {
                skip_ws();
                const std::string key = parse_string();
                skip_ws();
                if (pos_ >= src_.size() || src_[pos_] != ':') throw std::runtime_error("JSON: expected ':'");
                ++pos_;
                j.obj[key] = parse_value(depth + 1);
                skip_ws();
                if (pos_ < src_.size() && src_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < src_.size() && src_[pos_] == '}') { ++pos_; return j; }
                throw std::runtime_error("JSON: expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++pos_;
            JsonValue j;
            j.type = JsonValue::Type::Array;
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ']') { ++pos_; return j; }
            while (true) {
                j.arr.push_back(parse_value(depth + 1));
                skip_ws();
                if (pos_ < src_.size() && src_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < src_.size() && src_[pos_] == ']') { ++pos_; return j; }
                throw std::runtime_error("JSON: expected ',' or ']'");
            }
        }
        if (c == 't' && src_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            JsonValue j; j.type = JsonValue::Type::Bool; j.b = true; return j;
        }
        if (c == 'f' && src_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            JsonValue j; j.type = JsonValue::Type::Bool; j.b = false; return j;
        }
        if (c == 'n' && src_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            return JsonValue{};
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number();
        }
        throw std::runtime_error("JSON: unexpected token");
    }

public:
    explicit JsonParser(const std::string &src) : src_(src) {}

    JsonValue parse() {
        JsonValue v = parse_value(0);
        skip_ws();
        if (pos_ != src_.size()) throw std::runtime_error("JSON: trailing characters");
        return v;
    }
};

inline JsonValue parse_json(const std::string &s) {
    return JsonParser(s).parse();
}

} // namespace nem
