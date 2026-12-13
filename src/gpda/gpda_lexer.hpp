// gpda_lexer.hpp — regex longest-match lexer for the tokenized GPDA engine.
//
// A faithful C++ port of loom's Python auto-lexer (loom/grammar/_gpda.py,
// class Lexer): rules are tried in declaration order; the LONGEST match at the
// current position wins; ties are broken by declaration order (earlier rule
// wins).  An 'EOF' sentinel token is appended.  Whitespace/comment skipping is
// NOT done here — those token types are emitted and the parser's skip_types
// makes them invisible (matching the Python split: Lexer.ignore is empty, the
// GraphParser carries skip_types).
//
// The rule table (name, ECMAScript-regex pattern) is generated from the .epeg
// grammar by loom.grammar.emit_cpp, so the grammar stays the single source of
// truth.  Patterns are matched anchored at the cursor via match_continuous.
//
// PERFORMANCE.  The naive form of this loop — run all N patterns through
// std::regex_search at every token — was the dominant cost of loading a .ftsl
// scene once the shared grammar became ftrace's front end: ~8.7 us per byte of
// scene text, i.e. ~200 ms for the largest scene in the tree, dwarfing the
// graph walk itself.  std::regex costs on the order of a microsecond per call
// and FTSL's table has 16 rules, so nearly every byte paid for 16 of them.
//
// Two structural fixes, both derived from the patterns themselves so the
// grammar stays the single source of truth and no rule table needs annotating:
//
//   1. FIRST-BYTE PREFILTER.  Each pattern is analysed once, at construction,
//      into the set of bytes it can possibly start with.  At each position only
//      the rules whose first-set contains the current byte are tried at all.
//      The analysis is conservative: anything it cannot prove is reported as
//      "unknown", and an unknown rule is always tried, so a prefilter miss can
//      only ever cost speed, never a token.
//
//   2. LITERAL FAST PATH.  A pattern with no metacharacters is just a string
//      (FTSL's table is 9/16 keywords and punctuation).  Those match with a
//      compare instead of a regex.
//
//   3. COMPILED PATTERNS.  Every other pattern runs on a small backtracking
//      machine (detail::Program) that prefers what ECMAScript prefers, so it
//      finds std::regex's match at a few nanoseconds a byte.
//
// All three preserve the longest-match / declaration-order-tiebreak semantics
// exactly; std::regex remains the fallback for anything not recognised, and
// lexerSelfTest (`ftrace -checklexer`) holds the machine to std::regex.
#pragma once

#include <bitset>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

#include "tokenized.hpp"

namespace gpda_lex {

struct LexRule {
    std::string name;
    std::string pattern;
};

namespace detail {

using ByteSet = std::bitset<256>;

inline void set_range(ByteSet& s, unsigned char lo, unsigned char hi) {
    for (unsigned c = lo; c <= hi; ++c) s.set(c);
}

// The character an escape sequence stands for, or -1 if it stands for a class
// (\d, \w, …) or something we don't model.
inline int escape_char(char c) {
    switch (c) {
        case 'n': return '\n';
        case 'r': return '\r';
        case 't': return '\t';
        case 'f': return '\f';
        case 'v': return '\v';
        case '0': return '\0';
        default:
            // A punctuation escape (\., \[, \\, …) stands for itself.  A letter
            // we don't recognise is a class shorthand or an anchor.
            return (std::isalnum(static_cast<unsigned char>(c)) ? -1
                                                                : (unsigned char)c);
    }
}

// Byte set of a shorthand class escape, or false if unrecognised.
inline bool escape_class(char c, ByteSet& out) {
    ByteSet s;
    switch (std::tolower(static_cast<unsigned char>(c))) {
        case 'd': set_range(s, '0', '9'); break;
        case 'w': set_range(s, 'a', 'z'); set_range(s, 'A', 'Z');
                  set_range(s, '0', '9'); s.set('_'); break;
        case 's': for (char ws : {' ', '\t', '\n', '\r', '\f', '\v'}) s.set((unsigned char)ws);
                  break;
        default: return false;
    }
    if (std::isupper(static_cast<unsigned char>(c))) s.flip();  // \D \W \S
    out = s;
    return true;
}

// An escape `\e`'s byte set: a shorthand class (\d \w \s, negated by capitals) or a character escape. False for
// anything else (an anchor, a backreference, an escape not modelled).
inline bool escape_set(char e, ByteSet& out) {
    if (escape_class(e, out)) return true;
    const int ch = escape_char(e);
    if (ch < 0) return false;
    out.reset();
    out.set((unsigned char)ch);
    return true;
}

// The bracket class at p[i] (i at its '['): its byte set into `out`, i past its ']'. Ranges, escapes, and `^`
// negation. False -- the pattern then not modelled -- for what ECMAScript reads otherwise than this would: a ']'
// first in the class (to ECMAScript an empty class, not a literal), a '[' inside one (POSIX `[:name:]`, `[.x.]`,
// `[=x=]`), a range bounded by a class escape, a range backwards, an unterminated class. FirstSet and Program
// read classes alike through this.
inline bool parse_class(const std::string& p, std::size_t& i, ByteSet& out) {
    ++i;                                       // '['
    bool negate = false;
    if (i < p.size() && p[i] == '^') { negate = true; ++i; }
    if (i < p.size() && p[i] == ']') return false;
    ByteSet s;
    while (i < p.size() && p[i] != ']') {
        if (p[i] == '[') return false;
        int lo;
        if (p[i] == '\\') {
            if (++i >= p.size()) return false;
            const char e = p[i++];
            ByteSet cls;
            if (escape_class(e, cls)) { s |= cls; continue; }
            lo = escape_char(e);
            if (lo < 0) return false;
        } else {
            lo = (unsigned char)p[i++];
        }
        if (i + 1 < p.size() && p[i] == '-' && p[i + 1] != ']') {   // a range
            ++i;
            int hi;
            if (p[i] == '\\') {
                if (++i >= p.size()) return false;
                hi = escape_char(p[i++]);
                if (hi < 0) return false;
            } else {
                if (p[i] == '[') return false;
                hi = (unsigned char)p[i++];
            }
            if (hi < lo) return false;
            set_range(s, (unsigned char)lo, (unsigned char)hi);
        } else {
            s.set((unsigned char)lo);
        }
    }
    if (i >= p.size()) return false;           // unterminated
    ++i;                                       // ']'
    if (negate) s.flip();
    out = s;
    return true;
}

// Recursive-descent first-set analyser over the ECMAScript subset that .epeg
// lex patterns use: alternation, concatenation, groups, char classes, `.`,
// escapes, literals, and the ?/*/+ quantifiers.
//
// Returns false the moment it meets anything it does not model — the caller
// then treats the rule as "always try", which is always safe.  It must never
// return a set that is too SMALL, so every unmodelled construct is a bail-out
// rather than a guess.
class FirstSet {
public:
    static bool analyse(const std::string& p, ByteSet& out) {
        FirstSet f(p);
        ByteSet s;
        bool nullable = false;
        if (!f.alt(s, nullable) || f.i_ != p.size()) return false;
        // A pattern that can match the empty string can start with anything;
        // such a rule contributes nothing to the prefilter.
        if (nullable) return false;
        out = s;
        return true;
    }

private:
    explicit FirstSet(const std::string& p) : p_(p) {}

    const std::string& p_;
    std::size_t i_ = 0;

    bool eof() const { return i_ >= p_.size(); }
    char peek() const { return p_[i_]; }

    // alt := seq ('|' seq)*
    bool alt(ByteSet& out, bool& nullable) {
        ByteSet acc;
        bool any_nullable = false;
        for (;;) {
            ByteSet s;
            bool n = false;
            if (!seq(s, n)) return false;
            acc |= s;
            any_nullable = any_nullable || n;
            if (!eof() && peek() == '|') { ++i_; continue; }
            break;
        }
        out = acc;
        nullable = any_nullable;
        return true;
    }

    // seq := atom*  — the first-set accumulates across leading nullable atoms.
    bool seq(ByteSet& out, bool& nullable) {
        ByteSet acc;
        bool still_nullable = true;   // no atom consumed yet => matches empty
        while (!eof() && peek() != '|' && peek() != ')') {
            ByteSet s;
            bool n = false;
            if (!atom(s, n)) return false;
            if (still_nullable) acc |= s;
            if (!n) still_nullable = false;
        }
        out = acc;
        nullable = still_nullable;
        return true;
    }

    // atom := element quantifier?
    bool atom(ByteSet& out, bool& nullable) {
        ByteSet s;
        if (!element(s)) return false;
        bool opt = false;
        if (!eof()) {
            char q = peek();
            if (q == '{') return false;                  // {n,m}: not modelled
            if (q == '*' || q == '?' || q == '+') {
                opt = (q != '+');
                ++i_;
                // A lazy modifier (`*?`, `+?`, `??`) doesn't change the
                // first set, but it does need consuming.
                if (!eof() && peek() == '?') ++i_;
            }
        }
        out = s;
        nullable = opt;
        return true;
    }

    bool element(ByteSet& out) {
        if (eof()) return false;
        char c = p_[i_];
        if (c == '(') {
            ++i_;
            // Only plain and non-capturing groups; lookaround changes the
            // first-set rules, so bail on `(?=`, `(?!`, `(?<`.
            if (i_ + 1 < p_.size() && p_[i_] == '?') {
                if (p_[i_ + 1] != ':') return false;
                i_ += 2;
            }
            ByteSet s;
            bool n = false;
            if (!alt(s, n)) return false;
            if (eof() || peek() != ')') return false;
            ++i_;
            if (n) return false;         // nullable group: give up
            out = s;
            return true;
        }
        if (c == '[') return parse_class(p_, i_, out);
        if (c == '.') {
            ++i_;
            out.set();
            out.reset('\n');             // ECMAScript `.` excludes newline
            return true;
        }
        if (c == '\\') {
            ++i_;
            if (eof()) return false;
            return escape_set(p_[i_++], out);   // anchors and unmodelled escapes refused
        }
        // Anchors and quantifier-position metacharacters have no first-set
        // meaning here; refuse rather than mis-model them.
        if (c == '^' || c == '$' || c == '*' || c == '+' || c == '?' ||
            c == '{' || c == '}' || c == ')' || c == ']') return false;
        ++i_;
        out.reset();
        out.set((unsigned char)c);
        return true;
    }
};

// A pattern that is just a run of ordinary characters (and character escapes)
// is a plain string and needs no regex engine.
inline bool literal_pattern(const std::string& p, std::string& out) {
    std::string s;
    for (std::size_t i = 0; i < p.size(); ++i) {
        char c = p[i];
        if (c == '\\') {
            if (++i >= p.size()) return false;
            int ch = escape_char(p[i]);
            if (ch < 0) return false;
            s.push_back((char)ch);
            continue;
        }
        // Anything that could quantify, group, anchor or branch disqualifies it.
        if (std::strchr("[](){}.*+?|^$", c) != nullptr) return false;
        s.push_back(c);
    }
    if (s.empty()) return false;
    out = s;
    return true;
}

// A pattern compiled for a backtracking machine that takes ECMAScript's order of preference -- an
// alternation's left branch first, a greedy quantifier's next iteration before its exit, a lazy one's exit
// first -- so the first match it reaches is the one std::regex_search(match_continuous) returns, at a few
// nanoseconds a byte where std::regex costs a microsecond a call. It models the subset FirstSet does, less
// `.` (which line terminators it excludes differs between engines) and less a quantifier over a body that can
// match nothing (ECMAScript fails such an iteration by a rule of its own, for `?` as for `*` and `+`): `compile`
// refuses anything else, and the rule keeps std::regex. A match that takes more than kStepBudget steps (a
// pathological backtrack) is left to std::regex too (`matchAt` returns Budget).
class Program {
public:
    enum class Result { NoMatch, Match, Budget };
    struct Frame { std::uint32_t pc; const char* at; };   // a backtrack point: where to resume, and from where

    static bool compile(const std::string& p, Program& out) {
        Program prog;
        Compiler c{p, prog};
        bool nullable = false;
        if (!c.alt(nullable) || c.i != p.size()) return false;
        prog.code_.push_back({Op::Match, 0, 0});
        out = std::move(prog);
        return true;
    }

    // The length of the match anchored at `s` (the text running to `end`), in `len`. `stack`: the caller's
    // scratch for the backtrack points, kept from call to call (a lexer's, for the length of its text).
    Result matchAt(const char* s, const char* end, std::size_t& len, std::vector<Frame>& stack) const {
        stack.clear();
        std::uint32_t pc = 0;
        const char* at = s;
        std::size_t steps = 0;
        for (;;) {
            if (++steps > kStepBudget) return Result::Budget;
            const Inst& in = code_[pc];
            bool fail = false;
            switch (in.op) {
                case Op::Set:
                    if (at < end && sets_[in.a].test((unsigned char)*at)) { ++at; ++pc; }
                    else fail = true;
                    break;
                case Op::Split:
                    stack.push_back({in.b, at});
                    pc = in.a;
                    break;
                case Op::Jmp:
                    pc = in.a;
                    break;
                case Op::Match:
                    len = (std::size_t)(at - s);
                    return Result::Match;
            }
            if (fail) {
                if (stack.empty()) return Result::NoMatch;
                pc = stack.back().pc;
                at = stack.back().at;
                stack.pop_back();
            }
        }
    }

private:
    static constexpr std::size_t kStepBudget = 1u << 20;
    enum class Op : std::uint8_t { Set, Split, Jmp, Match };
    // Set: consume a byte in sets_[a]. Split: go to a, on failure to b. Jmp: go to a.
    struct Inst { Op op; std::uint32_t a, b; };
    std::vector<Inst> code_;
    std::vector<ByteSet> sets_;

    struct Compiler {
        const std::string& p;
        Program& prog;
        std::size_t i = 0;

        bool eof() const { return i >= p.size(); }
        std::uint32_t here() const { return (std::uint32_t)prog.code_.size(); }
        std::uint32_t emit(Op op, std::uint32_t a = 0, std::uint32_t b = 0) {
            prog.code_.push_back({op, a, b});
            return here() - 1;
        }

        // alt := seq ('|' seq)*: Split(left, right); left; Jmp end; right ... `nullable`: whether some branch can
        // match nothing.
        bool alt(bool& nullable) {
            nullable = false;
            std::vector<std::uint32_t> jumps;
            for (;;) {
                const std::uint32_t split = emit(Op::Split);
                prog.code_[split].a = here();
                bool n = false;
                if (!seq(n)) return false;
                nullable = nullable || n;
                if (!eof() && p[i] == '|') {
                    ++i;
                    jumps.push_back(emit(Op::Jmp));
                    prog.code_[split].b = here();
                    continue;
                }
                // The last branch needs no split: make this one a jump to its left side.
                prog.code_[split] = {Op::Jmp, prog.code_[split].a, 0};
                break;
            }
            for (std::uint32_t j : jumps) prog.code_[j].a = here();
            return true;
        }
        bool seq(bool& nullable) {
            nullable = true;
            while (!eof() && p[i] != '|' && p[i] != ')') {
                bool n = false;
                if (!atom(n)) return false;
                nullable = nullable && n;
            }
            return true;
        }
        // atom := element quantifier? -- the element compiled in place, then wrapped.
        bool atom(bool& nullable) {
            const std::uint32_t start = here();
            bool elemNullable = false;
            if (!element(elemNullable)) return false;
            if (eof()) { nullable = elemNullable; return true; }
            const char q = p[i];
            if (q == '{') return false;
            if (q != '*' && q != '+' && q != '?') { nullable = elemNullable; return true; }
            ++i;
            const bool lazy = !eof() && p[i] == '?';
            if (lazy) ++i;
            if (elemNullable) return false;   // a quantifier over a body that can match nothing
            // The element's code, lifted out, to be re-emitted inside the quantifier's frame.
            std::vector<Inst> body(prog.code_.begin() + start, prog.code_.end());
            prog.code_.resize(start);
            const auto place = [&](std::uint32_t at) {   // the body at `at`, its jumps moved with it
                for (Inst in : body) {
                    if (in.op != Op::Set && in.op != Op::Match) {
                        in.a = in.a - start + at;
                        if (in.op == Op::Split) in.b = in.b - start + at;
                    }
                    prog.code_.push_back(in);
                }
            };
            if (q == '?') {                     // Split(body, end) / lazy Split(end, body)
                const std::uint32_t split = emit(Op::Split);
                place(split + 1);
                const std::uint32_t end = here();
                prog.code_[split].a = lazy ? end : split + 1;
                prog.code_[split].b = lazy ? split + 1 : end;
                nullable = true;
            } else if (q == '*') {              // L: Split(body, end); body; Jmp L; end
                const std::uint32_t split = emit(Op::Split);
                place(split + 1);
                emit(Op::Jmp, split);
                const std::uint32_t end = here();
                prog.code_[split].a = lazy ? end : split + 1;
                prog.code_[split].b = lazy ? split + 1 : end;
                nullable = true;
            } else {                            // L: body; Split(L, end)
                const std::uint32_t loop = here();
                place(loop);
                const std::uint32_t split = emit(Op::Split);
                const std::uint32_t end = here();
                prog.code_[split].a = lazy ? end : loop;
                prog.code_[split].b = lazy ? loop : end;
                nullable = false;
            }
            return true;
        }
        bool set(const ByteSet& s) {
            prog.sets_.push_back(s);
            emit(Op::Set, (std::uint32_t)prog.sets_.size() - 1);
            return true;
        }
        bool element(bool& nullable) {
            nullable = false;
            if (eof()) return false;
            const char c = p[i];
            if (c == '(') {
                ++i;
                if (i + 1 < p.size() && p[i] == '?') {
                    if (p[i + 1] != ':') return false;   // lookaround
                    i += 2;
                }
                if (!alt(nullable)) return false;        // the group's nullability, for a quantifier after it
                if (eof() || p[i] != ')') return false;
                ++i;
                return true;
            }
            ByteSet s;
            if (c == '[') return parse_class(p, i, s) && set(s);
            if (c == '\\') {
                ++i;
                if (eof()) return false;
                return escape_set(p[i++], s) && set(s);
            }
            if (std::strchr("^$*+?{}).|]", c) != nullptr) return false;   // `.` too: see the class comment
            ++i;
            s.set((unsigned char)c);
            return set(s);
        }
    };
};

}  // namespace detail

class Lexer {
public:
    explicit Lexer(const std::vector<LexRule>& rules) {
        compiled_.reserve(rules.size());
        for (const auto& r : rules) {
            Compiled c;
            c.name = r.name;
            c.is_literal = detail::literal_pattern(r.pattern, c.literal);
            if (!c.is_literal) {
                c.re = std::regex(r.pattern, std::regex::ECMAScript);
                c.has_prog = detail::Program::compile(r.pattern, c.prog);
            }
            if (c.is_literal) {
                c.first.reset();
                c.first.set((unsigned char)c.literal[0]);
                c.first_known = true;
            } else {
                c.first_known = detail::FirstSet::analyse(r.pattern, c.first);
            }
            compiled_.push_back(std::move(c));
        }
    }

    // Tokenize `text`.  Throws std::runtime_error on an unlexable character.
    std::vector<gpda_tok::Token> tokenize(const std::string& text) const {
        std::vector<gpda_tok::Token> out;
        out.reserve(text.size() / 4 + 8);      // ~4 bytes/token on real .ftsl
        std::size_t pos = 0;
        std::uint32_t line = 1, col = 1;
        const auto begin = text.cbegin();
        const auto end = text.cend();
        std::smatch m;
        std::vector<detail::Program::Frame> stack;   // the machine's backtrack points, kept from token to token
        while (pos < text.size()) {
            const unsigned char cur = (unsigned char)text[pos];
            const std::string* best_name = nullptr;
            std::size_t best_len = 0;
            for (const auto& c : compiled_) {
                // Prefilter: skip rules that provably cannot start here.  An
                // unanalysable rule has first_known == false and is always run.
                if (c.first_known && !c.first.test(cur)) continue;

                std::size_t len = 0;
                if (c.is_literal) {
                    if (text.compare(pos, c.literal.size(), c.literal) != 0)
                        continue;
                    len = c.literal.size();
                } else {
                    using R = detail::Program::Result;
                    const R r = c.has_prog ? c.prog.matchAt(text.data() + pos, text.data() + text.size(), len, stack)
                                           : R::Budget;
                    if (r == R::NoMatch) continue;
                    if (r == R::Budget) {   // no program, or one past its step budget: std::regex
                        if (!std::regex_search(begin + pos, end, m, c.re,
                                               std::regex_constants::match_continuous))
                            continue;
                        len = static_cast<std::size_t>(m.length(0));
                    }
                }
                // strictly-greater keeps the earliest rule on ties
                if (len > best_len) {
                    best_len = len;
                    best_name = &c.name;
                }
            }
            if (best_name == nullptr || best_len == 0) {
                throw std::runtime_error(
                    "gpda_lex: unexpected character '" +
                    std::string(1, text[pos]) + "' at line " +
                    std::to_string(line) + ", col " + std::to_string(col));
            }
            out.push_back(gpda_tok::Token{*best_name,
                                          text.substr(pos, best_len), line, col});
            const std::string& value = out.back().value;
            for (char ch : value) {
                if (ch == '\n') { ++line; col = 1; }
                else { ++col; }
            }
            pos += best_len;
        }
        out.push_back(gpda_tok::Token{"EOF", "", line, col});
        return out;
    }

private:
    struct Compiled {
        std::string name;
        std::regex re;                 // unused when is_literal
        detail::Program prog;          // when has_prog: what runs, `re` its fallback
        std::string literal;
        detail::ByteSet first;
        bool first_known = false;
        bool is_literal = false;
        bool has_prog = false;
    };
    std::vector<Compiled> compiled_;
};

// `ftrace -checklexer`: detail::Program against std::regex_search(match_continuous), the matcher it stands in
// for -- on every pattern of `rules` that compiles, and on patterns made to tell an engine that prefers the
// longest match from ECMAScript's order (an alternation's left branch, lazy quantifiers), over random strings
// of the bytes the patterns care about. Each must match where std::regex matches, as far, and fail where it
// fails. Prints what it found; true when all agree.
inline bool lexerSelfTest(const std::vector<LexRule>& rules) {
    bool ok = true;
    // Every rule the lexer would run on the machine must compile: one that did not would fall back to std::regex
    // without a word.
    std::vector<std::string> pats;
    for (const LexRule& r : rules) {
        std::string lit;
        if (detail::literal_pattern(r.pattern, lit)) continue;   // a string compare, not the machine
        detail::Program prog;
        if (!detail::Program::compile(r.pattern, prog)) {
            std::printf("[checklexer] FAIL -- rule %s does not compile, and would run on std::regex: /%s/\n",
                        r.name.c_str(), r.pattern.c_str());
            ok = false;
        }
        pats.push_back(r.pattern);
    }
    const std::size_t ruleCount = pats.size();
    for (const char* p : {"a|ab", "(?:a|ab)c", "a*?b", "a+?", "(?:ab|a)(?:bc|c)", "x(?:y|yz)?z", "(?:a|b)*?c",
                          "[0-9]+\\.?[0-9]*", "(?:aa|a)+b", "(?:a|aa)*a", "b(?:a+?)?", "[^a-c]+|a"})
        pats.push_back(p);
    const std::string alphabet = " \t\r\n#/\"(){}[]=+-.eE019abcxyz_\xC3";   // and a byte of UTF-8 past ASCII
    // Fragments whose runs nest parentheses, as random bytes almost never do, for PARENWORD's and WORD's inner
    // branches.
    const char* const fragments[] = {"(", ")", "((", "))", "(a)", "(a b)", "((a) b)", "(((a)))", "x", "1.5e3", " ",
                                     "=", "#", "\"", "[", "]", "{", "a(b(c d)e)f"};
    const std::size_t nFrag = sizeof fragments / sizeof fragments[0];
    std::uint64_t st = 0x9E3779B97F4A7C15ull;
    const auto rnd = [&st]() { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; };
    std::vector<detail::Program::Frame> stack;
    int compiled = 0, failures = 0;
    long long cases = 0, budget = 0;
    for (const std::string& p : pats) {
        detail::Program prog;
        if (!detail::Program::compile(p, prog)) continue;
        ++compiled;
        const std::regex re(p, std::regex::ECMAScript);
        for (int k = 0; k < 40000; ++k) {
            std::string s;
            if (k % 2 == 0) {
                const int n = (int)(rnd() % 25);
                for (int j = 0; j < n; ++j) s.push_back(alphabet[rnd() % alphabet.size()]);
            } else {
                const int n = (int)(rnd() % 8);
                for (int j = 0; j < n; ++j) s += fragments[rnd() % nFrag];
            }
            std::smatch m;
            const bool want = std::regex_search(s.cbegin(), s.cend(), m, re, std::regex_constants::match_continuous);
            std::size_t len = 0;
            const detail::Program::Result r = prog.matchAt(s.data(), s.data() + s.size(), len, stack);
            ++cases;
            if (r == detail::Program::Result::Budget) { ++budget; continue; }
            const bool got = r == detail::Program::Result::Match;
            if (got != want || (got && len != (std::size_t)m.length(0))) {
                if (++failures <= 10)
                    std::printf("[checklexer] FAIL -- /%s/ on \"%s\": std::regex %s %zu, the machine %s %zu\n",
                                p.c_str(), s.c_str(), want ? "matches" : "fails", want ? (std::size_t)m.length(0) : 0,
                                got ? "matches" : "fails", len);
            }
        }
    }
    // What the machine must leave to std::regex: classes ECMAScript reads otherwise than a POSIX reading would, a
    // quantifier over a body that can match nothing, and what it does not model.
    for (const char* p : {"[]a]", "[^]a]", "[[:alpha:]]+", "(?:|a)?", "(?:a*?)?", "(?:b?|a)+", "a{2}", ".", "^a"}) {
        detail::Program prog;
        if (detail::Program::compile(p, prog)) {
            std::printf("[checklexer] FAIL -- /%s/ compiles, which the machine must leave to std::regex\n", p);
            ok = false;
        }
    }
    std::printf("[checklexer] %zu non-literal rule(s), %d pattern(s) compiled of %zu, %lld cases, %lld past the step "
                "budget, %d differing\n", ruleCount, compiled, pats.size(), cases, budget, failures);
    if (budget) std::printf("[checklexer] FAIL -- %lld match(es) ran past the step budget\n", budget);
    if (failures || budget) ok = false;
    if (!ok) return false;
    std::printf("[checklexer] PASS\n");
    return true;
}

}  // namespace gpda_lex
