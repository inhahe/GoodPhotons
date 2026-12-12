// tokenized.cpp — implementation of gpda_tok::Parser

#include "tokenized.hpp"

#include <algorithm>

namespace gpda_tok {

// ============================================================================
// ParseNode::pretty
// ============================================================================

std::string ParseNode::pretty(int indent) const {
    std::string prefix(indent * 2, ' ');
    std::ostringstream os;
    if (children.empty()) {
        // Terminal
        os << prefix << name << ": \"" << value << "\"";
    } else {
        os << prefix << name << ":";
        for (const auto& c : children) {
            os << "\n" << c->pretty(indent + 1);
        }
    }
    return os.str();
}

// ============================================================================
// expand_all / expand
// ============================================================================

std::vector<Cursor> Parser::expand_all(const std::vector<Cursor>& cursors,
                                       std::uint32_t tok_pos) {
    std::vector<Cursor> out;
    expand_all_into(cursors, tok_pos, out);
    return out;
}

void Parser::expand_all_into(const std::vector<Cursor>& cursors, std::uint32_t tok_pos,
                             std::vector<Cursor>& out) {
    out.clear();
    for (const auto& c : cursors) {
        Visited& visited = acquire_visited();
        expand(c.node, c.stack, c.children, tok_pos, out, visited);
        release_visited();
    }
}

void Parser::expand(std::uint32_t initial_node,
                    const PListPtr<StackEntry>& initial_stack,
                    const PListPtr<ParseNodePtr>& initial_children,
                    std::uint32_t tok_pos,
                    std::vector<Cursor>& out,
                    Visited& visited) {
    std::vector<WorkItem>& work = acquire_work();
    struct Release { Parser* p; ~Release() { p->release_work(); } } release{this};
    work.push_back({initial_node, initial_stack, initial_children});

    while (!work.empty()) {
        WorkItem it = std::move(work.back());
        work.pop_back();

        while (true) {
            if (it.stack && it.stack->length > max_depth) break;

            if (!visited.insert(it.node, it.stack)) break;

            const Node& n = graph.nodes[it.node];

            if (n.type == NodeType::Split || n.type == NodeType::RuleStart) {
                if (n.links.empty()) break;
                for (std::size_t i = n.links.size(); i-- > 1; ) {
                    work.push_back({n.links[i], it.stack, it.children});
                }
                it.node = n.links[0];
                continue;
            }

            if (n.type == NodeType::RuleRef) {
                if (n.rule_id >= graph.rule_starts.size()) {
                    throw std::runtime_error("Unknown rule: " + n.value);
                }
                StackEntry entry;
                entry.rule_id = n.rule_id;
                entry.return_links = n.links_shared;
                entry.parent_children = it.children;
                entry.start_pos = tok_pos;
                std::size_t prev = it.stack ? it.stack->head.merge_hash : 0;
                entry.merge_hash = prev * 2654435761u
                                   + (entry.rule_id * 65537u + entry.start_pos);
                it.stack = plist_push(it.stack, std::move(entry));
                it.children = nullptr;
                it.node = graph.rule_starts[n.rule_id];
                continue;
            }

            if (n.type == NodeType::RuleEnd) {
                if (!it.stack) break;
                const StackEntry& top = it.stack->head;
                PListPtr<ParseNodePtr> new_children;
                if (top.rule_id < graph.rule_stripped.size() &&
                        graph.rule_stripped[top.rule_id]) {
                    new_children = top.parent_children;
                } else {
                    auto rule_node = make_parse_node();
                    rule_node->name = graph.rule_names[top.rule_id];
                    rule_node->children = plist_to_vector(it.children);
                    new_children = plist_push(top.parent_children,
                                               rule_node);
                }

                auto new_stack = plist_pop(it.stack);
                if (top.return_links->empty()) break;
                for (std::size_t i = top.return_links->size(); i-- > 1; ) {
                    work.push_back({(*top.return_links)[i], new_stack,
                                    new_children});
                }
                it.node = (*top.return_links)[0];
                it.stack = std::move(new_stack);
                it.children = std::move(new_children);
                continue;
            }

            if (n.type == NodeType::PredNot || n.type == NodeType::PredAnd) {
                bool matched = evaluate_predicate(n.pred_start, tok_pos);
                bool passes = (n.type == NodeType::PredAnd && matched) ||
                              (n.type == NodeType::PredNot && !matched);
                if (!passes || n.links.empty()) break;
                for (std::size_t i = n.links.size(); i-- > 1; ) {
                    work.push_back({n.links[i], it.stack, it.children});
                }
                it.node = n.links[0];
                continue;
            }

            if (n.type == NodeType::SubCheckNot) {
                // EBNF A - B: stack.top().start_pos is A's start, tok_pos
                // is A's end.  Reject if B matches exactly that span.
                if (!it.stack) break;
                std::uint32_t sp = it.stack->head.start_pos;
                if (evaluate_predicate_bounded(n.pred_start, sp, tok_pos)) {
                    break;
                }
                if (n.links.empty()) break;
                for (std::size_t i = n.links.size(); i-- > 1; ) {
                    work.push_back({n.links[i], it.stack, it.children});
                }
                it.node = n.links[0];
                continue;
            }

            // Terminal
            out.push_back({it.node, it.stack, it.children});
            break;
        }
    }
}

// ============================================================================
// evaluate_predicate_bounded
// ============================================================================

bool Parser::evaluate_predicate_bounded(std::uint32_t pred_start,
                                        std::uint32_t start_pos,
                                        std::uint32_t end_pos) {
    if (++pred_depth_ > 50) { --pred_depth_; return false; }
    struct Scope { int* p; ~Scope() { --*p; } } scope{&pred_depth_};

    std::vector<Cursor> cursors = {{pred_start, nullptr, nullptr}};
    if (start_pos == end_pos) {
        return !find_completions(cursors, start_pos).empty();
    }
    const auto& toks = *tokens_;
    for (std::size_t i = start_pos; i < end_pos; ++i) {
        auto expanded = expand_all(cursors, static_cast<std::uint32_t>(i));
        std::vector<Cursor> next;
        for (const auto& e : expanded) {
            if (token_matches(graph.nodes[e.node], toks[i])) {
                for (std::uint32_t link : graph.nodes[e.node].links) {
                    next.push_back({link, e.stack, e.children});
                }
            }
        }
        if (next.empty()) return false;
        cursors = dedup(next);
    }
    return !find_completions(cursors, end_pos).empty();
}

// ============================================================================
// evaluate_predicate
// ============================================================================

bool Parser::evaluate_predicate(std::uint32_t pred_start,
                                std::uint32_t tok_pos) {
    if (++pred_depth_ > 50) { --pred_depth_; return false; }
    struct Scope { int* p; ~Scope() { --*p; } } scope{&pred_depth_};

    std::vector<Cursor> cursors = {{pred_start, nullptr, nullptr}};
    if (!find_completions(cursors, tok_pos).empty()) return true;

    const auto& toks = *tokens_;
    for (std::size_t i = tok_pos; i < toks.size(); ++i) {
        auto expanded = expand_all(cursors, static_cast<std::uint32_t>(i));
        std::vector<Cursor> next;
        for (const auto& e : expanded) {
            if (token_matches(graph.nodes[e.node], toks[i])) {
                for (std::uint32_t link : graph.nodes[e.node].links) {
                    next.push_back({link, e.stack, e.children});
                }
            }
        }
        // Predicates see skip tokens the same way the main loop does:
        // skip tokens are optionally-consumable, so keep original cursors
        // alongside matched ones.
        if (graph.skip_types.count(toks[i].type)) {
            for (const auto& c : cursors) next.push_back(c);
        } else if (next.empty()) {
            return false;
        }
        cursors = dedup(next);
        if (!find_completions(cursors,
                               static_cast<std::uint32_t>(i + 1)).empty())
            return true;
    }
    return !find_completions(cursors,
                              static_cast<std::uint32_t>(toks.size()))
                .empty();
}

// ============================================================================
// find_completions / find_completion
// ============================================================================

std::vector<ParseNodePtr> Parser::find_completions(
    const std::vector<Cursor>& cursors, std::uint32_t tok_pos) {
    std::vector<ParseNodePtr> results;
    for (const auto& c : cursors) {
        Visited& visited = acquire_visited();
        find_completion(c.node, c.stack, c.children, tok_pos,
                        results, visited);
        release_visited();
    }
    return results;
}

void Parser::find_completion(std::uint32_t initial_node,
                             const PListPtr<StackEntry>& initial_stack,
                             const PListPtr<ParseNodePtr>& initial_children,
                             std::uint32_t tok_pos,
                             std::vector<ParseNodePtr>& out,
                             Visited& visited) {
    std::vector<WorkItem>& work = acquire_work();
    struct Release { Parser* p; ~Release() { p->release_work(); } } release{this};
    work.push_back({initial_node, initial_stack, initial_children});

    while (!work.empty()) {
        WorkItem it = std::move(work.back());
        work.pop_back();

        while (true) {
            if (!visited.insert(it.node, it.stack)) break;

            const Node& n = graph.nodes[it.node];

            if (n.type == NodeType::Split || n.type == NodeType::RuleStart) {
                if (n.links.empty()) break;
                for (std::size_t i = n.links.size(); i-- > 1; ) {
                    work.push_back({n.links[i], it.stack, it.children});
                }
                it.node = n.links[0];
                continue;
            }

            if (n.type == NodeType::RuleRef) {
                if (n.rule_id >= graph.rule_starts.size()) break;
                StackEntry entry;
                entry.rule_id = n.rule_id;
                entry.return_links = n.links_shared;
                entry.parent_children = it.children;
                entry.start_pos = tok_pos;
                std::size_t prev = it.stack ? it.stack->head.merge_hash : 0;
                entry.merge_hash = prev * 2654435761u
                                   + (entry.rule_id * 65537u + entry.start_pos);
                it.stack = plist_push(it.stack, std::move(entry));
                it.children = nullptr;
                it.node = graph.rule_starts[n.rule_id];
                continue;
            }

            if (n.type == NodeType::PredNot || n.type == NodeType::PredAnd) {
                bool matched = evaluate_predicate(n.pred_start, tok_pos);
                bool passes = (n.type == NodeType::PredAnd && matched) ||
                              (n.type == NodeType::PredNot && !matched);
                if (!passes || n.links.empty()) break;
                for (std::size_t i = n.links.size(); i-- > 1; ) {
                    work.push_back({n.links[i], it.stack, it.children});
                }
                it.node = n.links[0];
                continue;
            }

            if (n.type == NodeType::SubCheckNot) {
                if (!it.stack) break;
                std::uint32_t sp = it.stack->head.start_pos;
                if (evaluate_predicate_bounded(n.pred_start, sp, tok_pos)) {
                    break;
                }
                if (n.links.empty()) break;
                for (std::size_t i = n.links.size(); i-- > 1; ) {
                    work.push_back({n.links[i], it.stack, it.children});
                }
                it.node = n.links[0];
                continue;
            }

            if (n.type == NodeType::RuleEnd) {
                if (it.stack) {
                    const StackEntry& top = it.stack->head;
                    PListPtr<ParseNodePtr> new_children;
                    if (top.rule_id < graph.rule_stripped.size() &&
                            graph.rule_stripped[top.rule_id]) {
                        new_children = top.parent_children;
                    } else {
                        auto rule_node = make_parse_node();
                        rule_node->name = graph.rule_names[top.rule_id];
                        rule_node->children = plist_to_vector(it.children);
                        new_children = plist_push(top.parent_children,
                                                   rule_node);
                    }

                    auto new_stack = plist_pop(it.stack);
                    if (top.return_links->empty()) break;
                    for (std::size_t i = top.return_links->size(); i-- > 1; ) {
                        work.push_back({(*top.return_links)[i], new_stack,
                                        new_children});
                    }
                    it.node = (*top.return_links)[0];
                    it.stack = std::move(new_stack);
                    it.children = std::move(new_children);
                    continue;
                } else {
                    auto result = make_parse_node();
                    result->name = n.rule_name;
                    result->children = plist_to_vector(it.children);
                    out.push_back(result);
                    break;
                }
            }

            // MatchStr / MatchTok — dead end
            break;
        }
    }
}

// ============================================================================
// dedup
// ============================================================================

std::vector<Cursor> Parser::dedup(const std::vector<Cursor>& cursors) {
    std::vector<Cursor> out;
    dedup_into(cursors, out);
    return out;
}

void Parser::dedup_into(const std::vector<Cursor>& cursors, std::vector<Cursor>& out) {
    // First-seen wins; combined with link-order traversal in expand(),
    // this implements ordered-choice disambiguation naturally.
    //
    // Prediction merging (Earley-style): see scannerless.cpp for the
    // full rationale.  The dedup key uses (node_id, stack_merge_hash)
    // which excludes return links; on key match we union the return-
    // link sets at every stack frame.
    std::vector<DedupEntry>& seen = dedup_seen_;
    seen.clear();
    out.clear();

    for (const auto& c : cursors) {
        const std::size_t sh = c.stack ? c.stack->head.merge_hash : 0;

        bool found = false;
        for (auto& e : seen) {
            if (e.node_id == c.node && e.stack_hash == sh) {
                const PList<StackEntry>* ra = out[e.out_idx].stack.get();
                const PList<StackEntry>* rb = c.stack.get();
                // A merge only where the two stacks are as long and some frame's return links differ: walked in
                // place, as nearly always no frame does, before any frame is copied.
                bool merge = false;
                if (ra != rb && ra && rb && ra->length == rb->length) {
                    for (auto a = ra, b = rb; a; a = a->tail.get(), b = b->tail.get())
                        if (a->head.return_links.get() != b->head.return_links.get()) { merge = true; break; }
                }
                if (merge) {
                    auto sa = out[e.out_idx].stack;
                    auto sb = c.stack;
                    std::vector<StackEntry> fa, fb;
                    for (auto p = sa.get(); p; p = p->tail.get())
                        fa.push_back(p->head);
                    for (auto p = sb.get(); p; p = p->tail.get())
                        fb.push_back(p->head);
                    if (fa.size() == fb.size()) {
                        bool any_diff = false;
                        for (std::size_t i = 0; i < fa.size(); ++i) {
                            if (fa[i].return_links.get()
                                    != fb[i].return_links.get()) {
                                any_diff = true;
                                auto merged = std::make_shared<
                                    std::vector<std::uint32_t>>(
                                        *fa[i].return_links);
                                for (auto id : *fb[i].return_links) {
                                    if (std::find(merged->begin(),
                                                  merged->end(), id)
                                            == merged->end()) {
                                        merged->push_back(id);
                                    }
                                }
                                fa[i].return_links = std::move(merged);
                            }
                        }
                        if (any_diff) {
                            PListPtr<StackEntry> ns;
                            for (std::size_t i = fa.size(); i-- > 0; ) {
                                ns = plist_push(ns, std::move(fa[i]));
                            }
                            out[e.out_idx].stack = std::move(ns);
                        }
                    }
                }
                found = true;
                break;
            }
        }
        if (!found) {
            seen.push_back({c.node, sh, out.size()});
            out.push_back(c);
        }
    }
}

// ============================================================================
// reconstruct_lr
// ============================================================================

ParseNodePtr Parser::reconstruct_lr(const ParseNodePtr& tree) {
    if (!tree || tree->children.empty()) return tree;

    // Recurse; return the input tree unchanged if no child was rebuilt
    // and this rule isn't itself LR.  Eliminates per-parse allocations
    // for non-LR subtrees (most of the tree for arith-style grammars).
    std::vector<ParseNodePtr> new_children;
    new_children.reserve(tree->children.size());
    bool any_changed = false;
    for (const auto& c : tree->children) {
        auto nc = reconstruct_lr(c);
        if (nc.get() != c.get()) any_changed = true;
        new_children.push_back(std::move(nc));
    }

    auto it = graph.lr_meta.find(tree->name);
    if (it == graph.lr_meta.end()) {
        if (!any_changed) return tree;
        auto n = make_parse_node();
        n->name = tree->name;
        n->value = tree->value;
        n->children = std::move(new_children);
        return n;
    }

    const std::string& tail_name = it->second;
    std::vector<ParseNodePtr> base, tails;
    for (const auto& c : new_children) {
        if (c->name == tail_name) tails.push_back(c);
        else                       base.push_back(c);
    }

    if (tails.empty()) {
        auto n = make_parse_node();
        n->name = tree->name;
        n->children = std::move(base);
        return n;
    }

    auto cur = make_parse_node();
    cur->name = tree->name;
    cur->children = base;
    for (const auto& t : tails) {
        auto nxt = make_parse_node();
        nxt->name = tree->name;
        nxt->children.reserve(1 + t->children.size());
        nxt->children.push_back(cur);
        for (const auto& tc : t->children) nxt->children.push_back(tc);
        cur = nxt;
    }
    return cur;
}

// ============================================================================
// make_error
// ============================================================================

// `expanded` holds nothing but terminal nodes (expand() only ever emits those),
// so it IS the accepted-continuation set at this position — no guessing, no
// separate FIRST-set computation.  Rendering it is the whole trick behind a
// decent GPDA diagnostic.
ParseError Parser::make_error(const std::vector<Cursor>& expanded,
                              const Token* tok, std::size_t pos,
                              const Token* last) const {
    std::vector<std::string> expected;
    std::vector<std::string> context;

    // Preserve graph link order (== the grammar's ordered choice), so the most
    // likely continuation is listed first; collapse duplicates.
    auto push_unique = [](std::vector<std::string>& v, std::string s) {
        for (const auto& x : v) if (x == s) return;
        v.push_back(std::move(s));
    };
    for (const auto& e : expanded) {
        const Node& n = graph.nodes[e.node];
        if (n.type == NodeType::MatchStr)      push_unique(expected, "'" + n.value + "'");
        else if (n.type == NodeType::MatchTok) push_unique(expected, n.value);
    }

    // Rule context, innermost first.  The FIRST cursor's stack is the one
    // reported: cursors come out of expand() in graph link order, which is the
    // grammar's ordered choice, so cursor 0 is the highest-priority alternative
    // the parser was pursuing — the one a human most likely meant.  (Listing
    // every cursor's stack would be exhaustive but unreadable.)
    //
    // Anonymous helpers (`_sub_N` from EBNF subtraction, and anything the
    // grammar marked stripped) are compiler artefacts, not language concepts —
    // never show them to a user.
    auto push_rule = [&](std::uint32_t rid) {
        if (rid >= graph.rule_names.size()) return;
        if (rid < graph.rule_stripped.size() && graph.rule_stripped[rid]) return;
        const std::string& nm = graph.rule_names[rid];
        if (nm.empty() || nm[0] == '_') return;
        push_unique(context, nm);
    };
    if (!expanded.empty())
        for (auto s = expanded.front().stack; s; s = s->tail) push_rule(s->head.rule_id);
    // The start rule is never pushed onto the stack (the parse begins inside
    // it), so add it explicitly as the outermost frame — otherwise a failure at
    // the top level of the grammar reports no context at all.
    push_rule(graph.start_rule_id);
    if (context.size() > 4) context.resize(4);

    std::ostringstream os;
    if (tok) {
        // A lexer that auto-generates a type per grammar literal names them
        // things like `_lit_9`; that is an artefact of compiling the grammar,
        // meaningless to whoever wrote the input, so such a token is described
        // by its text alone ("unexpected '}'" rather than "unexpected _lit_9
        // '}'").  Named types (WORD, STRING, NUMBER) do carry meaning and stay.
        const bool anon = tok->type.empty() || tok->type[0] == '_';
        os << "line " << tok->line << ", col " << tok->col << ": unexpected ";
        if (!anon) os << tok->type << " ";
        os << "'" << escape_token_text(tok->value) << "'";
    } else {
        os << "unexpected end of input";
        // `last` is the final real token, when there was one: a bare "unexpected
        // end of input" gives no idea *where* the input trailed off, and for an
        // unterminated block the last token is exactly what the reader needs.
        if (last) {
            os << " after '" << escape_token_text(last->value) << "' (line "
               << last->line << ", col " << last->col << ")";
        }
    }
    if (!expected.empty()) os << "; expected " << join_expected(expected);
    if (!context.empty()) {
        os << " (in " << context[0];
        for (std::size_t i = 1; i < context.size(); ++i) os << " < " << context[i];
        os << ")";
    }

    ParseError err(os.str());
    if (tok) {
        err.token_type  = tok->type;
        err.token_value = tok->value;
        err.line = tok->line;
        err.col  = tok->col;
    } else {
        err.at_eof = true;
        // No offending token, but a caller that wants to point at something (an
        // editor squiggle, a caret line) still needs coordinates — give it the end
        // of the input, i.e. the last token's position.
        if (last) { err.line = last->line; err.col = last->col; }
    }
    err.pos      = pos;
    err.expected = std::move(expected);
    err.context  = std::move(context);
    return err;
}

// ============================================================================
// parse — main entry point
// ============================================================================

ParseNodePtr Parser::parse(const std::vector<Token>& tokens) {
    graph.finalize();
    if (graph.start_rule_id >= graph.rule_starts.size()) {
        throw std::runtime_error("No start rule: " + graph.start_rule);
    }

    // Filter out EOF sentinels (match Python behavior) and, with them, every skip
    // token the graph provably cannot consume (Graph::inert_skip).  Dropping the
    // inert ones here rather than no-op'ing them inside the loop is what makes it a
    // saving: the loop below would otherwise run a full expand_all + dedup per
    // whitespace token only to restore the cursor set unchanged, and WS alone is
    // ~45% of a real .ftsl stream.
    //
    // The parse tree is unaffected: a token that no terminal matches never produced
    // a ParseNode, so removing it removes nothing from the output.  Token positions
    // renumber, but every consumer of a position (StackEntry::start_pos, the
    // SubCheckNot span, find_completions) indexes into `real` itself, and error
    // messages carry line/col on the Token — so all of them stay consistent.
    std::vector<Token> real;
    real.reserve(tokens.size());
    for (const auto& t : tokens) {
        if (t.type == "EOF") continue;
        if (graph.inert_skip(t)) continue;
        real.push_back(t);
    }
    tokens_ = &real;
    ScratchGuard scratch_guard{this};
    std::uint32_t start_node = graph.rule_starts[graph.start_rule_id];

    // The cursor sets, kept from token to token so that their storage is.
    std::vector<Cursor> cursors, expanded, next;
    cursors.push_back({start_node, nullptr, nullptr});

    std::size_t n = real.size();
    for (std::size_t tok_pos = 0; tok_pos < n; ++tok_pos) {
        const Token& tok = real[tok_pos];
        expand_all_into(cursors, static_cast<std::uint32_t>(tok_pos), expanded);

        next.clear();
        for (const auto& e : expanded) {
            if (token_matches(graph.nodes[e.node], tok)) {
                auto leaf = make_parse_node();
                leaf->name  = tok.type;
                leaf->value = tok.value;
                leaf->line  = tok.line;
                leaf->col   = tok.col;
                auto new_children = plist_push(e.children, leaf);
                for (std::uint32_t link : graph.nodes[e.node].links) {
                    next.push_back({link, e.stack, new_children});
                }
            }
        }

        if (graph.skip_types.count(tok.type)) {
            // Skip tokens are optional — keep the "was-ignored" cursors too.
            for (const auto& c : cursors) next.push_back(c);
        } else if (next.empty()) {
            throw make_error(expanded, &tok, tok_pos);
        }

        dedup_into(next, cursors);
    }

    auto completions = find_completions(cursors,
                                         static_cast<std::uint32_t>(n));
    if (completions.empty()) {
        // Ran out of input mid-rule.  Re-expand at the end position to recover
        // what would have let the parse continue — that is the useful half of
        // an "unexpected end of input" message ("expected '}'").
        throw make_error(expand_all(cursors, static_cast<std::uint32_t>(n)),
                         nullptr, n, real.empty() ? nullptr : &real.back());
    }

    ParseNodePtr tree = completions[0];
    if (!graph.lr_meta.empty()) tree = reconstruct_lr(tree);
    return tree;
}

}  // namespace gpda_tok
