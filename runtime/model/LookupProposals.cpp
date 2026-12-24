#include "model/LookupProposals.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace splash::model {
namespace {

// The table's first size in slots, 2 KB a request. A 128K-token prompt of
// this repository's sources doubles it 9 times, in about 14% of the time
// its append took on an M5 Pro; the 5 doublings from 4096 slots took as
// long.
constexpr size_t kInitialSlots = 256;

} // namespace

LookupIndex::LookupIndex() : nodes_(1), table_(kInitialSlots) {}

// The root consumes the minimum match in one step. Verify every token
// of the key at the child's latest end, including on a hash collision.
size_t LookupIndex::locate(uint32_t parent, uint32_t pos) const noexcept {
  static_assert(kMinimumMatch == 3);
  const auto depth = nodes_[parent].depth;
  const uint32_t token = tokens_[pos - depth];
  uint64_t key = (uint64_t{parent} << 32) | token;
  if (!parent) {
    key ^= uint64_t{tokens_[pos - 1]} * 0xbf58476d1ce4e5b9ULL;
    key ^= uint64_t{tokens_[pos - 2]} * 0x94d049bb133111ebULL;
  }
  key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
  key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
  const size_t mask = table_.size() - 1;
  for (size_t at = (key ^ (key >> 31)) & mask;; at = (at + 1) & mask) {
    const Edge e = table_[at];
    if (!e.child)
      return at;
    if (e.parent != parent)
      continue;
    const uint32_t prev = latest(e.child);
    if (tokens_[prev - depth] == token &&
        (parent || (tokens_[prev - 1] == tokens_[pos - 1] && tokens_[prev - 2] == tokens_[pos - 2])))
      return at;
  }
}

void LookupIndex::grow() {
  std::vector<Edge> old(table_.size() * 2);
  table_.swap(old);
  for (auto e : old)
    if (e.child)
      table_[locate(e.parent, latest(e.child))] = e;
}

void LookupIndex::extend(uint32_t pos) {
  // Each token adds at most one table entry. Splitting an existing
  // edge keeps both new branches inline.
  if ((occupied_ + 1) * 4 > table_.size() * 3)
    grow();
  match_ = {};
  uint32_t parent = 0;
  for (;;) {
    auto &node = nodes_[parent];
    const uint32_t token = tokens_[pos - node.depth];
    uint32_t *link = nullptr;
    if (parent && node.first.token == token)
      link = &node.first.child;
    else if (parent && node.second.token == token)
      link = &node.second.child;
    else {
      auto &edge = table_[locate(parent, pos)];
      if (!edge.child) {
        edge = {parent, kLeaf | pos};
        ++occupied_;
        return;
      }
      link = &edge.child;
    }
    const uint32_t child = *link;
    const uint32_t old = latest(child);
    const uint32_t depth = child & kLeaf ? std::min(kLongestMatch, old + 1) : nodes_[child].depth;
    uint32_t common = parent ? node.depth + 1 : kMinimumMatch;
    while (common < depth && tokens_[pos - common] == tokens_[old - common])
      ++common;
    // The latest end under this edge wins a tie anywhere along it.
    // Descending further can only improve the match.
    match_ = {common, old};
    if ((child & kLeaf) && common == depth) {
      // Even when the earlier occurrence reaches the start of the
      // request, the newer leaf wins every match the old one could.
      *link = kLeaf | pos;
      return;
    }
    if (common < depth) {
      // Replace the link before push_back can invalidate it.
      *link = static_cast<uint32_t>(nodes_.size());
      nodes_.push_back({common, pos, {tokens_[old - common], child}, {tokens_[pos - common], kLeaf | pos}});
      return;
    }
    nodes_[child].end = pos;
    parent = child;
  }
}

void LookupIndex::append(std::span<const uint32_t> tokens) {
  if (tokens.size() > kLeaf - tokens_.size())
    throw std::length_error("a lookup index holds at most 2^31 tokens");
  const auto begin = static_cast<uint32_t>(tokens_.size());
  tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
  for (uint32_t pos = std::max(begin, kMinimumMatch - 1); pos < tokens_.size(); ++pos)
    extend(pos);
}

std::span<const uint32_t> LookupIndex::proposals(uint32_t count) const noexcept {
  if (!match_.length)
    return {};
  const size_t begin = size_t{match_.end} + 1;
  return std::span(tokens_).subspan(begin, std::min<size_t>(count, tokens_.size() - begin));
}

namespace {

constexpr size_t kArithmeticTail = 512;
constexpr size_t kMaxArithmeticPeriod = 32;
constexpr size_t kMaxCounterSeparator = 32;
constexpr size_t kMaxCounterDigits = 18;

int digitValue(uint32_t token, std::span<const uint32_t> digits) noexcept {
  for (size_t i = 0; i < digits.size(); ++i)
    if (digits[i] == token) return static_cast<int>(i);
  return -1;
}

ArithmeticLookup proposeDecimalCounter(std::span<const uint32_t> tail, uint32_t count,
                                       std::span<const uint32_t> digits) {
  if (digits.size() != 10 || !count || tail.size() < 6) return {};
  size_t sepLen = 0;
  while (sepLen <= kMaxCounterSeparator && sepLen < tail.size() &&
         digitValue(tail[tail.size() - 1 - sepLen], digits) < 0)
    ++sepLen;
  if (!sepLen || sepLen > kMaxCounterSeparator || sepLen >= tail.size()) return {};
  const std::span<const uint32_t> separator = tail.last(sepLen);

  size_t cursor = tail.size();
  int64_t values[3]{};
  for (int64_t &value : values) {
    if (cursor < sepLen || !std::ranges::equal(tail.subspan(cursor - sepLen, sepLen), separator)) return {};
    cursor -= sepLen;
    size_t len = 0;
    while (len < kMaxCounterDigits && len < cursor && digitValue(tail[cursor - 1 - len], digits) >= 0) ++len;
    if (!len || (len < cursor && digitValue(tail[cursor - 1 - len], digits) >= 0)) return {};
    const size_t start = cursor - len;
    if (len > 1 && tail[start] == digits[0]) return {};
    int64_t acc = 0;
    for (size_t i = 0; i < len; ++i) {
      const int d = digitValue(tail[start + i], digits);
      if (d < 0) return {};
      acc = acc * 10 + d;
    }
    value = acc;
    cursor = start;
  }

  const int64_t last = values[0], middle = values[1], first = values[2];
  const int64_t step = last - middle;
  if (step == 0 || step != middle - first) return {};

  ArithmeticLookup result;
  result.matchLength =
      std::clamp<uint32_t>(static_cast<uint32_t>(tail.size() - cursor), LookupIndex::kMinimumMatch,
                           LookupIndex::kLongestMatch);
  result.tokens.reserve(count);
  int64_t current = last;
  char buf[32];
  while (result.tokens.size() < count) {
    if ((step > 0 && current > std::numeric_limits<int64_t>::max() - step) ||
        (step < 0 && current < -step))
      break;
    current += step;
    if (current < 0) break;
    // Format non-negative decimal digits in reverse, then emit with `digits`.
    size_t len = 0;
    int64_t v = current;
    do {
      buf[len++] = static_cast<char>(v % 10);
      v /= 10;
    } while (v > 0);
    for (size_t i = len; i-- > 0 && result.tokens.size() < count;)
      result.tokens.push_back(digits[static_cast<size_t>(buf[i])]);
    for (uint32_t tok : separator) {
      if (result.tokens.size() >= count) break;
      result.tokens.push_back(tok);
    }
  }
  if (result.tokens.empty()) result.matchLength = 0;
  return result;
}

} // namespace

ArithmeticLookup proposeArithmeticLookup(std::span<const uint32_t> tokens, uint32_t count, uint32_t vocabularySize,
                                         std::span<const uint32_t> digitTokens) {
  if (!count || !vocabularySize || tokens.size() < 3) return {};
  const std::span<const uint32_t> tail = tokens.last(std::min(tokens.size(), kArithmeticTail));
  if (digitTokens.size() == 10) {
    ArithmeticLookup counter = proposeDecimalCounter(tail, count, digitTokens);
    if (!counter.tokens.empty()) return counter;
  }
  const size_t n = tail.size();
  const size_t maxPeriod = std::min(n / 3, kMaxArithmeticPeriod);
  for (size_t period = 1; period <= maxPeriod; ++period) {
    const size_t last = n - period;
    bool matches = true;
    bool anyNonZero = false;
    for (size_t i = last; i < n; ++i) {
      const int64_t d1 = static_cast<int64_t>(tail[i]) - static_cast<int64_t>(tail[i - period]);
      const int64_t d2 = static_cast<int64_t>(tail[i - period]) - static_cast<int64_t>(tail[i - 2 * period]);
      if (d1 != d2) {
        matches = false;
        break;
      }
      if (d1 != 0) anyNonZero = true;
    }
    if (!matches || !anyNonZero) continue;
    ArithmeticLookup result;
    result.tokens.reserve(count);
    std::vector<uint32_t> ring(tail.begin() + static_cast<std::ptrdiff_t>(last - period), tail.end());
    ring.reserve(2 * period + count);
    for (uint32_t k = 0; k < count; ++k) {
      const size_t cur = period + k;
      const int64_t delta = static_cast<int64_t>(ring[cur]) - static_cast<int64_t>(ring[cur - period]);
      const int64_t next = static_cast<int64_t>(ring[cur]) + delta;
      if (next < 0 || static_cast<uint64_t>(next) >= vocabularySize) break;
      const auto tok = static_cast<uint32_t>(next);
      ring.push_back(tok);
      result.tokens.push_back(tok);
    }
    if (!result.tokens.empty()) {
      result.matchLength =
          std::clamp<uint32_t>(static_cast<uint32_t>(3 * period), LookupIndex::kMinimumMatch,
                               LookupIndex::kLongestMatch);
      return result;
    }
  }
  return {};
}

uint32_t LookupAcceptance::lengthBucket(uint32_t length) {
  if (length < LookupIndex::kMinimumMatch)
    throw std::invalid_argument("invalid lookup match length");
  return std::min(static_cast<uint32_t>(std::bit_width(length)) - 2, kLengthBuckets - 1);
}

uint32_t LookupAcceptance::depthBucket(uint32_t depth) noexcept {
  return std::min(static_cast<uint32_t>(std::bit_width(depth)), kDepthBuckets - 1);
}

float LookupAcceptance::rate(bool samples, uint32_t length, uint32_t depth, LookupAgreement agreement) const {
  const uint32_t l = lengthBucket(length), d = depthBucket(depth);
  const auto a = static_cast<uint32_t>(agreement);
  const Count &count = counts_[samples][l][d][a];
  return static_cast<float>((count.accepted + kPriorLabels * kPrior[l][d][a]) / (count.labels + kPriorLabels));
}

void LookupAcceptance::observe(bool samples, uint32_t length, std::span<const LookupAgreement> verified,
                               uint32_t accepted) {
  const uint32_t l = lengthBucket(length);
  if (accepted > verified.size())
    throw std::invalid_argument("invalid lookup outcome");
  const size_t labels = std::min<size_t>(accepted + 1, verified.size());
  const double decay = std::exp2(-static_cast<double>(labels) / kHalfLife);
  Counts &counts = counts_[samples];
  for (auto &depths : counts)
    for (auto &agreements : depths)
      for (Count &count : agreements) {
        count.accepted *= decay;
        count.labels *= decay;
      }
  for (uint32_t depth = 0; depth < labels; ++depth) {
    auto &cells = counts[l][depthBucket(depth)];
    const double label = depth < accepted ? 1.0 : 0.0;
    const auto add = [&](LookupAgreement agreement) {
      Count &count = cells[static_cast<uint32_t>(agreement)];
      count.accepted += label;
      count.labels += 1.0;
    };
    add(verified[depth]);
    if (verified[depth] != LookupAgreement::Unknown)
      add(LookupAgreement::Unknown);
  }
}

LookupAgreement lookupAgreement(uint32_t token, uint32_t depth, std::span<const uint32_t> candidates) {
  constexpr uint32_t kCandidates = SPLASH_DRAFT_CANDIDATES;
  if ((uint64_t{depth} + 1) * kCandidates > candidates.size())
    return LookupAgreement::Unknown;
  const std::span<const uint32_t> at = candidates.subspan(uint64_t{depth} * kCandidates, kCandidates);
  if (at.front() == token)
    return LookupAgreement::Top;
  return std::ranges::find(at, token) != at.end() ? LookupAgreement::Candidate : LookupAgreement::Absent;
}

LookupOutcome lookupOutcome(std::span<const uint32_t> chain, std::span<const uint32_t> treeTokens,
                            std::span<const ops::TreeRow> tree, uint32_t verifyRows, std::span<const uint32_t> retained,
                            std::span<const uint32_t> candidates) {
  if (verifyRows > treeTokens.size() || verifyRows > tree.size())
    throw std::invalid_argument("invalid lookup outcome tree");
  LookupOutcome outcome;
  uint32_t row = 0;
  for (uint32_t depth = 0; depth < chain.size() && depth < retained.size(); ++depth) {
    uint32_t child = 0;
    for (uint32_t at = row + 1; at < verifyRows && !child; ++at)
      child = tree[at].parent == row && treeTokens[at] == chain[depth] ? at : 0;
    if (!child)
      break;
    outcome.verified.push_back(lookupAgreement(chain[depth], depth, candidates));
    if (retained[depth] != chain[depth])
      break;
    ++outcome.accepted;
    row = child;
  }
  return outcome;
}

} // namespace splash::model
