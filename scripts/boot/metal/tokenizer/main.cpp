#include "chat.h"
#include "common.h"
#include "json.h"
#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr size_t kMaxLineBytes = 8 * 1024 * 1024;
constexpr off_t kLogitsOffset = 56 * 1024 * 1024;
constexpr off_t kSampledTokenOffset = 57 * 1024 * 1024;
constexpr size_t kShortlistCountOffset = 4092;
constexpr size_t kShortlistIdsOffset = 4096;
constexpr uint32_t kMaxShortlistIds = 15344;
constexpr size_t kThinkBitmapOffset = 65536;
constexpr size_t kThinkBitmapBytes = 32768;
constexpr uint32_t kThinkBitmapBits =
    static_cast<uint32_t>(kThinkBitmapBytes * 8u);
constexpr size_t kSamplerMinMapBytes =
    static_cast<size_t>(kSampledTokenOffset - kLogitsOffset) + 4096;
constexpr size_t kSamplerShortlistMapBytes =
    static_cast<size_t>(kSampledTokenOffset - kLogitsOffset) + 65536;
constexpr size_t kSamplerMapBytes =
    static_cast<size_t>(kSampledTokenOffset - kLogitsOffset) + 98304;
constexpr uint32_t kGuestArgmaxSentinel = 0x4152474du;
constexpr size_t kSpecNanMaskLoWords = 5;
constexpr size_t kReasoningTokensWords = 7;
constexpr size_t kThinkBypassWords = 8;
constexpr size_t kSpecNanMaskHiWords = 12;
constexpr size_t kGrammarForcedMaskLoWords = 13;
constexpr size_t kGrammarForcedMaskHiWords = 14;
constexpr size_t kSpecArgmaxWords = 640;
constexpr size_t kSpecDraftWords = 704;
constexpr size_t kGrammarDraftCountWords = 768;
constexpr size_t kGrammarDraftWords = 769;
constexpr size_t kGrammarSubsetCountWords = 832;
constexpr size_t kGrammarSubsetIdsWords = 833;
constexpr uint32_t kMaxSpecBatch = 64;
constexpr uint32_t kMaxGrammarDraft = 63;
constexpr uint32_t kMaxGrammarSubset = 128;
constexpr uint32_t kShortlistAckMask = 0x7fffffffu;
constexpr int32_t kDefaultReasoningBudget = 256;
static_assert(kSampledTokenOffset % alignof(uint32_t) == 0,
              "sampled-token offset must be naturally aligned");
static_assert(kShortlistCountOffset % alignof(uint32_t) == 0,
              "shortlist count offset must be naturally aligned");
static_assert(kShortlistIdsOffset % alignof(uint32_t) == 0,
              "shortlist ids offset must be naturally aligned");
static_assert(kShortlistIdsOffset + kMaxShortlistIds * sizeof(uint32_t) <=
                  65536,
              "shortlist region must fit within sampler map");
static_assert(kThinkBitmapOffset % alignof(uint32_t) == 0,
              "think bitmap offset must be naturally aligned");
static_assert(kThinkBitmapOffset + kThinkBitmapBytes == 98304,
              "think bitmap must occupy [+65536, +98304)");
static_assert(kSamplerMapBytes ==
                  static_cast<size_t>(kSampledTokenOffset - kLogitsOffset) +
                      kThinkBitmapOffset + kThinkBitmapBytes,
              "sampler map size must cover safe-think bitmap");
static_assert(kSpecNanMaskLoWords * sizeof(uint32_t) == 20,
              "spec_nan_mask_lo must sit at +20 B");
static_assert(kReasoningTokensWords * sizeof(uint32_t) == 28,
              "reasoning_tokens_shm must sit at +28 B");
static_assert(kThinkBypassWords * sizeof(uint32_t) == 32,
              "think_bypass_flag must sit at +32 B");
static_assert(kSpecNanMaskHiWords * sizeof(uint32_t) == 48,
              "spec_nan_mask_hi must sit at +48 B");
static_assert(kGrammarForcedMaskLoWords * sizeof(uint32_t) == 52,
              "grammar_forced_mask_lo must sit at +52 B");
static_assert(kGrammarForcedMaskHiWords * sizeof(uint32_t) == 56,
              "grammar_forced_mask_hi must sit at +56 B");
static_assert((kGrammarForcedMaskHiWords + 1u) * sizeof(uint32_t) <= 64,
              "header control words must fit before PERSISTENT_REQ at +64 B");
static_assert(kMaxShortlistIds <= kShortlistAckMask,
              "shortlist count must not collide with bit-31 guest ack flag");
static_assert(kSpecArgmaxWords * sizeof(uint32_t) == 2560,
              "spec_argmax must sit at +2560 B");
static_assert(kSpecDraftWords * sizeof(uint32_t) == 2816,
              "spec_draft must sit at +2816 B");
static_assert(kGrammarDraftCountWords * sizeof(uint32_t) == 3072,
              "grammar_draft_count must sit at +3072 B");
static_assert(kGrammarDraftWords * sizeof(uint32_t) == 3076,
              "grammar_draft must sit at +3076 B");
static_assert(kGrammarSubsetCountWords * sizeof(uint32_t) == 3328,
              "grammar_subset_count must sit at +3328 B");
static_assert(kGrammarSubsetIdsWords * sizeof(uint32_t) == 3332,
              "grammar_subset_ids must sit at +3332 B");
static_assert(kMaxSpecBatch <= kSpecDraftWords - kSpecArgmaxWords,
              "spec_argmax region must fit kMaxSpecBatch slots");
static_assert(kMaxSpecBatch <= kGrammarDraftCountWords - kSpecDraftWords,
              "spec_draft region must fit kMaxSpecBatch slots");
static_assert(kMaxSpecBatch <= 64,
              "64-bit spec_nan_mask bitmask must cover kMaxSpecBatch slots");
static_assert(kMaxGrammarDraft < kMaxSpecBatch,
              "grammar draft must leave slot 0 for the base token");
static_assert(kGrammarDraftWords + kMaxGrammarDraft <= kGrammarSubsetCountWords,
              "grammar_draft region must fit before grammar_subset_count");
static_assert((kGrammarSubsetIdsWords + kMaxGrammarSubset) * sizeof(uint32_t) <=
                  kShortlistCountOffset,
              "grammar_subset_ids must fit before shortlist_count at +4092 B");

struct GrammarUtf8State {
  uint32_t value = 0;
  int32_t n_remain = 0;
};

struct GrammarMeta {
  bool only_ascii_char_rules = false;
  bool has_token_not = false;
  std::vector<llama_token> explicit_tokens; // sorted, unique

  bool is_explicit_token(llama_token tok) const {
    return std::binary_search(explicit_tokens.begin(), explicit_tokens.end(),
                              tok);
  }
};

struct VocabAsciiFirstGroup {
  std::vector<llama_token> all;
  std::vector<llama_token> len1;
  std::vector<llama_token> cp1_non_ascii;
  std::vector<llama_token> cp1_always;
  // Tokens whose 2nd decoded codepoint is ASCII (0x01..0x7F), grouped by cp1.
  std::vector<llama_token> cp1_ascii_ids;
  uint32_t cp1_offsets[129] = {};
};

struct VocabGrammarIndex {
  bool valid = false;
  bool has_any_non_ascii_token = false;
  llama_token ascii_probe[128];
  llama_token non_ascii_probe_a = LLAMA_TOKEN_NULL;
  llama_token non_ascii_probe_b = LLAMA_TOKEN_NULL;
  std::vector<llama_token> eog_tokens;
  std::vector<llama_token> always_test_tokens;
  VocabAsciiFirstGroup ascii_groups[128];

  VocabGrammarIndex() {
    for (int i = 0; i < 128; ++i) {
      ascii_probe[i] = LLAMA_TOKEN_NULL;
    }
  }
};

struct SamplerState {
  llama_sampler *grammar = nullptr;
  llama_sampler *chain = nullptr;
  int logits_fd = -1;
  void *sampler_mapping = nullptr;
  size_t sampler_map_bytes = 0;
  std::string mapped_logits_path;
  std::string shortlist_written_path;
  const float *logits_map = nullptr;
  uint32_t *sampled_token = nullptr;
  const uint32_t *guest_argmax = nullptr;
  const uint32_t *guest_argmax_magic = nullptr;
  uint32_t *spec_cap = nullptr;
  const uint32_t *spec_count = nullptr;
  uint32_t *spec_argmax = nullptr;
  const uint32_t *spec_draft = nullptr;
  const uint32_t *spec_nan_mask_lo = nullptr;
  const uint32_t *spec_nan_mask_hi = nullptr;
  uint32_t *reasoning_tokens_shm = nullptr;
  uint32_t *think_bypass_flag = nullptr;
  uint32_t *grammar_forced_mask_lo = nullptr;
  uint32_t *grammar_forced_mask_hi = nullptr;
  uint32_t *grammar_draft_count = nullptr;
  uint32_t *grammar_draft = nullptr;
  uint32_t *grammar_subset_count = nullptr;
  uint32_t *grammar_subset_ids = nullptr;
  GrammarMeta grammar_meta;
  GrammarUtf8State grammar_utf8_state;
  std::vector<llama_token_data> candidates;
  std::vector<std::vector<uint32_t>> grammar_hints;
  std::vector<llama_token> structural_vocab;
  std::vector<uint32_t> emitted_tail;
  std::vector<uint32_t> cached_end_think_draft;
  bool cached_end_think_draft_valid = false;
  char think_tail[16] = {};
  uint8_t think_tail_len = 0;
  uint8_t think_partial_delim = 0;
  uint8_t utf8_pending_bytes = 0;
  bool is_pure_greedy = false;
  bool think_bypass_active = false;
  int32_t reasoning_budget = 0;
  int32_t reasoning_tokens = 0;
  bool in_thinking = false;
  llama_token end_think_token = LLAMA_TOKEN_NULL;

  ~SamplerState() { reset(); }

  void reset_request() {
    if (grammar != nullptr)
      llama_sampler_free(grammar);
    if (chain != nullptr)
      llama_sampler_free(chain);
    grammar = nullptr;
    chain = nullptr;
    grammar_meta = {};
    grammar_utf8_state = {};
    candidates.clear();
    grammar_hints.clear();
    structural_vocab.clear();
    emitted_tail.clear();
    cached_end_think_draft.clear();
    cached_end_think_draft_valid = false;
    think_tail_len = 0;
    think_partial_delim = 0;
    utf8_pending_bytes = 0;
    is_pure_greedy = false;
    think_bypass_active = false;
    reasoning_budget = 0;
    reasoning_tokens = 0;
    in_thinking = false;
    end_think_token = LLAMA_TOKEN_NULL;
  }

  void reset_mapping() {
    if (sampler_mapping != nullptr)
      munmap(sampler_mapping, sampler_map_bytes);
    if (logits_fd >= 0)
      close(logits_fd);
    logits_fd = -1;
    sampler_mapping = nullptr;
    sampler_map_bytes = 0;
    mapped_logits_path.clear();
    logits_map = nullptr;
    sampled_token = nullptr;
    guest_argmax = nullptr;
    guest_argmax_magic = nullptr;
    spec_cap = nullptr;
    spec_count = nullptr;
    spec_argmax = nullptr;
    spec_draft = nullptr;
    spec_nan_mask_lo = nullptr;
    spec_nan_mask_hi = nullptr;
    reasoning_tokens_shm = nullptr;
    think_bypass_flag = nullptr;
    grammar_forced_mask_lo = nullptr;
    grammar_forced_mask_hi = nullptr;
    grammar_draft_count = nullptr;
    grammar_draft = nullptr;
    grammar_subset_count = nullptr;
    grammar_subset_ids = nullptr;
  }

  void reset() {
    reset_request();
    reset_mapping();
    shortlist_written_path.clear();
  }
};

struct GrammarCacheKey {
  std::string grammar;
  bool lazy = false;
  std::string triggers_serialized;
  std::string prefill_prompt;

  bool operator==(const GrammarCacheKey &other) const {
    return lazy == other.lazy && grammar == other.grammar &&
           triggers_serialized == other.triggers_serialized &&
           prefill_prompt == other.prefill_prompt;
  }
};

struct GrammarCacheEntry {
  GrammarCacheKey key;
  llama_sampler *sampler = nullptr;
  GrammarMeta meta;
  GrammarUtf8State initial_utf8_state;
};

struct GrammarCache {
  static constexpr size_t kMaxEntries = 8;
  std::vector<GrammarCacheEntry> entries;

  ~GrammarCache() { clear(); }

  void clear() {
    for (auto &entry : entries) {
      if (entry.sampler != nullptr) {
        llama_sampler_free(entry.sampler);
        entry.sampler = nullptr;
      }
    }
    entries.clear();
  }

  bool contains(const GrammarCacheKey &key) const {
    for (const auto &entry : entries) {
      if (entry.key == key) {
        return true;
      }
    }
    return false;
  }

  llama_sampler *acquire_clone(const GrammarCacheKey &key,
                               GrammarMeta &out_meta,
                               GrammarUtf8State &out_utf8_state) {
    for (size_t i = 0; i < entries.size(); ++i) {
      if (entries[i].key == key) {
        if (i > 0) {
          GrammarCacheEntry hit = std::move(entries[i]);
          entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(i));
          entries.insert(entries.begin(), std::move(hit));
        }
        out_meta = entries.front().meta;
        out_utf8_state = entries.front().initial_utf8_state;
        return llama_sampler_clone(entries.front().sampler);
      }
    }
    return nullptr;
  }

  void insert_owned(GrammarCacheKey key, llama_sampler *owned,
                    GrammarMeta meta, GrammarUtf8State initial_utf8_state) {
    if (owned == nullptr) {
      return;
    }
    for (size_t i = 0; i < entries.size(); ++i) {
      if (entries[i].key == key) {
        if (entries[i].sampler != nullptr) {
          llama_sampler_free(entries[i].sampler);
        }
        entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(i));
        break;
      }
    }
    while (entries.size() >= kMaxEntries) {
      if (entries.back().sampler != nullptr) {
        llama_sampler_free(entries.back().sampler);
      }
      entries.pop_back();
    }
    entries.insert(entries.begin(),
                   GrammarCacheEntry{std::move(key), owned, std::move(meta),
                                     initial_utf8_state});
  }

  void insert(GrammarCacheKey key, llama_sampler *compiled,
              const GrammarMeta &meta, GrammarUtf8State initial_utf8_state) {
    if (compiled == nullptr) {
      return;
    }
    llama_sampler *cached_copy = llama_sampler_clone(compiled);
    if (cached_copy == nullptr) {
      return;
    }
    insert_owned(std::move(key), cached_copy, meta, initial_utf8_state);
  }
};

std::string serialize_grammar_triggers(
    bool grammar_lazy,
    const std::vector<common_grammar_trigger> &triggers) {
  if (!grammar_lazy) {
    return {};
  }
  std::string out;
  for (const auto &trigger : triggers) {
    out.append(std::to_string(static_cast<int>(trigger.type)));
    out.push_back(':');
    out.append(std::to_string(static_cast<int64_t>(trigger.token)));
    out.push_back(':');
    out.append(std::to_string(trigger.value.size()));
    out.push_back(':');
    out.append(trigger.value);
    out.push_back('\n');
  }
  return out;
}

std::vector<llama_token> tokenize_chat_prompt(
    const llama_vocab *vocab, const common_chat_prompt &prompt) {
  std::vector<llama_token> tokens;
  bool first = true;
  for (const auto &part : prompt.parts) {
    auto part_tokens = common_tokenize(vocab, part.text, first, !part.is_input);
    first = false;
    tokens.insert(tokens.end(), part_tokens.begin(), part_tokens.end());
  }
  return tokens;
}

void log_to_stderr(enum ggml_log_level, const char *text, void *) {
  if (text != nullptr) {
    std::cerr << text;
  }
}

std::string string_field(const common_json &object, const char *key) {
  if (!object.contains(key) || !object.at(key).is_string()) {
    throw std::runtime_error(std::string("field '") + key +
                             "' must be a string");
  }
  return object.at(key).get<std::string>();
}

std::vector<llama_token> tokenize(const llama_vocab *vocab,
                                  const std::string &text, bool add_special,
                                  bool parse_special) {
  if (text.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    throw std::runtime_error("content is too long");
  }
  std::vector<llama_token> tokens(std::max<size_t>(text.size() + 8, 32));
  int32_t count = llama_tokenize(
      vocab, text.data(), static_cast<int32_t>(text.size()), tokens.data(),
      static_cast<int32_t>(tokens.size()), add_special, parse_special);
  if (count < 0) {
    tokens.resize(static_cast<size_t>(-count));
    count = llama_tokenize(
        vocab, text.data(), static_cast<int32_t>(text.size()), tokens.data(),
        static_cast<int32_t>(tokens.size()), add_special, parse_special);
  }
  if (count < 0) {
    throw std::runtime_error("tokenizer could not encode content");
  }
  tokens.resize(static_cast<size_t>(count));
  return tokens;
}

common_json token_ids_json(const std::vector<llama_token> &tokens) {
  common_json result = common_json::array();
  for (const llama_token token : tokens) {
    result.push_back(common_json(token));
  }
  return result;
}

std::string regex_escape(const std::string &value) {
  std::string out;
  for (const char c : value) {
    if (std::string("\\.^$|()[]{}*+?").find(c) != std::string::npos)
      out.push_back('\\');
    out.push_back(c);
  }
  return out;
}

llama_token find_exact_special_token(const llama_vocab *vocab,
                                     const std::string &piece) {
  const auto seq = tokenize(vocab, piece, false, true);
  if (seq.size() != 1u) {
    return LLAMA_TOKEN_NULL;
  }
  const llama_token tok = seq[0];
  const char *text = llama_vocab_get_text(vocab, tok);
  if (text == nullptr || piece != text) {
    return LLAMA_TOKEN_NULL;
  }
  return tok;
}

common_json build_model_info(const llama_model *model,
                             const llama_vocab *vocab) {
  const int32_t vocab_size = llama_vocab_n_tokens(vocab);
  common_json eog_ids = common_json::array();
  for (int32_t id = 0; id < vocab_size; ++id) {
    if (llama_vocab_is_eog(vocab, static_cast<llama_token>(id))) {
      eog_ids.push_back(common_json(id));
    }
  }
  const llama_token eos_id = llama_vocab_eos(vocab);
  const llama_token eot_id = llama_vocab_eot(vocab);
  llama_token endoftext_id = find_exact_special_token(vocab, "<|endoftext|>");
  common_json endoftext_text = nullptr;
  if (endoftext_id != LLAMA_TOKEN_NULL) {
    endoftext_text = "<|endoftext|>";
  } else if (eos_id != LLAMA_TOKEN_NULL) {
    endoftext_id = eos_id;
    const char *eos_text = llama_vocab_get_text(vocab, eos_id);
    if (eos_text != nullptr && eos_text[0] != '\0') {
      endoftext_text = std::string(eos_text);
    }
  }
  const llama_token think_start_id = find_exact_special_token(vocab, "<think>");
  const llama_token end_think_id = find_exact_special_token(vocab, "</think>");
  common_json architecture = nullptr;
  char arch_buf[256] = {};
  const int32_t arch_len = llama_model_meta_val_str(
      model, "general.architecture", arch_buf, sizeof(arch_buf));
  if (arch_len > 0) {
    architecture = std::string(arch_buf);
  }
  common_json info = common_json::object();
  info["vocab_size"] = vocab_size;
  info["eog_ids"] = std::move(eog_ids);
  info["eos_id"] =
      eos_id != LLAMA_TOKEN_NULL ? common_json(eos_id) : common_json(nullptr);
  info["eot_id"] =
      eot_id != LLAMA_TOKEN_NULL ? common_json(eot_id) : common_json(nullptr);
  info["endoftext_id"] = endoftext_id != LLAMA_TOKEN_NULL
                             ? common_json(endoftext_id)
                             : common_json(nullptr);
  info["endoftext_text"] = std::move(endoftext_text);
  info["think_start_id"] = think_start_id != LLAMA_TOKEN_NULL
                               ? common_json(think_start_id)
                               : common_json(nullptr);
  info["end_think_id"] = end_think_id != LLAMA_TOKEN_NULL
                             ? common_json(end_think_id)
                             : common_json(nullptr);
  info["architecture"] = std::move(architecture);
  return info;
}

bool is_allowed_shortlist_codepoint(uint32_t cp) {
  if ((cp >= 0x20u && cp <= 0x7Eu) || cp == 0x09u || cp == 0x0Au ||
      cp == 0x0Du) {
    return true;
  }
  switch (cp) {
  case 0x2013u: // EN DASH (–)
  case 0x2014u: // EM DASH (—)
  case 0x2018u: // LEFT SINGLE QUOTATION MARK (‘)
  case 0x2019u: // RIGHT SINGLE QUOTATION MARK (’)
  case 0x201Cu: // LEFT DOUBLE QUOTATION MARK (“)
  case 0x201Du: // RIGHT DOUBLE QUOTATION MARK (”)
  case 0x2022u: // BULLET (•)
  case 0x2026u: // HORIZONTAL ELLIPSIS (…)
  case 0x2192u: // RIGHTWARDS ARROW (→)
  case 0x2260u: // NOT EQUAL TO (≠)
  case 0x2264u: // LESS-THAN OR EQUAL TO (≤)
  case 0x2265u: // GREATER-THAN OR EQUAL TO (≥)
    return true;
  default:
    return false;
  }
}

bool is_ascii_shortlist_piece(const char *txt, size_t len) {
  if (txt == nullptr || len == 0u) {
    return false;
  }
  const auto *p = reinterpret_cast<const unsigned char *>(txt);
  size_t i = 0;
  while (i < len) {
    const unsigned char b0 = p[i];
    uint32_t cp = 0;
    if (b0 < 0x80u) {
      cp = b0;
      i += 1u;
    } else if ((b0 & 0xE0u) == 0xC0u) {
      if (i + 1u >= len || (p[i + 1u] & 0xC0u) != 0x80u) {
        return false;
      }
      cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
           static_cast<uint32_t>(p[i + 1u] & 0x3Fu);
      if (cp < 0x80u) {
        return false;
      }
      i += 2u;
    } else if ((b0 & 0xF0u) == 0xE0u) {
      if (i + 2u >= len || (p[i + 1u] & 0xC0u) != 0x80u ||
          (p[i + 2u] & 0xC0u) != 0x80u) {
        return false;
      }
      cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
           (static_cast<uint32_t>(p[i + 1u] & 0x3Fu) << 6) |
           static_cast<uint32_t>(p[i + 2u] & 0x3Fu);
      if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) {
        return false;
      }
      i += 3u;
    } else if ((b0 & 0xF8u) == 0xF0u) {
      if (i + 3u >= len || (p[i + 1u] & 0xC0u) != 0x80u ||
          (p[i + 2u] & 0xC0u) != 0x80u || (p[i + 3u] & 0xC0u) != 0x80u) {
        return false;
      }
      cp = (static_cast<uint32_t>(b0 & 0x07u) << 18) |
           (static_cast<uint32_t>(p[i + 1u] & 0x3Fu) << 12) |
           (static_cast<uint32_t>(p[i + 2u] & 0x3Fu) << 6) |
           static_cast<uint32_t>(p[i + 3u] & 0x3Fu);
      if (cp < 0x10000u || cp > 0x10FFFFu) {
        return false;
      }
      i += 4u;
    } else {
      return false;
    }
    if (!is_allowed_shortlist_codepoint(cp)) {
      return false;
    }
  }
  return true;
}

std::vector<uint32_t> build_ascii_shortlist(const llama_vocab *vocab) {
  std::vector<uint32_t> ids;
  ids.reserve(kMaxShortlistIds);
  const int32_t n_vocab = llama_vocab_n_tokens(vocab);
  const llama_token scan_limit = std::min<llama_token>(n_vocab, 65536);
  char buf[256];
  for (llama_token id = 0; id < scan_limit && ids.size() < kMaxShortlistIds;
       ++id) {
    if (llama_vocab_is_eog(vocab, id) || llama_vocab_is_control(vocab, id)) {
      continue;
    }
    const int32_t piece_len = llama_token_to_piece(
        vocab, id, buf, static_cast<int32_t>(sizeof(buf)), 0, false);
    if (piece_len <= 0 || static_cast<size_t>(piece_len) > sizeof(buf) ||
        !is_ascii_shortlist_piece(buf, static_cast<size_t>(piece_len))) {
      continue;
    }
    ids.push_back(static_cast<uint32_t>(id));
  }
  ids.resize(ids.size() & ~size_t{15});
  return ids;
}

struct SafeThinkBitmap {
  std::vector<uint8_t> bits;
  llama_token probe_letter = LLAMA_TOKEN_NULL;
  llama_token probe_space = LLAMA_TOKEN_NULL;
};

bool is_safe_think_piece(const char *txt, size_t len) {
  if (txt == nullptr || len == 0u) {
    return false;
  }
  const auto *p = reinterpret_cast<const unsigned char *>(txt);
  bool has_lt = false;
  size_t i = 0;
  while (i < len) {
    const unsigned char b0 = p[i];
    if (b0 < 0x80u) {
      if (b0 == '<') {
        has_lt = true;
      }
      const bool ok = (b0 >= 0x20u && b0 <= 0x7Eu) || b0 == 0x09u ||
                      b0 == 0x0Au || b0 == 0x0Du;
      if (!ok) {
        return false;
      }
      i += 1u;
    } else if ((b0 & 0xE0u) == 0xC0u) {
      if (i + 1u >= len || (p[i + 1u] & 0xC0u) != 0x80u) {
        return false;
      }
      const uint32_t cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
                          static_cast<uint32_t>(p[i + 1u] & 0x3Fu);
      if (cp < 0x80u) {
        return false;
      }
      i += 2u;
    } else if ((b0 & 0xF0u) == 0xE0u) {
      if (i + 2u >= len || (p[i + 1u] & 0xC0u) != 0x80u ||
          (p[i + 2u] & 0xC0u) != 0x80u) {
        return false;
      }
      const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                          (static_cast<uint32_t>(p[i + 1u] & 0x3Fu) << 6) |
                          static_cast<uint32_t>(p[i + 2u] & 0x3Fu);
      if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) {
        return false;
      }
      i += 3u;
    } else if ((b0 & 0xF8u) == 0xF0u) {
      if (i + 3u >= len || (p[i + 1u] & 0xC0u) != 0x80u ||
          (p[i + 2u] & 0xC0u) != 0x80u || (p[i + 3u] & 0xC0u) != 0x80u) {
        return false;
      }
      const uint32_t cp = (static_cast<uint32_t>(b0 & 0x07u) << 18) |
                          (static_cast<uint32_t>(p[i + 1u] & 0x3Fu) << 12) |
                          (static_cast<uint32_t>(p[i + 2u] & 0x3Fu) << 6) |
                          static_cast<uint32_t>(p[i + 3u] & 0x3Fu);
      if (cp < 0x10000u || cp > 0x10FFFFu) {
        return false;
      }
      i += 4u;
    } else {
      return false;
    }
  }
  if (!has_lt) {
    return true;
  }
  // Qwen3.5's <think> grammar (until_one_of({"</think>", "<tool_call>"})) is an
  // Aho-Corasick DFA over those two exact delimiters. A valid complete UTF-8
  // piece starting at state_0 is an exact state_0 -> state_0 self-loop iff it
  // neither contains either delimiter nor ends with any non-empty proper prefix
  // of either delimiter.
  static constexpr std::string_view kDelimThink = "</think>";
  static constexpr std::string_view kDelimTool = "<tool_call>";
  const std::string_view sv(txt, len);
  if (sv.find(kDelimThink) != std::string_view::npos ||
      sv.find(kDelimTool) != std::string_view::npos) {
    return false;
  }
  const size_t max_think = std::min<size_t>(len, kDelimThink.size() - 1u);
  for (size_t k = 1u; k <= max_think; ++k) {
    if (std::memcmp(txt + len - k, kDelimThink.data(), k) == 0) {
      return false;
    }
  }
  const size_t max_tool = std::min<size_t>(len, kDelimTool.size() - 1u);
  for (size_t k = 2u; k <= max_tool; ++k) {
    if (std::memcmp(txt + len - k, kDelimTool.data(), k) == 0) {
      return false;
    }
  }
  return true;
}

bool is_safe_think_token(const std::vector<uint8_t> &bits, llama_token tok) {
  if (tok < 0) {
    return false;
  }
  const uint32_t id = static_cast<uint32_t>(tok);
  if (id >= kThinkBitmapBits || (id >> 3) >= bits.size()) {
    return false;
  }
  return (bits[id >> 3] & static_cast<uint8_t>(1u << (id & 7u))) != 0u;
}

SafeThinkBitmap build_safe_think_bitmap(const llama_vocab *vocab) {
  SafeThinkBitmap out;
  out.bits.assign(kThinkBitmapBytes, 0u);
  const int32_t n_vocab = llama_vocab_n_tokens(vocab);
  const int32_t scan_limit =
      std::min<int32_t>(n_vocab, static_cast<int32_t>(kThinkBitmapBits));
  const llama_token end_think_tok = find_exact_special_token(vocab, "</think>");
  const llama_token start_think_tok =
      find_exact_special_token(vocab, "<think>");
  llama_token fallback_a = LLAMA_TOKEN_NULL;
  llama_token fallback_b = LLAMA_TOKEN_NULL;
  char buf[256];
  for (llama_token id = 0; id < scan_limit; ++id) {
    if (id == end_think_tok || id == start_think_tok ||
        llama_vocab_is_control(vocab, id) || llama_vocab_is_eog(vocab, id)) {
      continue;
    }
    const int32_t piece_len = llama_token_to_piece(
        vocab, id, buf, static_cast<int32_t>(sizeof(buf)), 0, false);
    if (piece_len <= 0 || static_cast<size_t>(piece_len) > sizeof(buf) ||
        !is_safe_think_piece(buf, static_cast<size_t>(piece_len))) {
      continue;
    }
    const uint32_t uid = static_cast<uint32_t>(id);
    out.bits[uid >> 3] |= static_cast<uint8_t>(1u << (uid & 7u));
    if (fallback_a == LLAMA_TOKEN_NULL) {
      fallback_a = id;
    } else if (fallback_b == LLAMA_TOKEN_NULL) {
      fallback_b = id;
    }
    if (out.probe_letter == LLAMA_TOKEN_NULL && piece_len == 1 &&
        std::isalpha(static_cast<unsigned char>(buf[0]))) {
      out.probe_letter = id;
    } else if (out.probe_space == LLAMA_TOKEN_NULL && piece_len == 1 &&
               buf[0] == ' ') {
      out.probe_space = id;
    }
  }
  if (out.probe_letter == LLAMA_TOKEN_NULL) {
    out.probe_letter = fallback_a;
  }
  if (out.probe_space == LLAMA_TOKEN_NULL) {
    out.probe_space =
        (fallback_b != LLAMA_TOKEN_NULL && fallback_b != out.probe_letter)
            ? fallback_b
            : fallback_a;
  }
  return out;
}

uint32_t write_shortlist_to_file(
    const std::string &logits_path,
    const std::vector<uint32_t> &ascii_shortlist_ids,
    const std::vector<uint8_t> &safe_think_bitmap,
    SamplerState &sampler_state) {
  if (ascii_shortlist_ids.size() < 16u) {
    return 0u;
  }
  const uint32_t count = static_cast<uint32_t>(ascii_shortlist_ids.size());
  if (sampler_state.sampler_mapping != nullptr &&
      sampler_state.mapped_logits_path == logits_path) {
    if (sampler_state.sampler_map_bytes < kSamplerShortlistMapBytes) {
      return 0u;
    }
    auto *map_bytes = static_cast<uint8_t *>(sampler_state.sampler_mapping);
    auto *sync_base = map_bytes + (kSampledTokenOffset - kLogitsOffset);
    auto *shortlist_count =
        reinterpret_cast<uint32_t *>(sync_base + kShortlistCountOffset);
    auto *shortlist_ids =
        reinterpret_cast<uint32_t *>(sync_base + kShortlistIdsOffset);
    const uint32_t existing =
        __atomic_load_n(shortlist_count, __ATOMIC_ACQUIRE);
    if (sampler_state.shortlist_written_path != logits_path ||
        (existing & kShortlistAckMask) != count) {
      std::memcpy(shortlist_ids, ascii_shortlist_ids.data(),
                  ascii_shortlist_ids.size() * sizeof(uint32_t));
      if (sampler_state.sampler_map_bytes >= kSamplerMapBytes &&
          safe_think_bitmap.size() == kThinkBitmapBytes) {
        std::memcpy(sync_base + kThinkBitmapOffset, safe_think_bitmap.data(),
                    kThinkBitmapBytes);
      }
      __atomic_store_n(shortlist_count, count, __ATOMIC_RELEASE);
      sampler_state.shortlist_written_path = logits_path;
    }
    return count;
  }
  const int fd = open(logits_path.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) {
    throw std::runtime_error("cannot open shared logits file");
  }
  struct stat st {};
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
      st.st_size < kSampledTokenOffset + static_cast<off_t>(sizeof(uint32_t))) {
    close(fd);
    throw std::runtime_error("shared logits file has an invalid size or type");
  }
  if (st.st_size < kSampledTokenOffset + 65536) {
    close(fd);
    return 0u;
  }
  const bool has_think_bitmap =
      st.st_size >= kSampledTokenOffset +
                        static_cast<off_t>(kThinkBitmapOffset +
                                           kThinkBitmapBytes) &&
      safe_think_bitmap.size() == kThinkBitmapBytes;
  const size_t map_bytes =
      has_think_bitmap ? (kThinkBitmapOffset + kThinkBitmapBytes) : 65536;
  void *region = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                      fd, kSampledTokenOffset);
  close(fd);
  if (region == MAP_FAILED) {
    throw std::runtime_error("cannot map shared shortlist region");
  }
  auto *region_bytes = static_cast<uint8_t *>(region);
  auto *shortlist_count =
      reinterpret_cast<uint32_t *>(region_bytes + kShortlistCountOffset);
  auto *shortlist_ids =
      reinterpret_cast<uint32_t *>(region_bytes + kShortlistIdsOffset);
  const uint32_t existing = __atomic_load_n(shortlist_count, __ATOMIC_ACQUIRE);
  if (sampler_state.shortlist_written_path != logits_path ||
      (existing & kShortlistAckMask) != count) {
    std::memcpy(shortlist_ids, ascii_shortlist_ids.data(),
                ascii_shortlist_ids.size() * sizeof(uint32_t));
    if (has_think_bitmap) {
      std::memcpy(region_bytes + kThinkBitmapOffset, safe_think_bitmap.data(),
                  kThinkBitmapBytes);
    }
    __atomic_store_n(shortlist_count, count, __ATOMIC_RELEASE);
    sampler_state.shortlist_written_path = logits_path;
  }
  munmap(region, map_bytes);
  return count;
}

struct ExactDecodeUtf8Result {
  uint32_t cp0 = 0;
  uint32_t cp1 = 0;
  uint32_t n_cps = 0;
  GrammarUtf8State state;
};

// Matches upstream/llama.cpp/src/llama-grammar.cpp decode_utf8() bit-for-bit.
ExactDecodeUtf8Result exact_decode_grammar_utf8(
    const char *src, size_t len, GrammarUtf8State partial_start) {
  static constexpr int kLookup[16] = {
      1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 3, 4,
  };
  const auto *p = reinterpret_cast<const unsigned char *>(src);
  size_t i = 0;
  ExactDecodeUtf8Result res;
  uint32_t value = partial_start.value;
  int32_t n_remain = partial_start.n_remain;

  auto record_cp = [&](uint32_t cp) {
    if (res.n_cps == 0u) {
      res.cp0 = cp;
    } else if (res.n_cps == 1u) {
      res.cp1 = cp;
    }
    res.n_cps += 1u;
  };

  while (i < len && p[i] != 0u && n_remain > 0) {
    const uint8_t next_byte = p[i];
    if ((next_byte >> 6) != 2u) {
      res.cp0 = 0u;
      res.cp1 = 0u;
      res.n_cps = 0u;
      res.state = {0u, -1};
      return res;
    }
    value = (value << 6) + (next_byte & 0x3Fu);
    ++i;
    --n_remain;
  }

  if (partial_start.n_remain > 0 && n_remain == 0) {
    record_cp(value);
  }

  while (i < len && p[i] != 0u) {
    const uint8_t first_byte = p[i];
    const uint8_t highbits = static_cast<uint8_t>(first_byte >> 4);
    n_remain = kLookup[highbits] - 1;
    if (n_remain < 0) {
      res.cp0 = 0u;
      res.cp1 = 0u;
      res.n_cps = 0u;
      res.state = {0u, n_remain};
      return res;
    }
    const uint8_t mask = static_cast<uint8_t>((1u << (7 - n_remain)) - 1u);
    value = first_byte & mask;
    ++i;
    while (i < len && p[i] != 0u && n_remain > 0) {
      value = (value << 6) + (p[i] & 0x3Fu);
      ++i;
      --n_remain;
    }
    if (n_remain == 0) {
      record_cp(value);
    }
  }

  res.state = {value, n_remain};
  return res;
}

uint32_t partial_utf8_low_bound(GrammarUtf8State st) {
  uint32_t low = st.value << (st.n_remain * 6);
  if (low == 0u) {
    if (st.n_remain == 2) {
      low = 1u << 11;
    } else if (st.n_remain == 3) {
      low = 1u << 16;
    }
  }
  return low;
}

GrammarUtf8State advance_grammar_utf8_for_token(const llama_vocab *vocab,
                                                GrammarUtf8State state,
                                                llama_token tok) {
  if (llama_vocab_is_eog(vocab, tok)) {
    return state;
  }
  char stack_buf[256];
  std::string heap_buf;
  const char *txt = stack_buf;
  int32_t plen = llama_token_to_piece(
      vocab, tok, stack_buf, static_cast<int32_t>(sizeof(stack_buf)), 0, true);
  if (plen < 0) {
    heap_buf.resize(static_cast<size_t>(-plen));
    plen = llama_token_to_piece(vocab, tok, heap_buf.data(),
                                static_cast<int32_t>(heap_buf.size()), 0, true);
    txt = heap_buf.data();
  }
  if (plen <= 0) {
    return state;
  }
  return exact_decode_grammar_utf8(txt, static_cast<size_t>(plen), state).state;
}

VocabGrammarIndex build_vocab_grammar_index(const llama_vocab *vocab) {
  VocabGrammarIndex idx;
  const int32_t n_vocab = llama_vocab_n_tokens(vocab);
  std::vector<std::pair<uint8_t, llama_token>> cp1_pairs[128];
  char stack_buf[256];
  std::string heap_buf;
  for (llama_token id = 0; id < n_vocab; ++id) {
    if (llama_vocab_is_eog(vocab, id)) {
      idx.eog_tokens.push_back(id);
      continue;
    }
    const char *txt = stack_buf;
    int32_t plen = llama_token_to_piece(
        vocab, id, stack_buf, static_cast<int32_t>(sizeof(stack_buf)), 0, true);
    if (plen < 0) {
      heap_buf.resize(static_cast<size_t>(-plen));
      plen = llama_token_to_piece(
          vocab, id, heap_buf.data(), static_cast<int32_t>(heap_buf.size()), 0,
          true);
      txt = heap_buf.data();
    }
    if (plen <= 0 || txt[0] == '\0') {
      continue;
    }
    const ExactDecodeUtf8Result res =
        exact_decode_grammar_utf8(txt, static_cast<size_t>(plen), {0u, 0});
    if (res.n_cps == 0u) {
      if (res.state.n_remain < 0) {
        continue;
      }
      if (res.state.n_remain == 0) {
        idx.always_test_tokens.push_back(id);
        continue;
      }
      if (res.state.n_remain == 1 && res.state.value < 2u) {
        continue;
      }
      if (partial_utf8_low_bound(res.state) < 0x80u) {
        idx.always_test_tokens.push_back(id);
      } else {
        idx.has_any_non_ascii_token = true;
      }
    } else if (res.cp0 == 0u) {
      idx.always_test_tokens.push_back(id);
    } else if (res.cp0 < 0x80u) {
      auto &grp = idx.ascii_groups[res.cp0];
      grp.all.push_back(id);
      if (res.n_cps == 1u && res.state.n_remain == 0) {
        grp.len1.push_back(id);
        if (idx.ascii_probe[res.cp0] == LLAMA_TOKEN_NULL) {
          idx.ascii_probe[res.cp0] = id;
        }
      } else if (res.n_cps == 1u) {
        if (res.state.n_remain > 0 &&
            !(res.state.n_remain == 1 && res.state.value < 2u)) {
          if (partial_utf8_low_bound(res.state) < 0x80u) {
            grp.cp1_always.push_back(id);
          } else {
            grp.cp1_non_ascii.push_back(id);
          }
        }
      } else {
        if (res.cp1 == 0u) {
          grp.cp1_always.push_back(id);
        } else if (res.cp1 < 0x80u) {
          cp1_pairs[res.cp0].push_back({static_cast<uint8_t>(res.cp1), id});
        } else {
          grp.cp1_non_ascii.push_back(id);
        }
      }
    } else {
      idx.has_any_non_ascii_token = true;
      if (res.n_cps == 1u && res.state.n_remain == 0) {
        if (idx.non_ascii_probe_a == LLAMA_TOKEN_NULL) {
          idx.non_ascii_probe_a = id;
        } else if (idx.non_ascii_probe_b == LLAMA_TOKEN_NULL &&
                   id != idx.non_ascii_probe_a) {
          idx.non_ascii_probe_b = id;
        }
      }
    }
  }
  for (uint32_t b = 1u; b < 128u; ++b) {
    auto &grp = idx.ascii_groups[b];
    if (!grp.all.empty() && idx.ascii_probe[b] == LLAMA_TOKEN_NULL) {
      idx.always_test_tokens.insert(idx.always_test_tokens.end(),
                                    grp.all.begin(), grp.all.end());
    }
    auto &pairs = cp1_pairs[b];
    std::sort(pairs.begin(), pairs.end());
    grp.cp1_ascii_ids.reserve(pairs.size());
    uint32_t cur = 0u;
    size_t pos = 0u;
    for (uint32_t b1 = 0u; b1 < 128u; ++b1) {
      grp.cp1_offsets[b1] = cur;
      while (pos < pairs.size() && pairs[pos].first == b1) {
        grp.cp1_ascii_ids.push_back(pairs[pos].second);
        ++pos;
        ++cur;
      }
    }
    grp.cp1_offsets[128] = cur;
  }
  std::sort(idx.always_test_tokens.begin(), idx.always_test_tokens.end());
  idx.always_test_tokens.erase(
      std::unique(idx.always_test_tokens.begin(), idx.always_test_tokens.end()),
      idx.always_test_tokens.end());
  idx.valid = !idx.has_any_non_ascii_token ||
              (idx.non_ascii_probe_a != LLAMA_TOKEN_NULL &&
               idx.non_ascii_probe_b != LLAMA_TOKEN_NULL);
  return idx;
}

GrammarMeta analyze_grammar_meta(
    const llama_vocab *vocab, const std::string &grammar_str, bool grammar_lazy,
    const std::vector<common_grammar_trigger> &triggers) {
  GrammarMeta meta;
  if (grammar_str.empty()) {
    return meta;
  }
  if (grammar_lazy) {
    for (const auto &trig : triggers) {
      for (unsigned char ch : trig.value) {
        if (ch >= 0x80u) {
          return meta;
        }
      }
    }
  }
  const int32_t n_vocab = llama_vocab_n_tokens(vocab);
  const char *p = grammar_str.c_str();
  const char *end = p + grammar_str.size();

  auto parse_hex_exact = [&](const char *s, int digits,
                             uint32_t &out_val) -> const char * {
    if (end - s < digits) {
      return nullptr;
    }
    uint32_t v = 0u;
    for (int i = 0; i < digits; ++i) {
      v <<= 4;
      const char c = s[i];
      if ('0' <= c && c <= '9') {
        v += static_cast<uint32_t>(c - '0');
      } else if ('a' <= c && c <= 'f') {
        v += static_cast<uint32_t>(c - 'a' + 10);
      } else if ('A' <= c && c <= 'F') {
        v += static_cast<uint32_t>(c - 'A' + 10);
      } else {
        return nullptr;
      }
    }
    out_val = v;
    return s + digits;
  };

  auto parse_gbnf_char = [&](const char *s, uint32_t &out_cp) -> const char * {
    if (s >= end || *s == '\0') {
      return nullptr;
    }
    if (*s == '\\') {
      if (s + 1 >= end) {
        return nullptr;
      }
      switch (s[1]) {
      case 'x':
        return parse_hex_exact(s + 2, 2, out_cp);
      case 'u':
        return parse_hex_exact(s + 2, 4, out_cp);
      case 'U':
        return parse_hex_exact(s + 2, 8, out_cp);
      case 't':
        out_cp = '\t';
        return s + 2;
      case 'r':
        out_cp = '\r';
        return s + 2;
      case 'n':
        out_cp = '\n';
        return s + 2;
      case '\\':
      case '"':
      case '[':
      case ']':
        out_cp = static_cast<unsigned char>(s[1]);
        return s + 2;
      default:
        return nullptr;
      }
    }
    const unsigned char b0 = static_cast<unsigned char>(*s);
    if (b0 < 0x80u) {
      out_cp = b0;
      return s + 1;
    }
    out_cp = 0x80u;
    return s + 1;
  };

  while (p < end) {
    const char c = *p;
    if (c == '#') {
      while (p < end && *p != '\r' && *p != '\n') {
        ++p;
      }
      continue;
    }
    if (c == '"') {
      ++p;
      while (p < end && *p != '"') {
        uint32_t cp = 0u;
        p = parse_gbnf_char(p, cp);
        if (p == nullptr || cp >= 0x80u) {
          return meta;
        }
      }
      if (p >= end || *p != '"') {
        return meta;
      }
      ++p;
      continue;
    }
    if (c == '[') {
      ++p;
      if (p < end && *p == '^') {
        ++p;
      }
      while (p < end && *p != ']') {
        uint32_t cp = 0u;
        p = parse_gbnf_char(p, cp);
        if (p == nullptr || cp >= 0x80u) {
          return meta;
        }
        if (p + 1 < end && p[0] == '-' && p[1] != ']') {
          uint32_t hi = 0u;
          p = parse_gbnf_char(p + 1, hi);
          if (p == nullptr || hi >= 0x80u) {
            return meta;
          }
        }
      }
      if (p >= end || *p != ']') {
        return meta;
      }
      ++p;
      continue;
    }
    if (c == '!' || c == '<') {
      if (c == '!') {
        meta.has_token_not = true;
        ++p;
        if (p >= end || *p != '<') {
          return meta;
        }
      }
      const char *tok_start = p;
      ++p; // skip '<'
      if (p < end && *p == '[') {
        ++p;
        if (p >= end || !std::isdigit(static_cast<unsigned char>(*p))) {
          return meta;
        }
        uint64_t tid = 0u;
        while (p < end && std::isdigit(static_cast<unsigned char>(*p))) {
          tid = tid * 10u + static_cast<uint64_t>(*p - '0');
          if (tid > static_cast<uint64_t>(n_vocab)) {
            return meta;
          }
          ++p;
        }
        if (p + 1 >= end || p[0] != ']' || p[1] != '>') {
          return meta;
        }
        p += 2;
        if (tid < static_cast<uint64_t>(n_vocab)) {
          meta.explicit_tokens.push_back(static_cast<llama_token>(tid));
        }
      } else {
        while (p < end && *p != '>') {
          ++p;
        }
        if (p >= end || *p != '>') {
          return meta;
        }
        ++p;
        llama_token toks[2];
        const int32_t nt = llama_tokenize(
            vocab, tok_start, static_cast<int32_t>(p - tok_start), toks, 2,
            false, true);
        if (nt != 1) {
          return meta;
        }
        meta.explicit_tokens.push_back(toks[0]);
      }
      continue;
    }
    ++p;
  }

  std::sort(meta.explicit_tokens.begin(), meta.explicit_tokens.end());
  meta.explicit_tokens.erase(
      std::unique(meta.explicit_tokens.begin(), meta.explicit_tokens.end()),
      meta.explicit_tokens.end());
  meta.only_ascii_char_rules = true;
  return meta;
}

// 100% 0-ULP-exact full-vocab allowed-token query over all vocab tokens.
// Returns true iff `out_allowed` (sorted strictly ascending) is mathematically
// proven to equal the exact set of all tokens accepted by `g`, with
// `1 <= out_allowed.size() <= max_subset`. Returns false on any ambiguity,
// non-ASCII allowance, partial UTF-8 state, or candidate-budget overflow.
bool find_exact_grammar_allowed_subset(const VocabGrammarIndex &vidx,
                                       const GrammarMeta &gmeta,
                                       llama_sampler *g,
                                       GrammarUtf8State utf8_state,
                                       size_t max_subset,
                                       std::vector<llama_token> &out_allowed) {
  out_allowed.clear();
  if (g == nullptr || !vidx.valid || !gmeta.only_ascii_char_rules ||
      utf8_state.n_remain != 0 || max_subset == 0u) {
    return false;
  }
  if (!vidx.has_any_non_ascii_token && gmeta.has_token_not) {
    return false;
  }

  // Step 1: Single batched Level-1 probe over non-ASCII probes, 1-byte ASCII
  // probes, all EOG tokens, all explicit <token> rules, and defensive tokens.
  std::vector<llama_token_data> probe;
  probe.reserve(160u + vidx.eog_tokens.size() + gmeta.explicit_tokens.size() +
                vidx.always_test_tokens.size());

  const size_t non_ascii_begin = probe.size();
  if (vidx.non_ascii_probe_a != LLAMA_TOKEN_NULL) {
    probe.push_back({vidx.non_ascii_probe_a, 1.0f, 0.0f});
  }
  if (vidx.non_ascii_probe_b != LLAMA_TOKEN_NULL) {
    probe.push_back({vidx.non_ascii_probe_b, 1.0f, 0.0f});
  }
  const size_t non_ascii_end = probe.size();

  uint8_t ascii_probe_bytes[128];
  const size_t ascii_begin = probe.size();
  size_t ascii_count = 0u;
  for (uint32_t b = 1u; b < 128u; ++b) {
    if (vidx.ascii_probe[b] != LLAMA_TOKEN_NULL) {
      ascii_probe_bytes[ascii_count++] = static_cast<uint8_t>(b);
      probe.push_back({vidx.ascii_probe[b], 1.0f, 0.0f});
    }
  }
  const size_t ascii_end = probe.size();

  const size_t special_begin = probe.size();
  for (llama_token id : vidx.eog_tokens) {
    probe.push_back({id, 1.0f, 0.0f});
  }
  for (llama_token id : gmeta.explicit_tokens) {
    probe.push_back({id, 1.0f, 0.0f});
  }
  for (llama_token id : vidx.always_test_tokens) {
    probe.push_back({id, 1.0f, 0.0f});
  }
  const size_t special_end = probe.size();

  if (probe.empty()) {
    return false;
  }
  llama_token_data_array probe_tda = {probe.data(), probe.size(), -1, false};
  llama_sampler_apply(g, &probe_tda);

  // If either non-ASCII probe is allowed, non-ASCII / awaiting_trigger /
  // TOKEN_NOT is active -> bail out cleanly.
  for (size_t i = non_ascii_begin; i < non_ascii_end; ++i) {
    if (probe[i].logit != -INFINITY) {
      return false;
    }
  }

  constexpr size_t kMaxCandidateTest = 4096u;
  constexpr size_t kSmallGroupThreshold = 256u;

  // Fast |S| == 1 early-exit path (used for ALL draft slots >= 1 and trailing
  // forced-token extension). Stops immediately as soon as >= 2 distinct tokens
  // are allowed, avoiding unnecessary Level-2 clones and full candidate sweeps.
  if (max_subset == 1u) {
    llama_token only_tok = LLAMA_TOKEN_NULL;
    uint8_t only_byte = 0u;
    bool has_only_byte = false;
    for (size_t i = special_begin; i < special_end; ++i) {
      if (probe[i].logit != -INFINITY) {
        const llama_token id = probe[i].id;
        if (only_tok == LLAMA_TOKEN_NULL) {
          only_tok = id;
        } else if (id != only_tok) {
          return false;
        }
      }
    }
    for (size_t i = ascii_begin; i < ascii_end; ++i) {
      if (probe[i].logit != -INFINITY) {
        const llama_token id = probe[i].id;
        if (only_tok != LLAMA_TOKEN_NULL && id != only_tok) {
          return false;
        }
        only_tok = id;
        only_byte = ascii_probe_bytes[i - ascii_begin];
        has_only_byte = true;
      }
    }
    if (only_tok == LLAMA_TOKEN_NULL) {
      return false;
    }
    if (!has_only_byte) {
      out_allowed.push_back(only_tok);
      return true;
    }

    const auto &grp = vidx.ascii_groups[only_byte];
    const llama_token p0 = only_tok;
    if (grp.all.size() <= 1u) {
      out_allowed.push_back(p0);
      return true;
    }

    size_t tested = 0u;
    auto has_second_allowed_or_overflow = [&](const llama_token *ids,
                                              size_t count) -> bool {
      constexpr size_t kChunk = 32u;
      llama_token_data batch[kChunk];
      size_t batch_n = 0u;
      auto flush_batch = [&]() -> bool {
        if (batch_n == 0u) {
          return false;
        }
        llama_token_data_array tda = {batch, batch_n, -1, false};
        llama_sampler_apply(g, &tda);
        for (size_t j = 0u; j < batch_n; ++j) {
          if (batch[j].logit != -INFINITY) {
            return true;
          }
        }
        batch_n = 0u;
        return false;
      };
      for (size_t idx = 0u; idx < count; ++idx) {
        const llama_token id = ids[idx];
        if (id == p0) {
          continue;
        }
        if (tested >= kMaxCandidateTest) {
          return true;
        }
        ++tested;
        batch[batch_n++] = {id, 1.0f, 0.0f};
        if (batch_n == kChunk) {
          if (flush_batch()) {
            return true;
          }
        }
      }
      return flush_batch();
    };

    if (grp.all.size() <= kSmallGroupThreshold || gmeta.is_explicit_token(p0)) {
      if (has_second_allowed_or_overflow(grp.all.data(), grp.all.size())) {
        return false;
      }
      out_allowed.push_back(p0);
      return true;
    }

    if (has_second_allowed_or_overflow(grp.len1.data(), grp.len1.size()) ||
        has_second_allowed_or_overflow(grp.cp1_always.data(),
                                       grp.cp1_always.size())) {
      return false;
    }

    llama_sampler *g1 = llama_sampler_clone(g);
    if (g1 == nullptr) {
      return false;
    }
    llama_sampler_accept(g1, p0);

    std::vector<llama_token_data> l2_probe;
    l2_probe.reserve(130u);
    const size_t l2_na_begin = l2_probe.size();
    if (vidx.non_ascii_probe_a != LLAMA_TOKEN_NULL) {
      l2_probe.push_back({vidx.non_ascii_probe_a, 1.0f, 0.0f});
    }
    if (vidx.non_ascii_probe_b != LLAMA_TOKEN_NULL) {
      l2_probe.push_back({vidx.non_ascii_probe_b, 1.0f, 0.0f});
    }
    const size_t l2_na_end = l2_probe.size();

    uint8_t l2_bytes[128];
    size_t l2_byte_count = 0u;
    const size_t l2_ascii_begin = l2_probe.size();
    for (uint32_t b1 = 1u; b1 < 128u; ++b1) {
      if (grp.cp1_offsets[b1] < grp.cp1_offsets[b1 + 1u] &&
          vidx.ascii_probe[b1] != LLAMA_TOKEN_NULL) {
        l2_bytes[l2_byte_count++] = static_cast<uint8_t>(b1);
        l2_probe.push_back({vidx.ascii_probe[b1], 1.0f, 0.0f});
      }
    }
    const size_t l2_ascii_end = l2_probe.size();

    if (!l2_probe.empty()) {
      llama_token_data_array l2_tda = {l2_probe.data(), l2_probe.size(), -1,
                                       false};
      llama_sampler_apply(g1, &l2_tda);
    }
    llama_sampler_free(g1);

    bool l2_allows_non_ascii = false;
    for (size_t i = l2_na_begin; i < l2_na_end; ++i) {
      if (l2_probe[i].logit != -INFINITY) {
        l2_allows_non_ascii = true;
        break;
      }
    }
    if (l2_allows_non_ascii && gmeta.has_token_not) {
      return false;
    }
    if (l2_allows_non_ascii &&
        has_second_allowed_or_overflow(grp.cp1_non_ascii.data(),
                                       grp.cp1_non_ascii.size())) {
      return false;
    }

    bool b1_allowed[128] = {};
    for (size_t i = l2_ascii_begin; i < l2_ascii_end; ++i) {
      if (l2_probe[i].logit != -INFINITY) {
        b1_allowed[l2_bytes[i - l2_ascii_begin]] = true;
      }
    }
    for (uint32_t b1 = 1u; b1 < 128u; ++b1) {
      const uint32_t lo = grp.cp1_offsets[b1];
      const uint32_t hi = grp.cp1_offsets[b1 + 1u];
      if (lo >= hi) {
        continue;
      }
      if (vidx.ascii_probe[b1] != LLAMA_TOKEN_NULL && !b1_allowed[b1]) {
        continue;
      }
      if (has_second_allowed_or_overflow(&grp.cp1_ascii_ids[lo],
                                         static_cast<size_t>(hi - lo))) {
        return false;
      }
    }
    out_allowed.push_back(p0);
    return true;
  }

  std::vector<llama_token> known_allowed;
  known_allowed.reserve(max_subset + 8u);
  for (size_t i = special_begin; i < special_end; ++i) {
    if (probe[i].logit != -INFINITY) {
      known_allowed.push_back(probe[i].id);
    }
  }

  uint8_t allowed_bytes[128];
  size_t n_allowed_bytes = 0u;
  for (size_t i = ascii_begin; i < ascii_end; ++i) {
    if (probe[i].logit != -INFINITY) {
      allowed_bytes[n_allowed_bytes++] = ascii_probe_bytes[i - ascii_begin];
      known_allowed.push_back(probe[i].id);
    }
  }

  std::sort(known_allowed.begin(), known_allowed.end());
  known_allowed.erase(std::unique(known_allowed.begin(), known_allowed.end()),
                      known_allowed.end());
  if (known_allowed.size() > max_subset) {
    return false;
  }

  if (n_allowed_bytes == 0u) {
    if (known_allowed.empty()) {
      return false;
    }
    out_allowed = std::move(known_allowed);
    return true;
  }

  // Step 2: Incrementally test multi-codepoint candidates starting with an
  // allowed ASCII byte in small chunks, using exact Level-2 (2nd-codepoint)
  // pruning for large groups and returning false immediately as soon as the
  // distinct allowed count exceeds max_subset.
  constexpr size_t kMaxL2Clones = 6u;
  constexpr size_t kChunk = 64u;
  llama_token_data chunk[kChunk];
  size_t chunk_n = 0u;
  size_t tested = 0u;
  size_t l2_clones_used = 0u;

  auto flush_chunk = [&]() -> bool {
    if (chunk_n == 0u) {
      return true;
    }
    llama_token_data_array tda = {chunk, chunk_n, -1, false};
    llama_sampler_apply(g, &tda);
    for (size_t j = 0u; j < chunk_n; ++j) {
      if (chunk[j].logit != -INFINITY) {
        const llama_token id = chunk[j].id;
        if (std::find(known_allowed.begin(), known_allowed.end(), id) ==
            known_allowed.end()) {
          if (known_allowed.size() >= max_subset) {
            return false;
          }
          known_allowed.push_back(id);
        }
      }
    }
    chunk_n = 0u;
    return true;
  };

  auto test_slice_except = [&](const llama_token *ids, size_t count,
                               llama_token skip_tok) -> bool {
    for (size_t idx = 0u; idx < count; ++idx) {
      const llama_token id = ids[idx];
      if (id == skip_tok) {
        continue;
      }
      if (tested >= kMaxCandidateTest) {
        return false;
      }
      ++tested;
      chunk[chunk_n++] = {id, 1.0f, 0.0f};
      if (chunk_n == kChunk) {
        if (!flush_chunk()) {
          return false;
        }
      }
    }
    return true;
  };

  for (size_t bi = 0u; bi < n_allowed_bytes; ++bi) {
    const uint8_t b0 = allowed_bytes[bi];
    const auto &grp = vidx.ascii_groups[b0];
    const llama_token p0 = vidx.ascii_probe[b0];
    if (grp.all.size() <= 1u) {
      continue;
    }
    if (grp.all.size() <= kSmallGroupThreshold || gmeta.is_explicit_token(p0) ||
        l2_clones_used >= kMaxL2Clones) {
      if (!test_slice_except(grp.all.data(), grp.all.size(), p0)) {
        return false;
      }
      continue;
    }

    if (!test_slice_except(grp.len1.data(), grp.len1.size(), p0) ||
        !test_slice_except(grp.cp1_always.data(), grp.cp1_always.size(), p0) ||
        !flush_chunk()) {
      return false;
    }

    // Exact Level-2 pruning on g1 = accept(g, p0): since p0 is a 1-codepoint
    // complete ASCII token not referenced by <token>, advancing g by p0
    // produces the exact stack set after consuming codepoint b0.
    llama_sampler *g1 = llama_sampler_clone(g);
    if (g1 == nullptr) {
      return false;
    }
    ++l2_clones_used;
    llama_sampler_accept(g1, p0);

    std::vector<llama_token_data> l2_probe;
    l2_probe.reserve(130u);
    const size_t l2_na_begin = l2_probe.size();
    if (vidx.non_ascii_probe_a != LLAMA_TOKEN_NULL) {
      l2_probe.push_back({vidx.non_ascii_probe_a, 1.0f, 0.0f});
    }
    if (vidx.non_ascii_probe_b != LLAMA_TOKEN_NULL) {
      l2_probe.push_back({vidx.non_ascii_probe_b, 1.0f, 0.0f});
    }
    const size_t l2_na_end = l2_probe.size();

    uint8_t l2_bytes[128];
    size_t l2_byte_count = 0u;
    const size_t l2_ascii_begin = l2_probe.size();
    for (uint32_t b1 = 1u; b1 < 128u; ++b1) {
      if (grp.cp1_offsets[b1] < grp.cp1_offsets[b1 + 1u] &&
          vidx.ascii_probe[b1] != LLAMA_TOKEN_NULL) {
        l2_bytes[l2_byte_count++] = static_cast<uint8_t>(b1);
        l2_probe.push_back({vidx.ascii_probe[b1], 1.0f, 0.0f});
      }
    }
    const size_t l2_ascii_end = l2_probe.size();

    if (!l2_probe.empty()) {
      llama_token_data_array l2_tda = {l2_probe.data(), l2_probe.size(), -1,
                                       false};
      llama_sampler_apply(g1, &l2_tda);
    }
    llama_sampler_free(g1);

    bool l2_allows_non_ascii = false;
    for (size_t i = l2_na_begin; i < l2_na_end; ++i) {
      if (l2_probe[i].logit != -INFINITY) {
        l2_allows_non_ascii = true;
        break;
      }
    }
    if (l2_allows_non_ascii && gmeta.has_token_not) {
      return false;
    }
    if (l2_allows_non_ascii &&
        !test_slice_except(grp.cp1_non_ascii.data(), grp.cp1_non_ascii.size(),
                           p0)) {
      return false;
    }

    bool b1_allowed[128] = {};
    for (size_t i = l2_ascii_begin; i < l2_ascii_end; ++i) {
      if (l2_probe[i].logit != -INFINITY) {
        b1_allowed[l2_bytes[i - l2_ascii_begin]] = true;
      }
    }
    for (uint32_t b1 = 1u; b1 < 128u; ++b1) {
      const uint32_t lo = grp.cp1_offsets[b1];
      const uint32_t hi = grp.cp1_offsets[b1 + 1u];
      if (lo >= hi) {
        continue;
      }
      if (vidx.ascii_probe[b1] != LLAMA_TOKEN_NULL && !b1_allowed[b1]) {
        continue;
      }
      if (tested + static_cast<size_t>(hi - lo) > kMaxCandidateTest) {
        return false;
      }
      if (!test_slice_except(&grp.cp1_ascii_ids[lo],
                             static_cast<size_t>(hi - lo), p0)) {
        return false;
      }
    }
  }

  // Step 3: Flush any trailing candidates buffered in the final partial chunk.
  if (!flush_chunk()) {
    return false;
  }

  std::sort(known_allowed.begin(), known_allowed.end());
  if (known_allowed.empty() || known_allowed.size() > max_subset) {
    return false;
  }
  out_allowed = std::move(known_allowed);
  return true;
}

// Fast O(1) 2-token pre-check for draft slots >= 1: if `tok` is a multi-byte
// ASCII token distinct from `vidx.ascii_probe[b0]` and either `tok` is
// disallowed or both `tok` and `ascii_probe[b0]` are allowed, then `tok`
// cannot be the unique forced full-vocab token (`|S| != 1`).
bool is_multi_byte_ascii_non_unique(const llama_vocab *vocab,
                                    const VocabGrammarIndex &vidx,
                                    llama_sampler *g, llama_token tok) {
  if (g == nullptr || llama_vocab_is_eog(vocab, tok)) {
    return false;
  }
  char buf[256];
  const int32_t plen = llama_token_to_piece(
      vocab, tok, buf, static_cast<int32_t>(sizeof(buf)), 0, true);
  if (plen <= 1) {
    return false;
  }
  const unsigned char b0 = static_cast<unsigned char>(buf[0]);
  if (b0 == 0u || b0 >= 0x80u) {
    return false;
  }
  const llama_token p0 = vidx.ascii_probe[b0];
  if (p0 == LLAMA_TOKEN_NULL || p0 == tok) {
    return false;
  }
  llama_token_data pair[2] = {{tok, 1.0f, 0.0f}, {p0, 1.0f, 0.0f}};
  llama_token_data_array tda = {pair, 2u, -1, false};
  llama_sampler_apply(g, &tda);
  return pair[0].logit == -INFINITY || pair[1].logit != -INFINITY;
}

llama_sampler *compile_grammar_sampler(
    const llama_vocab *vocab, const std::string &grammar_str, bool grammar_lazy,
    const std::vector<common_grammar_trigger> &triggers,
    const std::string &prefill_prompt, GrammarMeta &out_meta,
    GrammarUtf8State &out_utf8_state) {
  out_meta = analyze_grammar_meta(vocab, grammar_str, grammar_lazy, triggers);
  out_utf8_state = {};
  llama_sampler *g = nullptr;
  if (grammar_lazy) {
    std::vector<std::string> patterns;
    std::vector<llama_token> trigger_tokens;
    for (const auto &trigger : triggers) {
      if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD)
        patterns.push_back(regex_escape(trigger.value));
      else if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN)
        patterns.push_back(trigger.value);
      else if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL) {
        std::string pattern = trigger.value;
        if (pattern.empty() || pattern.front() != '^')
          pattern.insert(pattern.begin(), '^');
        if (pattern.back() != '$')
          pattern.push_back('$');
        patterns.push_back(pattern);
      } else if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN)
        trigger_tokens.push_back(trigger.token);
      else
        throw std::runtime_error("unsupported grammar trigger type");
    }
    std::vector<const char *> pattern_ptrs;
    for (const auto &pattern : patterns)
      pattern_ptrs.push_back(pattern.c_str());
    g = llama_sampler_init_grammar_lazy_patterns(
        vocab, grammar_str.c_str(), "root", pattern_ptrs.data(),
        pattern_ptrs.size(), trigger_tokens.data(), trigger_tokens.size());
  } else {
    g = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
  }
  if (g == nullptr) {
    throw std::runtime_error("failed to initialize output grammar");
  }
  if (!prefill_prompt.empty()) {
    const auto prefill = common_tokenize(vocab, prefill_prompt, false, true);
    for (size_t i = 0; i < prefill.size(); ++i) {
      const std::string piece = common_token_to_piece(vocab, prefill[i], true);
      if (i == 0 && !piece.empty() &&
          std::isspace(static_cast<unsigned char>(piece[0])) &&
          !std::isspace(static_cast<unsigned char>(prefill_prompt[0])))
        continue;
      llama_sampler_accept(g, prefill[i]);
      if (!llama_vocab_is_eog(vocab, prefill[i])) {
        out_utf8_state =
            exact_decode_grammar_utf8(piece.data(), piece.size(),
                                      out_utf8_state)
                .state;
      }
    }
  }
  return g;
}

bool prewarm_grammar_cache(
    const llama_vocab *vocab, const std::string &grammar_str, bool grammar_lazy,
    const std::vector<common_grammar_trigger> &triggers,
    const std::string &prefill_prompt, GrammarCache &grammar_cache) {
  if (grammar_str.empty()) {
    return true;
  }
  GrammarCacheKey cache_key{
      grammar_str,
      grammar_lazy,
      serialize_grammar_triggers(grammar_lazy, triggers),
      prefill_prompt,
  };
  if (grammar_cache.contains(cache_key)) {
    return true;
  }
  GrammarMeta meta;
  GrammarUtf8State init_utf8;
  llama_sampler *compiled = compile_grammar_sampler(
      vocab, grammar_str, grammar_lazy, triggers, prefill_prompt, meta,
      init_utf8);
  grammar_cache.insert_owned(std::move(cache_key), compiled, std::move(meta),
                             init_utf8);
  return false;
}

bool can_bypass_think_now(const SamplerState &s) {
  return s.think_bypass_active && s.in_thinking &&
         s.think_partial_delim == 0u && s.utf8_pending_bytes == 0u;
}

void publish_think_bypass_flag(const SamplerState &s) {
  if (s.think_bypass_flag != nullptr) {
    __atomic_store_n(s.think_bypass_flag,
                     can_bypass_think_now(s) ? 1u : 0u, __ATOMIC_RELEASE);
  }
}

uint8_t advance_utf8_pending(uint8_t pending, const char *txt, size_t len) {
  if (pending == 255u) {
    return 255u;
  }
  static constexpr int8_t kLookup[16] = {
      1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, 2, 2, 3, 4,
  };
  const auto *p = reinterpret_cast<const unsigned char *>(txt);
  size_t i = 0;
  while (i < len && pending > 0u) {
    if (p[i] == 0u) {
      return pending;
    }
    if ((p[i] >> 6) != 2u) {
      return 255u;
    }
    ++i;
    --pending;
  }
  while (i < len) {
    const unsigned char b = p[i];
    if (b == 0u) {
      break;
    }
    const int8_t seq = kLookup[b >> 4];
    if (seq < 0) {
      return 255u;
    }
    uint8_t rem = static_cast<uint8_t>(seq - 1);
    ++i;
    while (i < len && rem > 0u) {
      if (p[i] == 0u) {
        return rem;
      }
      if ((p[i] >> 6) != 2u) {
        return 255u;
      }
      ++i;
      --rem;
    }
    pending = rem;
  }
  return pending;
}

void update_think_grammar_state(const llama_vocab *vocab, SamplerState &s,
                                llama_token tok) {
  if (!s.think_bypass_active || !s.in_thinking) {
    return;
  }
  char stack_buf[256];
  std::string heap_buf;
  const char *txt = stack_buf;
  int32_t piece_len = llama_token_to_piece(
      vocab, tok, stack_buf, static_cast<int32_t>(sizeof(stack_buf)), 0, true);
  if (piece_len < 0) {
    heap_buf.resize(static_cast<size_t>(-piece_len));
    piece_len = llama_token_to_piece(
        vocab, tok, heap_buf.data(), static_cast<int32_t>(heap_buf.size()), 0,
        true);
    txt = heap_buf.data();
  }
  if (piece_len <= 0) {
    return;
  }
  const size_t len = static_cast<size_t>(piece_len);
  s.utf8_pending_bytes = advance_utf8_pending(s.utf8_pending_bytes, txt, len);

  static constexpr const char kDelimThink[] = "</think>";
  static constexpr size_t kDelimThinkLen = sizeof(kDelimThink) - 1u;
  static constexpr const char kDelimTool[] = "<tool_call>";
  static constexpr size_t kDelimToolLen = sizeof(kDelimTool) - 1u;
  constexpr size_t kTailCap = sizeof(s.think_tail);

  if (len > kTailCap) {
    const std::string_view piece_sv(txt, len);
    if (piece_sv.find(kDelimThink) != std::string_view::npos ||
        piece_sv.find(kDelimTool) != std::string_view::npos) {
      s.in_thinking = false;
      s.think_tail_len = 0u;
      s.think_partial_delim = 0u;
      return;
    }
    std::memcpy(s.think_tail, txt + (len - kTailCap), kTailCap);
    s.think_tail_len = static_cast<uint8_t>(kTailCap);
  } else {
    const size_t total = static_cast<size_t>(s.think_tail_len) + len;
    if (total > kTailCap) {
      const size_t drop = total - kTailCap;
      const size_t keep = static_cast<size_t>(s.think_tail_len) - drop;
      std::memmove(s.think_tail, s.think_tail + drop, keep);
      s.think_tail_len = static_cast<uint8_t>(keep);
    }
    std::memcpy(s.think_tail + s.think_tail_len, txt, len);
    s.think_tail_len = static_cast<uint8_t>(s.think_tail_len + len);
  }

  const std::string_view tail_sv(s.think_tail, s.think_tail_len);
  if (tail_sv.find(kDelimThink) != std::string_view::npos ||
      tail_sv.find(kDelimTool) != std::string_view::npos) {
    s.in_thinking = false;
    s.think_tail_len = 0u;
    s.think_partial_delim = 0u;
    return;
  }

  // Track whether the emitted tail ends with any non-empty proper prefix of
  // "</think>" or "<tool_call>" (exact Aho-Corasick state_0 detection for
  // Qwen3.5's excluding <think> grammar).
  uint8_t partial = 0u;
  const size_t max_think =
      std::min<size_t>(s.think_tail_len, kDelimThinkLen - 1u);
  for (size_t k = max_think; k >= 1u; --k) {
    if (std::memcmp(s.think_tail + s.think_tail_len - k, kDelimThink, k) ==
        0) {
      partial = static_cast<uint8_t>(k);
      break;
    }
  }
  const size_t max_tool =
      std::min<size_t>(s.think_tail_len, kDelimToolLen - 1u);
  for (size_t k = max_tool; k > partial; --k) {
    if (std::memcmp(s.think_tail + s.think_tail_len - k, kDelimTool, k) == 0) {
      partial = static_cast<uint8_t>(k);
      break;
    }
  }
  s.think_partial_delim = partial;
  if (partial == 0u && s.utf8_pending_bytes == 0u) {
    s.think_tail_len = 0u;
  }
}

bool is_json_structural_token(const llama_vocab *vocab, llama_token tok) {
  if (llama_vocab_is_control(vocab, tok) || llama_vocab_is_eog(vocab, tok)) {
    return false;
  }
  char buf[16];
  const int32_t plen = llama_token_to_piece(
      vocab, tok, buf, static_cast<int32_t>(sizeof(buf)), 0, false);
  if (plen <= 0 || plen > 8) {
    return false;
  }
  const std::string_view sv(buf, static_cast<size_t>(plen));
  if (sv == "true" || sv == "false" || sv == "null") {
    return true;
  }
  for (const char c : sv) {
    switch (c) {
    case '{':
    case '}':
    case '[':
    case ']':
    case '"':
    case ':':
    case ',':
    case ' ':
    case '\t':
    case '\n':
    case '\r':
      break;
    default:
      return false;
    }
  }
  return true;
}

void sync_guest_reasoning_tokens(SamplerState &sampler_state) {
  if (sampler_state.think_bypass_active &&
      sampler_state.reasoning_tokens_shm != nullptr) {
    const uint32_t guest_rt =
        __atomic_load_n(sampler_state.reasoning_tokens_shm, __ATOMIC_ACQUIRE);
    if (guest_rt <= static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) &&
        guest_rt > static_cast<uint32_t>(sampler_state.reasoning_tokens)) {
      sampler_state.reasoning_tokens = static_cast<int32_t>(guest_rt);
    }
  }
}

bool grammar_allows_token(const SamplerState &sampler_state, llama_token tok) {
  if (sampler_state.grammar == nullptr)
    return true;
  llama_token_data single_data = {tok, 1.0f, 0.0f};
  llama_token_data_array single = {&single_data, 1, -1, false};
  llama_sampler_apply(sampler_state.grammar, &single);
  return single.data[0].logit != -INFINITY;
}

void accept_grammar_token(const llama_vocab *vocab, SamplerState &sampler_state,
                          llama_token tok) {
  llama_sampler_accept(sampler_state.grammar, tok);
  sampler_state.grammar_utf8_state = advance_grammar_utf8_for_token(
      vocab, sampler_state.grammar_utf8_state, tok);
}

uint32_t sample_slot0(const llama_vocab *vocab,
                      const VocabGrammarIndex &vocab_grammar_index,
                      SamplerState &sampler_state,
                      const std::vector<uint8_t> &safe_think_bitmap) {
  const int32_t n_vocab = llama_vocab_n_tokens(vocab);
  const bool apply_grammar = sampler_state.grammar != nullptr;
  // Enforce bounded thinking (<= reasoning_budget tokens) by forcing the
  // single </think> token once the budget is exhausted (keeping any active
  // grammar synchronized so post-think JSON / tool calls stay valid).
  if (sampler_state.in_thinking &&
      sampler_state.reasoning_tokens >= sampler_state.reasoning_budget &&
      sampler_state.end_think_token != LLAMA_TOKEN_NULL &&
      grammar_allows_token(sampler_state, sampler_state.end_think_token)) {
    sampler_state.in_thinking = false;
    const llama_token forced = sampler_state.end_think_token;
    if (apply_grammar)
      accept_grammar_token(vocab, sampler_state, forced);
    llama_sampler_accept(sampler_state.chain, forced);
    return static_cast<uint32_t>(forced);
  }
  const float *logits = sampler_state.logits_map;
  llama_token sampled = LLAMA_TOKEN_NULL;
  bool need_full_scan = true;
  if (sampler_state.is_pure_greedy &&
      __atomic_load_n(sampler_state.guest_argmax_magic, __ATOMIC_ACQUIRE) ==
          kGuestArgmaxSentinel) {
    const uint32_t gid =
        __atomic_load_n(sampler_state.guest_argmax, __ATOMIC_ACQUIRE);
    if (gid < static_cast<uint32_t>(n_vocab) && !std::isnan(logits[gid])) {
      sampled = static_cast<llama_token>(gid);
      const bool skip_grammar =
          can_bypass_think_now(sampler_state) &&
          is_safe_think_token(safe_think_bitmap, sampled);
      if (skip_grammar || grammar_allows_token(sampler_state, sampled)) {
        need_full_scan = false;
      }
    }
  }
  // Top-512 greedy grammar fast-path: when greedy argmax is rejected by a
  // grammar, a single linear scan with a 512-element binary min-heap finds
  // the exact top-512 (logit desc, id asc) candidates (~0.2 ms) and tests
  // grammar_allows_token on each in order. The first allowed candidate is
  // mathematically guaranteed to equal the full-vocab grammar-constrained
  // greedy argmax, avoiding the ~55 ms full 248,320-token grammar pass.
  if (need_full_scan && sampler_state.is_pure_greedy && apply_grammar &&
      n_vocab > 0) {
    constexpr int32_t kTopCap = 512;
    struct TopCand {
      float logit;
      int32_t id;
    };
    TopCand top[kTopCap];
    const int32_t kTopN = std::min<int32_t>(kTopCap, n_vocab);
    auto is_worse = [](const TopCand &a, const TopCand &b) -> bool {
      return a.logit < b.logit || (a.logit == b.logit && a.id > b.id);
    };
    auto sift_down = [&](int32_t idx) {
      for (;;) {
        int32_t l = idx * 2 + 1;
        if (l >= kTopN)
          break;
        int32_t worst = l;
        int32_t r = l + 1;
        if (r < kTopN && is_worse(top[r], top[l]))
          worst = r;
        if (!is_worse(top[worst], top[idx]))
          break;
        std::swap(top[idx], top[worst]);
        idx = worst;
      }
    };
    for (int32_t i = 0; i < kTopN; ++i) {
      const float v = logits[i];
      if (std::isnan(v))
        throw std::runtime_error("shared logits contain NaN");
      top[i] = {v, i};
    }
    for (int32_t p = kTopN / 2 - 1; p >= 0; --p)
      sift_down(p);
    for (int32_t i = kTopN; i < n_vocab; ++i) {
      const float v = logits[i];
      if (std::isnan(v))
        throw std::runtime_error("shared logits contain NaN");
      // Because i > every id currently in top[], a tie (v == top[0].logit)
      // always loses to the earlier id. Strict v > top[0].logit is exact.
      if (v > top[0].logit) {
        top[0] = {v, i};
        sift_down(0);
      }
    }
    std::sort(top, top + kTopN, [](const TopCand &a, const TopCand &b) {
      return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    });
    const bool bypass_now = can_bypass_think_now(sampler_state);
    const int32_t kFastIndiv = std::min<int32_t>(4, kTopN);
    for (int32_t k = 0; k < kFastIndiv; ++k) {
      const llama_token cand = static_cast<llama_token>(top[k].id);
      const bool skip_grammar =
          bypass_now && is_safe_think_token(safe_think_bitmap, cand);
      if (skip_grammar || grammar_allows_token(sampler_state, cand)) {
        sampled = cand;
        need_full_scan = false;
        break;
      }
    }
    if (need_full_scan && kTopN > kFastIndiv) {
      auto test_top_batch = [&](int32_t begin, int32_t end) -> bool {
        if (begin >= end) {
          return false;
        }
        llama_token_data batch[kTopCap];
        int32_t batch_n = 0;
        int32_t first_bypass_k = -1;
        for (int32_t k = begin; k < end; ++k) {
          const llama_token cand = static_cast<llama_token>(top[k].id);
          if (bypass_now && is_safe_think_token(safe_think_bitmap, cand)) {
            first_bypass_k = k;
            break;
          }
          batch[batch_n++] = {cand, 1.0f, 0.0f};
        }
        if (batch_n > 0) {
          llama_token_data_array tda = {batch, static_cast<size_t>(batch_n), -1,
                                        false};
          llama_sampler_apply(sampler_state.grammar, &tda);
          for (int32_t j = 0; j < batch_n; ++j) {
            if (batch[j].logit != -INFINITY) {
              sampled = batch[j].id;
              need_full_scan = false;
              return true;
            }
          }
        }
        if (first_bypass_k >= 0) {
          sampled = static_cast<llama_token>(top[first_bypass_k].id);
          need_full_scan = false;
          return true;
        }
        return false;
      };
      const int32_t kBatch1End = std::min<int32_t>(64, kTopN);
      if (!test_top_batch(kFastIndiv, kBatch1End)) {
        test_top_batch(kBatch1End, kTopN);
      }
    }
    // Exact grammar-subset greedy fast-path: when all Top-512 candidates are
    // grammar-rejected, query the exact allowed subset S (|S| <=
    // kMaxGrammarSubset) and pick argmax_{id in S} logits[id] with lowest-ID
    // tie-breaking. Because the Top-512 loop above already verified all
    // logits[0..n_vocab-1] are non-NaN and rejected top[0], this is 0-ULP
    // bit-exact with the full-vocab grammar pass while avoiding the ~45 ms
    // 248,320-token llama_sampler_apply.
    if (need_full_scan && vocab_grammar_index.valid &&
        sampler_state.grammar_meta.only_ascii_char_rules &&
        sampler_state.grammar_utf8_state.n_remain == 0) {
      std::vector<llama_token> exact_allowed;
      if (find_exact_grammar_allowed_subset(
              vocab_grammar_index, sampler_state.grammar_meta,
              sampler_state.grammar, sampler_state.grammar_utf8_state,
              kMaxGrammarSubset, exact_allowed) &&
          !exact_allowed.empty()) {
        llama_token best_id = LLAMA_TOKEN_NULL;
        float best_logit = -INFINITY;
        for (const llama_token id : exact_allowed) {
          if (id < 0 || id >= n_vocab) {
            continue;
          }
          const float v = logits[id];
          // exact_allowed is sorted strictly ascending, so strict `v >
          // best_logit` keeps the lowest token ID on ties, matching
          // llama_sampler_init_greedy.
          if (v > best_logit) {
            best_logit = v;
            best_id = id;
          }
        }
        if (best_id != LLAMA_TOKEN_NULL) {
          sampled = best_id;
          need_full_scan = false;
        }
      }
    }
  }
  if (need_full_scan) {
    auto &data = sampler_state.candidates;
    if (data.size() != static_cast<size_t>(n_vocab)) {
      data.resize(static_cast<size_t>(n_vocab));
    }
    for (int32_t i = 0; i < n_vocab; ++i) {
      const float v = logits[i];
      if (std::isnan(v))
        throw std::runtime_error("shared logits contain NaN");
      data[static_cast<size_t>(i)] = {i, v, 0.0f};
    }
    llama_token_data_array candidates = {data.data(), data.size(), -1, false};
    llama_sampler_apply(sampler_state.chain, &candidates);
    if (candidates.selected < 0 ||
        static_cast<size_t>(candidates.selected) >= candidates.size) {
      throw std::runtime_error("native sampler selected no token");
    }
    sampled = candidates.data[candidates.selected].id;
    const bool skip_grammar =
        can_bypass_think_now(sampler_state) &&
        is_safe_think_token(safe_think_bitmap, sampled);
    if (apply_grammar && !skip_grammar &&
        !grammar_allows_token(sampler_state, sampled)) {
      for (int32_t i = 0; i < n_vocab; ++i) {
        data[static_cast<size_t>(i)] = {i, logits[i], 0.0f};
      }
      candidates = {data.data(), data.size(), -1, false};
      llama_sampler_apply(sampler_state.grammar, &candidates);
      llama_sampler_apply(sampler_state.chain, &candidates);
      if (candidates.selected < 0 ||
          static_cast<size_t>(candidates.selected) >= candidates.size) {
        throw std::runtime_error("native grammar sampler selected no token");
      }
      sampled = candidates.data[candidates.selected].id;
    }
  }
  const bool skip_grammar_accept =
      can_bypass_think_now(sampler_state) &&
      is_safe_think_token(safe_think_bitmap, sampled);
  const bool was_in_thinking = sampler_state.in_thinking;
  if (sampler_state.in_thinking) {
    sampler_state.reasoning_tokens += 1;
    if (sampled == sampler_state.end_think_token) {
      sampler_state.in_thinking = false;
    }
  }
  const uint32_t token = static_cast<uint32_t>(sampled);
  if (apply_grammar && !skip_grammar_accept) {
    accept_grammar_token(vocab, sampler_state, sampled);
    if (was_in_thinking && sampler_state.in_thinking) {
      update_think_grammar_state(vocab, sampler_state, sampled);
    }
  }
  llama_sampler_accept(sampler_state.chain, sampled);
  return token;
}

void record_tail_and_publish_draft(
    const llama_vocab *vocab, const VocabGrammarIndex &vocab_grammar_index,
    SamplerState &sampler_state, const uint32_t *toks, size_t n_toks) {
  const bool apply_grammar = sampler_state.grammar != nullptr;
  for (size_t i = 0; i < n_toks; ++i) {
    sampler_state.emitted_tail.push_back(toks[i]);
  }
  if (sampler_state.emitted_tail.size() > 8u) {
    sampler_state.emitted_tail.erase(sampler_state.emitted_tail.begin(),
                                     sampler_state.emitted_tail.end() - 8);
  }
  uint32_t best_k = 0;
  uint32_t best_draft[kMaxGrammarDraft];
  // Speculate straight across a forced </think> reasoning-budget boundary
  // (or proactively 1 token before the budget so the guest can prepend a
  // 1-step MTP token + [</think>, ...] within kMaxGrammarDraft) into the
  // opening schema/tool-call skeleton when grammar hints exist.
  const bool budget_reached =
      sampler_state.reasoning_tokens >= sampler_state.reasoning_budget;
  const bool proactive_end_think =
      !budget_reached && sampler_state.reasoning_budget > 0 &&
      sampler_state.reasoning_tokens == sampler_state.reasoning_budget - 1;
  if (sampler_state.is_pure_greedy && sampler_state.in_thinking &&
      (budget_reached || proactive_end_think) &&
      sampler_state.end_think_token != LLAMA_TOKEN_NULL &&
      !sampler_state.grammar_hints.empty() &&
      grammar_allows_token(sampler_state, sampler_state.end_think_token)) {
    const uint32_t max_forced_draft =
        proactive_end_think ? (kMaxGrammarDraft - 1u) : kMaxGrammarDraft;
    const bool clean_think_state =
        sampler_state.think_partial_delim == 0u &&
        sampler_state.utf8_pending_bytes == 0u;
    if (clean_think_state && sampler_state.cached_end_think_draft_valid) {
      best_k = static_cast<uint32_t>(std::min<size_t>(
          max_forced_draft, sampler_state.cached_end_think_draft.size()));
      for (uint32_t i = 0; i < best_k; ++i)
        best_draft[i] = sampler_state.cached_end_think_draft[i];
    } else {
      const uint32_t validate_cap =
          clean_think_state ? kMaxGrammarDraft : max_forced_draft;
      const uint32_t et = static_cast<uint32_t>(sampler_state.end_think_token);
      best_draft[0] = et;
      best_k = 1u;
      size_t best_seq_len = std::numeric_limits<size_t>::max();
      std::vector<size_t> cands;
      cands.reserve(sampler_state.grammar_hints.size());
      for (size_t idx = 0; idx < sampler_state.grammar_hints.size(); ++idx) {
        const auto &seq = sampler_state.grammar_hints[idx];
        if (seq.size() >= 2u && seq[0] == et) {
          cands.push_back(idx);
        }
      }
      while (!cands.empty()) {
        size_t pick_pos = 0;
        size_t pick_len = sampler_state.grammar_hints[cands[0]].size();
        for (size_t i = 1; i < cands.size(); ++i) {
          const size_t len = sampler_state.grammar_hints[cands[i]].size();
          if (len + 2u < pick_len) {
            pick_len = len;
            pick_pos = i;
          }
        }
        const auto &seq = sampler_state.grammar_hints[cands[pick_pos]];
        cands.erase(cands.begin() + static_cast<std::ptrdiff_t>(pick_pos));
        if (best_k >= 2u && seq.size() != best_seq_len &&
            seq.size() + 2u >= best_seq_len)
          continue;
        uint32_t cand_draft[kMaxGrammarDraft];
        cand_draft[0] = et;
        uint32_t k = 1u;
        if (apply_grammar) {
          llama_sampler *gclone = llama_sampler_clone(sampler_state.grammar);
          if (gclone != nullptr) {
            llama_sampler_accept(gclone, sampler_state.end_think_token);
            llama_token_data td = {0, 0.0f, 0.0f};
            llama_token_data_array tda = {&td, 1, -1, false};
            while (k < validate_cap && k < seq.size()) {
              const llama_token cand = static_cast<llama_token>(seq[k]);
              td = {cand, 0.0f, 0.0f};
              tda.selected = -1;
              llama_sampler_apply(gclone, &tda);
              if (tda.data[0].logit <= -1e30f)
                break;
              llama_sampler_accept(gclone, cand);
              cand_draft[k] = seq[k];
              k++;
              if (llama_vocab_is_eog(vocab, cand))
                break;
            }
            llama_sampler_free(gclone);
          }
        } else {
          while (k < validate_cap && k < seq.size()) {
            const uint32_t dt = seq[k];
            cand_draft[k] = dt;
            k++;
            if (llama_vocab_is_eog(vocab, static_cast<llama_token>(dt)))
              break;
          }
        }
        if (k >= 2u &&
            (best_k < 2u || seq.size() + 2u < best_seq_len ||
             (seq.size() == best_seq_len && k > best_k))) {
          best_k = k;
          best_seq_len = seq.size();
          for (uint32_t i = 0; i < k; ++i)
            best_draft[i] = cand_draft[i];
          if (best_k >= std::min<size_t>(validate_cap, best_seq_len))
            break;
        }
      }
      if (clean_think_state) {
        sampler_state.cached_end_think_draft.assign(best_draft,
                                                    best_draft + best_k);
        sampler_state.cached_end_think_draft_valid = true;
      }
      if (best_k > max_forced_draft)
        best_k = max_forced_draft;
    }
  }
  if (best_k == 0u && sampler_state.is_pure_greedy && apply_grammar &&
      !sampler_state.in_thinking && !sampler_state.grammar_hints.empty() &&
      !sampler_state.emitted_tail.empty() &&
      !llama_vocab_is_eog(
          vocab, static_cast<llama_token>(sampler_state.emitted_tail.back()))) {
    const auto &tail = sampler_state.emitted_tail;
    const size_t max_m = std::min<size_t>(4u, tail.size());
    struct TokPair {
      uint32_t a;
      uint32_t b;
      bool operator==(const TokPair &o) const { return a == o.a && b == o.b; }
    };
    // Cache read-only grammar probes and failed 2-token prefixes across m so
    // hints sharing the same disallowed prefix never repeat grammar checks or
    // 520-rule grammar clones.
    std::vector<uint32_t> allowed_first;
    std::vector<uint32_t> rejected_first;
    std::vector<TokPair> failed_pairs;
    for (size_t m = max_m; m >= 1u && best_k == 0u; --m) {
      const bool natural_end_think =
          m == 1u && sampler_state.end_think_token != LLAMA_TOKEN_NULL &&
          tail.back() == static_cast<uint32_t>(sampler_state.end_think_token);
      size_t best_seq_len = std::numeric_limits<size_t>::max();
      if (natural_end_think) {
        const uint32_t et =
            static_cast<uint32_t>(sampler_state.end_think_token);
        std::vector<size_t> cands;
        cands.reserve(sampler_state.grammar_hints.size());
        for (size_t idx = 0; idx < sampler_state.grammar_hints.size(); ++idx) {
          const auto &seq = sampler_state.grammar_hints[idx];
          if (seq.size() >= 3u && seq[0] == et) {
            cands.push_back(idx);
          }
        }
        while (!cands.empty()) {
          size_t pick_pos = 0;
          size_t pick_len = sampler_state.grammar_hints[cands[0]].size();
          for (size_t i = 1; i < cands.size(); ++i) {
            const size_t len = sampler_state.grammar_hints[cands[i]].size();
            if (len + 2u < pick_len) {
              pick_len = len;
              pick_pos = i;
            }
          }
          const auto &seq = sampler_state.grammar_hints[cands[pick_pos]];
          cands.erase(cands.begin() + static_cast<std::ptrdiff_t>(pick_pos));
          if (best_k >= 2u && seq.size() != best_seq_len &&
              seq.size() + 2u >= best_seq_len)
            continue;
          const size_t start = 1u;
          if (seq.size() == best_seq_len && seq.size() - start <= best_k)
            continue;
          if (!grammar_allows_token(sampler_state,
                                    static_cast<llama_token>(seq[start])))
            continue;
          uint32_t k = 0;
          llama_sampler *gclone = llama_sampler_clone(sampler_state.grammar);
          if (gclone != nullptr) {
            llama_token_data td = {0, 0.0f, 0.0f};
            llama_token_data_array tda = {&td, 1, -1, false};
            while (k < kMaxGrammarDraft && start + k < seq.size()) {
              const llama_token cand =
                  static_cast<llama_token>(seq[start + k]);
              td = {cand, 0.0f, 0.0f};
              tda.selected = -1;
              llama_sampler_apply(gclone, &tda);
              if (tda.data[0].logit <= -1e30f)
                break;
              llama_sampler_accept(gclone, cand);
              k++;
              if (llama_vocab_is_eog(vocab, cand))
                break;
            }
            llama_sampler_free(gclone);
          }
          if (k >= 2u &&
              (best_k < 2u || seq.size() + 2u < best_seq_len ||
               (seq.size() == best_seq_len && k > best_k))) {
            best_k = k;
            best_seq_len = seq.size();
            for (uint32_t i = 0; i < k; ++i)
              best_draft[i] = seq[start + i];
            if (best_k >=
                std::min<size_t>(kMaxGrammarDraft, best_seq_len - 1u))
              break;
          }
        }
        continue;
      }
      struct HintMatch {
        size_t hint_idx;
        size_t start;
        size_t rem;
      };
      std::vector<HintMatch> cands;
      for (size_t h = 0; h < sampler_state.grammar_hints.size(); ++h) {
        const auto &seq = sampler_state.grammar_hints[h];
        if (seq.size() < m + 2u)
          continue;
        const size_t pos_limit = seq.size() - m - 1u;
        for (size_t pos = 0; pos < pos_limit; ++pos) {
          bool eq = true;
          for (size_t i = 0; i < m; ++i) {
            if (seq[pos + i] != tail[tail.size() - m + i]) {
              eq = false;
              break;
            }
          }
          if (!eq)
            continue;
          const size_t start = pos + m;
          const size_t rem = seq.size() - start;
          if (rem < 2u)
            continue;
          cands.push_back({h, start, rem});
        }
      }
      while (!cands.empty()) {
        size_t pick_pos = 0;
        size_t pick_rem = cands[0].rem;
        for (size_t i = 1; i < cands.size(); ++i) {
          if (cands[i].rem + 2u < pick_rem) {
            pick_rem = cands[i].rem;
            pick_pos = i;
          }
        }
        const HintMatch match = cands[pick_pos];
        cands.erase(cands.begin() + static_cast<std::ptrdiff_t>(pick_pos));
        const auto &seq = sampler_state.grammar_hints[match.hint_idx];
        const size_t start = match.start;
        const uint32_t tok0 = seq[start];
        const uint32_t tok1 = seq[start + 1u];
        const llama_token first_cand = static_cast<llama_token>(tok0);
        if (llama_vocab_is_eog(vocab, first_cand)) {
          continue;
        }
        if (std::find(rejected_first.begin(), rejected_first.end(), tok0) !=
            rejected_first.end()) {
          continue;
        }
        if (std::find(failed_pairs.begin(), failed_pairs.end(),
                      TokPair{tok0, tok1}) != failed_pairs.end()) {
          continue;
        }
        const bool already_allowed =
            std::find(allowed_first.begin(), allowed_first.end(), tok0) !=
            allowed_first.end();
        if (!already_allowed) {
          if (!grammar_allows_token(sampler_state, first_cand)) {
            rejected_first.push_back(tok0);
            continue;
          }
          allowed_first.push_back(tok0);
        }
        uint32_t k = 0;
        llama_sampler *gclone = llama_sampler_clone(sampler_state.grammar);
        if (gclone != nullptr) {
          llama_sampler_accept(gclone, first_cand);
          k = 1u;
          llama_token_data td = {0, 0.0f, 0.0f};
          llama_token_data_array tda = {&td, 1, -1, false};
          while (k < kMaxGrammarDraft && start + k < seq.size()) {
            const llama_token cand = static_cast<llama_token>(seq[start + k]);
            td = {cand, 0.0f, 0.0f};
            tda.selected = -1;
            llama_sampler_apply(gclone, &tda);
            if (tda.data[0].logit <= -1e30f)
              break;
            llama_sampler_accept(gclone, cand);
            k++;
            if (llama_vocab_is_eog(vocab, cand))
              break;
          }
          llama_sampler_free(gclone);
        }
        if (k >= 2u) {
          best_k = k;
          for (uint32_t i = 0; i < k; ++i)
            best_draft[i] = seq[start + i];
          break;
        }
        if (gclone != nullptr && k == 1u) {
          failed_pairs.push_back({tok0, tok1});
        }
      }
    }
  }
  if (best_k < 2u && apply_grammar && !sampler_state.in_thinking &&
      !sampler_state.structural_vocab.empty()) {
    // Batch all structural_vocab probes into one llama_sampler_apply call per
    // step; step 1 is read-only so avoid cloning sampler_state.grammar unless
    // step 1 finds a unique forced token.
    auto find_unique_structural_token = [&](llama_sampler *g,
                                            llama_token &out_tok) -> int {
      const auto &sv = sampler_state.structural_vocab;
      const size_t n = sv.size();
      llama_token_data stack_buf[128];
      std::vector<llama_token_data> heap_buf;
      llama_token_data *buf = stack_buf;
      if (n > 128u) {
        heap_buf.resize(n);
        buf = heap_buf.data();
      }
      for (size_t i = 0; i < n; ++i) {
        buf[i] = {sv[i], 1.0f, 0.0f};
      }
      llama_token_data_array tda = {buf, n, -1, false};
      llama_sampler_apply(g, &tda);
      int matches = 0;
      llama_token only = LLAMA_TOKEN_NULL;
      for (size_t i = 0; i < n; ++i) {
        if (buf[i].logit != -INFINITY) {
          only = buf[i].id;
          if (++matches > 1) {
            break;
          }
        }
      }
      out_tok = only;
      return matches;
    };
    llama_token first_tok = LLAMA_TOKEN_NULL;
    const int matches =
        find_unique_structural_token(sampler_state.grammar, first_tok);
    if (matches == 1 && !llama_vocab_is_eog(vocab, first_tok)) {
      llama_sampler *gclone = llama_sampler_clone(sampler_state.grammar);
      if (gclone != nullptr) {
        uint32_t forced_k = 0;
        uint32_t forced_draft[kMaxGrammarDraft];
        forced_draft[forced_k++] = static_cast<uint32_t>(first_tok);
        llama_sampler_accept(gclone, first_tok);
        while (forced_k < kMaxGrammarDraft) {
          llama_token only_tok = LLAMA_TOKEN_NULL;
          if (find_unique_structural_token(gclone, only_tok) != 1)
            break;
          forced_draft[forced_k++] = static_cast<uint32_t>(only_tok);
          llama_sampler_accept(gclone, only_tok);
          if (llama_vocab_is_eog(vocab, only_tok))
            break;
        }
        if (forced_k >= 1u && forced_k < kMaxGrammarDraft &&
            !sampler_state.grammar_hints.empty()) {
          llama_token_data td = {0, 0.0f, 0.0f};
          llama_token_data_array tda = {&td, 1, -1, false};
          const uint32_t ft = forced_draft[forced_k - 1u];
          const uint32_t ft_prev =
              forced_k >= 2u ? forced_draft[forced_k - 2u] : 0xffffffffu;
          const uint32_t base_k = forced_k;
          for (int require_pair = (forced_k >= 2u ? 1 : 0);
               require_pair >= 0 && forced_k == base_k; --require_pair) {
            for (const auto &seq : sampler_state.grammar_hints) {
              for (size_t i = (require_pair ? 1u : 0u); i + 1 < seq.size();
                   ++i) {
                if (seq[i] != ft)
                  continue;
                if (require_pair && seq[i - 1u] != ft_prev)
                  continue;
                uint32_t k = base_k;
                for (size_t j = i + 1;
                     j < seq.size() && k < kMaxGrammarDraft; ++j) {
                  llama_token nt = static_cast<llama_token>(seq[j]);
                  td = {nt, 0.0f, 0.0f};
                  tda.selected = -1;
                  llama_sampler_apply(gclone, &tda);
                  if (tda.data[0].logit <= -1e30f)
                    break;
                  forced_draft[k++] = seq[j];
                  llama_sampler_accept(gclone, nt);
                  if (llama_vocab_is_eog(vocab, nt))
                    break;
                }
                if (k > base_k) {
                  forced_k = k;
                  break;
                }
              }
              if (forced_k > base_k)
                break;
            }
          }
        }
        llama_sampler_free(gclone);
        if (forced_k >= 1u) {
          best_k = forced_k;
          for (uint32_t i = 0; i < forced_k; ++i)
            best_draft[i] = forced_draft[i];
        }
      }
    }
  }
  uint64_t forced_mask = 0u;
  uint32_t subset_count = 0u;
  uint32_t subset_ids[kMaxGrammarSubset];
  const bool last_tok_is_eog =
      !sampler_state.emitted_tail.empty() &&
      llama_vocab_is_eog(
          vocab, static_cast<llama_token>(sampler_state.emitted_tail.back()));
  if (sampler_state.is_pure_greedy && apply_grammar &&
      !sampler_state.in_thinking && !last_tok_is_eog &&
      vocab_grammar_index.valid &&
      sampler_state.grammar_meta.only_ascii_char_rules &&
      sampler_state.grammar_utf8_state.n_remain == 0) {
    // 100% 0-ULP-exact full-vocab allowed-token query for slot 0.
    std::vector<llama_token> exact_allowed;
    if (find_exact_grammar_allowed_subset(
            vocab_grammar_index, sampler_state.grammar_meta,
            sampler_state.grammar, sampler_state.grammar_utf8_state,
            kMaxGrammarSubset, exact_allowed)) {
      subset_count = static_cast<uint32_t>(exact_allowed.size());
      for (uint32_t i = 0u; i < subset_count; ++i) {
        subset_ids[i] = static_cast<uint32_t>(exact_allowed[i]);
      }
      if (exact_allowed.size() == 1u) {
        const llama_token only0 = exact_allowed[0];
        if (best_k == 0u && !llama_vocab_is_eog(vocab, only0)) {
          best_draft[0] = static_cast<uint32_t>(only0);
          best_k = 1u;
        }
        if (best_k >= 1u && best_draft[0] == static_cast<uint32_t>(only0)) {
          forced_mask |= uint64_t{1};
        }
      }
    }
    // Compute exact full-vocab forced bits across SAMPLER_GRAMMAR_DRAFT[1..]
    // and extend any trailing exact forced tokens up to kMaxGrammarDraft.
    if (best_k >= 1u &&
        !llama_vocab_is_eog(vocab, static_cast<llama_token>(best_draft[0]))) {
      llama_sampler *gclone = llama_sampler_clone(sampler_state.grammar);
      if (gclone != nullptr) {
        GrammarUtf8State clone_utf8 = sampler_state.grammar_utf8_state;
        const llama_token tok0 = static_cast<llama_token>(best_draft[0]);
        bool stopped_at_eog = false;
        llama_sampler_accept(gclone, tok0);
        clone_utf8 = advance_grammar_utf8_for_token(vocab, clone_utf8, tok0);
        for (uint32_t m = 1u;
             m < best_k && !stopped_at_eog && clone_utf8.n_remain == 0; ++m) {
          const llama_token tokm = static_cast<llama_token>(best_draft[m]);
          if (!is_multi_byte_ascii_non_unique(vocab, vocab_grammar_index,
                                              gclone, tokm) &&
              find_exact_grammar_allowed_subset(
                  vocab_grammar_index, sampler_state.grammar_meta, gclone,
                  clone_utf8, 1u, exact_allowed) &&
              exact_allowed.size() == 1u && exact_allowed[0] == tokm) {
            forced_mask |= (uint64_t{1} << m);
          }
          stopped_at_eog = llama_vocab_is_eog(vocab, tokm);
          llama_sampler_accept(gclone, tokm);
          clone_utf8 = advance_grammar_utf8_for_token(vocab, clone_utf8, tokm);
        }
        while (!stopped_at_eog && best_k < kMaxGrammarDraft &&
               clone_utf8.n_remain == 0) {
          if (!find_exact_grammar_allowed_subset(
                  vocab_grammar_index, sampler_state.grammar_meta, gclone,
                  clone_utf8, 1u, exact_allowed) ||
              exact_allowed.size() != 1u) {
            break;
          }
          const llama_token ftok = exact_allowed[0];
          best_draft[best_k] = static_cast<uint32_t>(ftok);
          forced_mask |= (uint64_t{1} << best_k);
          ++best_k;
          stopped_at_eog = llama_vocab_is_eog(vocab, ftok);
          llama_sampler_accept(gclone, ftok);
          clone_utf8 = advance_grammar_utf8_for_token(vocab, clone_utf8, ftok);
        }
        llama_sampler_free(gclone);
      }
    }
  }
  for (uint32_t i = 0; i < subset_count; ++i) {
    __atomic_store_n(sampler_state.grammar_subset_ids + i, subset_ids[i],
                     __ATOMIC_RELAXED);
  }
  for (uint32_t i = 0; i < best_k; ++i) {
    __atomic_store_n(sampler_state.grammar_draft + i, best_draft[i],
                     __ATOMIC_RELAXED);
  }
  __atomic_store_n(sampler_state.grammar_forced_mask_lo,
                   static_cast<uint32_t>(forced_mask & 0xffffffffu),
                   __ATOMIC_RELAXED);
  __atomic_store_n(sampler_state.grammar_forced_mask_hi,
                   static_cast<uint32_t>(forced_mask >> 32), __ATOMIC_RELAXED);
  __atomic_store_n(sampler_state.grammar_subset_count, subset_count,
                   __ATOMIC_RELEASE);
  __atomic_store_n(sampler_state.grammar_draft_count, best_k, __ATOMIC_RELEASE);
}

uint32_t sample_once(const llama_vocab *vocab,
                     const VocabGrammarIndex &vocab_grammar_index,
                     SamplerState &sampler_state,
                     const std::vector<uint8_t> &safe_think_bitmap) {
  if (sampler_state.chain == nullptr || sampler_state.logits_fd < 0 ||
      sampler_state.sampled_token == nullptr) {
    throw std::runtime_error("init-sampler must be called before sample");
  }
  sync_guest_reasoning_tokens(sampler_state);
  const uint32_t token = sample_slot0(vocab, vocab_grammar_index, sampler_state,
                                      safe_think_bitmap);
  record_tail_and_publish_draft(vocab, vocab_grammar_index, sampler_state,
                                &token, 1u);
  publish_think_bypass_flag(sampler_state);
  // The guest polls this shared word while it waits for the sampled token.
  __atomic_store_n(sampler_state.sampled_token, token, __ATOMIC_RELEASE);
  return token;
}

void sample_spec_once(const llama_vocab *vocab,
                      const VocabGrammarIndex &vocab_grammar_index,
                      SamplerState &sampler_state,
                      const std::vector<uint8_t> &safe_think_bitmap,
                      std::vector<uint32_t> &accepted) {
  if (sampler_state.chain == nullptr || sampler_state.logits_fd < 0 ||
      sampler_state.sampled_token == nullptr) {
    throw std::runtime_error("init-sampler must be called before sample");
  }
  if (!sampler_state.is_pure_greedy) {
    throw std::runtime_error("sample-spec requires pure greedy sampling");
  }
  sync_guest_reasoning_tokens(sampler_state);
  const int32_t n_vocab = llama_vocab_n_tokens(vocab);
  const bool apply_grammar = sampler_state.grammar != nullptr;
  const uint32_t batch_n =
      __atomic_load_n(sampler_state.spec_count, __ATOMIC_ACQUIRE);
  if (batch_n < 2u || batch_n > kMaxSpecBatch) {
    throw std::runtime_error("invalid speculative verification batch size");
  }
  uint32_t argmax[kMaxSpecBatch];
  uint32_t draft[kMaxSpecBatch];
  for (uint32_t m = 0; m < batch_n; ++m)
    argmax[m] =
        __atomic_load_n(sampler_state.spec_argmax + m, __ATOMIC_ACQUIRE);
  for (uint32_t m = 0; m + 1u < batch_n; ++m)
    draft[m] = __atomic_load_n(sampler_state.spec_draft + m, __ATOMIC_ACQUIRE);
  const uint32_t nan_lo =
      __atomic_load_n(sampler_state.spec_nan_mask_lo, __ATOMIC_ACQUIRE);
  const uint32_t nan_hi =
      __atomic_load_n(sampler_state.spec_nan_mask_hi, __ATOMIC_ACQUIRE);
  const uint64_t nan_mask =
      static_cast<uint64_t>(nan_lo) | (static_cast<uint64_t>(nan_hi) << 32);

  accepted.clear();
  accepted.reserve(batch_n);
  const uint32_t tok0 = sample_slot0(vocab, vocab_grammar_index, sampler_state,
                                     safe_think_bitmap);
  accepted.push_back(tok0);
  if (tok0 == draft[0] &&
      !llama_vocab_is_eog(vocab, static_cast<llama_token>(tok0))) {
    for (uint32_t m = 1u; m < batch_n; ++m) {
      if (sampler_state.in_thinking &&
          sampler_state.reasoning_tokens >= sampler_state.reasoning_budget &&
          sampler_state.end_think_token != LLAMA_TOKEN_NULL &&
          grammar_allows_token(sampler_state, sampler_state.end_think_token)) {
        sampler_state.in_thinking = false;
        const llama_token forced = sampler_state.end_think_token;
        if (apply_grammar)
          accept_grammar_token(vocab, sampler_state, forced);
        llama_sampler_accept(sampler_state.chain, forced);
        const uint32_t ftok = static_cast<uint32_t>(forced);
        accepted.push_back(ftok);
        if (llama_vocab_is_eog(vocab, forced) || m + 1u >= batch_n ||
            ftok != draft[m]) {
          break;
        }
        continue;
      }
      if ((nan_mask & (uint64_t{1} << m)) != 0u ||
          argmax[m] >= static_cast<uint32_t>(n_vocab)) {
        break;
      }
      const llama_token cand = static_cast<llama_token>(argmax[m]);
      const bool skip_grammar =
          can_bypass_think_now(sampler_state) &&
          is_safe_think_token(safe_think_bitmap, cand);
      if (!skip_grammar && !grammar_allows_token(sampler_state, cand)) {
        // Stop before slot m so the guest falls back to single-token full
        // logits sampling for slot m.
        break;
      }
      const bool was_in_thinking = sampler_state.in_thinking;
      if (sampler_state.in_thinking) {
        sampler_state.reasoning_tokens += 1;
        if (cand == sampler_state.end_think_token) {
          sampler_state.in_thinking = false;
        }
      }
      if (apply_grammar && !skip_grammar) {
        accept_grammar_token(vocab, sampler_state, cand);
        if (was_in_thinking && sampler_state.in_thinking) {
          update_think_grammar_state(vocab, sampler_state, cand);
        }
      }
      llama_sampler_accept(sampler_state.chain, cand);
      accepted.push_back(argmax[m]);
      if (llama_vocab_is_eog(vocab, cand) || m + 1u >= batch_n ||
          argmax[m] != draft[m]) {
        break;
      }
    }
  }
  const uint32_t k = static_cast<uint32_t>(accepted.size());
  for (uint32_t m = 0; m < k; ++m) {
    __atomic_store_n(sampler_state.spec_argmax + m, accepted[m],
                     __ATOMIC_RELAXED);
  }
  record_tail_and_publish_draft(vocab, vocab_grammar_index, sampler_state,
                                accepted.data(), k);
  publish_think_bypass_flag(sampler_state);
  __atomic_store_n(sampler_state.sampled_token, k, __ATOMIC_RELEASE);
}

std::vector<common_grammar_trigger> parse_grammar_triggers_json(
    const common_json &arr) {
  std::vector<common_grammar_trigger> triggers;
  if (!arr.is_array()) {
    throw std::runtime_error("grammar_triggers must be an array");
  }
  triggers.reserve(arr.size());
  for (size_t i = 0; i < arr.size(); ++i) {
    const auto &item = arr.at(i);
    if (!item.is_object() || !item.contains("type")) {
      throw std::runtime_error("grammar_triggers entries must be objects");
    }
    common_grammar_trigger trig{};
    const auto &t = item.at("type");
    if (t.is_string()) {
      const std::string ts = t.get<std::string>();
      if (ts == "word")
        trig.type = COMMON_GRAMMAR_TRIGGER_TYPE_WORD;
      else if (ts == "pattern")
        trig.type = COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN;
      else if (ts == "pattern_full")
        trig.type = COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL;
      else if (ts == "token")
        trig.type = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
      else
        throw std::runtime_error("unsupported grammar trigger type");
    } else if (t.is_number_integer()) {
      trig.type = static_cast<common_grammar_trigger_type>(t.get<int64_t>());
    } else {
      throw std::runtime_error("grammar trigger type must be string or int");
    }
    if (item.contains("value") && item.at("value").is_string()) {
      trig.value = item.at("value").get<std::string>();
    }
    if (item.contains("token") && item.at("token").is_number_integer()) {
      trig.token = static_cast<llama_token>(item.at("token").get<int64_t>());
    }
    triggers.push_back(std::move(trig));
  }
  return triggers;
}

common_json handle(const common_json &request, const llama_model *model,
                   const llama_vocab *vocab,
                   const common_chat_templates *templates,
                   const common_json &model_info,
                   const std::vector<uint32_t> &ascii_shortlist_ids,
                   const SafeThinkBitmap &safe_think_bitmap,
                   const VocabGrammarIndex &vocab_grammar_index,
                   common_chat_parser_params &parser_state,
                   common_chat_prompt &prompt_state, std::string &grammar_state,
                   bool &grammar_lazy_state,
                   std::vector<common_grammar_trigger> &grammar_triggers_state,
                   std::string &generation_prompt_state,
                   bool &grammar_prefill_state, bool &has_parser_state,
                   SamplerState &sampler_state, GrammarCache &grammar_cache) {
  if (!request.is_object()) {
    throw std::runtime_error("request must be a JSON object");
  }
  const std::string op = string_field(request, "op");
  if (op == "ready") {
    common_json res = model_info;
    res["ready"] = true;
    return res;
  }
  if (op == "model-info") {
    return model_info;
  }
  if (op == "tokenize") {
    const std::string content = string_field(request, "content");
    const bool add_special = request.contains("add_special") &&
                                     request.at("add_special").is_boolean()
                                 ? request.at("add_special").get<bool>()
                                 : false;
    const bool parse_special = request.contains("parse_special") &&
                                       request.at("parse_special").is_boolean()
                                   ? request.at("parse_special").get<bool>()
                                   : false;
    return common_json::object(
        {{"tokens", token_ids_json(tokenize(vocab, content, add_special,
                                            parse_special))}});
  }
  if (op == "detokenize") {
    if (!request.contains("tokens") || !request.at("tokens").is_array()) {
      throw std::runtime_error("field 'tokens' must be an array of token IDs");
    }
    const auto &values = request.at("tokens");
    if (values.size() >
        static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      throw std::runtime_error("too many token IDs");
    }
    std::vector<llama_token> tokens;
    tokens.reserve(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
      const auto &value = values.at(i);
      if (!value.is_number_integer()) {
        throw std::runtime_error("token IDs must be integers");
      }
      const int64_t id = value.get<int64_t>();
      if (id < 0 || id >= llama_vocab_n_tokens(vocab)) {
        throw std::runtime_error("token ID is outside the model vocabulary");
      }
      tokens.push_back(static_cast<llama_token>(id));
    }
    std::vector<char> buffer(std::max<size_t>(tokens.size() * 16 + 64, 64));
    int32_t size = llama_detokenize(
        vocab, tokens.data(), static_cast<int32_t>(tokens.size()),
        buffer.data(), static_cast<int32_t>(buffer.size()), false, true);
    if (size < 0) {
      buffer.resize(static_cast<size_t>(-size));
      size = llama_detokenize(
          vocab, tokens.data(), static_cast<int32_t>(tokens.size()),
          buffer.data(), static_cast<int32_t>(buffer.size()), false, true);
    }
    if (size < 0) {
      throw std::runtime_error("tokenizer could not decode token IDs");
    }
    return common_json::object(
        {{"content", std::string(buffer.data(), static_cast<size_t>(size))}});
  }
  if (op == "apply-template") {
    if (!request.contains("messages") || !request.at("messages").is_array()) {
      throw std::runtime_error("field 'messages' must be an array");
    }
    common_chat_templates_inputs inputs;
    inputs.messages = common_chat_msgs_parse_oaicompat(request.at("messages"));
    int32_t reasoning_budget = kDefaultReasoningBudget;
    if (request.contains("reasoning_budget") &&
        request.at("reasoning_budget").is_number_integer()) {
      reasoning_budget =
          static_cast<int32_t>(request.at("reasoning_budget").get<int64_t>());
      if (reasoning_budget < 0)
        throw std::runtime_error("reasoning_budget must be non-negative");
    }
    const bool enable_thinking = reasoning_budget > 0;
    inputs.enable_thinking = enable_thinking;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    inputs.chat_template_kwargs["enable_thinking"] =
        enable_thinking ? "true" : "false";
    inputs.add_generation_prompt =
        !request.contains("add_generation_prompt") ||
        !request.at("add_generation_prompt").is_boolean() ||
        request.at("add_generation_prompt").get<bool>();
    if (request.contains("tools")) {
      inputs.tools = common_chat_tools_parse_oaicompat(request.at("tools"));
    }
    const common_json caps = common_chat_templates_get_caps(templates);
    inputs.parallel_tool_calls =
        caps.contains("supports_parallel_tool_calls") &&
        caps.at("supports_parallel_tool_calls").is_boolean() &&
        caps.at("supports_parallel_tool_calls").get<bool>();
    if (request.contains("parallel_tool_calls")) {
      if (!request.at("parallel_tool_calls").is_boolean())
        throw std::runtime_error("parallel_tool_calls must be boolean");
      inputs.parallel_tool_calls =
          request.at("parallel_tool_calls").get<bool>();
    }
    if (request.contains("tool_choice")) {
      const auto &choice = request.at("tool_choice");
      if (choice.is_string()) {
        inputs.tool_choice =
            common_chat_tool_choice_parse_oaicompat(choice.get<std::string>());
      } else if (choice.is_object() && choice.contains("type") &&
                 choice.at("type").is_string()) {
        const std::string type = choice.at("type").get<std::string>();
        if (type == "auto" || type == "none" || type == "required") {
          inputs.tool_choice = common_chat_tool_choice_parse_oaicompat(type);
        } else {
          throw std::runtime_error("named tool_choice is unsupported by the "
                                   "pinned llama.cpp common-chat API");
        }
      } else {
        throw std::runtime_error("tool_choice must be auto, none, required, or "
                                 "an equivalent object");
      }
    }
    if (request.contains("response_format")) {
      const auto &format = request.at("response_format");
      if (!format.is_object() || !format.contains("type") ||
          !format.at("type").is_string()) {
        throw std::runtime_error(
            "response_format must be a JSON object with a type");
      }
      const std::string type = format.at("type").get<std::string>();
      if (type == "json_object") {
        common_json schema = format.contains("schema") ? format.at("schema")
                                                       : common_json::object();
        if (schema.is_object() && schema.empty())
          schema["type"] = "object";
        inputs.json_schema = schema.dump();
      } else if (type == "json_schema") {
        const common_json *schema = nullptr;
        if (format.contains("json_schema") &&
            format.at("json_schema").is_object() &&
            format.at("json_schema").contains("schema")) {
          schema = &format.at("json_schema").at("schema");
        } else if (format.contains("schema")) {
          schema = &format.at("schema");
        }
        if (schema == nullptr || !schema->is_object()) {
          throw std::runtime_error(
              "json_schema response_format requires a schema object");
        }
        inputs.json_schema = schema->dump();
      } else {
        throw std::runtime_error(
            "response_format type must be json_object or json_schema");
      }
    }
    if (request.contains("return_tokens") &&
        !request.at("return_tokens").is_boolean()) {
      throw std::runtime_error("return_tokens must be boolean");
    }
    if (request.contains("preserve_state") &&
        !request.at("preserve_state").is_boolean()) {
      throw std::runtime_error("preserve_state must be boolean");
    }
    if (request.contains("prewarm_grammar") &&
        !request.at("prewarm_grammar").is_boolean()) {
      throw std::runtime_error("prewarm_grammar must be boolean");
    }
    const bool return_tokens = request.contains("return_tokens") &&
                               request.at("return_tokens").get<bool>();
    const bool preserve_state = request.contains("preserve_state") &&
                                request.at("preserve_state").get<bool>();
    const bool prewarm_grammar = request.contains("prewarm_grammar") &&
                                 request.at("prewarm_grammar").get<bool>();
    common_chat_params rendered =
        common_chat_templates_apply(templates, inputs);
    const bool wants_grammar_prefill =
        !inputs.json_schema.empty() ||
        (!inputs.tools.empty() &&
         inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE);
    bool grammar_prewarmed = false;
    bool grammar_was_cached = false;
    if (prewarm_grammar && !rendered.grammar.empty()) {
      const std::string prefill_prompt =
          (!rendered.grammar_lazy && wants_grammar_prefill &&
           !rendered.generation_prompt.empty())
              ? rendered.generation_prompt
              : std::string();
      grammar_was_cached = prewarm_grammar_cache(
          vocab, rendered.grammar, rendered.grammar_lazy,
          rendered.grammar_triggers, prefill_prompt, grammar_cache);
      grammar_prewarmed = true;
    }
    if (preserve_state) {
      common_json res = common_json::object(
          {{"prompt", rendered.prompt.str()}, {"state_preserved", true}});
      if (return_tokens) {
        res["tokens"] =
            token_ids_json(tokenize_chat_prompt(vocab, rendered.prompt));
      }
      if (grammar_prewarmed) {
        res["grammar_prewarmed"] = true;
        res["grammar_cached"] = grammar_was_cached;
      }
      return res;
    }
    parser_state.format = rendered.format;
    parser_state.generation_prompt =
        common_chat_input_tokenize(vocab, rendered.generation_prompt);
    parser_state.parser = std::move(rendered.parser);
    grammar_state = std::move(rendered.grammar);
    grammar_lazy_state = rendered.grammar_lazy;
    grammar_triggers_state = std::move(rendered.grammar_triggers);
    generation_prompt_state = std::move(rendered.generation_prompt);
    grammar_prefill_state = wants_grammar_prefill;
    prompt_state = std::move(rendered.prompt);
    has_parser_state = true;
    sampler_state.reset_request();
    common_json res = common_json::object({{"prompt", prompt_state.str()}});
    if (return_tokens) {
      res["tokens"] =
          token_ids_json(tokenize_chat_prompt(vocab, prompt_state));
    }
    if (grammar_prewarmed) {
      res["grammar_prewarmed"] = true;
      res["grammar_cached"] = grammar_was_cached;
    }
    return res;
  }
  if (op == "prewarm-grammar") {
    std::string grammar_str;
    bool grammar_lazy = false;
    std::vector<common_grammar_trigger> triggers;
    std::string prefill_prompt;
    if (request.contains("grammar")) {
      grammar_str = string_field(request, "grammar");
      if (request.contains("grammar_lazy")) {
        if (!request.at("grammar_lazy").is_boolean()) {
          throw std::runtime_error("grammar_lazy must be boolean");
        }
        grammar_lazy = request.at("grammar_lazy").get<bool>();
      }
      if (request.contains("grammar_triggers")) {
        triggers = parse_grammar_triggers_json(request.at("grammar_triggers"));
      }
      if (request.contains("grammar_prefill")) {
        prefill_prompt = string_field(request, "grammar_prefill");
      }
    } else {
      grammar_str = grammar_state;
      grammar_lazy = grammar_lazy_state;
      triggers = grammar_triggers_state;
      if (!grammar_lazy_state && grammar_prefill_state &&
          !generation_prompt_state.empty()) {
        prefill_prompt = generation_prompt_state;
      }
    }
    const bool cached = prewarm_grammar_cache(
        vocab, grammar_str, grammar_lazy, triggers, prefill_prompt,
        grammar_cache);
    return common_json::object({{"ok", true}, {"cached", cached}});
  }
  if (op == "prompt-tokens") {
    if (!has_parser_state) {
      throw std::runtime_error(
          "apply-template must be called before prompt-tokens");
    }
    return common_json::object(
        {{"tokens", token_ids_json(tokenize_chat_prompt(vocab, prompt_state))}});
  }
  if (op == "parse-chat") {
    if (!has_parser_state) {
      throw std::runtime_error(
          "apply-template must be called before parse-chat");
    }
    common_chat_input input;
    if (request.contains("tokens")) {
      if (!request.at("tokens").is_array())
        throw std::runtime_error("tokens must be an array");
      const auto &values = request.at("tokens");
      if (values.size() >
          static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        throw std::runtime_error("too many token IDs");
      for (size_t i = 0; i < values.size(); ++i) {
        if (!values.at(i).is_number_integer())
          throw std::runtime_error("token IDs must be integers");
        const int64_t id = values.at(i).get<int64_t>();
        if (id < 0 || id >= llama_vocab_n_tokens(vocab))
          throw std::runtime_error("token ID is outside the model vocabulary");
        const auto token = static_cast<llama_token>(id);
        input.append(common_token_to_piece(vocab, token, true), token);
      }
    } else {
      const std::string content = string_field(request, "content");
      input = common_chat_input_tokenize(vocab, content);
    }
    if (request.contains("partial") && !request.at("partial").is_boolean())
      throw std::runtime_error("partial must be a boolean");
    const bool partial = request.contains("partial") &&
                         request.at("partial").get<bool>();
    const common_chat_msg parsed =
        common_chat_parse(input, partial, parser_state);
    return common_json::object({{"message", parsed.to_json_oaicompat()}});
  }
  if (op == "write-shortlist") {
    const std::string logits_path = string_field(request, "logits_path");
    const uint32_t count = write_shortlist_to_file(
        logits_path, ascii_shortlist_ids, safe_think_bitmap.bits,
        sampler_state);
    return common_json::object({{"ok", true}, {"count", count}});
  }
  if (op == "init-sampler") {
    sampler_state.reset_request();
    const std::string logits_path = string_field(request, "logits_path");
    if (!request.contains("temperature") ||
        !request.at("temperature").is_number()) {
      throw std::runtime_error("temperature must be a number");
    }
    for (const char *key :
         {"top_p", "top_k", "seed", "presence_penalty", "frequency_penalty"}) {
      if (request.contains(key) && !request.at(key).is_number()) {
        throw std::runtime_error(std::string(key) + " must be numeric");
      }
    }
    if (request.contains("top_k") && !request.at("top_k").is_number_integer()) {
      throw std::runtime_error("top_k must be an integer");
    }
    if (request.contains("seed") && !request.at("seed").is_number_integer()) {
      throw std::runtime_error("seed must be an integer");
    }
    const float temperature =
        static_cast<float>(request.at("temperature").get<double>());
    const float top_p =
        request.contains("top_p") && request.at("top_p").is_number()
            ? static_cast<float>(request.at("top_p").get<double>())
            : 1.0f;
    const int32_t top_k =
        request.contains("top_k") && request.at("top_k").is_number_integer()
            ? static_cast<int32_t>(request.at("top_k").get<int64_t>())
            : (temperature > 0.0f ? 40 : 1);
    const float presence_penalty =
        request.contains("presence_penalty") &&
                request.at("presence_penalty").is_number()
            ? static_cast<float>(request.at("presence_penalty").get<double>())
            : 0.0f;
    const float frequency_penalty =
        request.contains("frequency_penalty") &&
                request.at("frequency_penalty").is_number()
            ? static_cast<float>(request.at("frequency_penalty").get<double>())
            : 0.0f;
    const int64_t seed_value = request.contains("seed")
                                   ? request.at("seed").get<int64_t>()
                                   : LLAMA_DEFAULT_SEED;
    if (seed_value < 0 || static_cast<uint64_t>(seed_value) >
                              std::numeric_limits<uint32_t>::max()) {
      throw std::runtime_error("seed must be an unsigned 32-bit integer");
    }
    const uint32_t seed = static_cast<uint32_t>(seed_value);
    if (!std::isfinite(temperature) || temperature < 0.0f ||
        !std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f ||
        !std::isfinite(presence_penalty) || !std::isfinite(frequency_penalty) ||
        top_k < 1 || top_k > llama_vocab_n_tokens(vocab)) {
      throw std::runtime_error("sampler values are outside supported ranges");
    }
    for (const auto &item : request.items()) {
      const auto &key = item.key();
      if (key != "op" && key != "logits_path" && key != "temperature" &&
          key != "top_p" && key != "top_k" && key != "seed" &&
          key != "presence_penalty" && key != "frequency_penalty" &&
          key != "reasoning_budget" && key != "draft_hints") {
        if (key == "prompt_tokens")
          continue;
        throw std::runtime_error("unsupported sampler option: " + key);
      }
    }
    if (request.contains("draft_hints") &&
        !request.at("draft_hints").is_array()) {
      throw std::runtime_error("draft_hints must be an array");
    }
    if ((presence_penalty != 0.0f || frequency_penalty != 0.0f) &&
        (!request.contains("prompt_tokens") ||
         !request.at("prompt_tokens").is_array())) {
      throw std::runtime_error(
          "prompt_tokens array is required when penalties are enabled");
    }
    const bool reuse_mapping =
        sampler_state.sampler_mapping != nullptr &&
        sampler_state.logits_fd >= 0 &&
        sampler_state.mapped_logits_path == logits_path;
    if (!reuse_mapping) {
      sampler_state.reset_mapping();
      sampler_state.logits_fd =
          open(logits_path.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
      if (sampler_state.logits_fd < 0)
        throw std::runtime_error("cannot open shared logits file");
      struct stat st {};
      const size_t logits_bytes =
          static_cast<size_t>(llama_vocab_n_tokens(vocab)) * sizeof(float);
      if (fstat(sampler_state.logits_fd, &st) != 0 || !S_ISREG(st.st_mode) ||
          st.st_size <
              kSampledTokenOffset + static_cast<off_t>(sizeof(uint32_t)) ||
          st.st_size < kLogitsOffset + static_cast<off_t>(logits_bytes)) {
        sampler_state.reset();
        throw std::runtime_error(
            "shared logits file has an invalid size or type");
      }
      const size_t map_len =
          st.st_size >= kSampledTokenOffset +
                            static_cast<off_t>(kThinkBitmapOffset +
                                               kThinkBitmapBytes)
              ? kSamplerMapBytes
              : (st.st_size >= kSampledTokenOffset + 65536
                     ? kSamplerShortlistMapBytes
                     : kSamplerMinMapBytes);
      sampler_state.sampler_mapping = mmap(
          nullptr, map_len, PROT_READ | PROT_WRITE, MAP_SHARED,
          sampler_state.logits_fd, kLogitsOffset);
      if (sampler_state.sampler_mapping == MAP_FAILED) {
        sampler_state.sampler_mapping = nullptr;
        sampler_state.reset();
        throw std::runtime_error("cannot map shared sampler region");
      }
      sampler_state.sampler_map_bytes = map_len;
      sampler_state.mapped_logits_path = logits_path;
      auto *map_bytes = static_cast<uint8_t *>(sampler_state.sampler_mapping);
      sampler_state.logits_map = reinterpret_cast<const float *>(map_bytes);
      sampler_state.sampled_token = reinterpret_cast<uint32_t *>(
          map_bytes + (kSampledTokenOffset - kLogitsOffset));
      sampler_state.guest_argmax = sampler_state.sampled_token + 1;
      sampler_state.guest_argmax_magic = sampler_state.sampled_token + 2;
      sampler_state.spec_cap = sampler_state.sampled_token + 3;
      sampler_state.spec_count = sampler_state.sampled_token + 4;
      sampler_state.spec_nan_mask_lo =
          sampler_state.sampled_token + kSpecNanMaskLoWords;
      sampler_state.spec_nan_mask_hi =
          sampler_state.sampled_token + kSpecNanMaskHiWords;
      sampler_state.reasoning_tokens_shm =
          sampler_state.sampled_token + kReasoningTokensWords;
      sampler_state.think_bypass_flag =
          sampler_state.sampled_token + kThinkBypassWords;
      sampler_state.grammar_forced_mask_lo =
          sampler_state.sampled_token + kGrammarForcedMaskLoWords;
      sampler_state.grammar_forced_mask_hi =
          sampler_state.sampled_token + kGrammarForcedMaskHiWords;
      sampler_state.spec_argmax =
          sampler_state.sampled_token + kSpecArgmaxWords;
      sampler_state.spec_draft = sampler_state.sampled_token + kSpecDraftWords;
      sampler_state.grammar_draft_count =
          sampler_state.sampled_token + kGrammarDraftCountWords;
      sampler_state.grammar_draft =
          sampler_state.sampled_token + kGrammarDraftWords;
      sampler_state.grammar_subset_count =
          sampler_state.sampled_token + kGrammarSubsetCountWords;
      sampler_state.grammar_subset_ids =
          sampler_state.sampled_token + kGrammarSubsetIdsWords;
    }
    if (!grammar_state.empty()) {
      const std::string prefill_prompt =
          (!grammar_lazy_state && grammar_prefill_state &&
           !generation_prompt_state.empty())
              ? generation_prompt_state
              : std::string();
      GrammarCacheKey cache_key{
          grammar_state,
          grammar_lazy_state,
          serialize_grammar_triggers(grammar_lazy_state,
                                     grammar_triggers_state),
          prefill_prompt,
      };
      sampler_state.grammar = grammar_cache.acquire_clone(
          cache_key, sampler_state.grammar_meta,
          sampler_state.grammar_utf8_state);
      if (sampler_state.grammar == nullptr) {
        try {
          sampler_state.grammar = compile_grammar_sampler(
              vocab, grammar_state, grammar_lazy_state, grammar_triggers_state,
              prefill_prompt, sampler_state.grammar_meta,
              sampler_state.grammar_utf8_state);
        } catch (...) {
          sampler_state.reset_request();
          throw;
        }
        grammar_cache.insert(std::move(cache_key), sampler_state.grammar,
                             sampler_state.grammar_meta,
                             sampler_state.grammar_utf8_state);
      }
    }
    auto chain_params = llama_sampler_chain_default_params();
    sampler_state.chain = llama_sampler_chain_init(chain_params);
    if (presence_penalty != 0.0f || frequency_penalty != 0.0f) {
      llama_sampler_chain_add(
          sampler_state.chain,
          llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), 64, 1.0f,
                                       frequency_penalty, presence_penalty));
    }
    if (temperature == 0.0f || top_k == 1) {
      llama_sampler_chain_add(sampler_state.chain, llama_sampler_init_greedy());
    } else {
      llama_sampler_chain_add(sampler_state.chain,
                              llama_sampler_init_top_k(top_k));
      if (top_p < 1.0f)
        llama_sampler_chain_add(sampler_state.chain,
                                llama_sampler_init_top_p(top_p, 1));
      llama_sampler_chain_add(sampler_state.chain,
                              llama_sampler_init_temp(temperature));
      llama_sampler_chain_add(sampler_state.chain,
                              llama_sampler_init_dist(seed));
    }
    if (presence_penalty != 0.0f || frequency_penalty != 0.0f) {
      const auto &prompt_tokens = request.at("prompt_tokens");
      for (size_t i = 0; i < prompt_tokens.size(); ++i) {
        if (!prompt_tokens.at(i).is_number_integer()) {
          sampler_state.reset_request();
          throw std::runtime_error("prompt token IDs must be integers");
        }
        const int64_t id = prompt_tokens.at(i).get<int64_t>();
        if (id < 0 || id >= llama_vocab_n_tokens(vocab)) {
          sampler_state.reset_request();
          throw std::runtime_error(
              "prompt token ID is outside the model vocabulary");
        }
        llama_sampler_accept(sampler_state.chain, static_cast<llama_token>(id));
      }
    }
    write_shortlist_to_file(logits_path, ascii_shortlist_ids,
                            safe_think_bitmap.bits, sampler_state);
    sampler_state.is_pure_greedy =
        (temperature == 0.0f || top_k == 1) &&
        presence_penalty == 0.0f && frequency_penalty == 0.0f;
    __atomic_store_n(sampler_state.spec_cap,
                     sampler_state.is_pure_greedy ? 1u : 0u, __ATOMIC_RELEASE);
    __atomic_store_n(sampler_state.grammar_forced_mask_lo, 0u,
                     __ATOMIC_RELAXED);
    __atomic_store_n(sampler_state.grammar_forced_mask_hi, 0u,
                     __ATOMIC_RELAXED);
    __atomic_store_n(sampler_state.grammar_subset_count, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(sampler_state.grammar_draft_count, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(sampler_state.reasoning_tokens_shm, 0u, __ATOMIC_RELAXED);
    const auto end_think_seq = tokenize(vocab, "</think>", false, true);
    const llama_token end_think_tok =
        end_think_seq.empty() ? LLAMA_TOKEN_NULL : end_think_seq.front();
    const bool prompt_opens_think =
        !generation_prompt_state.empty() &&
        generation_prompt_state.find("<think>") != std::string::npos &&
        generation_prompt_state.find("</think>") == std::string::npos;
    if (request.contains("reasoning_budget") &&
        request.at("reasoning_budget").is_number_integer()) {
      sampler_state.reasoning_budget =
          static_cast<int32_t>(request.at("reasoning_budget").get<int64_t>());
    } else if (prompt_opens_think) {
      sampler_state.reasoning_budget = kDefaultReasoningBudget;
    }
    if (prompt_opens_think && end_think_tok != LLAMA_TOKEN_NULL) {
      sampler_state.in_thinking = true;
      sampler_state.end_think_token = end_think_tok;
    }
    bool think_bypass_ok =
        sampler_state.is_pure_greedy && sampler_state.in_thinking &&
        sampler_state.reasoning_budget > 0 &&
        sampler_state.end_think_token != LLAMA_TOKEN_NULL &&
        sampler_state.grammar != nullptr && !grammar_lazy_state &&
        grammar_prefill_state && !generation_prompt_state.empty() &&
        generation_prompt_state.find("<think>") != std::string::npos &&
        sampler_state.sampler_map_bytes >= kSamplerMapBytes &&
        safe_think_bitmap.probe_letter != LLAMA_TOKEN_NULL &&
        safe_think_bitmap.probe_space != LLAMA_TOKEN_NULL;
    if (think_bypass_ok) {
      think_bypass_ok =
          grammar_allows_token(sampler_state, safe_think_bitmap.probe_letter) &&
          grammar_allows_token(sampler_state, safe_think_bitmap.probe_space);
    }
    sampler_state.think_bypass_active = think_bypass_ok;
    publish_think_bypass_flag(sampler_state);
    if (request.contains("draft_hints") &&
        request.at("draft_hints").is_array()) {
      const int32_t nv = llama_vocab_n_tokens(vocab);
      for (const auto &seq_json : request.at("draft_hints")) {
        if (!seq_json.is_array())
          continue;
        std::vector<uint32_t> seq;
        seq.reserve(seq_json.size());
        for (const auto &item : seq_json) {
          if (!item.is_number_integer())
            continue;
          const int64_t tid = item.get<int64_t>();
          if (tid >= 0 && tid < nv)
            seq.push_back(static_cast<uint32_t>(tid));
        }
        if (seq.size() >= 3u)
          sampler_state.grammar_hints.push_back(std::move(seq));
      }
      if (!sampler_state.grammar_hints.empty()) {
        std::vector<llama_token> uniq;
        for (const auto &seq : sampler_state.grammar_hints) {
          for (uint32_t tid : seq)
            uniq.push_back(static_cast<llama_token>(tid));
        }
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        auto structural_tier = [&](llama_token tok) -> int {
          if (is_json_structural_token(vocab, tok)) {
            return 0;
          }
          const char *txt = llama_vocab_get_text(vocab, tok);
          const size_t tlen = txt != nullptr ? std::strlen(txt) : 0u;
          const bool is_tag_tok =
              tlen >= 3u && txt[0] == '<' && txt[tlen - 1u] == '>';
          if (llama_vocab_is_control(vocab, tok) ||
              llama_vocab_is_eog(vocab, tok) ||
              (llama_vocab_get_attr(vocab, tok) &
               LLAMA_TOKEN_ATTR_USER_DEFINED) != 0 ||
              is_tag_tok || tok == end_think_tok ||
              tok == sampler_state.end_think_token) {
            return 1;
          }
          return 2;
        };
        std::stable_sort(uniq.begin(), uniq.end(),
                         [&](llama_token a, llama_token b) {
                           return structural_tier(a) < structural_tier(b);
                         });
        if (uniq.size() > 128u)
          uniq.resize(128u);
        sampler_state.structural_vocab = std::move(uniq);
      }
    }
    if (reinterpret_cast<uintptr_t>(sampler_state.sampled_token) %
            alignof(uint32_t) !=
        0 ||
        !__atomic_is_lock_free(sizeof(uint32_t), sampler_state.sampled_token)) {
      sampler_state.reset();
      throw std::runtime_error(
          "sampled-token rendezvous does not support aligned atomic stores");
    }
    return common_json::object({{"ready", true}});
  }
  if (op == "sample") {
    const uint32_t token = sample_once(vocab, vocab_grammar_index,
                                       sampler_state, safe_think_bitmap.bits);
    return common_json::object({{"token", token}});
  }
  if (op == "sample-spec") {
    std::vector<uint32_t> accepted;
    sample_spec_once(vocab, vocab_grammar_index, sampler_state,
                     safe_think_bitmap.bits, accepted);
    common_json tokens_json = common_json::array();
    for (const uint32_t tok : accepted) {
      tokens_json.push_back(common_json(tok));
    }
    return common_json::object({{"tokens", std::move(tokens_json)}});
  }
  (void)model;
  throw std::runtime_error("unsupported operation");
}

bool set_fd_cloexec_nonblock(int fd, bool nonblock) {
  const int fd_flags = fcntl(fd, F_GETFD);
  if (fd_flags < 0 || fcntl(fd, F_SETFD, fd_flags | FD_CLOEXEC) < 0)
    return false;
  if (nonblock) {
    const int status_flags = fcntl(fd, F_GETFL);
    if (status_flags < 0 || fcntl(fd, F_SETFL, status_flags | O_NONBLOCK) < 0)
      return false;
  }
  return true;
}

bool write_ipc_byte(int fd, char value) {
  for (;;) {
    const ssize_t n = write(fd, &value, 1);
    if (n == 1)
      return true;
    if (n == 0)
      return false;
    if (errno == EINTR)
      continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      struct pollfd pfd {};
      pfd.fd = fd;
      pfd.events = POLLOUT;
      const int prc = poll(&pfd, 1, 5000);
      if (prc > 0 && (pfd.revents & POLLOUT) != 0)
        continue;
      if (prc < 0 && errno == EINTR)
        continue;
    }
    return false;
  }
}

bool write_ipc_bytes(int fd, const char *data, size_t len) {
  size_t written = 0;
  while (written < len) {
    const ssize_t n = write(fd, data + written, len - written);
    if (n > 0) {
      written += static_cast<size_t>(n);
      continue;
    }
    if (n == 0)
      return false;
    if (errno == EINTR)
      continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      struct pollfd pfd {};
      pfd.fd = fd;
      pfd.events = POLLOUT;
      const int prc = poll(&pfd, 1, 5000);
      if (prc > 0 && (pfd.revents & POLLOUT) != 0)
        continue;
      if (prc < 0 && errno == EINTR)
        continue;
    }
    return false;
  }
  return true;
}

volatile sig_atomic_t g_control_shutdown = 0;

void on_control_shutdown_signal(int /*sig*/) { g_control_shutdown = 1; }

struct SamplerIpcServer {
  std::string path;
  int listen_fd = -1;
  int client_fd = -1;
  bool bound = false;

  ~SamplerIpcServer() { close_all(); }

  void close_client() {
    if (client_fd >= 0) {
      close(client_fd);
      client_fd = -1;
    }
  }

  void close_all() {
    close_client();
    if (listen_fd >= 0) {
      close(listen_fd);
      listen_fd = -1;
    }
    if (bound && !path.empty()) {
      unlink(path.c_str());
      bound = false;
    }
  }

  bool open_listening(const std::string &sock_path) {
    struct sockaddr_un addr {};
    if (sock_path.empty() || sock_path.size() >= sizeof(addr.sun_path)) {
      std::cerr << "invalid --sampler-ipc-sock path: " << sock_path << '\n';
      return false;
    }
    path = sock_path;
    listen_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (listen_fd < 0) {
      std::cerr << "failed to create sampler IPC socket: "
                << std::strerror(errno) << '\n';
      return false;
    }
    if (!set_fd_cloexec_nonblock(listen_fd, true)) {
      std::cerr << "failed to configure sampler IPC socket: "
                << std::strerror(errno) << '\n';
      close_all();
      return false;
    }
    if (unlink(path.c_str()) < 0 && errno != ENOENT) {
      std::cerr << "failed to remove stale sampler IPC socket " << path << ": "
                << std::strerror(errno) << '\n';
      close_all();
      return false;
    }
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
    if (bind(listen_fd, reinterpret_cast<struct sockaddr *>(&addr),
             sizeof(addr)) < 0) {
      std::cerr << "failed to bind sampler IPC socket " << path << ": "
                << std::strerror(errno) << '\n';
      close_all();
      return false;
    }
    bound = true;
    if (chmod(path.c_str(), 0600) < 0) {
      std::cerr << "failed to chmod sampler IPC socket " << path << ": "
                << std::strerror(errno) << '\n';
      close_all();
      return false;
    }
    if (listen(listen_fd, 4) < 0) {
      std::cerr << "failed to listen on sampler IPC socket " << path << ": "
                << std::strerror(errno) << '\n';
      close_all();
      return false;
    }
    return true;
  }
};

struct VocabCacheFingerprint {
  uint64_t file_size = 0;
  int64_t mtime_sec = 0;
  uint64_t head_fnv1a = 0;
  uint32_t n_vocab = 0;
  bool valid = false;
};

constexpr char kVocabCacheMagic[8] = {'A', 'T', 'V', 'C', '0', '0', '0', '1'};
constexpr uint32_t kVocabCacheVersion = 1u;

uint64_t fnv1a_64_update(uint64_t h, const uint8_t *data, size_t len) {
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<uint64_t>(data[i]);
    h *= 1099511628211ull;
  }
  return h;
}

VocabCacheFingerprint compute_model_vocab_fingerprint(
    const std::string &model_path, const llama_vocab *vocab) {
  VocabCacheFingerprint fp;
  struct stat st{};
  if (::stat(model_path.c_str(), &st) != 0 || st.st_size < 0) {
    return fp;
  }
  const int fd = ::open(model_path.c_str(), O_RDONLY);
  if (fd < 0) {
    return fp;
  }
  uint8_t buf[65536];
  size_t total_read = 0;
  uint64_t h = 14695981039346656037ull;
  while (total_read < sizeof(buf)) {
    const ssize_t n = ::read(fd, buf, sizeof(buf) - total_read);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      ::close(fd);
      return fp;
    }
    if (n == 0) {
      break;
    }
    h = fnv1a_64_update(h, buf, static_cast<size_t>(n));
    total_read += static_cast<size_t>(n);
  }
  ::close(fd);
  fp.file_size = static_cast<uint64_t>(st.st_size);
  fp.mtime_sec = static_cast<int64_t>(st.st_mtime);
  fp.head_fnv1a = h;
  const int32_t nv = llama_vocab_n_tokens(vocab);
  fp.n_vocab = nv > 0 ? static_cast<uint32_t>(nv) : 0u;
  fp.valid = fp.n_vocab > 0u;
  return fp;
}

void vocab_cache_append_bytes(std::vector<uint8_t> &out, const void *src,
                              size_t len) {
  if (len == 0u) {
    return;
  }
  const auto *p = static_cast<const uint8_t *>(src);
  out.insert(out.end(), p, p + len);
}

template <typename T>
void vocab_cache_append_pod(std::vector<uint8_t> &out, const T &val) {
  vocab_cache_append_bytes(out, &val, sizeof(T));
}

template <typename T>
void vocab_cache_append_vec(std::vector<uint8_t> &out,
                            const std::vector<T> &vec) {
  const uint32_t cnt = static_cast<uint32_t>(vec.size());
  vocab_cache_append_pod(out, cnt);
  if (cnt > 0u) {
    vocab_cache_append_bytes(out, vec.data(),
                             static_cast<size_t>(cnt) * sizeof(T));
  }
}

struct VocabCacheReader {
  const uint8_t *data = nullptr;
  size_t size = 0;
  size_t pos = 0;

  bool read_bytes(void *dst, size_t len) {
    if (len > size - pos) {
      return false;
    }
    if (len > 0u) {
      std::memcpy(dst, data + pos, len);
      pos += len;
    }
    return true;
  }

  template <typename T> bool read_pod(T &val) {
    return read_bytes(&val, sizeof(T));
  }

  template <typename T> bool read_vec(std::vector<T> &vec, size_t max_elems) {
    uint32_t cnt = 0;
    if (!read_pod(cnt) || cnt > max_elems) {
      return false;
    }
    const size_t bytes = static_cast<size_t>(cnt) * sizeof(T);
    if (bytes > size - pos) {
      return false;
    }
    vec.resize(cnt);
    if (bytes > 0u) {
      std::memcpy(vec.data(), data + pos, bytes);
      pos += bytes;
    }
    return true;
  }
};

struct VocabCacheHeader {
  char magic[8];
  uint32_t version;
  uint32_t n_vocab;
  uint64_t file_size;
  int64_t mtime_sec;
  uint64_t head_fnv1a;
  uint64_t payload_fnv1a;
};

static_assert(sizeof(VocabCacheHeader) == 48u,
              "VocabCacheHeader must be 48 bytes");

bool load_vocab_cache(const std::string &cache_path,
                      const VocabCacheFingerprint &fp,
                      common_json &model_info_out,
                      std::vector<uint32_t> &shortlist_out,
                      SafeThinkBitmap &think_out,
                      VocabGrammarIndex &grammar_out) {
  if (!fp.valid || cache_path.empty()) {
    return false;
  }
  const int fd = ::open(cache_path.c_str(), O_RDONLY);
  if (fd < 0) {
    return false;
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 ||
      st.st_size < static_cast<off_t>(sizeof(VocabCacheHeader)) ||
      st.st_size > 64 * 1024 * 1024) {
    ::close(fd);
    return false;
  }
  std::vector<uint8_t> buf(static_cast<size_t>(st.st_size));
  size_t off = 0;
  while (off < buf.size()) {
    const ssize_t n = ::read(fd, buf.data() + off, buf.size() - off);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      ::close(fd);
      return false;
    }
    if (n == 0) {
      ::close(fd);
      return false;
    }
    off += static_cast<size_t>(n);
  }
  ::close(fd);

  VocabCacheHeader hdr{};
  std::memcpy(&hdr, buf.data(), sizeof(hdr));
  if (std::memcmp(hdr.magic, kVocabCacheMagic, sizeof(kVocabCacheMagic)) != 0 ||
      hdr.version != kVocabCacheVersion || hdr.n_vocab != fp.n_vocab ||
      hdr.file_size != fp.file_size || hdr.mtime_sec != fp.mtime_sec ||
      hdr.head_fnv1a != fp.head_fnv1a) {
    return false;
  }
  const uint8_t *payload = buf.data() + sizeof(hdr);
  const size_t payload_len = buf.size() - sizeof(hdr);
  const uint64_t actual_hash =
      fnv1a_64_update(14695981039346656037ull, payload, payload_len);
  if (actual_hash != hdr.payload_fnv1a) {
    return false;
  }

  VocabCacheReader r{payload, payload_len, 0u};
  uint32_t info_len = 0;
  if (!r.read_pod(info_len) || info_len == 0u ||
      info_len > 4u * 1024u * 1024u) {
    return false;
  }
  std::string info_str(info_len, '\0');
  if (!r.read_bytes(info_str.data(), info_len)) {
    return false;
  }
  common_json parsed_info;
  try {
    parsed_info = common_json::parse(info_str);
  } catch (...) {
    return false;
  }

  std::vector<uint32_t> parsed_shortlist;
  if (!r.read_vec(parsed_shortlist, kMaxShortlistIds)) {
    return false;
  }

  SafeThinkBitmap parsed_think;
  int32_t probe_letter = LLAMA_TOKEN_NULL;
  int32_t probe_space = LLAMA_TOKEN_NULL;
  if (!r.read_pod(probe_letter) || !r.read_pod(probe_space) ||
      !r.read_vec(parsed_think.bits, kThinkBitmapBytes)) {
    return false;
  }
  parsed_think.probe_letter = static_cast<llama_token>(probe_letter);
  parsed_think.probe_space = static_cast<llama_token>(probe_space);

  VocabGrammarIndex parsed_grammar;
  uint8_t valid_u8 = 0;
  uint8_t non_ascii_u8 = 0;
  if (!r.read_pod(valid_u8) || !r.read_pod(non_ascii_u8) ||
      !r.read_bytes(parsed_grammar.ascii_probe,
                    sizeof(parsed_grammar.ascii_probe)) ||
      !r.read_pod(parsed_grammar.non_ascii_probe_a) ||
      !r.read_pod(parsed_grammar.non_ascii_probe_b)) {
    return false;
  }
  parsed_grammar.valid = (valid_u8 != 0u);
  parsed_grammar.has_any_non_ascii_token = (non_ascii_u8 != 0u);
  const size_t max_tok = static_cast<size_t>(fp.n_vocab);
  if (!r.read_vec(parsed_grammar.eog_tokens, max_tok) ||
      !r.read_vec(parsed_grammar.always_test_tokens, max_tok)) {
    return false;
  }
  for (int c = 0; c < 128; ++c) {
    auto &g = parsed_grammar.ascii_groups[c];
    if (!r.read_vec(g.all, max_tok) || !r.read_vec(g.len1, max_tok) ||
        !r.read_vec(g.cp1_non_ascii, max_tok) ||
        !r.read_vec(g.cp1_always, max_tok) ||
        !r.read_vec(g.cp1_ascii_ids, max_tok) ||
        !r.read_bytes(g.cp1_offsets, sizeof(g.cp1_offsets))) {
      return false;
    }
    if (g.cp1_offsets[0] != 0u ||
        g.cp1_offsets[128] != static_cast<uint32_t>(g.cp1_ascii_ids.size())) {
      return false;
    }
    for (int k = 0; k < 128; ++k) {
      if (g.cp1_offsets[k] > g.cp1_offsets[k + 1]) {
        return false;
      }
    }
  }
  if (r.pos != r.size) {
    return false;
  }

  model_info_out = std::move(parsed_info);
  shortlist_out = std::move(parsed_shortlist);
  think_out = std::move(parsed_think);
  grammar_out = std::move(parsed_grammar);
  return true;
}

void save_vocab_cache_atomic(const std::string &cache_path,
                             const VocabCacheFingerprint &fp,
                             const common_json &model_info,
                             const std::vector<uint32_t> &shortlist,
                             const SafeThinkBitmap &think,
                             const VocabGrammarIndex &grammar) {
  if (!fp.valid || cache_path.empty()) {
    return;
  }
  std::vector<uint8_t> payload;
  payload.reserve(4u * 1024u * 1024u);
  const std::string info_str = model_info.dump();
  const uint32_t info_len = static_cast<uint32_t>(info_str.size());
  vocab_cache_append_pod(payload, info_len);
  vocab_cache_append_bytes(payload, info_str.data(), info_str.size());
  vocab_cache_append_vec(payload, shortlist);
  const int32_t probe_letter = static_cast<int32_t>(think.probe_letter);
  const int32_t probe_space = static_cast<int32_t>(think.probe_space);
  vocab_cache_append_pod(payload, probe_letter);
  vocab_cache_append_pod(payload, probe_space);
  vocab_cache_append_vec(payload, think.bits);
  const uint8_t valid_u8 = grammar.valid ? 1u : 0u;
  const uint8_t non_ascii_u8 = grammar.has_any_non_ascii_token ? 1u : 0u;
  vocab_cache_append_pod(payload, valid_u8);
  vocab_cache_append_pod(payload, non_ascii_u8);
  vocab_cache_append_bytes(payload, grammar.ascii_probe,
                           sizeof(grammar.ascii_probe));
  vocab_cache_append_pod(payload, grammar.non_ascii_probe_a);
  vocab_cache_append_pod(payload, grammar.non_ascii_probe_b);
  vocab_cache_append_vec(payload, grammar.eog_tokens);
  vocab_cache_append_vec(payload, grammar.always_test_tokens);
  for (int c = 0; c < 128; ++c) {
    const auto &g = grammar.ascii_groups[c];
    vocab_cache_append_vec(payload, g.all);
    vocab_cache_append_vec(payload, g.len1);
    vocab_cache_append_vec(payload, g.cp1_non_ascii);
    vocab_cache_append_vec(payload, g.cp1_always);
    vocab_cache_append_vec(payload, g.cp1_ascii_ids);
    vocab_cache_append_bytes(payload, g.cp1_offsets, sizeof(g.cp1_offsets));
  }

  VocabCacheHeader hdr{};
  std::memcpy(hdr.magic, kVocabCacheMagic, sizeof(kVocabCacheMagic));
  hdr.version = kVocabCacheVersion;
  hdr.n_vocab = fp.n_vocab;
  hdr.file_size = fp.file_size;
  hdr.mtime_sec = fp.mtime_sec;
  hdr.head_fnv1a = fp.head_fnv1a;
  hdr.payload_fnv1a =
      fnv1a_64_update(14695981039346656037ull, payload.data(), payload.size());

  const std::string tmp_path = cache_path + "." +
                               std::to_string(static_cast<long>(::getpid())) +
                               ".tmp";
  const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (fd < 0) {
    return;
  }
  auto write_exact = [&](const uint8_t *p, size_t len) -> bool {
    size_t written = 0;
    while (written < len) {
      const ssize_t n = ::write(fd, p + written, len - written);
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        return false;
      }
      if (n == 0) {
        return false;
      }
      written += static_cast<size_t>(n);
    }
    return true;
  };
  const bool ok =
      write_exact(reinterpret_cast<const uint8_t *>(&hdr), sizeof(hdr)) &&
      write_exact(payload.data(), payload.size());
  ::close(fd);
  if (!ok || ::rename(tmp_path.c_str(), cache_path.c_str()) != 0) {
    ::unlink(tmp_path.c_str());
  }
}

} // namespace

int main(int argc, char **argv) {
  std::string model_path;
  std::string sampler_ipc_sock;
  std::string control_sock;
  std::string vocab_cache_path;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--model" && i + 1 < argc) {
      model_path = argv[++i];
    } else if (arg == "--sampler-ipc-sock" && i + 1 < argc) {
      sampler_ipc_sock = argv[++i];
    } else if (arg == "--control-sock" && i + 1 < argc) {
      control_sock = argv[++i];
    } else if (arg == "--vocab-cache" && i + 1 < argc) {
      vocab_cache_path = argv[++i];
    } else {
      std::cerr << "usage: aiah-metal-tokenizer --model MODEL.gguf "
                   "[--sampler-ipc-sock PATH] [--control-sock PATH] "
                   "[--vocab-cache PATH]\n";
      return 2;
    }
  }
  if (model_path.empty()) {
    std::cerr << "usage: aiah-metal-tokenizer --model MODEL.gguf "
                 "[--sampler-ipc-sock PATH] [--control-sock PATH] "
                 "[--vocab-cache PATH]\n";
    return 2;
  }

  std::signal(SIGPIPE, SIG_IGN);

  llama_log_set(log_to_stderr, nullptr);
  llama_backend_init();
  auto model_params = llama_model_default_params();
  model_params.vocab_only = true;
  model_params.check_tensors = false;
  llama_model *model =
      llama_model_load_from_file(model_path.c_str(), model_params);
  if (model == nullptr) {
    std::cerr << "failed to load GGUF vocabulary: " << model_path << '\n';
    llama_backend_free();
    return 1;
  }
  const llama_vocab *vocab = llama_model_get_vocab(model);
  common_chat_templates_ptr templates;
  try {
    templates = common_chat_templates_init(model, "");
  } catch (const std::exception &error) {
    std::cerr << "failed to initialize GGUF chat template: " << error.what()
              << '\n';
    llama_model_free(model);
    llama_backend_free();
    return 1;
  }
  common_json model_info;
  std::vector<uint32_t> ascii_shortlist_ids;
  SafeThinkBitmap safe_think_bitmap;
  VocabGrammarIndex vocab_grammar_index;
  try {
    bool cache_hit = false;
    VocabCacheFingerprint cache_fp;
    if (!vocab_cache_path.empty()) {
      cache_fp = compute_model_vocab_fingerprint(model_path, vocab);
      cache_hit = load_vocab_cache(vocab_cache_path, cache_fp, model_info,
                                   ascii_shortlist_ids, safe_think_bitmap,
                                   vocab_grammar_index);
    }
    if (!cache_hit) {
      model_info = build_model_info(model, vocab);
      ascii_shortlist_ids = build_ascii_shortlist(vocab);
      safe_think_bitmap = build_safe_think_bitmap(vocab);
      vocab_grammar_index = build_vocab_grammar_index(vocab);
      if (!vocab_cache_path.empty() && cache_fp.valid) {
        save_vocab_cache_atomic(vocab_cache_path, cache_fp, model_info,
                                ascii_shortlist_ids, safe_think_bitmap,
                                vocab_grammar_index);
      }
    }
  } catch (const std::exception &error) {
    std::cerr << "failed to inspect GGUF metadata: " << error.what() << '\n';
    templates.reset();
    llama_model_free(model);
    llama_backend_free();
    return 1;
  }

  SamplerIpcServer ipc_server;
  if (!sampler_ipc_sock.empty() &&
      !ipc_server.open_listening(sampler_ipc_sock)) {
    templates.reset();
    llama_model_free(model);
    llama_backend_free();
    return 1;
  }

  SamplerIpcServer control_server;
  if (!control_sock.empty() && !control_server.open_listening(control_sock)) {
    ipc_server.close_all();
    templates.reset();
    llama_model_free(model);
    llama_backend_free();
    return 1;
  }

  std::string line;
  common_chat_parser_params parser_state;
  common_chat_prompt prompt_state;
  std::string grammar_state;
  bool grammar_lazy_state = false;
  std::vector<common_grammar_trigger> grammar_triggers_state;
  std::string generation_prompt_state;
  bool grammar_prefill_state = false;
  SamplerState sampler_state;
  GrammarCache grammar_cache;
  bool has_parser_state = false;
  std::vector<uint32_t> spec_out;
  spec_out.reserve(kMaxSpecBatch);

  auto reset_session_state = [&]() {
    parser_state = common_chat_parser_params{};
    prompt_state = common_chat_prompt{};
    grammar_state.clear();
    grammar_lazy_state = false;
    grammar_triggers_state.clear();
    generation_prompt_state.clear();
    grammar_prefill_state = false;
    has_parser_state = false;
    sampler_state.reset();
    ipc_server.close_client();
  };

  auto format_request_response = [&](const std::string &req_line) -> std::string {
    if (req_line.size() > kMaxLineBytes) {
      std::string out =
          common_json::object({{"error", "request exceeds maximum line size"}})
              .dump();
      out.push_back('\n');
      return out;
    }
    try {
      if (req_line == "S") {
        const uint32_t token = sample_once(
            vocab, vocab_grammar_index, sampler_state, safe_think_bitmap.bits);
        return std::to_string(token) + '\n';
      }
      if (req_line == "P") {
        sample_spec_once(vocab, vocab_grammar_index, sampler_state,
                         safe_think_bitmap.bits, spec_out);
        std::string out;
        for (size_t i = 0; i < spec_out.size(); ++i) {
          if (i > 0)
            out.push_back(',');
          out += std::to_string(spec_out[i]);
        }
        out.push_back('\n');
        return out;
      }
      const common_json request = common_json::parse(req_line);
      common_json response =
          handle(request, model, vocab, templates.get(), model_info,
                 ascii_shortlist_ids, safe_think_bitmap, vocab_grammar_index,
                 parser_state, prompt_state, grammar_state, grammar_lazy_state,
                 grammar_triggers_state, generation_prompt_state,
                 grammar_prefill_state, has_parser_state, sampler_state,
                 grammar_cache);
      if (!control_sock.empty() && !sampler_ipc_sock.empty() &&
          request.is_object() && string_field(request, "op") == "ready") {
        response["sampler_ipc_sock"] = sampler_ipc_sock;
      }
      std::string out = response.dump();
      out.push_back('\n');
      return out;
    } catch (const std::exception &error) {
      std::string out =
          common_json::object({{"error", error.what()}}).dump();
      out.push_back('\n');
      return out;
    }
  };

  auto process_stdin_line = [&](const std::string &req_line) {
    const std::string resp = format_request_response(req_line);
    std::cout.write(resp.data(), static_cast<std::streamsize>(resp.size()));
    std::cout.flush();
  };

  auto handle_ipc_client_read = [&]() {
    if (ipc_server.client_fd < 0)
      return;
    char cmd = 0;
    const ssize_t n = read(ipc_server.client_fd, &cmd, 1);
    if (n < 0) {
      if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
        return;
      ipc_server.close_client();
      return;
    }
    if (n == 0) {
      ipc_server.close_client();
      return;
    }
    char reply = 'K';
    try {
      if (cmd == 'S') {
        (void)sample_once(vocab, vocab_grammar_index, sampler_state,
                          safe_think_bitmap.bits);
      } else if (cmd == 'P') {
        sample_spec_once(vocab, vocab_grammar_index, sampler_state,
                         safe_think_bitmap.bits, spec_out);
      } else {
        reply = 'E';
      }
    } catch (const std::exception &error) {
      std::cerr << "sampler-ipc error: " << error.what() << '\n';
      reply = 'E';
    }
    if (!write_ipc_byte(ipc_server.client_fd, reply)) {
      ipc_server.close_client();
    }
  };

  auto service_ipc_client_nonblocking = [&]() {
    while (ipc_server.client_fd >= 0) {
      struct pollfd cpfd {};
      cpfd.fd = ipc_server.client_fd;
      cpfd.events = POLLIN;
      const int rc = poll(&cpfd, 1, 0);
      if (rc <= 0)
        break;
      if ((cpfd.revents & POLLIN) != 0) {
        handle_ipc_client_read();
      } else if ((cpfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) {
        ipc_server.close_client();
      } else {
        break;
      }
    }
  };

  if (control_server.listen_fd >= 0) {
    g_control_shutdown = 0;
    std::signal(SIGTERM, on_control_shutdown_signal);
    std::signal(SIGINT, on_control_shutdown_signal);
    common_json banner = model_info;
    banner["ready"] = true;
    banner["control_sock"] = control_sock;
    if (!sampler_ipc_sock.empty()) {
      banner["sampler_ipc_sock"] = sampler_ipc_sock;
    }
    std::cout << banner.dump() << '\n';
    std::cout.flush();

    std::string ctrl_buf;
    char read_chunk[8192];
    while (!g_control_shutdown) {
      struct pollfd pfds[4] {};
      nfds_t nfds = 0;
      int ipc_client_idx = -1;
      int ipc_listen_idx = -1;
      int ctrl_client_idx = -1;
      int ctrl_listen_idx = -1;

      if (ipc_server.client_fd >= 0) {
        ipc_client_idx = static_cast<int>(nfds);
        pfds[nfds].fd = ipc_server.client_fd;
        pfds[nfds].events = POLLIN;
        ++nfds;
      }
      if (ipc_server.listen_fd >= 0) {
        ipc_listen_idx = static_cast<int>(nfds);
        pfds[nfds].fd = ipc_server.listen_fd;
        pfds[nfds].events = POLLIN;
        ++nfds;
      }
      if (control_server.client_fd >= 0) {
        ctrl_client_idx = static_cast<int>(nfds);
        pfds[nfds].fd = control_server.client_fd;
        pfds[nfds].events = POLLIN;
        ++nfds;
      }
      ctrl_listen_idx = static_cast<int>(nfds);
      pfds[nfds].fd = control_server.listen_fd;
      pfds[nfds].events = POLLIN;
      ++nfds;

      const int rc = poll(pfds, nfds, 1000);
      if (rc < 0) {
        if (errno == EINTR)
          continue;
        break;
      }
      if (rc == 0)
        continue;

      if (ipc_client_idx >= 0 && pfds[ipc_client_idx].revents != 0) {
        if ((pfds[ipc_client_idx].revents & POLLIN) != 0) {
          handle_ipc_client_read();
        } else if ((pfds[ipc_client_idx].revents &
                    (POLLHUP | POLLERR | POLLNVAL)) != 0) {
          ipc_server.close_client();
        }
        continue;
      }

      if (ctrl_listen_idx >= 0 &&
          (pfds[ctrl_listen_idx].revents & POLLIN) != 0) {
        bool accepted_ctrl = false;
        for (;;) {
          const int new_fd = accept(control_server.listen_fd, nullptr, nullptr);
          if (new_fd < 0) {
            if (errno == EINTR)
              continue;
            break;
          }
          if (!set_fd_cloexec_nonblock(new_fd, true)) {
            close(new_fd);
            continue;
          }
          control_server.close_client();
          ctrl_buf.clear();
          reset_session_state();
          control_server.client_fd = new_fd;
          accepted_ctrl = true;
        }
        if (accepted_ctrl)
          continue;
      }

      if (ipc_listen_idx >= 0 && (pfds[ipc_listen_idx].revents & POLLIN) != 0) {
        for (;;) {
          const int new_fd = accept(ipc_server.listen_fd, nullptr, nullptr);
          if (new_fd < 0) {
            if (errno == EINTR)
              continue;
            break;
          }
          if (!set_fd_cloexec_nonblock(new_fd, true)) {
            close(new_fd);
            continue;
          }
          ipc_server.close_client();
          ipc_server.client_fd = new_fd;
        }
      }

      if (ctrl_client_idx >= 0 && control_server.client_fd >= 0 &&
          pfds[ctrl_client_idx].revents != 0) {
        if ((pfds[ctrl_client_idx].revents & (POLLIN | POLLHUP)) != 0) {
          bool client_eof = false;
          for (;;) {
            const ssize_t n =
                read(control_server.client_fd, read_chunk, sizeof(read_chunk));
            if (n > 0) {
              ctrl_buf.append(read_chunk, static_cast<size_t>(n));
              if (ctrl_buf.size() > kMaxLineBytes + 1024) {
                client_eof = true;
                break;
              }
              continue;
            }
            if (n == 0) {
              client_eof = true;
              break;
            }
            if (errno == EINTR)
              continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK)
              break;
            client_eof = true;
            break;
          }
          size_t start = 0;
          bool write_ok = true;
          for (;;) {
            const size_t nl = ctrl_buf.find('\n', start);
            if (nl == std::string::npos)
              break;
            line.assign(ctrl_buf, start, nl - start);
            if (!line.empty() && line.back() == '\r') {
              line.pop_back();
            }
            start = nl + 1;
            const std::string resp = format_request_response(line);
            if (!write_ipc_bytes(control_server.client_fd, resp.data(),
                                 resp.size())) {
              write_ok = false;
              break;
            }
            if (start < ctrl_buf.size()) {
              service_ipc_client_nonblocking();
            }
          }
          if (start > 0) {
            ctrl_buf.erase(0, start);
          }
          if (!write_ok || client_eof) {
            control_server.close_client();
            ctrl_buf.clear();
            reset_session_state();
          }
        } else if ((pfds[ctrl_client_idx].revents & (POLLERR | POLLNVAL)) !=
                   0) {
          control_server.close_client();
          ctrl_buf.clear();
          reset_session_state();
        }
      }
    }
  } else if (ipc_server.listen_fd < 0) {
    while (std::getline(std::cin, line)) {
      process_stdin_line(line);
    }
  } else {
    const int stdin_flags = fcntl(STDIN_FILENO, F_GETFL);
    if (stdin_flags >= 0) {
      (void)fcntl(STDIN_FILENO, F_SETFL, stdin_flags | O_NONBLOCK);
    }

    std::string stdin_buf;
    bool stdin_eof = false;
    char read_chunk[8192];

    for (;;) {
      if (stdin_eof)
        break;
      struct pollfd pfds[3] {};
      nfds_t nfds = 0;
      int client_idx = -1;
      int listen_idx = -1;
      int stdin_idx = -1;

      if (ipc_server.client_fd >= 0) {
        client_idx = static_cast<int>(nfds);
        pfds[nfds].fd = ipc_server.client_fd;
        pfds[nfds].events = POLLIN;
        ++nfds;
      }
      listen_idx = static_cast<int>(nfds);
      pfds[nfds].fd = ipc_server.listen_fd;
      pfds[nfds].events = POLLIN;
      ++nfds;

      stdin_idx = static_cast<int>(nfds);
      pfds[nfds].fd = STDIN_FILENO;
      pfds[nfds].events = POLLIN;
      ++nfds;

      const int rc = poll(pfds, nfds, -1);
      if (rc < 0) {
        if (errno == EINTR)
          continue;
        break;
      }

      // Priority 1: active direct sampler IPC client.
      if (client_idx >= 0 && pfds[client_idx].revents != 0) {
        if ((pfds[client_idx].revents & POLLIN) != 0) {
          handle_ipc_client_read();
        } else if ((pfds[client_idx].revents &
                    (POLLHUP | POLLERR | POLLNVAL)) != 0) {
          ipc_server.close_client();
        }
        continue;
      }

      // Priority 2: accept new direct sampler IPC client (replacing any stale
      // client so warm guest respawns reconnect cleanly).
      if (listen_idx >= 0 && (pfds[listen_idx].revents & POLLIN) != 0) {
        for (;;) {
          const int new_fd = accept(ipc_server.listen_fd, nullptr, nullptr);
          if (new_fd < 0) {
            if (errno == EINTR)
              continue;
            break;
          }
          if (!set_fd_cloexec_nonblock(new_fd, true)) {
            close(new_fd);
            continue;
          }
          ipc_server.close_client();
          ipc_server.client_fd = new_fd;
        }
      }

      // Priority 3: JSON / text control requests on stdin.
      if (stdin_idx >= 0 && pfds[stdin_idx].revents != 0) {
        if ((pfds[stdin_idx].revents & (POLLIN | POLLHUP)) != 0) {
          for (;;) {
            const ssize_t n = read(STDIN_FILENO, read_chunk, sizeof(read_chunk));
            if (n > 0) {
              stdin_buf.append(read_chunk, static_cast<size_t>(n));
              continue;
            }
            if (n == 0) {
              stdin_eof = true;
              break;
            }
            if (errno == EINTR)
              continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK)
              break;
            stdin_eof = true;
            break;
          }
          size_t start = 0;
          for (;;) {
            const size_t nl = stdin_buf.find('\n', start);
            if (nl == std::string::npos)
              break;
            line.assign(stdin_buf, start, nl - start);
            start = nl + 1;
            process_stdin_line(line);
            if (start < stdin_buf.size()) {
              service_ipc_client_nonblocking();
            }
          }
          if (start > 0) {
            stdin_buf.erase(0, start);
          }
          if (stdin_eof) {
            if (!stdin_buf.empty()) {
              process_stdin_line(stdin_buf);
              stdin_buf.clear();
            }
            break;
          }
        } else if ((pfds[stdin_idx].revents & (POLLERR | POLLNVAL)) != 0) {
          break;
        }
      }
    }
  }

  control_server.close_all();
  ipc_server.close_all();
  grammar_cache.clear();
  sampler_state.reset();
  templates.reset();
  llama_model_free(model);
  llama_backend_free();
  return 0;
}
