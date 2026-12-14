/*
 * The mitsume engine's C interface (crates/mitsume-ffi). The engine does everything but run pruner, the neural
 * network that scores every edge of the lattice; the caller supplies it as a backend of function pointers, so each
 * platform can run it its own way (MLX on the Mac, ONNX Runtime elsewhere). The candidates are the CRF's top K over
 * pruner's scores.
 *
 * An engine handle may be used from one thread at a time. Strings are UTF-8 and NUL-terminated. On failure every
 * function returns a nonzero status, and mitsume_last_error_message() describes it.
 */
#ifndef MITSUME_H
#define MITSUME_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Statuses */
#define MITSUME_OK 0
#define MITSUME_ERROR_IO 1               /* a file could not be read */
#define MITSUME_ERROR_FORMAT 2           /* a file is not in the expected format */
#define MITSUME_ERROR_INVALID_ARGUMENT 3
#define MITSUME_ERROR_BACKEND 4          /* a backend function returned nonzero */
#define MITSUME_ERROR_PANIC 5            /* a bug in the engine */

/* Array widths */
#define MITSUME_SURFACE_WIDTH 12   /* characters per surface row (padded with 0) */
#define MITSUME_EDGE_FEATURES 7    /* start, end, kinds, rank bucket, Mozc cost bucket, Sudachi cost bucket, length */

/* Defaults for MitsumeEngineConfig */
#define MITSUME_DEFAULT_BEAM 16

/* Whether a self-conditioned pruner runs with its feedback (MitsumeEngineConfig.self_cond) */
#define MITSUME_SELF_COND_AUTO 0     /* through pruner_lower and pruner_upper if the backend has them */
#define MITSUME_SELF_COND_OFF 1      /* through pruner alone: no feedback (not how it was trained; for measuring) */

typedef struct MitsumeEngine MitsumeEngine;
typedef struct MitsumeConversion MitsumeConversion;

/* Pruner's input (mitsume's dataset.collate for one input). The arrays belong to the engine and are valid only
 * during the call. Token ids are those of the vocabulary file. */
typedef struct {
    const uint32_t *token_ids;          /* [token_count]: <bos> context <sep> reading <eos> */
    const uint8_t *segments;            /* [token_count]: 0 for <bos> and the context, 1 from <sep> on */
    size_t token_count;
    const uint32_t *reading_positions;  /* [reading_length]: index in token_ids of each reading character */
    size_t reading_length;
    const int32_t *features;            /* [edge_count][MITSUME_EDGE_FEATURES] */
    size_t edge_count;
    const uint32_t *unique_surfaces;    /* [unique_surface_count][MITSUME_SURFACE_WIDTH] */
    size_t unique_surface_count;
    const uint32_t *surface_index;      /* [edge_count]: row of unique_surfaces for each edge */
    /* Per-edge writer style buckets (mitsume_engine_set_style): per axis, 0 when the setting or edge side is unset,
     * else (setting - 1) * 2 + side (1 .. 4); the pruner adds its learned rows. NULL unless the backend reads style
     * features (reads_style) and a setting is active. */
    const uint8_t *style;               /* [edge_count][MITSUME_STYLE_AXES] */
    /* Per-edge input history buckets (mitsume_input_history_record): of recalled items matching the edge's reading,
     * summarizes matching-surface items (count, min age, POS, context overlap) and competing-surface items (count,
     * min age, POS); 0 for none. Table sizes: 6, 7, 5, 4, 6, 7, 5. NULL unless reads_history is true, input history
     * is enabled, and at least one edge matches. */
    const uint8_t *history;             /* [edge_count][MITSUME_HISTORY_FEATURES] */
} MitsumePrunerInput;

/* Pruner, supplied by the caller. Each function returns 0 on success. */
typedef struct {
    void *context;                      /* passed to every function */
    uint32_t rank;                      /* width of pruner's transition factors */
    const float *bos;                   /* [rank], copied when the engine opens */
    const float *eos;                   /* [rank], copied when the engine opens */
    /* Pruner: fill phi [edge_count], left and right [edge_count][rank]. */
    int32_t (*pruner)(void *context, const MitsumePrunerInput *input, float *phi, float *left, float *right);
    /* Called once when the engine closes. May be NULL. Not called if mitsume_engine_open fails. */
    void (*release)(void *context);
    /* Self-conditioning: for a pruner with an intermediate head whose CRF edge marginals feed its upper layers;
     * leave all NULL for a single-pass pruner. The engine runs pruner_lower, computes intermediate CRF marginals,
     * and calls pruner_upper instead of pruner (unless MITSUME_SELF_COND_OFF is set). A backend that runs the
     * intermediate CRF internally (e.g. fused on GPU) may leave these NULL and run both passes inside pruner. */
    const float *inter_bos;             /* [rank]: the intermediate CRF's start vector, copied when the engine opens */
    const float *inter_eos;             /* [rank] */
    /* The layers up to the intermediate head, and that head: fill phi [edge_count], left and right
     * [edge_count][rank] with its scores. The backend keeps what pruner_upper needs. */
    int32_t (*pruner_lower)(void *context, const MitsumePrunerInput *input, float *phi, float *left, float *right);
    /* Then the rest: coverage [reading_length][edge_count] holds each edge's marginal under the intermediate CRF at
     * every reading position the edge covers, else 0 (times the edges' projected features, the feedback of each
     * position); fill phi, left and right with the final head's scores, as pruner does. */
    int32_t (*pruner_upper)(void *context, const float *coverage, size_t reading_length, size_t edge_count,
                             float *phi, float *left, float *right);
    /* Whether pruner reads writer style preferences (MitsumePrunerInput.style). */
    bool reads_style;
    /* Whether pruner reads input history features (MitsumePrunerInput.history). */
    bool reads_history;
} MitsumeBackend;

typedef struct {
    const char *dictionary_path;        /* the compact dictionary (mitsume-dict) */
    const char *vocab_path;             /* the character vocabulary (vocab.json) */
    const char *english_path;           /* English words (mitsume-english) for mitsume_conversion_open_keys; may be
                                         * NULL (keys then convert as their reading) */
    uint32_t beam;                      /* partial paths kept per edge; 0 for MITSUME_DEFAULT_BEAM */
    uint32_t self_cond;                 /* MITSUME_SELF_COND_*; 0 is MITSUME_SELF_COND_AUTO */
} MitsumeEngineConfig;

typedef struct {
    char *text;
    float score;                        /* the score of the candidate's best path in the CRF (below all of these for a
                                         * sign or a single kanji the lattice lacks). Whole-sentence candidates are
                                         * best first by it; a segment's have the order given at
                                         * mitsume_conversion_segment_candidates */
    bool english;                       /* the candidate writes an English word, or keys as typed */
    bool user;                          /* the candidate writes one of the user's words (mitsume_user_lexicon_add) */
    bool partial;                       /* true for a prefix candidate shorter than the offered span */
    bool sign;                          /* one of the emoji and other signs offered for what the span can be spelled
                                         * as (寿司: 🍣, 矢印: →), and no word of the dictionary or the user's */
} MitsumeCandidate;

typedef struct {
    MitsumeCandidate *items;
    size_t count;
} MitsumeCandidateList;

/* Keys [start, end) (characters of the key string) made `kana`: one step of the IME's romaji composition. */
typedef struct {
    uint32_t start;
    uint32_t end;
    const char *kana;
} MitsumeChunk;

/* Part of the reading converted as one unit: reading characters [start, end). A segment that starts or ends inside
 * a romaji chunk (an English word typed as keys that also made kana) covers that whole chunk, so two segments may
 * overlap there. */
typedef struct {
    uint32_t start;
    uint32_t end;
    char *text;
} MitsumeSegment;

typedef struct {
    MitsumeSegment *items;
    size_t count;
} MitsumeSegmentList;

/* One edge of a conversion's decoupled-temperature (T_prune = 1.25) homophone-safe pruned DAG. */
typedef struct {
    uint32_t start;
    uint32_t end;
    uint32_t lattice_start;
    uint32_t lattice_end;
    char *surface;
    float marginal;
    float attn_marginal;
    bool protected_homophone;
} MitsumeDagEdge;

typedef struct {
    MitsumeDagEdge *items;
    size_t count;
    uint32_t lattice_len;
} MitsumeDagEdgeList;

/* Opens an engine. On success *out is set and the engine owns backend->context (see release). */
int32_t mitsume_engine_open(const MitsumeEngineConfig *config, const MitsumeBackend *backend, MitsumeEngine **out);

/* Closes an engine (NULL is ignored). */
void mitsume_engine_close(MitsumeEngine *engine);

/* The dictionary's Mozc surfaces per reading (mitsume-dict --top-n), 0 for NULL. */
uint32_t mitsume_engine_dictionary_top_n(const MitsumeEngine *engine);

/* Where the last conversion (mitsume_convert, mitsume_conversion_open or _open_keys) spent its time, in nanoseconds.
 * pruner_lower_ns and pruner_upper_ns are inside the backend calls (a single-call pruner counts as pruner_upper_ns);
 * marginals_ns is the intermediate self-conditioning CRF between them. */
typedef struct {
    uint64_t lattice_ns;
    uint64_t inputs_ns;
    uint64_t pruner_lower_ns;
    uint64_t marginals_ns;
    uint64_t pruner_upper_ns;
    uint64_t search_ns;
    uint64_t total_ns;
} MitsumeTiming;

int32_t mitsume_engine_last_timing(const MitsumeEngine *engine, MitsumeTiming *out);

/* Up to k candidates for reading (hiragana) after context (the text before it; may be NULL), best first.
 * Free *out with mitsume_candidate_list_free, also after a failure (it is then empty). */
int32_t mitsume_convert(MitsumeEngine *engine, const char *context, const char *reading, uint32_t k,
                        MitsumeCandidateList *out);

void mitsume_candidate_list_free(MitsumeCandidateList *list);

/*
 * Editing a conversion segment by segment. A conversion keeps one reading's lattice and scores; its segments are the
 * edges of a candidate's path (the model's own units). A segment's candidates, and a conversion that must break at a
 * new boundary, come from the same scores (pruner does not run again), best first by the CRF.
 * A conversion is used with the engine that opened it, from one thread at a time.
 */

/* Converts like mitsume_convert (*candidates gets the same list) and keeps the conversion. */
int32_t mitsume_conversion_open(MitsumeEngine *engine, const char *context, const char *reading, uint32_t k,
                                MitsumeConversion **out, MitsumeCandidateList *candidates);

/* The same for a reading typed as `keys`: `chunks` (chunk_count of them) are the IME's composition of the keys, in
 * order, covering them; the reading is their kana. With English words (english_path), the candidates also include
 * English words and the keys as typed (MitsumeCandidate.english). */
int32_t mitsume_conversion_open_keys(MitsumeEngine *engine, const char *context, const char *keys,
                                     const MitsumeChunk *chunks, size_t chunk_count, uint32_t k,
                                     MitsumeConversion **out, MitsumeCandidateList *candidates);

/* Closes a conversion (NULL is ignored). */
void mitsume_conversion_close(MitsumeConversion *conversion);

/* Starts editing candidate `candidate`: *out gets its segments. */
int32_t mitsume_conversion_split(MitsumeConversion *conversion, uint32_t candidate, MitsumeSegmentList *out);

/* The segments of candidate `candidate`, without starting to edit it (the segments being edited stay as they are). */
int32_t mitsume_conversion_candidate_segments(MitsumeConversion *conversion, uint32_t candidate,
                                              MitsumeSegmentList *out);

/* Spells segments first..last (inclusive) as candidate `candidate` spells their span, with the segments around them
 * as they are: they become that candidate's segments there. An error if its segments do not start and end where the
 * span does. */
int32_t mitsume_conversion_take(MitsumeConversion *conversion, uint32_t first, uint32_t last, uint32_t candidate,
                                MitsumeSegmentList *out);

/* Up to k candidates for segment `segment` (k == 0: all of them), with the segments around it as they are, best first;
 * its current spelling is always among them. The signs whose Japanese name or keyword in Unicode CLDR the segment can
 * be spelled as (すし: 寿司 🍣; `sign`) and the single kanji read so, where the lattice lacks them (ぼう: 望), are scored
 * below every other candidate for the whole segment. Those typed before with that reading (the input history) come
 * right after the candidates at the front (the first, the user's words and what the history learned, and the signs that
 * the lattice has: どる $), then the first 20 of the other signs, then the other candidates for the whole segment, then
 * the rest of the signs (for a symbol, all of them), then the other kanji, and then the partial ones. Where there are
 * signs before the words, all that come there have up to a third of the k places, however many words there are; the
 * others have the room that is left. mitsume_engine_set_emoji limits the emoji among the signs. */
int32_t mitsume_conversion_segment_candidates(MitsumeEngine *engine, MitsumeConversion *conversion, uint32_t segment,
                                              uint32_t k, MitsumeCandidateList *out);

/* Up to k candidates for segments first..last inclusive (k == 0: all of them), with the segments around them as they
 * are, best first; covers every reachable lattice edge inside the span (full-span words and all split patterns such as
 * 3+1 or 2+2) as well as top multi-edge combinations, and the signs and single kanji, as
 * mitsume_conversion_segment_candidates gives them. */
int32_t mitsume_conversion_span_candidates(MitsumeEngine *engine, MitsumeConversion *conversion, uint32_t first,
                                           uint32_t last, uint32_t k, MitsumeCandidateList *out);

/* Whether the candidates for segments first..last (mitsume_conversion_span_candidates) have any with `sign`, found
 * without the others. false for NULL or where there are no such segments. */
bool mitsume_conversion_has_signs(const MitsumeEngine *engine, MitsumeConversion *conversion, uint32_t first,
                                  uint32_t last);

/* Spells segment `segment` as candidate `candidate` of the last mitsume_conversion_segment_candidates for it. */
int32_t mitsume_conversion_choose(MitsumeConversion *conversion, uint32_t segment, uint32_t candidate,
                                  MitsumeSegmentList *out);

/* Spells segments first..last (inclusive) as candidate `candidate` of the last mitsume_conversion_span_candidates
 * for that span. */
int32_t mitsume_conversion_choose_span(MitsumeConversion *conversion, uint32_t first, uint32_t last,
                                       uint32_t candidate, MitsumeSegmentList *out);

/* Moves the end of segment `segment` by `delta` lattice positions (reading characters, and with English words the
 * key positions inside chunks where words end) and converts what follows again. *resized is 0, and
 * nothing changes, if the segment would be empty or run past the reading. */
int32_t mitsume_conversion_resize(MitsumeEngine *engine, MitsumeConversion *conversion, uint32_t segment,
                                  int32_t delta, int32_t *resized, MitsumeSegmentList *out);

/* The conversion's decoupled-temperature (T_prune = 1.25) homophone-safe pruned DAG edges. */
int32_t mitsume_conversion_pruned_dag(const MitsumeConversion *conversion, MitsumeDagEdgeList *out);

/* mitsume-v1 Exact Additive Semi-Markov CRF Fusion over the conversion's Pruned DAG. Replaces the conversion's
 * candidates with the exact top-k fused paths (preserving English & user-registered words). */
int32_t mitsume_conversion_fuse_dag_lm(const MitsumeEngine *engine, MitsumeConversion *conversion,
                                       const float *lm_bos, const float *lm_unary, const float *lm_eos,
                                       size_t edge_count,
                                       const uint32_t *trans_from, const uint32_t *trans_to,
                                       const float *trans_score, size_t trans_count,
                                       float pruner_weight, uint32_t k, MitsumeCandidateList *out);

void mitsume_dag_edge_list_free(MitsumeDagEdgeList *list);

void mitsume_segment_list_free(MitsumeSegmentList *list);

/*
 * User-registered words (nouns, fixed phrases and adjectives). No retraining: a registered word is laid over the
 * dictionary lattice wherever its reading matches, as a dictionary-shaped edge of rank 0 with the median Mozc cost
 * of its kind (or the dictionary's own edge moved to rank 0 when it already has the surface), scored by pruner like
 * any edge plus a fixed bonus (mitsume_engine_set_user_scoring), and the best paths through it are always among the
 * candidates (MitsumeCandidate.user, up to 4, one per span). A word whose reading is a spelling in Latin letters
 * ("github") lies over the English word list for mitsume_conversion_open_keys. The words are in every conversion
 * from the moment they are registered. The engine keeps them in memory; mitsume_user_lexicon_load / _save read and
 * write its TSV file (reading, surface, kind, count, last chosen). Opening an engine with the environment variable
 * MITSUME_USER_LEXICON naming a file loads it automatically.
 */

/* Kinds (MitsumeUserEntry.kind, mitsume_user_lexicon_add) */
#define MITSUME_USER_KIND_SURNAME 0       /* 人名姓 */
#define MITSUME_USER_KIND_GIVEN_NAME 1    /* 人名名 */
#define MITSUME_USER_KIND_PLACE 2         /* 地名 */
#define MITSUME_USER_KIND_ORGANIZATION 3  /* 組織 */
#define MITSUME_USER_KIND_PRODUCT 4       /* 製品/作品 */
#define MITSUME_USER_KIND_NOUN 5          /* 一般名詞 */
#define MITSUME_USER_KIND_PHRASE 6        /* 固定句 */
#define MITSUME_USER_KIND_ADJECTIVE 7     /* 形容詞: registered in the form ending in い (違い); its other forms (違く, 違かっ,
                                           * 違けれ, ...) come up too */
#define MITSUME_USER_KIND_COUNT 8

typedef struct {
    char *reading;                      /* hiragana, or the spelling (lower case) of a word typed in Latin letters */
    char *surface;
    uint32_t kind;                      /* MITSUME_USER_KIND_* */
    uint32_t count;                     /* how often the user chose the word */
    int64_t last_selected;              /* seconds since 1970-01-01T00:00:00Z the user chose it last; 0 for never */
} MitsumeUserEntry;

typedef struct {
    MitsumeUserEntry *items;
    size_t count;
} MitsumeUserEntryList;

/* The kind's name (人名姓, ...), a static string; NULL for an unknown kind. */
const char *mitsume_user_kind_name(uint32_t kind);

/* Replaces the engine's words with the file's (the TSV mitsume_user_lexicon_save writes). */
int32_t mitsume_user_lexicon_load(MitsumeEngine *engine, const char *path);

/* Writes the engine's words to the file. */
int32_t mitsume_user_lexicon_save(const MitsumeEngine *engine, const char *path);

/* Registers a word (reading: hiragana or katakana, or a spelling in Latin letters; 1 to 32 characters), replacing one
 * of the same reading and surface, history included (count uses, last_selected as in MitsumeUserEntry; 0 for
 * never). */
int32_t mitsume_user_lexicon_add(MitsumeEngine *engine, const char *reading, const char *surface, uint32_t kind,
                                 uint32_t count, int64_t last_selected);

/* Removes the word; *removed says whether it was there. */
int32_t mitsume_user_lexicon_remove(MitsumeEngine *engine, const char *reading, const char *surface, int32_t *removed);

/* The user chose the word (in a candidate or a segment; an adjective in any of its forms): one more use, at now (seconds since the epoch; 0 for the
 * clock). *found says whether the word is registered. */
int32_t mitsume_user_lexicon_record_use(MitsumeEngine *engine, const char *reading, const char *surface, int64_t now,
                                        int32_t *found);

/* Removes every word. */
int32_t mitsume_user_lexicon_clear(MitsumeEngine *engine);

/*
 * Large-scale extra dictionaries (追加辞書): file-based, zero-copy mmap dictionaries extending the system dictionary.
 * Supported text formats (auto-detected): Mitsume/Mozc/Google/ATOK/MS-IME TSV/CSV, Mozc 5-col TSV, SKK-JISYO, or
 * pre-compiled MTSMDICT binaries (.mdict).
 */
typedef struct {
    size_t entry_count;
    size_t reading_count;
    size_t skipped_lines;
    bool was_prebuilt;
} MitsumeExtraDictStats;

/* Compiles src_path into a compact mmap-ready .mdict binary at dst_path (atomic write). out_stats may be NULL. */
int32_t mitsume_extra_dict_compile(const char *src_path, const char *dst_path, MitsumeExtraDictStats *out_stats);

/* Loads or replaces an extra dictionary file under `id` (zero-copy mmap for .mdict). out_* may be NULL. */
int32_t mitsume_engine_add_extra_dict(MitsumeEngine *engine, const char *id, const char *path,
                                      size_t *out_entry_count, size_t *out_reading_count);

/* Removes the extra dictionary with `id`. *removed (may be NULL) is 1 if it was loaded. */
int32_t mitsume_engine_remove_extra_dict(MitsumeEngine *engine, const char *id, int32_t *removed);

/* Removes all loaded extra dictionaries. */
int32_t mitsume_engine_clear_extra_dicts(MitsumeEngine *engine);

/* Number of currently loaded extra dictionaries; 0 for NULL. */
uint32_t mitsume_engine_extra_dict_count(const MitsumeEngine *engine);

/* How many words are registered; 0 for NULL. */
uint32_t mitsume_user_lexicon_count(const MitsumeEngine *engine);

/* Every registered word, in the order they were added. Free *out with mitsume_user_entry_list_free, also after a
 * failure. */
int32_t mitsume_user_lexicon_list(const MitsumeEngine *engine, MitsumeUserEntryList *out);

void mitsume_user_entry_list_free(MitsumeUserEntryList *list);

/* The fixed bonuses on the user's words' pruner scores: a on every one (half of it for a reading of one or two
 * characters), and the history's b x ln(1 + count), halved every half_life_days since the word was last chosen (0 or
 * less: no decay). The defaults are 4, 1 and 30. Settings, not learning. */
int32_t mitsume_engine_set_user_scoring(MitsumeEngine *engine, float a, float b, float half_life_days);

/* Fixes the user's word over lattice positions [start, end) (reading characters; with English words over keys, the
 * positions as mitsume_conversion_resize counts them): only the registered words inside the span stay, every other
 * edge inside it and every edge across either end is dropped, and the whole reading is converted again over the same
 * lattice and scores (pruner does not run again). *candidates gets the new whole-reading candidates (best first,
 * every one through a registered word; they replace the conversion's), *segments the best one's segments (the
 * conversion is being edited from then on, as after mitsume_conversion_split). An error when no registered word lies
 * inside the span. Free both lists as usual, also after a failure. */
int32_t mitsume_conversion_fix_user_span(MitsumeEngine *engine, MitsumeConversion *conversion, uint32_t start,
                                         uint32_t end, MitsumeCandidateList *candidates, MitsumeSegmentList *segments);

/*
 * Confirmed commit history: what the user commits is learned without retraining, and subsequent conversions prefer
 * the same spelling for the same reading. The history never changes the lattice or pruner's inputs: after pruner,
 * each learned spelling's bonus goes to the score of the edge that spells it (or is shared by the fewest edges that
 * spell it together, such as one katakana passthrough per character), so with nothing learned a conversion is
 * unchanged. What a commit teaches: every segment (a run of one-character katakana segments is one word; a
 * one-character segment written as its own hiragana, a particle, is skipped); a segment that is a whole number
 * teaches only its format (half-width, full-width, kanji, with commas) for the counter after it (the first character
 * of the next segment: 年, 人, つ); a registered word counts as one more use of it (mitsume_user_lexicon_record_use)
 * instead. Committing a spelling halves the other spellings of its reading. A spelling's bonus is its class's weight
 * x ln(1 + times chosen + default_weight x times kept as offered), halved every half_life_days, times short_weight
 * for a reading of one or two characters, and more where the reading around it is the one it was last committed in
 * (MitsumeHistoryScoring.context: the same phrase typed again). The weight is strong against the span's other
 * spellings in the item's own script (another kana spelling, another kanji spelling of a name, another case or width)
 * and weak against another script (MitsumeHistoryScoring.mixed: kana against kanji). At most 10,000 spellings are
 * kept (mitsume_history_set_capacity); the least recently committed go first. The engine keeps the history in memory;
 * mitsume_history_load / _save read and write its TSV file. Opening an engine with the environment variable
 * MITSUME_HISTORY naming a file loads it automatically.
 */

/* Classes of learned items (MitsumeHistoryItem.kind) */
#define MITSUME_HISTORY_CLASS_KANA 0     /* kana only: ウサギ, ぎりぎり, できる */
#define MITSUME_HISTORY_CLASS_LATIN 1    /* Latin letters, or full-width letters, digits and symbols: HP, ＨＪ, ％ */
#define MITSUME_HISTORY_CLASS_WORD 2     /* anything else: kanji spellings, names */
#define MITSUME_HISTORY_CLASS_NUMBER 3   /* a number's format before a counter */

/* Formats of numbers (MitsumeHistoryItem.format) */
#define MITSUME_NUMBER_FORMAT_HALF 0     /* 2023 */
#define MITSUME_NUMBER_FORMAT_FULL 1     /* ２０２３ */
#define MITSUME_NUMBER_FORMAT_KANJI 2    /* 二千二十三 */
#define MITSUME_NUMBER_FORMAT_COMMA 3    /* 2,023 */

/* The writer's settings (mitsume_engine_set_style): the axes, and each setting's values */
#define MITSUME_STYLE_AXES 4             /* numerals, the width of letters and digits, of symbols, native counts */
#define MITSUME_STYLE_UNSET 0            /* the model's own choice */
#define MITSUME_STYLE_ARABIC 1           /* numerals, native counts: 3人, 2024年 / 1つ, 2人 */
#define MITSUME_STYLE_KANJI 2            /* 三人, 二〇二四年 / 一つ, 二人 */
#define MITSUME_STYLE_HALF 1             /* widths: A1! */
#define MITSUME_STYLE_FULL 2             /* Ａ１！ */

/* The input history's columns per edge (MitsumePrunerInput.history) */
#define MITSUME_HISTORY_FEATURES 7

/* The user's width for Latin letters, digits and symbols (mitsume_engine_set_char_width) */
#define MITSUME_CHAR_WIDTH_AUTO 0        /* the model's and the history's */
#define MITSUME_CHAR_WIDTH_HALF 1        /* of two spellings that differ only in width, the half-width one */
#define MITSUME_CHAR_WIDTH_FULL 2        /* ... the full-width one */

typedef struct {
    uint32_t start;                     /* reading characters [start, end) */
    uint32_t end;
    const char *surface;
    bool chosen;                        /* the user chose this spelling over the engine's first candidate */
} MitsumeCommitSegment;

typedef struct {
    float kana;                         /* the weight of each class against the span's other spellings in its own script
                                         * (kana: other kana; latin: other cases and widths; word: other kanji
                                         * spellings, as a name's), and of numbers' formats (2, 2, 2, 1) */
    float latin;
    float word;
    float number;
    float mixed;                        /* the weight against spellings in another script (kana against kanji) (0.6) */
    float default_weight;               /* how much a commit kept as offered counts against a chosen one (0.3) */
    float short_weight;                 /* the fraction for a reading of one or two characters (0.5) */
    float half_life_days;               /* 30; 0 or less: no decay */
    float context;                      /* x (1 + context x the share of the reading around the match that is the one
                                         * the item was last committed in: 3 characters each side) (6) */
    float cap;                          /* the most strength counted; 0 or less: no limit (7) */
    float kept_cap;                     /* the most the commits kept as offered add to it; 0 or less: no limit (0.5) */
} MitsumeHistoryScoring;

typedef struct {
    char *reading;                      /* hiragana; empty for a number's format */
    char *surface;                      /* the spelling; for a number's format, its counter (∅ for none) */
    uint32_t kind;                      /* MITSUME_HISTORY_CLASS_* */
    uint32_t format;                    /* MITSUME_NUMBER_FORMAT_* for a number's format, else 0 */
    uint32_t count;                     /* how often it was committed */
    uint32_t chosen;                    /* how many of those chose it over the first candidate */
    int64_t last;                       /* seconds since 1970-01-01T00:00:00Z it was last committed */
} MitsumeHistoryItem;

typedef struct {
    MitsumeHistoryItem *items;
    size_t count;
} MitsumeHistoryItemList;

/* The user committed segments (in order, not overlapping, inside the reading; gaps allowed) of reading (hiragana or
 * katakana) at now (seconds since the epoch; 0 for the clock). */
int32_t mitsume_history_commit(MitsumeEngine *engine, const char *reading, const MitsumeCommitSegment *segments,
                               size_t count, int64_t now);

/* Commits the conversion as it stands: the segments being edited (after mitsume_conversion_split; candidate 0's
 * before it), or with candidate 0 or more, that whole candidate. A segment counts as chosen unless the first candidate
 * spells its span the same way; segments with English words, keys as typed, or what the candidates add to the lattice
 * (the digits of numbers read in English, symbols, signs, single kanji) are not learned. */
int32_t mitsume_conversion_commit(MitsumeEngine *engine, const MitsumeConversion *conversion, int32_t candidate,
                                  int64_t now);

/* Replaces the engine's history with the file's (the TSV mitsume_history_save writes). */
int32_t mitsume_history_load(MitsumeEngine *engine, const char *path);

/* Writes the engine's history to the file. */
int32_t mitsume_history_save(const MitsumeEngine *engine, const char *path);

/* Forgets everything learned. */
int32_t mitsume_history_clear(MitsumeEngine *engine);

/* How many items are learned (spellings and numbers' formats); 0 for NULL. */
uint32_t mitsume_history_count(const MitsumeEngine *engine);

/* Forgets the learned spelling; *removed says whether it was there. */
int32_t mitsume_history_forget(MitsumeEngine *engine, const char *reading, const char *surface, int32_t *removed);

/* The most spellings kept (at least 1; default 10,000); the least recently committed are dropped first. */
int32_t mitsume_history_set_capacity(MitsumeEngine *engine, uint32_t capacity);

/* Every learned item: the spellings, oldest first, then the numbers' formats. Free *out with
 * mitsume_history_item_list_free, also after a failure. */
int32_t mitsume_history_list(const MitsumeEngine *engine, MitsumeHistoryItemList *out);

void mitsume_history_item_list_free(MitsumeHistoryItemList *list);

/* The weights of the history's bonuses (settings, not learning), and the engine's current ones. */
int32_t mitsume_engine_set_history_scoring(MitsumeEngine *engine, const MitsumeHistoryScoring *scoring);
int32_t mitsume_engine_history_scoring(const MitsumeEngine *engine, MitsumeHistoryScoring *out);

/* The user's width for Latin letters, digits and symbols: MITSUME_CHAR_WIDTH_*. Under half- or full-width, of two
 * edges over the same span that differ only in width (23 / ２３, A / Ａ, % / ％), the preferred one gets the better of
 * their scores and a margin; kanji numerals and kana are left to the model. */
int32_t mitsume_engine_set_char_width(MitsumeEngine *engine, uint32_t width);

/* The newest version of Unicode Emoji whose emoji are offered among the candidates: what the system's font draws, as
 * (15, 1) for E15.1. (0, 0) offers no signs at all. An engine offers all it has when it opens. */
int32_t mitsume_engine_set_emoji(MitsumeEngine *engine, uint8_t major, uint8_t minor);

/* Writer style settings, for a pruner trained to read them (MitsumeBackend.reads_style;
 * any other ignores them): how numbers of quantities are written (dates, amounts, counts: MITSUME_STYLE_ARABIC or
 * _KANJI), the width of Latin letters and digits and of symbols (MITSUME_STYLE_HALF or _FULL), and native counts
 * (ひとつ, ふたり: 1つ or 一つ); MITSUME_STYLE_UNSET leaves an axis to the model. Kanji numerals in words (一般, 一番, 第一)
 * are the model's under any setting. A value over 2 is an error. */
int32_t mitsume_engine_set_style(MitsumeEngine *engine, uint32_t numerals, uint32_t alnum_width, uint32_t symbol_width,
                                 uint32_t native_counts);
/* Whether the engine's pruner reads the settings (MitsumeBackend.reads_style). */
bool mitsume_engine_reads_style(const MitsumeEngine *engine);

/* Input history features, for a pruner trained to read them (MitsumeBackend.reads_history; with any
 * other, nothing below records or supplies features): each commit is a sentence whose segments and 2-3 segment runs
 * (within 12 characters of surface and 16 of reading, with a content word) are tracked with count, recency, coarse
 * POS, and 3 reading characters on each side; over 25,000 items the least recent are evicted down to 20,000. A sign
 * (🍣, →) that is not a registered word is also kept by itself, for the order of the candidates: no conversion recalls
 * it. An emoji is in no run; another sign is in those with the segments around it (右→), as any symbol. A conversion
 * supplies pruner with buckets (MitsumePrunerInput.history) of up to 24 matching recalled items. */
typedef struct {
    const char *reading;                /* hiragana (or katakana) */
    const char *surface;
} MitsumeInputSegment;

typedef struct {
    char *reading;                      /* hiragana */
    char *surface;
    int64_t count;                      /* how often it was typed */
    int64_t age;                        /* the sentences (commits) typed since; 0 for the last one */
    int64_t part_of_speech;             /* 1 proper noun, 2 noun, 3 verb / adjective, 4 other word */
    char *left;                         /* the reading before it, up to 3 characters, and after it */
    char *right;
} MitsumeInputHistoryItem;

typedef struct {
    MitsumeInputHistoryItem *items;
    size_t count;
} MitsumeInputHistoryItemList;

/* Whether the engine's pruner reads the input history (MitsumeBackend.reads_history). */
bool mitsume_engine_reads_history(const MitsumeEngine *engine);

/* Uses the input history or not (on when the engine opens). Off, conversions get no buckets and commits are not
 * recorded; what was recorded is kept. */
int32_t mitsume_engine_set_input_history(MitsumeEngine *engine, bool on);

/* The user committed segments (in order: the conversion's segments as committed, the user's changes included) as one
 * sentence. *recorded (may be NULL) says whether it was recorded: not with a pruner that does not read the history,
 * or with the history off. */
int32_t mitsume_input_history_record(MitsumeEngine *engine, const MitsumeInputSegment *segments, size_t count,
                                     bool *recorded);

/* Replaces the engine's input history with the file's (the TSV mitsume_input_history_save writes). */
int32_t mitsume_input_history_load(MitsumeEngine *engine, const char *path);

/* Writes the engine's input history to the file, whole or not at all (a temporary file beside it, renamed). */
int32_t mitsume_input_history_save(const MitsumeEngine *engine, const char *path);

/* Forgets everything typed. */
int32_t mitsume_input_history_clear(MitsumeEngine *engine);

/* How many items are kept; 0 for NULL. */
uint32_t mitsume_input_history_count(const MitsumeEngine *engine);

/* Overrides the history items supplied to each conversion with a JSON array of
 * [reading, surface, count, age, part_of_speech, left, right] entries; NULL resumes automatic recall. */
int32_t mitsume_input_history_set_items(MitsumeEngine *engine, const char *items);

/* The items a conversion of reading reads (the ones set, else what the history recalls). Free *out with
 * mitsume_input_history_item_list_free, also after a failure. */
int32_t mitsume_input_history_recall(const MitsumeEngine *engine, const char *reading, MitsumeInputHistoryItemList *out);

void mitsume_input_history_item_list_free(MitsumeInputHistoryItemList *list);

/*
 * Shared Pruner preprocessing helpers (Single Source of Truth in mitsume-core::pruner_plan).
 */

/* Counts leading non-zero tokens for each row of unique_surfaces [unique_count][MITSUME_SURFACE_WIDTH]. */
int32_t mitsume_pruner_surface_lengths(const uint32_t *unique_surfaces, size_t unique_count, int32_t *out_lengths);

/* Computes hashed word-embedding buckets [unique_count][2] using 2x12 multipliers in word_hash_24. */
int32_t mitsume_pruner_surface_buckets(const uint32_t *unique_surfaces, size_t unique_count,
                                       const int64_t *word_hash_24, int32_t buckets, int32_t *out_buckets);

/* Computes EdgeStack Top-K selection, [K][K] relation matrix (0..5), and log(max(m, 1e-6)) [K].
 * Caller supplies buffers of capacity >= edge_count (out_indices, out_log_m) and >= k_cap * k_cap (out_rel), or
 * queries *out_k first with NULL buffers. */
int32_t mitsume_pruner_edge_stack_plan(const int32_t *edge_starts, const int32_t *edge_ends, const float *marginals,
                                       size_t edge_count, size_t n_reading, double per_char, size_t min_keep,
                                       size_t *out_k, int32_t *out_indices, uint8_t *out_rel, float *out_log_m);

/*
 * Unified 3-Tier Bidirectional CharLM Orchestrator (Single Source of Truth in mitsume-core::lm_plan).
 * Neural-network backends (Apple MLX in Swift, ggml in C++) implement only the 4 pure tensor callbacks below.
 */

typedef struct {
    const char *ctx_slice;       /* NUL-terminated UTF-8 tail context */
    bool prefix_hit;             /* true if prefix KV for ctx_slice is already cached in backend */
    const int32_t *prefix_ids;   /* [prefix_len] */
    size_t prefix_len;
    const int32_t *dag_toks;     /* [dag_len] */
    const int32_t *dag_pos;      /* [dag_len] */
    size_t dag_len;
    size_t reuse_tokens;         /* incremental DAG-prefix tokens reusable from previous keystroke */
    const float *mask;           /* [mask_rows * mask_cols], NULL when reuse_tokens == dag_len */
    size_t mask_rows;
    size_t mask_cols;
    const int32_t *q_rows;       /* [n_queries] */
    const int32_t *q_toks;       /* [n_queries] */
    size_t n_queries;
} MitsumeForwardDagPlan;

typedef struct {
    const int32_t *toks;         /* [seq_len] */
    const int32_t *pos;          /* [seq_len] */
    size_t seq_len;
    const float *mask;           /* [seq_len * seq_len] */
    const int32_t *q_rows;       /* [n_queries] */
    const int32_t *q_toks;       /* [n_queries] */
    size_t n_queries;
} MitsumeReverseDagPlan;

typedef struct {
    const char *ctx_slice;       /* NUL-terminated UTF-8 tail context */
    const int32_t *prefix_ids;   /* [prefix_len] */
    size_t prefix_len;
    const int32_t *targets;      /* [n_cands * max_c] */
    const float *keep;           /* [n_cands * max_c] */
    size_t n_cands;
    size_t max_c;
} MitsumeExactForwardPlan;

typedef struct {
    const int32_t *inputs;       /* [n_cands * seq_len] */
    const int32_t *targets;      /* [n_cands * seq_len] */
    const float *out_mask;       /* [n_cands * seq_len] */
    const float *ctx_mask;       /* [n_cands * seq_len] */
    size_t n_cands;
    size_t seq_len;
} MitsumeExactReversePlan;

typedef struct {
    float rw;
    float rc;
    float pruner_weight;
    float rev_gate;
    float verify_gate;
    float prior_weight;
    float finalist_gap;
    uint32_t max_finalists;
    /* Tier-3 exact reranking: when true, adds exact_pruner_weight * the pruner's CRF path score in place of
     * prior_weight * the fused score (config.json "exact_pruner_weight": mitsume-v1-nano). */
    bool has_exact_pruner_weight;
    float exact_pruner_weight;
} MitsumeThreeTierConfig;

typedef struct {
    uint64_t fwd_ns;
    uint64_t rev_ns;
    uint64_t fuse_ns;
} MitsumeLmTiming;

typedef struct {
    void *context;
    uint32_t max_context;
    uint32_t rev_max_context;
    int32_t rev_bos;
    bool has_reverse;
    int32_t (*eval_dag_forward)(void *context, const MitsumeForwardDagPlan *plan, float *out_logprobs);
    int32_t (*eval_dag_reverse)(void *context, const MitsumeReverseDagPlan *plan, float *out_logprobs);
    int32_t (*eval_exact_forward)(void *context, const MitsumeExactForwardPlan *plan, float *out_sums);
    int32_t (*eval_exact_reverse)(void *context, const MitsumeExactReversePlan *plan, float *out_rev, float *out_ctx);
} MitsumeLmBackend;

/* Runs the full 3-Tier CharLM pipeline (Early-Exit, Tier-1 Fwd DAG, Tier-2 Rev DAG, Tier-3 Exact Rerank) in Rust.
 * If Tier-3 reranked candidates, *out_order_count > 0 and *out_order holds each candidate's index in the conversion
 * handle (free with mitsume_order_free); otherwise *out_order is NULL and *out_order_count is 0 (identity mapping). */
int32_t mitsume_conversion_fuse_three_tier(MitsumeEngine *engine, MitsumeConversion *conversion,
                                           const char *context, uint32_t limit,
                                           const MitsumeThreeTierConfig *cfg, const MitsumeLmBackend *lm,
                                           MitsumeCandidateList *out_candidates,
                                           uint32_t **out_order, size_t *out_order_count,
                                           MitsumeLmTiming *out_timing);

void mitsume_order_free(uint32_t *order, size_t count);

/* Clears Rust-side Forward DAG incremental cache metadata (call alongside backend KV clear). */
void mitsume_engine_clear_lm_cache(MitsumeEngine *engine);

/* Marks prefix KV as cached for `context` (call after async context prefill). */
int32_t mitsume_engine_mark_lm_prefix_cached(MitsumeEngine *engine, const char *context, uint32_t max_context);

/*
 * Safe Sliding-Window Prefix Promotion for Near-O(1) Long-Preedit Live Conversion (mitsume-core::prefix_window).
 * Promotes settled, high-confidence leading bunsetsu far from the cursor into left context (`effective_context`)
 * and rolls back cleanly on Backspace, edits, or context changes.
 */

typedef struct {
    char *reading;
    char *surface;
} MitsumePromotedClause;

typedef struct {
    char *effective_context;
    size_t promoted_reading_bytes;
    MitsumePromotedClause *clauses;
    size_t clause_count;
} MitsumeLiveSlice;

/* Reconciles promoted clauses with (context, reading) and returns the active window slice.
 * Free `out_slice` with mitsume_live_slice_free(). */
int32_t mitsume_engine_live_prepare(MitsumeEngine *engine, const char *context, const char *reading,
                                    MitsumeLiveSlice *out_slice);

void mitsume_live_slice_free(MitsumeLiveSlice *slice);

/* Observes a completed active-window conversion (after mitsume_conversion_fuse_three_tier) and promotes any
 * leading bunsetsu passing all 5 safety gates. Sets *out_promoted_bytes to the newly promoted byte length of
 * `active_reading` (0 if nothing was promoted on this keystroke). */
int32_t mitsume_engine_live_observe(MitsumeEngine *engine, const char *active_reading,
                                    const MitsumeConversion *conversion, size_t *out_promoted_bytes);

/* Resets all promoted live-window clauses (call on commit, cancel, or idle clear). */
void mitsume_engine_live_reset(MitsumeEngine *engine);

/*
 * Customizable UTF-8 romaji table.
 * Replaces the engine's built-in romaji table (used by mitsume_engine_compose_romaji and by English-word bridge
 * re-composition inside mitsume_conversion_open_keys). Any valid UTF-8 strings (including 4-byte non-BMP Unicode
 * scalars such as "𛀆" U+1B006, IVS, or emoji) are supported for both `keys` and `output`.
 * Opening an engine with MITSUME_ROMAJI_TABLE naming a UTF-8 TSV file loads it automatically.
 */

typedef struct {
    const char *keys;        /* UTF-8 input sequence (non-empty) */
    const char *output;      /* UTF-8 output text (non-empty) */
    const char *next_input;  /* optional UTF-8 carry-over input (NULL or "" for none) */
} MitsumeRomajiRule;

typedef struct {
    uint32_t start;          /* start Unicode scalar offset in `keys` */
    uint32_t end;            /* end Unicode scalar offset in `keys` */
    char *kana;              /* UTF-8 composed output chunk (owned; freed by mitsume_chunk_list_free) */
} MitsumeOwnedChunk;

typedef struct {
    MitsumeOwnedChunk *items;
    size_t count;
} MitsumeChunkList;

/* Replaces the engine's romaji table with `rule_count` UTF-8 rules. */
int32_t mitsume_engine_set_romaji_table(MitsumeEngine *engine, const MitsumeRomajiRule *rules, size_t rule_count);

/* Replaces the engine's romaji table by parsing UTF-8 TSV text (`keys<TAB>output[<TAB>next_input]`). */
int32_t mitsume_engine_set_romaji_table_tsv(MitsumeEngine *engine, const char *tsv);

/* Loads a UTF-8 TSV romaji table from `path` and sets it on the engine. */
int32_t mitsume_engine_load_romaji_table(MitsumeEngine *engine, const char *path);

/* Restores the engine's built-in default romaji table. */
int32_t mitsume_engine_reset_romaji_table(MitsumeEngine *engine);

/* Returns the number of active romaji rules on `engine` (0 if NULL). */
size_t mitsume_engine_romaji_rule_count(const MitsumeEngine *engine);

/* Composes UTF-8 `keys` using the engine's active romaji table. Free `*out` with mitsume_chunk_list_free(). */
int32_t mitsume_engine_compose_romaji(const MitsumeEngine *engine, const char *keys, MitsumeChunkList *out);

void mitsume_chunk_list_free(MitsumeChunkList *list);

/* The last error on this thread; valid until the next call on this thread. Never NULL. */
const char *mitsume_last_error_message(void);

#ifdef __cplusplus
}
#endif

#endif /* MITSUME_H */
