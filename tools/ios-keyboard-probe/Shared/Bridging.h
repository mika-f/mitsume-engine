#include <os/proc.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// crates/mitsume-ggml/src/ffi.rs
typedef struct GgmlRuntime GgmlRuntime;
typedef struct { const char *model_dir; int32_t device_mode; int32_t lm_quant; int32_t n_threads; } MitsumeGgmlConfig;
typedef struct { char *text; float score; bool english; bool user; } MitsumeGgmlCandidate;
typedef struct { MitsumeGgmlCandidate *items; size_t count; } MitsumeGgmlCandidateList;
GgmlRuntime *mitsume_ggml_open(const MitsumeGgmlConfig *cfg);
void mitsume_ggml_close(GgmlRuntime *rt);
void mitsume_ggml_reset_live(GgmlRuntime *rt);
int32_t mitsume_ggml_convert_live(GgmlRuntime *rt, const char *context, const char *reading, uint32_t limit,
                                  MitsumeGgmlCandidateList *out);
void mitsume_ggml_candidate_list_free(MitsumeGgmlCandidateList *list);
