// The pointer-table scheduler is pinned and fingerprinted by CMake before this
// explicit packed-format template instances are compiled into the optional path.
#include "moe_mmq_tab.cuh"

namespace strata::prefill::mmq {
#define LOKAI_MMQ_TAB_INSTANCE(type) \
    template bool mul_mat_q_tab_case<type>(ggml_backend_cuda_context&, \
        const mmq_args&, const mmq_x_tab&, cudaStream_t)
LOKAI_MMQ_TAB_INSTANCE(GGML_TYPE_Q2_0);
LOKAI_MMQ_TAB_INSTANCE(GGML_TYPE_Q4_K);
LOKAI_MMQ_TAB_INSTANCE(GGML_TYPE_IQ4_XS);
LOKAI_MMQ_TAB_INSTANCE(GGML_TYPE_IQ4_NL);
LOKAI_MMQ_TAB_INSTANCE(GGML_TYPE_Q8_0);
#undef LOKAI_MMQ_TAB_INSTANCE
}  // namespace strata::prefill::mmq
