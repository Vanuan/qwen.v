// kernels_all.cu — unity translation unit.
//
// nvcc refuses more than one input file for a non-link phase:
//   "nvcc fatal : A single input file is required for a non-link phase
//    when an outputfile is specified"
// so --cubin and --ptx both consume only this file.

#include "api.h"
#include "gemv_sm61.cu"
#include "hc_mix_sm61.cu"
#include "router_sm61.cu"
#include "qsa_sm61.cu"
#include "ple_sm61.cu"
#include "gdn_sm61.cu"
#include "prefill_sm61.cu"
#include "gguf_sm61.cu"
#include "aux_sm61.cu"
