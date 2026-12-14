#pragma once

#include "denoise.h"

#ifdef __cplusplus
extern "C" {
#endif

DENOISE_API bool denoiseSetGPU(int whichGPU);

#ifdef __cplusplus
}
#endif
