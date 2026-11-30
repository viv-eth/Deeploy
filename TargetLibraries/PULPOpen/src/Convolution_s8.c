/*
 * SPDX-FileCopyrightText: 2026 ETH Zurich and University of Bologna
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "DeeployPULPMath.h"
#include "pmsis.h"
#include "pulp_nn_utils.h"

// HWC conv into int32, split over output pixels; SIMD when C % 4 == 0
#define PULP_CONV2D_8_S8_S32_HWC(NAME, IN_TYPE, VEC_TYPE, DOTP)                \
  void NAME(const IN_TYPE *__restrict__ pSrcA, uint32_t H, uint32_t W,         \
            uint32_t C, const int8_t *__restrict__ pSrcB, uint32_t F,          \
            uint32_t P, uint32_t Q, uint32_t SP, uint32_t SQ,                  \
            const int32_t *__restrict__ pSrcBias, const bool has_bias,         \
            int32_t *__restrict__ pDstC, uint32_t pad_top,                     \
            uint32_t pad_bottom, uint32_t pad_left, uint32_t pad_right) {      \
    uint32_t H_out = (H + pad_top + pad_bottom - P) / SP + 1;                  \
    uint32_t W_out = (W + pad_left + pad_right - Q) / SQ + 1;                  \
    uint32_t pixels = H_out * W_out;                                           \
    int8_t log2Core = LOG2(NUM_CORES);                                         \
    uint32_t chunk = (pixels >> log2Core) + ((pixels & (NUM_CORES - 1)) != 0); \
    uint32_t start = MIN(chunk * pi_core_id(), pixels);                        \
    uint32_t end = MIN(start + chunk, pixels);                                 \
    uint32_t C4 = (C & 3) ? 0 : C >> 2;                                        \
    for (uint32_t pix = start; pix < end; pix++) {                             \
      int32_t h0 = (int32_t)((pix / W_out) * SP) - (int32_t)pad_top;           \
      int32_t w0 = (int32_t)((pix % W_out) * SQ) - (int32_t)pad_left;          \
      int32_t pBeg = h0 < 0 ? -h0 : 0;                                         \
      int32_t qBeg = w0 < 0 ? -w0 : 0;                                         \
      int32_t pEnd =                                                           \
          (int32_t)H - h0 < (int32_t)P ? (int32_t)H - h0 : (int32_t)P;         \
      int32_t qEnd =                                                           \
          (int32_t)W - w0 < (int32_t)Q ? (int32_t)W - w0 : (int32_t)Q;         \
      int32_t *pOut = pDstC + pix * F;                                         \
      for (uint32_t f = 0; f < F; f++) {                                       \
        int32_t sum = has_bias ? pSrcBias[f] : 0;                              \
        for (int32_t p = pBeg; p < pEnd; p++) {                                \
          for (int32_t q = qBeg; q < qEnd; q++) {                              \
            const IN_TYPE *pA =                                                \
                pSrcA + ((h0 + p) * (int32_t)W + w0 + q) * (int32_t)C;         \
            const int8_t *pB = pSrcB + ((f * P + p) * Q + q) * C;              \
            if (C4) {                                                          \
              for (uint32_t c = 0; c < C4; c++) {                              \
                sum = DOTP(((const VEC_TYPE *)pA)[c], ((const v4s *)pB)[c],    \
                           sum);                                               \
              }                                                                \
            } else {                                                           \
              for (uint32_t c = 0; c < C; c++) {                               \
                sum += (int32_t)pA[c] * (int32_t)pB[c];                        \
              }                                                                \
            }                                                                  \
          }                                                                    \
        }                                                                      \
        pOut[f] = sum;                                                         \
      }                                                                        \
    }                                                                          \
  }

PULP_CONV2D_8_S8_S32_HWC(PULP_Conv2d_s8_s8_s32_HWC, int8_t, v4s, SumDotps4)
PULP_CONV2D_8_S8_S32_HWC(PULP_Conv2d_u8_s8_s32_HWC, uint8_t, v4u, SumDotp4)
