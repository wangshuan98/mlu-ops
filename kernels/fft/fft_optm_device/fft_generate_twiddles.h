/*************************************************************************
 * Copyright (C) [2026] by Cambricon, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *************************************************************************/

#pragma once

#include <cstdint>

// All offsets and lengths in this descriptor are float elements, not bytes or
// complex elements. Small stages always use the row layout.
struct FFTTwiddleStage {
  int radix;
  int section_num;
  int butterfly_num;
  int nfft;
  int half_butterfly;
  int is_column;
  int64_t offset;
};

// FFT_MAX_TWIDDLE_STAGES bounds the number of descriptors derived from a
// valid factors array. The MPU counts them without accessing IPU NRAM.
__mlu_func__ int buildFFTTwiddleStages(const FFTKernelFactors &args,
                                       bool is_r2c, bool is_c2r, bool is_column,
                                       FFTTwiddleStage *stages, int64_t &total) {
  const int *factors = args.factors;
  int count = 0;
  total = 0;
  for (int stage = 2; stage <= factors[0]; ++stage) {
    const int radix = factors[5 * stage];
    const int butterflies = factors[5 * stage + 2];
    const int half_butterfly = is_r2c || is_c2r;
    if (stages != nullptr) {
      stages[count] = {radix,       factors[5 * stage + 1],
                       butterflies, factors[1],
                       half_butterfly, is_column,
                       total};
    }
    ++count;
    const int used = half_butterfly ? butterflies / 2 + 1 : butterflies;
    total += int64_t(2) * used * (radix - 1);
  }
  for (int stage = 1; stage <= factors[0]; ++stage) {
    const int small_offset = factors[5 * stage + 4];
    const int large_radix = factors[5 * stage];
    for (int small = 2; small <= factors[small_offset]; ++small) {
      const int index = small_offset + 4 * small;
      const int radix = factors[index];
      const int butterflies = factors[index + 2];
      // C2R reduces only large stages; R2C also reduces small stages inside
      // the first large stage. Every other small stage is a full C2C stage.
      const int half_butterfly = is_r2c && stage == 1;
      if (stages != nullptr) {
        stages[count] = {
            radix, factors[index + 1], butterflies, large_radix, half_butterfly, 0,
            total};
      }
      ++count;
      const int used = half_butterfly ? butterflies / 2 + 1 : butterflies;
      total += int64_t(2) * used * (radix - 1);
    }
  }
  return count;
}

// Generate an arbitrary interval of the concatenated per-stage [cos, sin]
// tables. Each core supplies increasing interval starts, keeping the search
// cursor monotonic even when one interval crosses multiple stages.
__mlu_func__ void generateFFTTwiddleSegment(const FFTTwiddleStage *stages,
                                            int stage_count, int &stage_cursor,
                                            float sign, const float *j_base,
                                            float *j_buf, float *phase_buf,
                                            int64_t out_start, int out_num,
                                            float *out_buf) {
  int written = 0;
  while (written < out_num && stage_cursor < stage_count) {
    const FFTTwiddleStage &stage = stages[stage_cursor];
    const int butterflies = stage.half_butterfly ? stage.butterfly_num / 2 + 1
                                                 : stage.butterfly_num;
    const int64_t cos_len = static_cast<int64_t>(butterflies) * (stage.radix - 1);
    int64_t position = out_start + written - stage.offset;
    if (position >= 2 * cos_len) {
      ++stage_cursor;
      continue;
    }
    const bool sin_flag = position >= cos_len;
    const int64_t half_pos = position - (sin_flag ? cos_len : 0);
    const int inner_len = stage.is_column ? stage.radix - 1 : butterflies;
    const int inner_pos = half_pos % inner_len;
    const int j_start = inner_pos + (stage.is_column ? 1 : 0);
    const int k_mul = half_pos / inner_len + (stage.is_column ? 0 : 1);
    const int run = (inner_len - inner_pos < out_num - written)
                        ? inner_len - inner_pos
                        : out_num - written;
    const float scalar = sign * 2.0f * static_cast<float>(FFT_PI) *
                         stage.section_num / stage.nfft;
    for (int j = 0; j < run; j += 64) {
      const int valid = run - j < 64 ? run - j : 64;
      __bang_add_scalar(j_buf, j_base, static_cast<float>(j_start + j), valid);
      __bang_mul_scalar(phase_buf, j_buf, scalar * k_mul, valid);
      if (sin_flag) {
        __bang_sin(out_buf + written + j, phase_buf, valid);
      } else {
        __bang_cos(out_buf + written + j, phase_buf, valid);
      }
    }
    written += run;
  }
}
