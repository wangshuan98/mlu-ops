/*************************************************************************
 * Copyright (C) [2024] by Cambricon, Inc.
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

// Preserve first-occurrence order and complex-element offsets from the host
// fftGenerateDftMatrix. All entries, including the sentinel, are initialized.
__mlu_func__ int buildFFTDftTable(const FFTKernelFactors &args,
                                  dft_table_entry *table, int *seen) {
  for (int i = 0; i <= FFT_MAX_SMALL_RADIX; ++i) seen[i] = 0;
  for (int i = 0; i <= MAX_DFT_MATRIX_NR; ++i) table[i] = {-1, -1};
  int count = 0;
  int offset =
      (MAX_DFT_MATRIX_NR + 1) * sizeof(dft_table_entry) / (2 * sizeof(float));
  for (int large = 1; large <= args.factors[0]; ++large) {
    const int start = args.factors[5 * large + 4];
    for (int small = 1; small <= args.factors[start]; ++small) {
      const int radix = args.factors[start + 4 * small];
      if (radix < 1 || radix > FFT_MAX_SMALL_RADIX) return -1;
      if (seen[radix]) continue;
      // The old host function returned NOT_SUPPORTED upon adding entry eight.
      if (count >= MAX_DFT_MATRIX_NR - 1) return -1;
      const int k_align = 64 / sizeof(float);
      const int align_k = (radix + k_align - 1) / k_align * k_align;
      table[count++] = {radix, offset};
      seen[radix] = 1;
      offset += radix * align_k;
    }
  }
  return count;
}

// Based on genSinCosVec/genSelectOffsetVec in fft_common_kernels.mlu. Phases
// stay float; gather offsets are separate integer BYTE offsets.
struct FFTDftScratch {
  float *indices;
  float *phase;
  float *cos_values;
  float *sin_values;
  float *real_row;
  float *imag_row;
  int32_t *offsets;
};

__mlu_func__ void prepareFFTDftRoots(int radix, int direction,
                                     FFTDftScratch &scratch) {
  for (int j = 0; j < radix; ++j) scratch.indices[j] = static_cast<float>(j);
  const float sign = direction == FFT_FORWARD ? -1.0f : 1.0f;
  const float scale = sign * 2.0f * static_cast<float>(FFT_PI) / radix;
  __bang_mul_scalar(scratch.phase, scratch.indices, scale, radix);
  __bang_cos(scratch.cos_values, scratch.phase, radix);
  __bang_sin(scratch.sin_values, scratch.phase, radix);
}

__mlu_func__ void generateFFTDftRow(int radix, int row, int columns, int width,
                                    bool is_c2r, FFTDftScratch &scratch) {
  __bang_write_value(scratch.real_row, width, 0.0f);
  __bang_write_value(scratch.imag_row, width, 0.0f);
  __bang_mul_scalar(scratch.phase, scratch.indices, static_cast<float>(row),
                    columns);
  __bang_rem(scratch.phase, scratch.phase, static_cast<float>(radix), columns);
  __bang_mul_scalar(scratch.phase, scratch.phase,
                    static_cast<float>(sizeof(float)), columns);
  __bang_float2int32(scratch.offsets, scratch.phase, columns, 0);
#if __BANG_ARCH__ >= 372 && __BANG_ARCH__ != 520
  __gather(scratch.real_row, scratch.cos_values,
           reinterpret_cast<uint32_t *>(scratch.offsets), sizeof(float),
           NRAM2NRAM, sizeof(float), columns);
  __gather(scratch.imag_row, scratch.sin_values,
           reinterpret_cast<uint32_t *>(scratch.offsets), sizeof(float),
           NRAM2NRAM, sizeof(float), columns);
#else
  for (int j = 0; j < columns; ++j) {
    const int index = scratch.offsets[j] / sizeof(float);
    scratch.real_row[j] = scratch.cos_values[index];
    scratch.imag_row[j] = scratch.sin_values[index];
  }
#endif
  if (is_c2r) {
    // DC is unique; a Nyquist endpoint exists only for even lengths.
    for (int j = 0; j < columns; ++j) {
      const bool is_endpoint = j == 0 || (radix % 2 == 0 && j == radix / 2);
      const float weight = is_endpoint ? 1.0f : 2.0f;
      scratch.real_row[j] *= weight;
      scratch.imag_row[j] *= -weight;
    }
  }
}
