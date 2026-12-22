typedef unsigned char uint8_t;
typedef short int16_t;
typedef int int32_t;
typedef long long int64_t;

extern "C" __global__ void rgb_to_gray(const uint8_t* source, uint8_t* output, int64_t count) {
  int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  float r = __fmul_rn(0.2989f, (float)source[index * 3]);
  float g = __fmul_rn(0.587f, (float)source[index * 3 + 1]);
  float b = __fmul_rn(0.114f, (float)source[index * 3 + 2]);
  output[index] = (uint8_t)__fadd_rn(__fadd_rn(r, g), b);
}

extern "C" __global__ void normalize_rgb(const uint8_t* source, float* output, int64_t count) {
  int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const float mean[3] = {0.485f, 0.456f, 0.406f};
  const float std[3] = {0.229f, 0.224f, 0.225f};
  float value = __fdiv_rn((float)source[index], 255.0f);
  value = __fsub_rn(value, mean[index % 3]);
  output[index] = __fdiv_rn(value, std[index % 3]);
}

extern "C" __global__ void resize_horizontal(
    const uint8_t* source, uint8_t* output, const int32_t* starts,
    const int32_t* counts, const int16_t* weights, int64_t frame_offset,
    int32_t source_top, int32_t rows, int32_t width, int32_t out_width,
    int32_t channels, int32_t taps, int32_t precision) {
  int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t elements = (int64_t)rows * out_width * channels;
  if (index >= elements) return;
  int32_t channel = index % channels;
  int32_t x = (index / channels) % out_width;
  int32_t y = index / ((int64_t)out_width * channels);
  int64_t first = frame_offset + ((int64_t)(source_top + y) * width + starts[x]) * channels + channel;
  int32_t value = 1 << (precision - 1);
  for (int32_t k = 0; k < counts[x]; ++k)
    value += (int32_t)source[first + (int64_t)k * channels] * weights[(int64_t)x * taps + k];
  value >>= precision;
  output[index] = value < 0 ? 0 : value > 255 ? 255 : value;
}

extern "C" __global__ void resize_vertical(
    const uint8_t* source, uint8_t* output, const int32_t* starts,
    const int32_t* counts, const int16_t* weights, int64_t frame_offset,
    int32_t source_top, int32_t top, int32_t bottom, int32_t out_width,
    int32_t channels, int32_t taps, int32_t precision) {
  int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t row_bytes = (int64_t)out_width * channels;
  if (index >= (int64_t)(bottom - top) * row_bytes) return;
  int32_t y = top + index / row_bytes;
  int64_t column = index % row_bytes;
  int64_t first = (int64_t)(starts[y] - source_top) * row_bytes + column;
  int32_t value = 1 << (precision - 1);
  for (int32_t k = 0; k < counts[y]; ++k)
    value += (int32_t)source[first + (int64_t)k * row_bytes] * weights[(int64_t)y * taps + k];
  value >>= precision;
  output[frame_offset + (int64_t)y * row_bytes + column] = value < 0 ? 0 : value > 255 ? 255 : value;
}
