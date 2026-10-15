#include <cstdint>
#include <cstddef>

namespace {
constexpr int kAbiVersion = 1;
}

extern "C" int npar_abi_version() { return kAbiVersion; }

extern "C" int npar_resize_bgr_1080p_to_640x360_area3(
    const std::uint8_t* src,
    int src_stride,
    std::uint8_t* dst,
    int dst_stride) {
  if (!src || !dst || src_stride < 1920 * 3 || dst_stride < 640 * 3) return -1;
  for (int y = 0; y < 360; ++y) {
    const std::uint8_t* r0 = src + (3 * y + 0) * src_stride;
    const std::uint8_t* r1 = src + (3 * y + 1) * src_stride;
    const std::uint8_t* r2 = src + (3 * y + 2) * src_stride;
    std::uint8_t* out = dst + y * dst_stride;
    for (int x = 0; x < 640; ++x) {
      const int base = x * 9;
      const int output = x * 3;
      for (int channel = 0; channel < 3; ++channel) {
        const unsigned sum =
            r0[base + channel] + r0[base + 3 + channel] + r0[base + 6 + channel] +
            r1[base + channel] + r1[base + 3 + channel] + r1[base + 6 + channel] +
            r2[base + channel] + r2[base + 3 + channel] + r2[base + 6 + channel];
        out[output + channel] = static_cast<std::uint8_t>((sum + 4u) / 9u);
      }
    }
  }
  return 0;
}
