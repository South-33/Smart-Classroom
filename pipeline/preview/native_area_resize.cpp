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
    // Split a 3x3 box into column sums and one final rounded mean. A small
    // planar tile lets the compiler vectorize both loops without an image copy.
    constexpr int tile = 16;
    static_assert(640 % tile == 0);
    for (int x = 0; x < 640; x += tile) {
      alignas(64) std::uint16_t sums[3][tile * 3];
      for (int dx = 0; dx < tile * 3; ++dx) {
        for (int c = 0; c < 3; ++c) {
          const int i = x * 9 + dx * 3 + c;
          sums[c][dx] = r0[i] + r1[i] + r2[i];
        }
      }
      for (int dx = 0; dx < tile; ++dx) {
        for (int c = 0; c < 3; ++c) {
          const auto* p = sums[c] + 3 * dx;
          const std::uint16_t sum = p[0] + p[1] + p[2];
          out[(x + dx) * 3 + c] = static_cast<std::uint8_t>((sum + 4u) / 9u);
        }
      }
    }
  }
  return 0;
}
