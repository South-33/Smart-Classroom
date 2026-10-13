#include <algorithm>
#include <cstdint>
#include <cstring>

#if defined(_WIN32)
#define NYUV_API __declspec(dllexport)
#else
#define NYUV_API __attribute__((visibility("default")))
#endif

namespace {
constexpr int kWidth = 1920;
constexpr int kHeight = 1080;
constexpr int kDetectorWidth = 640;
constexpr int kDetectorHeight = 384;
constexpr int kContentHeight = 360;
constexpr int kPadTop = 12;

// OpenCV's integer BT.601 YUV420/422 -> RGB constants. Keeping the exact
// coefficients and rounding makes this byte-identical to
// cv2.COLOR_YUV2BGR_YUY2 for the sampled source pixels.
constexpr int kCY = 1220542;
constexpr int kCUB = 2116026;
constexpr int kCUG = -409993;
constexpr int kCVG = -852492;
constexpr int kCVR = 1673527;
constexpr int kShift = 20;
constexpr int kHalf = 1 << (kShift - 1);

inline std::uint8_t saturate_u8(int value) {
    return static_cast<std::uint8_t>(
        value < 0 ? 0 : (value > 255 ? 255 : value)
    );
}

inline void convert_pixel(
    std::uint8_t y,
    std::uint8_t u,
    std::uint8_t v,
    std::uint8_t* output
) {
    const int uu = static_cast<int>(u) - 128;
    const int vv = static_cast<int>(v) - 128;
    const int yy = std::max(0, static_cast<int>(y) - 16) * kCY;
    output[0] = saturate_u8((yy + kHalf + kCUB * uu) >> kShift);
    output[1] = saturate_u8(
        (yy + kHalf + kCVG * vv + kCUG * uu) >> kShift
    );
    output[2] = saturate_u8((yy + kHalf + kCVR * vv) >> kShift);
}
}  // namespace

extern "C" {

NYUV_API int nyuv_abi_version() { return 1; }

NYUV_API int nyuv_prepare_detector_1080p_640(
    const std::uint8_t* source,
    int source_stride,
    std::uint8_t* output,
    int output_stride
) {
    if (
        source == nullptr || output == nullptr ||
        source_stride < kWidth * 2 ||
        output_stride < kDetectorWidth * 3
    ) {
        return -1;
    }

    // The exact 1920 -> 640 INTER_LINEAR mapping samples source x=3*x+1
    // and y=3*y+1. Every two destination pixels therefore consume a regular
    // six-source-pixel YUYV group:
    //   output 2k   <- source 6k+1, chroma from pair (6k,6k+1)
    //   output 2k+1 <- source 6k+4, chroma from pair (6k+4,6k+5)
    // Convert only those 230,400 pixels instead of all 691,200 pixels in the
    // retained 360 source rows.
    for (int row = 0; row < kPadTop; ++row) {
        std::memset(output + row * output_stride, 114, kDetectorWidth * 3);
    }
    for (int row = kPadTop + kContentHeight; row < kDetectorHeight; ++row) {
        std::memset(output + row * output_stride, 114, kDetectorWidth * 3);
    }

    for (int dy = 0; dy < kContentHeight; ++dy) {
        const std::uint8_t* source_row =
            source + (3 * dy + 1) * source_stride;
        std::uint8_t* output_row =
            output + (dy + kPadTop) * output_stride;
        for (int pair = 0; pair < kDetectorWidth / 2; ++pair) {
            const std::uint8_t* group = source_row + pair * 12;
            std::uint8_t* destination = output_row + pair * 6;
            convert_pixel(group[2], group[1], group[3], destination);
            convert_pixel(group[8], group[9], group[11], destination + 3);
        }
    }
    return 0;
}

}  // extern "C"
