#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_WIN32)
#define DP_API __declspec(dllexport)
#else
#define DP_API __attribute__((visibility("default")))
#endif

namespace {
constexpr int kSourceWidth = 1920;
constexpr int kSourceHeight = 1080;
constexpr int kOutputWidth = 640;
constexpr int kOutputHeight = 384;
constexpr int kContentHeight = 360;
constexpr int kTopPad = 12;
constexpr int kChannels = 3;
constexpr std::uint8_t kPadValue = 114;
}  // namespace

extern "C" {

DP_API int dp_abi_version() { return 1; }

DP_API int dp_prepare_bgr_1080p_640(
    const std::uint8_t* source,
    std::size_t source_stride,
    std::uint8_t* destination,
    std::size_t destination_stride) {
    if (source == nullptr || destination == nullptr ||
        source_stride < static_cast<std::size_t>(kSourceWidth * kChannels) ||
        destination_stride < static_cast<std::size_t>(kOutputWidth * kChannels)) {
        return -1;
    }

    const std::size_t output_bytes = static_cast<std::size_t>(kOutputWidth * kChannels);
    for (int y = 0; y < kTopPad; ++y) {
        std::memset(destination + static_cast<std::size_t>(y) * destination_stride,
                    kPadValue, output_bytes);
    }
    for (int y = 0; y < kContentHeight; ++y) {
        const auto* src = source +
            static_cast<std::size_t>(y * 3 + 1) * source_stride + kChannels;
        auto* dst = destination +
            static_cast<std::size_t>(y + kTopPad) * destination_stride;
        for (int x = 0; x < kOutputWidth; ++x) {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst += kChannels;
            src += kChannels * 3;
        }
    }
    for (int y = kTopPad + kContentHeight; y < kOutputHeight; ++y) {
        std::memset(destination + static_cast<std::size_t>(y) * destination_stride,
                    kPadValue, output_bytes);
    }
    return 0;
}

}  // extern "C"
