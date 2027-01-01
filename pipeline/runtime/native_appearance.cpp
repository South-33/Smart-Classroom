#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(_WIN32)
#define NA_API __declspec(dllexport)
#else
#define NA_API __attribute__((visibility("default")))
#endif

namespace {
constexpr int kAbiVersion = 1;
constexpr int kTargetSampleGrid = 10;

struct ScratchBuffers {
    std::vector<std::uint8_t> bgr;
    std::vector<std::uint8_t> lab;
    std::vector<int> counts;
    std::vector<std::uint8_t> ch[3];
};

inline int compute_median_rounded(std::uint8_t* values, int n) {
    const int half = n / 2;
    std::nth_element(values, values + half, values + n);
    if ((n & 1) != 0) {
        return static_cast<int>(values[half]);
    }
    const std::uint8_t low = *std::max_element(values, values + half);
    const std::uint8_t high = values[half];
    return static_cast<int>(std::nearbyint(
        0.5 * (static_cast<double>(low) + static_cast<double>(high))));
}
}  // namespace

extern "C" {

NA_API int na_abi_version() { return kAbiVersion; }

NA_API int na_extract_lab_batch(
    const std::uint8_t* frame_bgr,
    int frame_height,
    int frame_width,
    int frame_stride,
    const std::int32_t* boxes,
    const std::uint8_t* include_std,
    int count,
    std::int32_t* out_med,
    std::int32_t* out_std) {
    if (frame_bgr == nullptr || boxes == nullptr || include_std == nullptr ||
        out_med == nullptr || out_std == nullptr ||
        frame_height <= 0 || frame_width <= 0 ||
        frame_stride < frame_width * 3 || count < 0) {
        return -1;
    }
    if (count == 0) {
        return 0;
    }

    thread_local ScratchBuffers scratch;
    scratch.counts.resize(static_cast<std::size_t>(count));

    int total_pixels = 0;
    int max_pixels = 0;
    for (int i = 0; i < count; ++i) {
        const int x1 = boxes[i * 4 + 0];
        const int y1 = boxes[i * 4 + 1];
        const int x2 = boxes[i * 4 + 2];
        const int y2 = boxes[i * 4 + 3];
        if (x1 < 0 || y1 < 0 || x2 > frame_width || y2 > frame_height ||
            x2 <= x1 || y2 <= y1) {
            return -2;
        }
        const int h = y2 - y1;
        const int w = x2 - x1;
        const int step_y = std::max(1, h / kTargetSampleGrid);
        const int step_x = std::max(1, w / kTargetSampleGrid);
        const int ny = (h + step_y - 1) / step_y;
        const int nx = (w + step_x - 1) / step_x;
        const int n = ny * nx;
        scratch.counts[static_cast<std::size_t>(i)] = n;
        total_pixels += n;
        if (n > max_pixels) {
            max_pixels = n;
        }
    }

    if (total_pixels <= 0) {
        return 0;
    }

    scratch.bgr.resize(static_cast<std::size_t>(total_pixels) * 3);
    scratch.lab.resize(static_cast<std::size_t>(total_pixels) * 3);
    for (int c = 0; c < 3; ++c) {
        if (static_cast<int>(scratch.ch[c].size()) < max_pixels) {
            scratch.ch[c].resize(static_cast<std::size_t>(max_pixels));
        }
    }

    std::uint8_t* dst = scratch.bgr.data();
    for (int i = 0; i < count; ++i) {
        const int x1 = boxes[i * 4 + 0];
        const int y1 = boxes[i * 4 + 1];
        const int x2 = boxes[i * 4 + 2];
        const int y2 = boxes[i * 4 + 3];
        const int step_y = std::max(1, (y2 - y1) / kTargetSampleGrid);
        const int step_x = std::max(1, (x2 - x1) / kTargetSampleGrid);
        for (int y = y1; y < y2; y += step_y) {
            const std::uint8_t* row =
                frame_bgr + static_cast<std::size_t>(y) * static_cast<std::size_t>(frame_stride);
            for (int x = x1; x < x2; x += step_x) {
                const std::uint8_t* px = row + x * 3;
                dst[0] = px[0];
                dst[1] = px[1];
                dst[2] = px[2];
                dst += 3;
            }
        }
    }

    cv::Mat bgr_mat(1, total_pixels, CV_8UC3, scratch.bgr.data());
    cv::Mat lab_mat(1, total_pixels, CV_8UC3, scratch.lab.data());
    cv::cvtColor(bgr_mat, lab_mat, cv::COLOR_BGR2Lab);

    const std::uint8_t* lab_ptr = scratch.lab.data();
    for (int i = 0; i < count; ++i) {
        const int n = scratch.counts[static_cast<std::size_t>(i)];
        std::uint8_t* c0 = scratch.ch[0].data();
        std::uint8_t* c1 = scratch.ch[1].data();
        std::uint8_t* c2 = scratch.ch[2].data();
        const bool want_std = include_std[i] != 0;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        float sum2 = 0.0f;
        for (int k = 0; k < n; ++k) {
            const std::uint8_t v0 = lab_ptr[k * 3 + 0];
            const std::uint8_t v1 = lab_ptr[k * 3 + 1];
            const std::uint8_t v2 = lab_ptr[k * 3 + 2];
            c0[k] = v0;
            c1[k] = v1;
            c2[k] = v2;
            if (want_std) {
                sum0 += static_cast<float>(v0);
                sum1 += static_cast<float>(v1);
                sum2 += static_cast<float>(v2);
            }
        }
        lab_ptr += n * 3;

        if (want_std) {
            const float inv_n = 1.0f / static_cast<float>(n);
            const float m0 = sum0 * inv_n;
            const float m1 = sum1 * inv_n;
            const float m2 = sum2 * inv_n;
            float sq0 = 0.0f;
            float sq1 = 0.0f;
            float sq2 = 0.0f;
            for (int k = 0; k < n; ++k) {
                const float d0 = static_cast<float>(c0[k]) - m0;
                const float d1 = static_cast<float>(c1[k]) - m1;
                const float d2 = static_cast<float>(c2[k]) - m2;
                sq0 += d0 * d0;
                sq1 += d1 * d1;
                sq2 += d2 * d2;
            }
            out_std[i * 3 + 0] = static_cast<std::int32_t>(
                std::nearbyint(static_cast<double>(std::sqrt(sq0 * inv_n))));
            out_std[i * 3 + 1] = static_cast<std::int32_t>(
                std::nearbyint(static_cast<double>(std::sqrt(sq1 * inv_n))));
            out_std[i * 3 + 2] = static_cast<std::int32_t>(
                std::nearbyint(static_cast<double>(std::sqrt(sq2 * inv_n))));
        }

        out_med[i * 3 + 0] = compute_median_rounded(c0, n);
        out_med[i * 3 + 1] = compute_median_rounded(c1, n);
        out_med[i * 3 + 2] = compute_median_rounded(c2, n);
    }

    return 0;
}

}  // extern "C"
