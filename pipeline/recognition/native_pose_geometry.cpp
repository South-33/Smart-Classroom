#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(_WIN32)
#define NPG_API __declspec(dllexport)
#else
#define NPG_API __attribute__((visibility("default")))
#endif

namespace {
constexpr float kTargetPoints[6] = {
    38.2946f, 51.6963f,
    73.5318f, 51.5014f,
    56.0252f, 71.7366f,
};
constexpr float kFacePoints[10] = {
    38.2946f, 51.6963f,
    73.5318f, 51.5014f,
    56.0252f, 71.7366f,
    41.5493f, 92.3655f,
    70.7299f, 92.2041f,
};
}  // namespace

extern "C" {

NPG_API int npg_abi_version() { return 1; }

NPG_API int npg_geometry(
    const float* points,
    const std::int32_t* boxes,
    int count,
    int frame_width,
    int frame_height,
    double min_confidence,
    double min_eye_ratio,
    double max_nose_ratio,
    float* ordered_out,
    double* transforms,
    float* predicted,
    std::int32_t* face_boxes,
    double* confidence_out,
    double* score_out,
    std::uint8_t* status) {
    if (points == nullptr || boxes == nullptr || count < 0 || frame_width <= 0 ||
        frame_height <= 0 || ordered_out == nullptr || transforms == nullptr ||
        predicted == nullptr || face_boxes == nullptr || confidence_out == nullptr ||
        score_out == nullptr || status == nullptr) {
        return -1;
    }

    cv::Mat target(3, 2, CV_32F, const_cast<float*>(kTargetPoints));
    cv::Mat canonical(1, 5, CV_32FC2, const_cast<float*>(kFacePoints));
    for (int index = 0; index < count; ++index) {
        const float* input = points + index * 9;
        float source_data[6] = {
            input[0], input[1], input[3], input[4], input[6], input[7],
        };
        float confidence[3] = {input[2], input[5], input[8]};
        bool finite = true;
        for (float value : source_data) finite = finite && std::isfinite(value);
        for (float value : confidence) finite = finite && std::isfinite(value);
        if (!finite) {
            status[index] = 1;
            continue;
        }
        if (source_data[0] > source_data[2]) {
            std::swap(source_data[0], source_data[2]);
            std::swap(source_data[1], source_data[3]);
            std::swap(confidence[0], confidence[1]);
        }
        std::memcpy(ordered_out + index * 6, source_data, sizeof(source_data));

        const float minimum_confidence =
            std::min(confidence[0], std::min(confidence[1], confidence[2]));
        confidence_out[index] = static_cast<double>(minimum_confidence);
        if (static_cast<double>(minimum_confidence) < min_confidence) {
            status[index] = 2;
            continue;
        }

        const double track_width = std::max(
            1.0,
            static_cast<double>(boxes[index * 4 + 2] - boxes[index * 4 + 0]));
        const float eye_dx = source_data[0] - source_data[2];
        const float eye_dy = source_data[1] - source_data[3];
        const float eye_span_float = std::sqrt(eye_dx * eye_dx + eye_dy * eye_dy);
        const double eye_span = static_cast<double>(eye_span_float);
        if (eye_span < std::max(20.0, track_width * min_eye_ratio)) {
            status[index] = 3;
            continue;
        }
        const float eye_mid_x = (source_data[0] + source_data[2]) * 0.5f;
        const double nose_offset_ratio =
            std::abs(static_cast<double>(source_data[4]) - static_cast<double>(eye_mid_x)) /
            std::max(eye_span, 1e-6);
        if (max_nose_ratio >= 0.0 && nose_offset_ratio > max_nose_ratio) {
            status[index] = 4;
            continue;
        }

        cv::Mat source(3, 2, CV_32F, source_data);
        cv::Mat transform = cv::estimateAffinePartial2D(
            source,
            target,
            cv::noArray(),
            cv::LMEDS,
            3.0,
            2000,
            0.99,
            0);
        if (transform.empty() || !cv::checkRange(transform)) {
            status[index] = 5;
            continue;
        }
        std::memcpy(
            transforms + index * 6,
            transform.ptr<double>(),
            6 * sizeof(double));
        cv::Mat inverse;
        cv::invertAffineTransform(transform, inverse);
        cv::Mat output;
        cv::transform(canonical, output, inverse);
        if (!cv::checkRange(output)) {
            status[index] = 5;
            continue;
        }
        const float* landmarks = output.ptr<float>();
        std::memcpy(predicted + index * 10, landmarks, 10 * sizeof(float));

        float min_x = landmarks[0];
        float max_x = landmarks[0];
        float min_y = landmarks[1];
        float max_y = landmarks[1];
        for (int point = 1; point < 5; ++point) {
            min_x = std::min(min_x, landmarks[point * 2]);
            max_x = std::max(max_x, landmarks[point * 2]);
            min_y = std::min(min_y, landmarks[point * 2 + 1]);
            max_y = std::max(max_y, landmarks[point * 2 + 1]);
        }
        int x1 = static_cast<int>(std::nearbyint(static_cast<double>(min_x) - eye_span * 0.34));
        int x2 = static_cast<int>(std::nearbyint(static_cast<double>(max_x) + eye_span * 0.34));
        int y1 = static_cast<int>(std::nearbyint(static_cast<double>(min_y) - eye_span * 0.62));
        int y2 = static_cast<int>(std::nearbyint(static_cast<double>(max_y) + eye_span * 0.44));
        x1 = std::max(0, std::min(frame_width - 1, x1));
        y1 = std::max(0, std::min(frame_height - 1, y1));
        x2 = std::max(x1 + 1, std::min(frame_width, x2));
        y2 = std::max(y1 + 1, std::min(frame_height, y2));
        face_boxes[index * 4 + 0] = x1;
        face_boxes[index * 4 + 1] = y1;
        face_boxes[index * 4 + 2] = x2;
        face_boxes[index * 4 + 3] = y2;
        score_out[index] = static_cast<double>(minimum_confidence) * eye_span;
        status[index] = 0;
    }
    return 0;
}

}  // extern "C"
