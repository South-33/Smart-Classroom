#include <cmath>
#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#if defined(_WIN32)
#define NOV_API __declspec(dllexport)
#else
#define NOV_API __attribute__((visibility("default")))
#endif

namespace {

constexpr int kAbiVersion = 1;
constexpr int kPersonBoxThickness = 2;
constexpr double kPoseConfidence = 0.35;

constexpr int kCocoSkeleton[16][2] = {
    {0, 1},
    {0, 2},
    {1, 3},
    {2, 4},
    {5, 6},
    {5, 7},
    {7, 9},
    {6, 8},
    {8, 10},
    {5, 11},
    {6, 12},
    {11, 12},
    {11, 13},
    {13, 15},
    {12, 14},
    {14, 16},
};

}  // namespace

extern "C" {

NOV_API int nov_abi_version() {
  return kAbiVersion;
}

NOV_API int nov_draw_poses_and_boxes(
    uint8_t* frame_data,
    int frame_height,
    int frame_width,
    int frame_stride,
    int n_items,
    const int32_t* boxes,
    const uint8_t* box_colors,
    int show_boxes,
    const int32_t* pose_offsets,
    const double* pose_kpts,
    int show_pose,
    double scale) {
  if (!frame_data || frame_height <= 0 || frame_width <= 0 ||
      frame_stride < frame_width * 3 || n_items <= 0) {
    return -1;
  }
  if (show_boxes && (!boxes || !box_colors)) {
    return -1;
  }
  if (show_pose && !pose_offsets) {
    return -1;
  }

  cv::Mat canvas(
      frame_height,
      frame_width,
      CV_8UC3,
      frame_data,
      static_cast<size_t>(frame_stride));

  const cv::Scalar link_color(255, 170, 40);
  const cv::Scalar point_color(255, 210, 80);

  thread_local std::vector<cv::Point> pts;
  thread_local std::vector<double> confs;

  for (int i = 0; i < n_items; ++i) {
    if (show_pose) {
      const int start = pose_offsets[i];
      const int end = pose_offsets[i + 1];
      const int n_pts = end - start;
      if (n_pts > 0 && pose_kpts != nullptr) {
        pts.resize(static_cast<size_t>(n_pts));
        confs.resize(static_cast<size_t>(n_pts));
        for (int k = 0; k < n_pts; ++k) {
          const double* kp = pose_kpts + static_cast<size_t>(start + k) * 3;
          pts[static_cast<size_t>(k)] = cv::Point(
              static_cast<int>(std::nearbyint(kp[0] * scale)),
              static_cast<int>(std::nearbyint(kp[1] * scale)));
          confs[static_cast<size_t>(k)] = kp[2];
        }
        for (int e = 0; e < 16; ++e) {
          const int a = kCocoSkeleton[e][0];
          const int b = kCocoSkeleton[e][1];
          if (a >= n_pts || b >= n_pts ||
              confs[static_cast<size_t>(a)] < kPoseConfidence ||
              confs[static_cast<size_t>(b)] < kPoseConfidence) {
            continue;
          }
          cv::line(
              canvas,
              pts[static_cast<size_t>(a)],
              pts[static_cast<size_t>(b)],
              link_color,
              1,
              cv::LINE_AA);
        }
        for (int k = 0; k < n_pts; ++k) {
          if (confs[static_cast<size_t>(k)] >= kPoseConfidence) {
            cv::circle(
                canvas,
                pts[static_cast<size_t>(k)],
                2,
                point_color,
                -1,
                cv::LINE_AA);
          }
        }
      }
    }

    if (show_boxes) {
      const int32_t* b = boxes + static_cast<size_t>(i) * 4;
      const uint8_t* c = box_colors + static_cast<size_t>(i) * 3;
      cv::rectangle(
          canvas,
          cv::Point(b[0], b[1]),
          cv::Point(b[2], b[3]),
          cv::Scalar(c[0], c[1], c[2]),
          kPersonBoxThickness,
          cv::LINE_8);
    }
  }

  return 0;
}

}  // extern "C"
