#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define TT_API __declspec(dllexport)
#else
#define TT_API __attribute__((visibility("default")))
#endif

namespace {

constexpr int kNew = 0;
constexpr int kTracked = 1;
constexpr int kLost = 2;
constexpr int kRemoved = 3;
constexpr double kPositionWeight = 1.0 / 20.0;
constexpr double kVelocityWeight = 1.0 / 160.0;

struct Config {
    float high_thresh;
    float low_thresh;
    float new_track_thresh;
    int track_buffer;
    float match_thresh;
    float conf_weight;
    float angle_weight;
    float penalty_low;
    float reduce_step;
    float tai_thresh;
    int min_track_len;
    int use_oru;
    int use_ocr;
    float biou_pad;
    int unconfirmed_grace;
};

struct Detection {
    std::array<float, 4> tlwh{};
    float score = 0.0F;
    float cls = 0.0F;
    int index = 0;

    std::array<float, 4> xyxy() const {
        auto out = tlwh;
        out[2] += out[0];
        out[3] += out[1];
        return out;
    }

    std::array<float, 4> xywh() const {
        auto out = tlwh;
        out[0] += out[2] / 2.0F;
        out[1] += out[3] / 2.0F;
        return out;
    }
};

struct HistoryBox {
    int frame_id = 0;
    std::array<double, 4> values{};
    bool float32_source = false;
};

struct Track {
    std::int64_t id = 0;
    bool is_activated = false;
    int state = kNew;
    float score = 0.0F;
    float prev_score = 0.0F;
    int start_frame = 0;
    int frame_id = 0;
    int tracklet_len = 0;
    float cls = 0.0F;
    int index = 0;
    std::array<double, 8> mean{};
    std::array<double, 64> covariance{};
    std::array<float, 8> velocity{};
    std::array<HistoryBox, 4> history{};
    int history_size = 0;
    int association_stage = 1;  // new, main, unconfirmed
    float association_cost = std::numeric_limits<float>::quiet_NaN();
    float association_margin = std::numeric_limits<float>::quiet_NaN();
    bool association_reciprocal = false;
    // Hybrid-TrackTrack++ state (ORU / OCR / unconfirmed grace)
    std::array<double, 8> saved_mean{};
    std::array<double, 64> saved_covariance{};
    std::array<float, 4> last_obs_xywh{};
    std::array<float, 4> last_obs_xyxy{};
    int last_obs_frame = 0;
    bool has_saved_kf = false;
    int unconfirmed_missed = 0;
};

std::int64_t g_next_id = 0;

inline float f32(double value) {
    return static_cast<float>(value);
}

std::array<float, 4> detection_tlwh_from_row(const float* row) {
    const float center_x = (row[0] + row[2]) / 2.0F;
    const float center_y = (row[1] + row[3]) / 2.0F;
    const float width = row[2] - row[0];
    const float height = row[3] - row[1];
    return {
        center_x - width / 2.0F,
        center_y - height / 2.0F,
        width,
        height,
    };
}

std::array<double, 4> track_xyxy_double(const Track& track) {
    const double half_w = track.mean[2] / 2.0;
    const double half_h = track.mean[3] / 2.0;
    return {
        track.mean[0] - half_w,
        track.mean[1] - half_h,
        track.mean[0] + half_w,
        track.mean[1] + half_h,
    };
}

std::array<float, 4> track_xyxy_float(const Track& track) {
    const auto box = track_xyxy_double(track);
    return {f32(box[0]), f32(box[1]), f32(box[2]), f32(box[3])};
}

void append_history(Track& track, int frame_id, const std::array<double, 4>& box, bool float32_source) {
    if (track.history_size < 4) {
        track.history[track.history_size++] = HistoryBox{frame_id, box, float32_source};
        return;
    }
    for (int i = 1; i < 4; ++i) {
        track.history[i - 1] = track.history[i];
    }
    track.history[3] = HistoryBox{frame_id, box, float32_source};
}

HistoryBox history_box(const Track& track, int frame_id, int dt) {
    const int target = frame_id - dt;
    for (int i = 0; i < track.history_size; ++i) {
        if (track.history[i].frame_id == target) {
            return track.history[i];
        }
    }
    if (track.history_size > 0) {
        return track.history[track.history_size - 1];
    }
    return HistoryBox{frame_id, track_xyxy_double(track), false};
}

void kalman_initiate(Track& track, const std::array<float, 4>& measurement) {
    for (int i = 0; i < 4; ++i) {
        track.mean[i] = static_cast<double>(measurement[i]);
        track.mean[i + 4] = 0.0;
    }
    track.covariance.fill(0.0);
    const double width = track.mean[2];
    const double height = track.mean[3];
    const std::array<double, 8> stddev = {
        2.0 * kPositionWeight * width,
        2.0 * kPositionWeight * height,
        2.0 * kPositionWeight * width,
        2.0 * kPositionWeight * height,
        10.0 * kVelocityWeight * width,
        10.0 * kVelocityWeight * height,
        10.0 * kVelocityWeight * width,
        10.0 * kVelocityWeight * height,
    };
    for (int i = 0; i < 8; ++i) {
        track.covariance[i * 8 + i] = stddev[i] * stddev[i];
    }
}

void kalman_predict(Track& track) {
    if (track.state != kTracked) {
        track.mean[6] = 0.0;
        track.mean[7] = 0.0;
    }
    const double width = track.mean[2];
    const double height = track.mean[3];
    const std::array<double, 8> stddev = {
        kPositionWeight * width,
        kPositionWeight * height,
        kPositionWeight * width,
        kPositionWeight * height,
        kVelocityWeight * width,
        kVelocityWeight * height,
        kVelocityWeight * width,
        kVelocityWeight * height,
    };

    std::array<double, 64> left{};
    for (int row = 0; row < 8; ++row) {
        for (int col = 0; col < 8; ++col) {
            left[row * 8 + col] = track.covariance[row * 8 + col];
            if (row < 4) {
                left[row * 8 + col] += track.covariance[(row + 4) * 8 + col];
            }
        }
    }
    std::array<double, 64> predicted{};
    for (int row = 0; row < 8; ++row) {
        for (int col = 0; col < 8; ++col) {
            predicted[row * 8 + col] = left[row * 8 + col];
            if (col < 4) {
                predicted[row * 8 + col] += left[row * 8 + col + 4];
            }
        }
    }
    for (int i = 0; i < 8; ++i) {
        predicted[i * 8 + i] += stddev[i] * stddev[i];
    }
    for (int i = 0; i < 4; ++i) {
        track.mean[i] += track.mean[i + 4];
    }
    track.covariance = predicted;
}

bool solve_4x8(std::array<double, 16> matrix, std::array<double, 32>& rhs) {
    for (int pivot_col = 0; pivot_col < 4; ++pivot_col) {
        int pivot_row = pivot_col;
        double pivot_abs = std::abs(matrix[pivot_col * 4 + pivot_col]);
        for (int row = pivot_col + 1; row < 4; ++row) {
            const double candidate = std::abs(matrix[row * 4 + pivot_col]);
            if (candidate > pivot_abs) {
                pivot_abs = candidate;
                pivot_row = row;
            }
        }
        if (!(pivot_abs > 0.0)) {
            return false;
        }
        if (pivot_row != pivot_col) {
            for (int col = 0; col < 4; ++col) {
                std::swap(matrix[pivot_col * 4 + col], matrix[pivot_row * 4 + col]);
            }
            for (int col = 0; col < 8; ++col) {
                std::swap(rhs[pivot_col * 8 + col], rhs[pivot_row * 8 + col]);
            }
        }
        const double pivot = matrix[pivot_col * 4 + pivot_col];
        for (int row = pivot_col + 1; row < 4; ++row) {
            matrix[row * 4 + pivot_col] /= pivot;
            const double factor = matrix[row * 4 + pivot_col];
            for (int col = pivot_col + 1; col < 4; ++col) {
                matrix[row * 4 + col] -= factor * matrix[pivot_col * 4 + col];
            }
            for (int col = 0; col < 8; ++col) {
                rhs[row * 8 + col] -= factor * rhs[pivot_col * 8 + col];
            }
        }
    }
    for (int row = 3; row >= 0; --row) {
        const double diagonal = matrix[row * 4 + row];
        for (int col = 0; col < 8; ++col) {
            double value = rhs[row * 8 + col];
            for (int inner = row + 1; inner < 4; ++inner) {
                value -= matrix[row * 4 + inner] * rhs[inner * 8 + col];
            }
            rhs[row * 8 + col] = value / diagonal;
        }
    }
    return true;
}

bool kalman_update(Track& track, const std::array<float, 4>& measurement, float confidence) {
    std::array<double, 16> projected{};
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            projected[row * 4 + col] = track.covariance[row * 8 + col];
        }
    }
    const double width = track.mean[2];
    const double height = track.mean[3];
    const std::array<double, 4> stddev = {
        kPositionWeight * width,
        kPositionWeight * height,
        kPositionWeight * width,
        kPositionWeight * height,
    };
    const double noise_scale = std::max(1.0 - static_cast<double>(confidence), 0.05);
    for (int i = 0; i < 4; ++i) {
        projected[i * 4 + i] += stddev[i] * stddev[i] * noise_scale;
    }

    std::array<double, 32> solved{};
    for (int projected_row = 0; projected_row < 4; ++projected_row) {
        for (int state = 0; state < 8; ++state) {
            solved[projected_row * 8 + state] = track.covariance[state * 8 + projected_row];
        }
    }
    if (!solve_4x8(projected, solved)) {
        return false;
    }

    std::array<double, 32> gain{};
    for (int state = 0; state < 8; ++state) {
        for (int obs = 0; obs < 4; ++obs) {
            gain[state * 4 + obs] = solved[obs * 8 + state];
        }
    }

    std::array<double, 4> innovation{};
    for (int i = 0; i < 4; ++i) {
        innovation[i] = static_cast<double>(measurement[i]) - track.mean[i];
    }
    std::array<double, 8> new_mean = track.mean;
    for (int state = 0; state < 8; ++state) {
        double delta = 0.0;
        for (int obs = 0; obs < 4; ++obs) {
            delta += innovation[obs] * gain[state * 4 + obs];
        }
        new_mean[state] += delta;
    }

    std::array<double, 32> gain_projected{};
    for (int row = 0; row < 8; ++row) {
        for (int col = 0; col < 4; ++col) {
            double value = 0.0;
            for (int inner = 0; inner < 4; ++inner) {
                value += gain[row * 4 + inner] * projected[inner * 4 + col];
            }
            gain_projected[row * 4 + col] = value;
        }
    }
    std::array<double, 64> correction{};
    for (int row = 0; row < 8; ++row) {
        for (int col = 0; col < 8; ++col) {
            double value = 0.0;
            for (int inner = 0; inner < 4; ++inner) {
                value += gain_projected[row * 4 + inner] * gain[col * 4 + inner];
            }
            correction[row * 8 + col] = value;
        }
    }
    for (int i = 0; i < 64; ++i) {
        track.covariance[i] -= correction[i];
    }
    track.mean = new_mean;
    return true;
}

float iou(const std::array<float, 4>& a, const std::array<float, 4>& b) {
    const float iw = std::max(0.0F, std::min(a[2], b[2]) - std::max(a[0], b[0]));
    const float ih = std::max(0.0F, std::min(a[3], b[3]) - std::max(a[1], b[1]));
    const float intersection = iw * ih;
    const float area_a = (a[2] - a[0]) * (a[3] - a[1]);
    const float area_b = (b[2] - b[0]) * (b[3] - b[1]);
    return intersection / (area_a + area_b - intersection + 1.0e-7F);
}

std::array<float, 4> expand_box(const std::array<float, 4>& b, float pad) {
    const float w = std::max(1.0F, b[2] - b[0]);
    const float h = std::max(1.0F, b[3] - b[1]);
    return {b[0] - pad * w, b[1] - pad * h, b[2] + pad * w, b[3] + pad * h};
}

float height_iou(const std::array<float, 4>& a, const std::array<float, 4>& b) {
    const float h_over = std::min(a[3], b[3]) - std::max(a[1], b[1]);
    const float h_union = std::max(a[3], b[3]) - std::min(a[1], b[1]);
    return std::clamp(h_over / (h_union + 1.0e-9F), 0.0F, 1.0F);
}

// Tiny 12 -> 32 -> 1 learned pairwise cost MLP (449 floats, <0.03 ms/frame)
struct CostMLP {
    static constexpr int kIn = 12;
    static constexpr int kHidden = 32;
    static constexpr int kParamCount = kIn * kHidden + kHidden + kHidden + 1;
    bool enabled = false;
    float alpha = 0.0F;
    std::array<float, kParamCount> w{};

    float eval(const std::array<float, kIn>& x) const {
        const float* w1 = w.data();
        const float* b1 = w1 + kIn * kHidden;
        const float* w2 = b1 + kHidden;
        const float b2 = w2[kHidden];
        float logit = b2;
        for (int h = 0; h < kHidden; ++h) {
            float acc = b1[h];
            const float* row = w1 + h * kIn;
            for (int i = 0; i < kIn; ++i) acc += row[i] * x[i];
            if (acc > 0.0F) logit += w2[h] * acc;
        }
        const float clamped = std::clamp(logit, -15.0F, 15.0F);
        return 1.0F / (1.0F + std::exp(-clamped));
    }
};

struct CostMatrix {
    int rows = 0;
    int cols = 0;
    std::vector<float> values;

    float& at(int row, int col) { return values[static_cast<std::size_t>(row) * cols + col]; }
    float at(int row, int col) const { return values[static_cast<std::size_t>(row) * cols + col]; }
};

struct MatchResult {
    std::vector<std::pair<int, int>> matches;
    std::vector<int> unmatched_tracks;
    std::vector<int> unmatched_dets;
};

void record_association(Track& track, const CostMatrix& cost, int row, int col, int stage) {
    const float chosen = cost.at(row, col);
    float rival = std::numeric_limits<float>::infinity();
    int best_col = 0;
    for (int j = 0; j < cost.cols; ++j) {
        if (cost.at(row, j) < cost.at(row, best_col)) best_col = j;
        if (j != col) rival = std::min(rival, cost.at(row, j));
    }
    int best_row = 0;
    for (int i = 0; i < cost.rows; ++i) {
        if (cost.at(i, col) < cost.at(best_row, col)) best_row = i;
        if (i != row) rival = std::min(rival, cost.at(i, col));
    }
    track.association_stage = stage;
    track.association_cost = chosen;
    track.association_margin = rival - chosen;
    track.association_reciprocal = best_col == col && best_row == row;
}

MatchResult iterative_associate(CostMatrix cost, float threshold, float reduce_step) {
    MatchResult result;
    if (cost.rows == 0 || cost.cols == 0) {
        for (int row = 0; row < cost.rows; ++row) result.unmatched_tracks.push_back(row);
        for (int col = 0; col < cost.cols; ++col) result.unmatched_dets.push_back(col);
        return result;
    }
    while (true) {
        std::vector<int> nearest_det(cost.rows, 0);
        std::vector<int> nearest_track(cost.cols, 0);
        for (int row = 0; row < cost.rows; ++row) {
            float best = cost.at(row, 0);
            int best_col = 0;
            for (int col = 1; col < cost.cols; ++col) {
                const float candidate = cost.at(row, col);
                if (candidate < best) {
                    best = candidate;
                    best_col = col;
                }
            }
            nearest_det[row] = best_col;
        }
        for (int col = 0; col < cost.cols; ++col) {
            float best = cost.at(0, col);
            int best_row = 0;
            for (int row = 1; row < cost.rows; ++row) {
                const float candidate = cost.at(row, col);
                if (candidate < best) {
                    best = candidate;
                    best_row = row;
                }
            }
            nearest_track[col] = best_row;
        }
        std::vector<std::pair<int, int>> round;
        for (int row = 0; row < cost.rows; ++row) {
            const int col = nearest_det[row];
            if (nearest_track[col] == row && cost.at(row, col) < threshold) {
                round.emplace_back(row, col);
            }
        }
        if (round.empty()) break;
        result.matches.insert(result.matches.end(), round.begin(), round.end());
        for (const auto& [row, col] : round) {
            for (int j = 0; j < cost.cols; ++j) cost.at(row, j) = std::numeric_limits<float>::infinity();
            for (int i = 0; i < cost.rows; ++i) cost.at(i, col) = std::numeric_limits<float>::infinity();
        }
        threshold -= reduce_step;
    }
    std::unordered_set<int> matched_tracks;
    std::unordered_set<int> matched_dets;
    for (const auto& [track, det] : result.matches) {
        matched_tracks.insert(track);
        matched_dets.insert(det);
    }
    for (int row = 0; row < cost.rows; ++row) {
        if (!matched_tracks.count(row)) result.unmatched_tracks.push_back(row);
    }
    for (int col = 0; col < cost.cols; ++col) {
        if (!matched_dets.count(col)) result.unmatched_dets.push_back(col);
    }
    return result;
}

class NativeTracker {
public:
    explicit NativeTracker(Config config) : config_(config) {}

    void reset() {
        tracked_.clear();
        lost_.clear();
        removed_.clear();
        storage_.clear();
        frame_id_ = 0;
        g_next_id = 0;
    }

    bool set_cost_mlp(const float* weights, int count, float alpha) {
        if (weights == nullptr || count == 0 || alpha <= 0.0F) {
            cost_mlp_.enabled = false;
            cost_mlp_.alpha = 0.0F;
            return true;
        }
        if (count != CostMLP::kParamCount) return false;
        std::copy_n(weights, CostMLP::kParamCount, cost_mlp_.w.begin());
        cost_mlp_.alpha = std::clamp(alpha, 0.0F, 1.0F);
        cost_mlp_.enabled = true;
        return true;
    }

    int update(const float* rows, int row_count, float* output, int output_capacity) {
        ++frame_id_;
        std::vector<Detection> detections;
        detections.reserve(std::max(0, row_count));
        for (int i = 0; i < row_count; ++i) {
            const float* row = rows + static_cast<std::size_t>(i) * 6;
            Detection det;
            det.tlwh = detection_tlwh_from_row(row);
            det.score = row[4];
            det.cls = row[5];
            det.index = i;
            detections.push_back(det);
        }

        std::vector<Detection*> high;
        std::vector<Detection*> low;
        for (auto& det : detections) {
            if (det.score >= config_.high_thresh) {
                high.push_back(&det);
            } else if (det.score > config_.low_thresh && det.score < config_.high_thresh) {
                low.push_back(&det);
            }
        }

        std::vector<Track*> unconfirmed;
        std::vector<Track*> confirmed;
        for (Track* track : tracked_) {
            (track->state == kTracked ? confirmed : unconfirmed).push_back(track);
        }
        std::vector<Track*> pool = joint(confirmed, lost_);
        for (Track* track : pool) kalman_predict(*track);
        for (Track* track : unconfirmed) kalman_predict(*track);

        std::vector<Detection*> all_dets = high;
        all_dets.insert(all_dets.end(), low.begin(), low.end());
        const int high_count = static_cast<int>(high.size());
        CostMatrix main_cost = cost_matrix(pool, all_dets);
        for (int row = 0; row < main_cost.rows; ++row) {
            for (int col = high_count; col < main_cost.cols; ++col) {
                main_cost.at(row, col) = std::clamp(main_cost.at(row, col) + config_.penalty_low, 0.0F, 1.0F);
            }
        }
        auto main_matches = iterative_associate(main_cost, config_.match_thresh, config_.reduce_step);

        std::vector<Track*> activated;
        std::vector<Track*> refind;
        std::vector<Track*> became_lost;
        std::vector<Track*> removed_now;
        for (const auto& [track_idx, det_idx] : main_matches.matches) {
            Track* track = pool[track_idx];
            Detection* det = all_dets[det_idx];
            // Use the original matrix, before iterative matching removes rivals.
            record_association(*track, main_cost, track_idx, det_idx, 2);
            if (track->state == kTracked) {
                update_track(*track, *det);
                activated.push_back(track);
            } else {
                reactivate_track(*track, *det);
                refind.push_back(track);
            }
        }
        for (int track_idx : main_matches.unmatched_tracks) {
            Track* track = pool[track_idx];
            if (track->state != kLost) {
                if (config_.use_oru) {
                    track->saved_mean = track->mean;
                    track->saved_covariance = track->covariance;
                    track->has_saved_kf = true;
                }
                track->state = kLost;
                became_lost.push_back(track);
            }
        }

        std::vector<Detection*> leftover;
        for (int det_idx : main_matches.unmatched_dets) {
            if (det_idx < high_count) leftover.push_back(all_dets[det_idx]);
        }

        // Stage 1.5: Velocity-damped lost-track recovery (Hybrid-TrackTrack++)
        // Runs only on unmatched lost tracks & unmatched high detections before
        // spawning new IDs, so active-track precision is never weakened.
        if ((config_.biou_pad > 0.0F || cost_mlp_.enabled) && !leftover.empty()) {
            std::vector<Track*> unmatched_lost;
            for (int track_idx : main_matches.unmatched_tracks) {
                Track* track = pool[track_idx];
                if (track->state == kLost && track->last_obs_frame > 0) {
                    const int gap = frame_id_ - track->last_obs_frame;
                    if (gap >= 1 && gap <= config_.track_buffer) {
                        unmatched_lost.push_back(track);
                    }
                }
            }
            if (!unmatched_lost.empty()) {
                CostMatrix rec_cost = lost_recovery_cost_matrix(unmatched_lost, leftover);
                const float rec_thresh = 0.52F;
                auto rec_matches = iterative_associate(rec_cost, rec_thresh, config_.reduce_step);
                for (const auto& [t_idx, d_idx] : rec_matches.matches) {
                    Track* track = unmatched_lost[t_idx];
                    Detection* det = leftover[d_idx];
                    record_association(*track, rec_cost, t_idx, d_idx, 2);
                    reactivate_track(*track, *det);
                    refind.push_back(track);
                }
                std::vector<Detection*> next_leftover;
                next_leftover.reserve(rec_matches.unmatched_dets.size());
                for (int det_idx : rec_matches.unmatched_dets) {
                    next_leftover.push_back(leftover[det_idx]);
                }
                leftover = std::move(next_leftover);
            }
        }

        if (!unconfirmed.empty() && !leftover.empty()) {
            CostMatrix uc_cost = cost_matrix(unconfirmed, leftover);
            auto uc_matches = iterative_associate(uc_cost, config_.match_thresh, config_.reduce_step);
            for (const auto& [track_idx, det_idx] : uc_matches.matches) {
                Track* track = unconfirmed[track_idx];
                record_association(*track, uc_cost, track_idx, det_idx, 3);
                update_track(*track, *leftover[det_idx]);
                activated.push_back(track);
            }
            for (int track_idx : uc_matches.unmatched_tracks) {
                Track* track = unconfirmed[track_idx];
                ++track->unconfirmed_missed;
                if (track->unconfirmed_missed > config_.unconfirmed_grace) {
                    track->state = kRemoved;
                    removed_now.push_back(track);
                } else {
                    activated.push_back(track);
                }
            }
            std::vector<Detection*> next_leftover;
            for (int det_idx : uc_matches.unmatched_dets) next_leftover.push_back(leftover[det_idx]);
            leftover = std::move(next_leftover);
        } else {
            for (Track* track : unconfirmed) {
                ++track->unconfirmed_missed;
                if (track->unconfirmed_missed > config_.unconfirmed_grace) {
                    track->state = kRemoved;
                    removed_now.push_back(track);
                } else {
                    activated.push_back(track);
                }
            }
        }

        std::vector<Track*> active_for_tai;
        for (Track* track : tracked_) {
            if (track->state == kTracked) active_for_tai.push_back(track);
        }
        active_for_tai.insert(active_for_tai.end(), activated.begin(), activated.end());
        const auto tai_allow = track_aware_nms(active_for_tai, leftover);
        for (std::size_t i = 0; i < leftover.size(); ++i) {
            if (!tai_allow[i]) continue;
            Track* track = create_and_activate(*leftover[i]);
            activated.push_back(track);
        }

        for (Track* track : lost_) {
            if (frame_id_ - track->frame_id > config_.track_buffer) {
                track->state = kRemoved;
                removed_now.push_back(track);
            }
        }

        merge_pools(activated, refind, became_lost, removed_now);

        int output_count = 0;
        for (Track* track : tracked_) {
            if (!track->is_activated || track->frame_id != frame_id_) continue;
            if (output_count >= output_capacity) return -2;
            const auto box = track_xyxy_double(*track);
            float* row = output + static_cast<std::size_t>(output_count) * 8;
            row[0] = f32(box[0]);
            row[1] = f32(box[1]);
            row[2] = f32(box[2]);
            row[3] = f32(box[3]);
            row[4] = static_cast<float>(track->id);
            row[5] = track->score;
            row[6] = track->cls;
            row[7] = static_cast<float>(track->index);
            ++output_count;
        }
        return output_count;
    }

    int copy_tracked_state(std::int64_t* ids, std::uint8_t* activated, float* associations, int capacity) const {
        if (static_cast<int>(tracked_.size()) > capacity) return -2;
        for (std::size_t i = 0; i < tracked_.size(); ++i) {
            ids[i] = tracked_[i]->id;
            activated[i] = tracked_[i]->is_activated ? 1 : 0;
            const Track& track = *tracked_[i];
            associations[i * 4] = static_cast<float>(track.association_stage);
            associations[i * 4 + 1] = track.association_cost;
            associations[i * 4 + 2] = track.association_margin;
            associations[i * 4 + 3] = track.association_reciprocal ? 1.0F : 0.0F;
        }
        return static_cast<int>(tracked_.size());
    }

    std::vector<std::int64_t> lost_ids() const {
        std::vector<std::int64_t> ids;
        for (Track* track : lost_) ids.push_back(track->id);
        return ids;
    }

    int storage_count() const { return static_cast<int>(storage_.size()); }
    int removed_count() const { return static_cast<int>(removed_.size()); }

private:
    Track* create_track(const Detection& det) {
        auto track = std::make_unique<Track>();
        track->score = det.score;
        track->prev_score = det.score;
        track->cls = det.cls;
        track->index = det.index;
        Track* ptr = track.get();
        storage_.push_back(std::move(track));
        return ptr;
    }

    Track* create_and_activate(const Detection& det) {
        Track* track = create_track(det);
        const auto measurement = det.xywh();
        kalman_initiate(*track, measurement);
        track->id = ++g_next_id;
        track->tracklet_len = 0;
        track->state = config_.min_track_len <= 1 ? kTracked : kNew;
        track->is_activated = frame_id_ == 1 || track->state == kTracked;
        track->frame_id = frame_id_;
        track->start_frame = frame_id_;
        track->last_obs_xywh = measurement;
        track->last_obs_xyxy = det.xyxy();
        track->last_obs_frame = frame_id_;
        track->has_saved_kf = false;
        track->unconfirmed_missed = 0;
        append_history(*track, frame_id_, track_xyxy_double(*track), false);
        return track;
    }

    void update_track(Track& track, const Detection& det) {
        ++track.tracklet_len;
        track.frame_id = frame_id_;
        track.prev_score = track.score;
        kalman_update(track, det.xywh(), det.score);
        const auto current_box_float = det.xyxy();
        std::array<double, 4> current_box = {
            current_box_float[0], current_box_float[1], current_box_float[2], current_box_float[3]
        };
        append_history(track, frame_id_, current_box, true);

        std::array<float, 8> velocity{};
        for (int dt = 1; dt <= 3; ++dt) {
            const HistoryBox old = history_box(track, frame_id_, dt);
            const std::array<int, 4> x_idx = {0, 0, 2, 2};
            const std::array<int, 4> y_idx = {1, 3, 1, 3};
            for (int corner = 0; corner < 4; ++corner) {
                double dx_d = static_cast<double>(current_box_float[x_idx[corner]]) - old.values[x_idx[corner]];
                double dy_d = static_cast<double>(current_box_float[y_idx[corner]]) - old.values[y_idx[corner]];
                if (old.float32_source) {
                    const float dx = current_box_float[x_idx[corner]] - static_cast<float>(old.values[x_idx[corner]]);
                    const float dy = current_box_float[y_idx[corner]] - static_cast<float>(old.values[y_idx[corner]]);
                    const float norm = std::sqrt(dx * dx + dy * dy) + 1.0e-5F;
                    velocity[corner * 2] += (dx / norm) / static_cast<float>(dt);
                    velocity[corner * 2 + 1] += (dy / norm) / static_cast<float>(dt);
                } else {
                    const double norm = std::sqrt(dx_d * dx_d + dy_d * dy_d) + 1.0e-5;
                    velocity[corner * 2] += static_cast<float>((dx_d / norm) / static_cast<double>(dt));
                    velocity[corner * 2 + 1] += static_cast<float>((dy_d / norm) / static_cast<double>(dt));
                }
            }
        }
        for (float& value : velocity) value /= 3.0F;
        track.velocity = velocity;
        track.score = det.score;
        track.last_obs_xywh = det.xywh();
        track.last_obs_xyxy = current_box_float;
        track.last_obs_frame = frame_id_;
        track.has_saved_kf = false;
        track.unconfirmed_missed = 0;
        if (track.state == kTracked || track.tracklet_len + 1 >= config_.min_track_len) {
            track.state = kTracked;
            track.is_activated = true;
        }
        track.cls = det.cls;
        track.index = det.index;
    }

    void reactivate_track(Track& track, const Detection& det) {
        track.prev_score = track.score;
        const auto det_xywh = det.xywh();
        const auto det_xyxy = det.xyxy();
        const int gap = frame_id_ - track.last_obs_frame;
        if (config_.use_oru && track.has_saved_kf && gap >= 2 && gap <= config_.track_buffer + 2) {
            track.mean = track.saved_mean;
            track.covariance = track.saved_covariance;
            const auto start_xywh = track.last_obs_xywh;
            for (int step = 1; step < gap; ++step) {
                const float alpha = static_cast<float>(step) / static_cast<float>(gap);
                std::array<float, 4> interp{};
                for (int k = 0; k < 4; ++k) {
                    interp[k] = start_xywh[k] + alpha * (det_xywh[k] - start_xywh[k]);
                }
                kalman_predict(track);
                kalman_update(track, interp, std::max(0.15F, det.score * 0.65F));
            }
            kalman_predict(track);
            kalman_update(track, det_xywh, det.score);
            const std::array<int, 4> x_idx = {0, 0, 2, 2};
            const std::array<int, 4> y_idx = {1, 3, 1, 3};
            for (int corner = 0; corner < 4; ++corner) {
                const float dx = det_xyxy[x_idx[corner]] - track.last_obs_xyxy[x_idx[corner]];
                const float dy = det_xyxy[y_idx[corner]] - track.last_obs_xyxy[y_idx[corner]];
                const float norm = std::sqrt(dx * dx + dy * dy) + 1.0e-5F;
                track.velocity[corner * 2] = dx / norm;
                track.velocity[corner * 2 + 1] = dy / norm;
            }
        } else {
            kalman_update(track, det_xywh, det.score);
        }
        append_history(track, frame_id_, track_xyxy_double(track), false);
        track.score = det.score;
        track.last_obs_xywh = det_xywh;
        track.last_obs_xyxy = det_xyxy;
        track.last_obs_frame = frame_id_;
        track.has_saved_kf = false;
        track.unconfirmed_missed = 0;
        track.tracklet_len = 0;
        track.state = kTracked;
        track.is_activated = true;
        track.frame_id = frame_id_;
        track.cls = det.cls;
        track.index = det.index;
    }

    CostMatrix cost_matrix(const std::vector<Track*>& tracks, const std::vector<Detection*>& dets) const {
        CostMatrix out;
        out.rows = static_cast<int>(tracks.size());
        out.cols = static_cast<int>(dets.size());
        out.values.assign(static_cast<std::size_t>(out.rows) * out.cols, 1.0F);
        for (int i = 0; i < out.rows; ++i) {
            const Track& trk = *tracks[i];
            const auto track_box = track_xyxy_float(trk);
            const bool is_lost = (trk.state == kLost);
            const int lost_age = std::max(0, frame_id_ - trk.last_obs_frame);
            for (int j = 0; j < out.cols; ++j) {
                const auto det_box = dets[j]->xyxy();
                const float overlap = iou(track_box, det_box);
                const float h_iou = height_iou(track_box, det_box);
                float base_sim = (overlap > 0.10F) ? (h_iou * overlap) : 0.0F;

                float obs_overlap = 0.0F;
                float obs_biou = 0.0F;
                if (config_.use_ocr && is_lost && trk.last_obs_frame > 0) {
                    obs_overlap = iou(trk.last_obs_xyxy, det_box);
                    if (obs_overlap > 0.10F) {
                        const float obs_h = height_iou(trk.last_obs_xyxy, det_box);
                        const float decay = std::max(0.72F, 1.0F - 0.007F * static_cast<float>(lost_age));
                        base_sim = std::max(base_sim, obs_h * obs_overlap * decay);
                    }
                }

                float biou = 0.0F;
                if (config_.biou_pad > 0.0F) {
                    const float pad = is_lost ? (config_.biou_pad * 1.35F) : config_.biou_pad;
                    const auto exp_trk = expand_box(track_box, pad);
                    const auto exp_det = expand_box(det_box, pad);
                    biou = iou(exp_trk, exp_det);
                    if (base_sim <= 0.0F && biou > 0.15F) {
                        const float bh_iou = height_iou(exp_trk, exp_det);
                        base_sim = std::max(base_sim, 0.85F * bh_iou * biou);
                    }
                    if (config_.use_ocr && is_lost && trk.last_obs_frame > 0) {
                        const auto exp_obs = expand_box(trk.last_obs_xyxy, pad);
                        obs_biou = iou(exp_obs, exp_det);
                        if (base_sim <= 0.0F && obs_biou > 0.15F) {
                            const float obh_iou = height_iou(exp_obs, exp_det);
                            const float decay = std::max(0.70F, 1.0F - 0.008F * static_cast<float>(lost_age));
                            base_sim = std::max(base_sim, 0.80F * obh_iou * obs_biou * decay);
                        }
                    }
                }

                if (base_sim <= 0.0F) {
                    out.at(i, j) = 1.0F;
                    continue;
                }
                float cost = 1.0F - base_sim;
                const float projected_score = trk.score + (trk.score - trk.prev_score);
                const float conf_diff = std::abs(projected_score - dets[j]->score);
                const float ang_dist = angle_distance(trk, *dets[j]);
                cost += config_.conf_weight * conf_diff;
                cost += config_.angle_weight * ang_dist;
                cost = std::clamp(cost, 0.0F, 1.0F);

                if (cost_mlp_.enabled) {
                    const float mlp_pad = (config_.biou_pad > 0.0F) ? config_.biou_pad : 0.25F;
                    const float mlp_biou = (config_.biou_pad > 0.0F)
                        ? biou
                        : iou(expand_box(track_box, mlp_pad), expand_box(det_box, mlp_pad));
                    const float mlp_obs_iou = (trk.last_obs_frame > 0)
                        ? iou(trk.last_obs_xyxy, det_box)
                        : overlap;
                    const float mlp_obs_biou = (trk.last_obs_frame > 0)
                        ? iou(expand_box(trk.last_obs_xyxy, mlp_pad), expand_box(det_box, mlp_pad))
                        : mlp_biou;
                    const float tw = std::max(1.0F, track_box[2] - track_box[0]);
                    const float th = std::max(1.0F, track_box[3] - track_box[1]);
                    const float dw = std::max(1.0F, det_box[2] - det_box[0]);
                    const float dh = std::max(1.0F, det_box[3] - det_box[1]);
                    const float tcx = 0.5F * (track_box[0] + track_box[2]);
                    const float tcy = 0.5F * (track_box[1] + track_box[3]);
                    const float dcx = 0.5F * (det_box[0] + det_box[2]);
                    const float dcy = 0.5F * (det_box[1] + det_box[3]);
                    const std::array<float, CostMLP::kIn> feats = {
                        overlap,
                        h_iou,
                        mlp_biou,
                        mlp_obs_iou,
                        mlp_obs_biou,
                        std::clamp((dcx - tcx) / th, -3.0F, 3.0F),
                        std::clamp((dcy - tcy) / th, -3.0F, 3.0F),
                        std::clamp(std::log(dw / tw), -2.0F, 2.0F),
                        std::clamp(std::log(dh / th), -2.0F, 2.0F),
                        ang_dist,
                        conf_diff,
                        std::min(1.0F, static_cast<float>(lost_age) / 30.0F),
                    };
                    const float mlp_cost = cost_mlp_.eval(feats);
                    cost = std::clamp((1.0F - cost_mlp_.alpha) * cost + cost_mlp_.alpha * mlp_cost, 0.0F, 1.0F);
                }
                out.at(i, j) = cost;
            }
        }
        return out;
    }

    CostMatrix lost_recovery_cost_matrix(
        const std::vector<Track*>& lost_tracks,
        const std::vector<Detection*>& dets
    ) const {
        CostMatrix out;
        out.rows = static_cast<int>(lost_tracks.size());
        out.cols = static_cast<int>(dets.size());
        out.values.assign(static_cast<std::size_t>(out.rows) * out.cols, 1.0F);
        for (int i = 0; i < out.rows; ++i) {
            const Track& trk = *lost_tracks[i];
            const int gap = std::max(1, frame_id_ - trk.last_obs_frame);
            const float tw = std::max(1.0F, trk.last_obs_xywh[2]);
            const float th = std::max(1.0F, trk.last_obs_xywh[3]);
            const float vx = trk.has_saved_kf ? static_cast<float>(trk.saved_mean[4]) : 0.0F;
            const float vy = trk.has_saved_kf ? static_cast<float>(trk.saved_mean[5]) : 0.0F;
            // Exponentially damped velocity displacement (avoids linear KF runaway)
            constexpr float kGamma = 0.88F;
            const float eff_steps = (1.0F - std::pow(kGamma, static_cast<float>(gap))) / (1.0F - kGamma);
            const float damped_cx = trk.last_obs_xywh[0] + vx * eff_steps;
            const float damped_cy = trk.last_obs_xywh[1] + vy * eff_steps;
            const std::array<float, 4> damped_box = {
                damped_cx - 0.5F * tw,
                damped_cy - 0.5F * th,
                damped_cx + 0.5F * tw,
                damped_cy + 0.5F * th,
            };
            const auto pred_box = track_xyxy_float(trk);
            // Conservative recovery radius: prevents old lost tracks from stealing new entrants
            const float max_dist = std::min(1.15F, 0.35F + 0.045F * static_cast<float>(gap));
            const float pad = std::min(0.45F, std::max(0.20F, config_.biou_pad) + 0.012F * static_cast<float>(gap));
            const auto exp_damped = expand_box(damped_box, pad);
            const auto exp_obs = expand_box(trk.last_obs_xyxy, pad);

            for (int j = 0; j < out.cols; ++j) {
                const auto det_box = dets[j]->xyxy();
                const float dw = std::max(1.0F, det_box[2] - det_box[0]);
                const float dh = std::max(1.0F, det_box[3] - det_box[1]);
                const float h_ratio = std::min(th, dh) / std::max(th, dh);
                const float w_ratio = std::min(tw, dw) / std::max(tw, dw);
                if (h_ratio < 0.68F || w_ratio < 0.52F) continue;

                const float dcx = 0.5F * (det_box[0] + det_box[2]);
                const float dcy = 0.5F * (det_box[1] + det_box[3]);
                const float ref_h = std::max(th, dh);
                const float dist_damped = std::hypot(dcx - damped_cx, dcy - damped_cy) / ref_h;
                const float dist_obs = std::hypot(dcx - trk.last_obs_xywh[0], dcy - trk.last_obs_xywh[1]) / ref_h;
                const float min_dist = std::min(dist_damped, dist_obs);
                if (min_dist > max_dist) continue;

                const auto exp_det = expand_box(det_box, pad);
                const float biou_damped = iou(exp_damped, exp_det);
                const float biou_obs = iou(exp_obs, exp_det);
                const float best_biou = std::max(biou_damped, biou_obs);
                if (best_biou < 0.18F) continue;

                const float dist_pen = 0.46F * (min_dist / max_dist);
                const float size_pen = 0.30F * (1.0F - h_ratio) + 0.12F * (1.0F - w_ratio);
                const float biou_pen = 0.25F * (1.0F - best_biou);
                const float age_pen = 0.10F * std::min(1.0F, static_cast<float>(gap) / 45.0F);
                float cost = std::clamp(dist_pen + size_pen + biou_pen + age_pen, 0.0F, 1.0F);

                if (cost_mlp_.enabled) {
                    const float overlap = iou(pred_box, det_box);
                    const float h_iou = height_iou(damped_box, det_box);
                    const float obs_overlap = iou(trk.last_obs_xyxy, det_box);
                    const float conf_diff = std::abs(trk.score - dets[j]->score);
                    const float ang_dist = angle_distance(trk, *dets[j]);
                    const std::array<float, CostMLP::kIn> feats = {
                        overlap,
                        h_iou,
                        biou_damped,
                        obs_overlap,
                        biou_obs,
                        std::clamp((dcx - damped_cx) / ref_h, -3.0F, 3.0F),
                        std::clamp((dcy - damped_cy) / ref_h, -3.0F, 3.0F),
                        std::clamp(std::log(dw / tw), -2.0F, 2.0F),
                        std::clamp(std::log(dh / th), -2.0F, 2.0F),
                        ang_dist,
                        conf_diff,
                        std::min(1.0F, static_cast<float>(gap) / 30.0F),
                    };
                    const float mlp_cost = cost_mlp_.eval(feats);
                    cost = std::clamp((1.0F - cost_mlp_.alpha) * cost + cost_mlp_.alpha * mlp_cost, 0.0F, 1.0F);
                }
                out.at(i, j) = cost;
            }
        }
        return out;
    }

    float angle_distance(const Track& track, const Detection& det) const {
        const HistoryBox old = history_box(track, frame_id_, 3);
        const auto det_box = det.xyxy();
        const std::array<int, 4> x_idx = {0, 0, 2, 2};
        const std::array<int, 4> y_idx = {1, 3, 1, 3};
        double total = 0.0;
        for (int corner = 0; corner < 4; ++corner) {
            const double dx = static_cast<double>(det_box[x_idx[corner]]) - old.values[x_idx[corner]];
            const double dy = static_cast<double>(det_box[y_idx[corner]]) - old.values[y_idx[corner]];
            const double norm = std::sqrt(dx * dx + dy * dy) + 1.0e-5;
            const double dot = static_cast<double>(track.velocity[corner * 2]) * (dx / norm)
                + static_cast<double>(track.velocity[corner * 2 + 1]) * (dy / norm);
            total += std::abs(std::acos(std::clamp(dot, -1.0, 1.0)));
        }
        const double distance = (total / 4.0) / 3.141592653589793238462643383279502884;
        return static_cast<float>(distance * static_cast<double>(det.score));
    }

    std::vector<bool> track_aware_nms(const std::vector<Track*>& tracks, const std::vector<Detection*>& dets) const {
        std::vector<bool> allow(dets.size(), false);
        for (std::size_t i = 0; i < dets.size(); ++i) allow[i] = dets[i]->score > config_.new_track_thresh;
        if (tracks.size() + dets.size() < 2) return allow;
        for (std::size_t i = 0; i < dets.size(); ++i) {
            if (!allow[i] || tracks.empty()) continue;
            float max_overlap = 0.0F;
            const auto det_box = dets[i]->xyxy();
            for (Track* track : tracks) max_overlap = std::max(max_overlap, iou(det_box, track_xyxy_float(*track)));
            if (max_overlap > config_.tai_thresh) allow[i] = false;
        }
        std::vector<int> order(dets.size());
        for (std::size_t i = 0; i < dets.size(); ++i) order[i] = static_cast<int>(i);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (dets[a]->score == dets[b]->score) return a > b;
            return dets[a]->score > dets[b]->score;
        });
        for (int index : order) {
            if (!allow[index]) continue;
            const auto box = dets[index]->xyxy();
            for (std::size_t other = 0; other < dets.size(); ++other) {
                if (static_cast<int>(other) == index) continue;
                if (iou(box, dets[other]->xyxy()) > config_.tai_thresh) allow[other] = false;
            }
        }
        return allow;
    }

    static std::vector<Track*> joint(const std::vector<Track*>& first, const std::vector<Track*>& second) {
        std::vector<Track*> out = first;
        std::unordered_set<std::int64_t> ids;
        for (Track* track : first) ids.insert(track->id);
        for (Track* track : second) {
            if (ids.insert(track->id).second) out.push_back(track);
        }
        return out;
    }

    static std::vector<Track*> subtract(const std::vector<Track*>& source, const std::vector<Track*>& excluded) {
        std::unordered_set<std::int64_t> ids;
        for (Track* track : excluded) ids.insert(track->id);
        std::vector<Track*> out;
        for (Track* track : source) if (!ids.count(track->id)) out.push_back(track);
        return out;
    }

    void remove_duplicates(std::vector<Track*>& tracked, std::vector<Track*>& lost) const {
        std::unordered_set<int> drop_tracked;
        std::unordered_set<int> drop_lost;
        for (int i = 0; i < static_cast<int>(tracked.size()); ++i) {
            const auto a = track_xyxy_float(*tracked[i]);
            for (int j = 0; j < static_cast<int>(lost.size()); ++j) {
                const auto b = track_xyxy_float(*lost[j]);
                if (1.0F - iou(a, b) >= 0.15F) continue;
                const int tracked_age = tracked[i]->frame_id - tracked[i]->start_frame;
                const int lost_age = lost[j]->frame_id - lost[j]->start_frame;
                if (tracked_age > lost_age) drop_lost.insert(j);
                else drop_tracked.insert(i);
            }
        }
        std::vector<Track*> kept_tracked;
        std::vector<Track*> kept_lost;
        for (int i = 0; i < static_cast<int>(tracked.size()); ++i) if (!drop_tracked.count(i)) kept_tracked.push_back(tracked[i]);
        for (int i = 0; i < static_cast<int>(lost.size()); ++i) if (!drop_lost.count(i)) kept_lost.push_back(lost[i]);
        tracked = std::move(kept_tracked);
        lost = std::move(kept_lost);
    }

    void merge_pools(
        const std::vector<Track*>& activated,
        const std::vector<Track*>& refind,
        const std::vector<Track*>& became_lost,
        const std::vector<Track*>& removed_now
    ) {
        std::vector<Track*> next_tracked;
        for (Track* track : tracked_) if (track->state == kTracked) next_tracked.push_back(track);
        next_tracked = joint(next_tracked, activated);
        next_tracked = joint(next_tracked, refind);

        std::vector<Track*> next_lost = subtract(lost_, next_tracked);
        next_lost.insert(next_lost.end(), became_lost.begin(), became_lost.end());
        next_lost = subtract(next_lost, removed_);
        remove_duplicates(next_tracked, next_lost);

        removed_.insert(removed_.end(), removed_now.begin(), removed_now.end());
        if (removed_.size() > 1000) {
            removed_.erase(removed_.begin(), removed_.end() - 1000);
        }
        tracked_ = std::move(next_tracked);
        lost_ = std::move(next_lost);

        // Keep ownership bounded to the same durable state the Python tracker
        // retains. Pointers remain stable because erasing a unique_ptr moves
        // only the owner, not the Track allocation itself.
        std::unordered_set<Track*> retained;
        retained.reserve(tracked_.size() + lost_.size() + removed_.size());
        for (Track* track : tracked_) retained.insert(track);
        for (Track* track : lost_) retained.insert(track);
        for (Track* track : removed_) retained.insert(track);
        storage_.erase(
            std::remove_if(
                storage_.begin(),
                storage_.end(),
                [&](const std::unique_ptr<Track>& track) {
                    return !retained.count(track.get());
                }
            ),
            storage_.end()
        );
    }

    Config config_{};
    CostMLP cost_mlp_{};
    int frame_id_ = 0;
    std::vector<std::unique_ptr<Track>> storage_;
    std::vector<Track*> tracked_;
    std::vector<Track*> lost_;
    std::vector<Track*> removed_;
};

}  // namespace

extern "C" {

TT_API int tt_abi_version() {
    return 3;
}

struct TTConfig {
    float high_thresh;
    float low_thresh;
    float new_track_thresh;
    int track_buffer;
    float match_thresh;
    float conf_weight;
    float angle_weight;
    float penalty_low;
    float reduce_step;
    float tai_thresh;
    int min_track_len;
    int use_oru;
    int use_ocr;
    float biou_pad;
    int unconfirmed_grace;
};

TT_API void* tt_create(const TTConfig* config) {
    if (config == nullptr) return nullptr;
    Config native{
        config->high_thresh,
        config->low_thresh,
        config->new_track_thresh,
        config->track_buffer,
        config->match_thresh,
        config->conf_weight,
        config->angle_weight,
        config->penalty_low,
        config->reduce_step,
        config->tai_thresh,
        config->min_track_len,
        config->use_oru,
        config->use_ocr,
        config->biou_pad,
        config->unconfirmed_grace,
    };
    return new NativeTracker(native);
}

TT_API int tt_set_cost_mlp(void* handle, const float* weights, int count, float alpha) {
    if (handle == nullptr) return -1;
    return static_cast<NativeTracker*>(handle)->set_cost_mlp(weights, count, alpha) ? 0 : -2;
}

TT_API void tt_destroy(void* handle) {
    delete static_cast<NativeTracker*>(handle);
}

TT_API void tt_reset(void* handle) {
    if (handle != nullptr) static_cast<NativeTracker*>(handle)->reset();
}

TT_API int tt_update(void* handle, const float* rows, int row_count, float* output, int output_capacity) {
    if (handle == nullptr || row_count < 0 || output_capacity < 0) return -1;
    if (row_count > 0 && rows == nullptr) return -1;
    if (output_capacity > 0 && output == nullptr) return -1;
    return static_cast<NativeTracker*>(handle)->update(rows, row_count, output, output_capacity);
}

TT_API int tt_filter_detector_rows(
    const float* rows,
    int row_count,
    float normal_confidence,
    float person_confidence,
    float person_iou,
    int person_limit,
    int auxiliary_limit,
    float* people_output,
    int people_capacity,
    float* auxiliary_output,
    int auxiliary_capacity,
    int* people_count,
    int* auxiliary_count
) {
    if (
        row_count < 0 || person_limit < 0 || auxiliary_limit < 0 ||
        people_capacity < person_limit || auxiliary_capacity < auxiliary_limit ||
        people_count == nullptr || auxiliary_count == nullptr
    ) {
        return -1;
    }
    if (row_count > 0 && rows == nullptr) return -1;
    if (people_capacity > 0 && people_output == nullptr) return -1;
    if (auxiliary_capacity > 0 && auxiliary_output == nullptr) return -1;

    std::vector<int> people;
    people.reserve(static_cast<std::size_t>(person_limit));
    int aux_count = 0;
    for (int index = 0; index < row_count; ++index) {
        const float* row = rows + static_cast<std::size_t>(index) * 6;
        const float score = row[4];
        const float cls = row[5];
        if (
            aux_count < auxiliary_limit &&
            score > normal_confidence &&
            (cls == 62.0F || cls == 63.0F || cls == 67.0F)
        ) {
            std::copy_n(
                row,
                6,
                auxiliary_output + static_cast<std::size_t>(aux_count) * 6
            );
            ++aux_count;
        }
        if (
            static_cast<int>(people.size()) < person_limit &&
            score > person_confidence &&
            cls == 0.0F
        ) {
            people.push_back(index);
        }
    }

    if (person_iou >= 0.0F && people.size() > 1) {
        std::stable_sort(
            people.begin(),
            people.end(),
            [rows](int left, int right) {
                return rows[static_cast<std::size_t>(left) * 6 + 4] >
                    rows[static_cast<std::size_t>(right) * 6 + 4];
            }
        );
        std::vector<std::uint8_t> alive(people.size(), 1);
        int output_count = 0;
        for (std::size_t position = 0; position < people.size(); ++position) {
            if (!alive[position]) continue;
            const int current_index = people[position];
            const float* current = rows + static_cast<std::size_t>(current_index) * 6;
            std::copy_n(
                current,
                6,
                people_output + static_cast<std::size_t>(output_count) * 6
            );
            ++output_count;

            const float current_width = std::max(current[2] - current[0], 0.0F);
            const float current_height = std::max(current[3] - current[1], 0.0F);
            const float current_area = current_width * current_height;
            for (std::size_t other_position = position + 1;
                 other_position < people.size();
                 ++other_position) {
                if (!alive[other_position]) continue;
                const int other_index = people[other_position];
                const float* other = rows + static_cast<std::size_t>(other_index) * 6;
                const float other_width = std::max(other[2] - other[0], 0.0F);
                const float other_height = std::max(other[3] - other[1], 0.0F);
                const float other_area = other_width * other_height;
                const float overlap_width = std::max(
                    std::min(current[2], other[2]) -
                        std::max(current[0], other[0]),
                    0.0F
                );
                const float overlap_height = std::max(
                    std::min(current[3], other[3]) -
                        std::max(current[1], other[1]),
                    0.0F
                );
                const float intersection = overlap_width * overlap_height;
                const float denominator = std::max(
                    current_area + other_area - intersection,
                    1.0e-7F
                );
                const float iou = intersection / denominator;
                if (iou > person_iou) alive[other_position] = 0;
            }
        }
        *people_count = output_count;
    } else {
        int output_count = 0;
        for (const int index : people) {
            const float* row = rows + static_cast<std::size_t>(index) * 6;
            std::copy_n(
                row,
                6,
                people_output + static_cast<std::size_t>(output_count) * 6
            );
            ++output_count;
        }
        *people_count = output_count;
    }
    *auxiliary_count = aux_count;
    return 0;
}

TT_API int tt_copy_tracked_state(
    void* handle,
    std::int64_t* ids,
    std::uint8_t* activated,
    float* associations,
    int capacity
) {
    if (handle == nullptr || capacity < 0) return -1;
    if (capacity > 0 && (ids == nullptr || activated == nullptr || associations == nullptr)) return -1;
    return static_cast<NativeTracker*>(handle)->copy_tracked_state(ids, activated, associations, capacity);
}

TT_API int tt_copy_lost_ids(void* handle, std::int64_t* output, int capacity) {
    if (handle == nullptr || capacity < 0) return -1;
    const auto ids = static_cast<NativeTracker*>(handle)->lost_ids();
    if (static_cast<int>(ids.size()) > capacity) return -2;
    for (std::size_t i = 0; i < ids.size(); ++i) output[i] = ids[i];
    return static_cast<int>(ids.size());
}

TT_API int tt_storage_count(void* handle) {
    return handle == nullptr ? -1 : static_cast<NativeTracker*>(handle)->storage_count();
}

TT_API int tt_removed_count(void* handle) {
    return handle == nullptr ? -1 : static_cast<NativeTracker*>(handle)->removed_count();
}

}
