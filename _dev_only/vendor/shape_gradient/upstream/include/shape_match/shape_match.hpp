#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace shape_match {

enum class Polarity { Preserve, GlobalInversion, LocalInversion };
enum class Backend { Auto, Scalar, AVX2 };
enum class SearchStrategy { Reference, Hierarchical, Adaptive };
enum class OverlapMetric { IoU, SmallerArea };
bool avx2Available() noexcept;

struct TrainOptions {
    int pyramid_levels = 6;       // Includes level zero; tiny levels are discarded.
    int max_features = 600;       // Fine contour budget per level.
    int coarse_features = 100;    // Spatially distributed subset for coarse search.
    int min_features = 8;
    double canny_low = 30.0;
    double canny_high = 80.0;
    double min_gradient = 10.0;
    double gaussian_sigma = 1.0;
    double min_feature_distance = 2.0;
    bool stable_features = false; // Keep level-zero edges whose direction survives stronger smoothing.
};

struct MatchOptions {
    double angle_start = -180.0;
    double angle_extent = 360.0;   // Inclusive interval, except the duplicate full-turn endpoint.
    double angle_step = 0.0;      // Degrees at the coarsest level; zero selects automatically.
    double scale_min = 1.0;
    double scale_max = 1.0;
    double scale_step = 0.0;      // Reference: top-level step. Other strategies may enlarge it;
                                 // all strategies halve steps on each finer level.
    double min_score = 0.75;
    double min_gradient = 10.0;
    double max_overlap = 0.3;     // Rotated-rectangle overlap; denominator selected below.
    OverlapMetric overlap_metric = OverlapMetric::IoU;
    int max_matches = 0;         // Zero means no output-count limit.
    int max_candidates = 500;    // Beam cap at each level; zero disables the cap.
    double greediness = 0.0;     // Zero: safe score upper-bound pruning; >0 can miss matches.
    bool subpixel = true;        // Local continuous coordinate-descent refinement.
    Backend backend = Backend::Auto; // AVX2 only when supported by CPU and OS; scalar fallback.
    SearchStrategy strategy = SearchStrategy::Hierarchical; // Faster approximate proposals; final float scores.
    cv::Rect search_region;       // Search bounds for the model CENTER, in full-image pixels.
};

// Explicit performance preset; ordinary defaults retain the v1 hierarchy/model.
// Both functions should be used together. Fast matching remains approximate.
TrainOptions fastTrainOptions();
MatchOptions fastMatchOptions();

struct Match {
    cv::Point2d center;           // Center of the trained ROI, in scene coordinates.
    double angle = 0.0;          // Degrees; POSITIVE IS CLOCKWISE in x-right/y-down coordinates.
    double scale = 1.0;
    double score = 0.0;          // Similarity, not a probability.
    cv::RotatedRect bounds;
};

struct SearchStats {
    int pyramid_levels = 0;
    int pose_variants = 0;
    int coarse_candidates = 0;
    int final_candidates = 0;
    bool candidate_limit_hit = false;
    double elapsed_ms = 0.0;     // Entire find(): preprocessing, search, refinement and NMS.
    double preprocess_ms = 0.0;
    double coarse_ms = 0.0;
    double propagate_ms = 0.0;
    double refine_ms = 0.0;
    double nms_ms = 0.0;
    bool used_avx2 = false;
};

struct Feature {
    cv::Point2f offset;
    cv::Point2f direction;
};

struct ModelLevel {
    std::vector<Feature> fine;
    std::vector<Feature> coarse;
};

// Independent implementation of classic gradient-direction shape matching.
// Input images: CV_8UC1, CV_8UC3 (BGR), or CV_8UC4 (BGRA).
// train() changes the model. find() is const and can be called concurrently.
class ShapeMatcher {
public:
    explicit ShapeMatcher(TrainOptions options = {});
    void train(const cv::Mat& image, cv::Rect roi = {}, const cv::Mat& mask = {});
    std::vector<Match> find(const cv::Mat& image, const MatchOptions& options = {},
                            Polarity polarity = Polarity::Preserve,
                            SearchStats* stats = nullptr) const;

    void restore(cv::Size size, std::vector<ModelLevel> levels);

    bool trained() const noexcept { return !levels_.empty(); }
    cv::Size templateSize() const noexcept { return template_size_; }
    const std::vector<ModelLevel>& levels() const noexcept { return levels_; }
    const TrainOptions& trainingOptions() const noexcept { return options_; }

    // Contour coordinates in the scene, useful for overlays and downstream inspection.
    std::vector<cv::Point2f> contour(const Match& match, bool coarse = false) const;

private:
    TrainOptions options_;
    cv::Size template_size_;
    std::vector<ModelLevel> levels_;
};

cv::Mat drawMatches(const cv::Mat& image, const ShapeMatcher& model,
                    const std::vector<Match>& matches);
const char* polarityName(Polarity polarity);

} // namespace shape_match
