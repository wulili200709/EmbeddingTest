#include "shape_match/shape_match.hpp"
#include "kernels.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace shape_match {
namespace {
constexpr double pi = 3.14159265358979323846;
constexpr float rejected = -2.0f;

void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

bool finite(double x) { return std::isfinite(x); }

cv::Mat gray8(const cv::Mat& input) {
    require(!input.empty(), "image must not be empty");
    require(input.dims == 2 && input.depth() == CV_8U,
            "image must be a two-dimensional 8-bit image");
    cv::Mat gray;
    switch (input.channels()) {
        case 1: gray = input; break;
        case 3: cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY); break;
        case 4: cv::cvtColor(input, gray, cv::COLOR_BGRA2GRAY); break;
        default: throw std::invalid_argument("image must have 1, 3, or 4 channels");
    }
    return gray;
}

void validate(const TrainOptions& p) {
    require(p.pyramid_levels >= 1 && p.pyramid_levels <= 12,
            "pyramid_levels must be in [1,12]");
    require(p.min_features >= 3, "min_features must be at least 3");
    require(p.max_features >= p.min_features && p.max_features <= 100000,
            "max_features must be >= min_features and <= 100000");
    require(p.coarse_features >= p.min_features && p.coarse_features <= p.max_features,
            "coarse_features must be between min_features and max_features");
    require(finite(p.canny_low) && finite(p.canny_high) && p.canny_low >= 0 &&
            p.canny_high > p.canny_low && p.canny_high <= 10000,
            "Canny thresholds must satisfy 0 <= low < high <= 10000");
    require(finite(p.min_gradient) && p.min_gradient > 0,
            "min_gradient must be finite and positive");
    require(finite(p.gaussian_sigma) && p.gaussian_sigma > 0 && p.gaussian_sigma <= 10,
            "gaussian_sigma must be in (0,10]");
    require(finite(p.min_feature_distance) && p.min_feature_distance >= 0 &&
            p.min_feature_distance <= 10000,
            "min_feature_distance must be finite and in [0,10000]");
}

void validate(const MatchOptions& p, Polarity polarity) {
    require(p.overlap_metric==OverlapMetric::IoU || p.overlap_metric==OverlapMetric::SmallerArea,
            "invalid overlap metric");
    require(p.strategy == SearchStrategy::Reference || p.strategy == SearchStrategy::Hierarchical || p.strategy == SearchStrategy::Adaptive,
            "invalid search strategy");
    require(finite(p.angle_start) && finite(p.angle_extent) &&
            p.angle_extent >= 0 && p.angle_extent <= 360,
            "angle_start must be finite and angle_extent must be in [0,360]");
    require(finite(p.angle_step) && p.angle_step >= 0 && p.angle_step <= 360,
            "angle_step must be in [0,360]");
    require(finite(p.scale_min) && finite(p.scale_max) && p.scale_min > 0 &&
            p.scale_max >= p.scale_min && p.scale_max <= 100,
            "scales must satisfy 0 < scale_min <= scale_max <= 100");
    require(finite(p.scale_step) && p.scale_step >= 0,
            "scale_step must be finite and nonnegative");
    require(finite(p.min_score) && p.min_score > 0 && p.min_score <= 1,
            "min_score must be in (0,1]");
    require(finite(p.min_gradient) && p.min_gradient > 0,
            "min_gradient must be finite and positive");
    require(finite(p.max_overlap) && p.max_overlap >= 0 && p.max_overlap <= 1,
            "max_overlap must be in [0,1]");
    require(p.max_matches >= 0 && p.max_candidates >= 0,
            "max_matches and max_candidates must be nonnegative");
    require(finite(p.greediness) && p.greediness >= 0 && p.greediness <= 1,
            "greediness must be in [0,1]");
    require(polarity == Polarity::Preserve || polarity == Polarity::GlobalInversion ||
            polarity == Polarity::LocalInversion, "invalid polarity");
}

cv::Rect checkedRoi(cv::Rect roi, cv::Size size, const char* name) {
    if (roi == cv::Rect()) return cv::Rect(0, 0, size.width, size.height);
    require(roi.x >= 0 && roi.y >= 0 && roi.width > 0 && roi.height > 0 &&
            static_cast<long long>(roi.x) + roi.width <= size.width &&
            static_cast<long long>(roi.y) + roi.height <= size.height, name);
    return roi;
}

struct Gradient {
    detail::Field field;
    cv::Mat_<float> magnitude;
    cv::Mat smoothed;
};

Gradient gradients(const cv::Mat& gray, double sigma, double min_gradient,Backend backend=Backend::Auto) {
    Gradient g;
    cv::GaussianBlur(gray, g.smoothed, cv::Size(), sigma, sigma, cv::BORDER_REFLECT_101);
    detail::selectKernels(backend).gradient(g.smoothed,g.field,g.magnitude,min_gradient);
    return g;
}

struct FeatureCandidate { Feature feature; float strength; };

// Farthest-point ordering gives every prefix spatial coverage. Weakly weighted by
// contrast; all output directions are continuous, never quantized into bins.
std::vector<Feature> selectFeatures(const std::vector<FeatureCandidate>& points,
                                    int limit, double minimum_distance) {
    if (points.empty()) return {};
    const int n = static_cast<int>(points.size());
    std::vector<float> distance(n, std::numeric_limits<float>::infinity());
    std::vector<unsigned char> used(n, 0);
    int next = static_cast<int>(std::max_element(points.begin(), points.end(),
        [](const auto& a, const auto& b) { return a.strength < b.strength; }) - points.begin());
    const float max_strength = std::max(1.0f, points[next].strength);
    std::vector<Feature> out;
    out.reserve(std::min(limit, n));
    while (next >= 0 && static_cast<int>(out.size()) < limit) {
        used[next] = 1;
        const auto& chosen = points[next].feature;
        out.push_back(chosen);
        double best = -1;
        int best_index = -1;
        for (int j = 0; j < n; ++j) {
            if (used[j]) continue;
            const auto delta = points[j].feature.offset - chosen.offset;
            distance[j] = std::min(distance[j], delta.dot(delta));
            if (distance[j] + 1e-6 < minimum_distance * minimum_distance) continue;
            const double priority = distance[j] * (0.8 + 0.2 * points[j].strength / max_strength);
            if (priority > best) { best = priority; best_index = j; }
        }
        next = best_index;
    }
    return out;
}

double normalizeAngle(double degrees) {
    double result = std::fmod(degrees + 180.0, 360.0);
    if (result < 0) result += 360.0;
    return result - 180.0;
}

struct Pose {
    double x = 0, y = 0, angle = 0, scale = 1;
    double score = rejected;
    double angle_step = 0, scale_step = 0;
};

struct SearchDomain {
    double angle_begin, angle_end;
    double scale_begin, scale_end;
    double x_begin, x_end, y_begin, y_end;
    bool circular;

    double constrainAngle(double a) const {
        if (!circular) return std::clamp(a, angle_begin, angle_end);
        double v = std::fmod(a - angle_begin, 360.0);
        if (v < 0) v += 360.0;
        return angle_begin + v;
    }
};

double angleDistance(double a, double b, bool circular) {
    return circular ? std::abs(normalizeAngle(a - b)) : std::abs(a - b);
}

void transformInto(const std::vector<Feature>& features,double angle,double scale,detail::Transformed& result) {
    result.response_bins.clear();
    const double rad = normalizeAngle(angle) * pi / 180.0;
    const float c = static_cast<float>(std::cos(rad)), s = static_cast<float>(std::sin(rad));
    for (int i=0;i<result.count;++i) {
        const auto& f=features[i];
        result.x()[i]=static_cast<float>(scale*(c*f.offset.x-s*f.offset.y));
        result.y()[i]=static_cast<float>(scale*(s*f.offset.x+c*f.offset.y));
        result.dx()[i]=c*f.direction.x-s*f.direction.y;
        result.dy()[i]=s*f.direction.x+c*f.direction.y;
    }
}

detail::Transformed transform(const std::vector<Feature>& features,double angle,double scale) {
    detail::Transformed result(static_cast<int>(features.size()));
    transformInto(features,angle,scale,result);
    return result;
}

std::vector<double> axisSamples(double begin, double end, double step, bool circular) {
    if (end == begin) return {begin};
    require(step > 0 && finite(step), "search step must be finite and positive");
    const double raw_count = std::ceil((end - begin) / step);
    require(raw_count <= 100000, "search grid too dense: increase angle_step or scale_step");
    const int intervals = std::max(1, static_cast<int>(raw_count));
    std::vector<double> values;
    for (int i = 0; i < intervals; ++i) values.push_back(begin + i * step);
    if (!circular) values.push_back(end);
    return values;
}

bool poseOrder(const Pose& a, const Pose& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.y != b.y) return a.y < b.y;
    if (a.x != b.x) return a.x < b.x;
    if (a.angle != b.angle) return a.angle < b.angle;
    return a.scale < b.scale;
}

std::vector<Pose> consolidate(std::vector<Pose> candidates, int capacity,
                              double angle_step, double scale_step, bool circular,
                              bool& limit_hit) {
    std::sort(candidates.begin(), candidates.end(), poseOrder);
    std::vector<Pose> kept;
    kept.reserve(capacity > 0 ? std::min<int>(capacity, candidates.size()) : candidates.size());
    // Index 2-pixel cells, while retaining the exact sorted greedy policy.
    // Hash collisions only add comparisons; the full predicate is always checked.
    const bool indexed=candidates.size()>64;
    std::array<int,1024> heads;
    std::vector<int> links;
    if(indexed){heads.fill(-1);links.reserve(kept.capacity());}
    auto bucket=[](std::int64_t x,std::int64_t y){
        const auto mixed=static_cast<std::uint64_t>(x)*0x9e3779b97f4a7c15ULL^
                         static_cast<std::uint64_t>(y)*0xc2b2ae3d27d4eb4fULL;
        return static_cast<unsigned>((mixed^(mixed>>32))&1023);
    };
    auto same=[&](const Pose& p,const Pose& q){
        return std::abs(p.x-q.x)<=1.5&&std::abs(p.y-q.y)<=1.5&&
            angleDistance(p.angle,q.angle,circular)<=std::max({angle_step,p.angle_step,q.angle_step})*1.01+1e-9&&
            std::abs(p.scale-q.scale)<=std::max({scale_step,p.scale_step,q.scale_step})*1.01+1e-9;
    };
    for (const auto& p : candidates) {
        bool duplicate = false;
        if(indexed){
            const auto left=static_cast<std::int64_t>(std::floor((p.x-1.5)/2));
            const auto right=static_cast<std::int64_t>(std::floor((p.x+1.5)/2));
            const auto top=static_cast<std::int64_t>(std::floor((p.y-1.5)/2));
            const auto bottom=static_cast<std::int64_t>(std::floor((p.y+1.5)/2));
            for(auto y=top;y<=bottom&&!duplicate;++y)for(auto x=left;x<=right&&!duplicate;++x){
                for(int j=heads[bucket(x,y)];j>=0;j=links[j])
                    if(same(p,kept[j])){duplicate=true;break;}
            }
        }else{
            for(const auto& q:kept)if(same(p,q)){duplicate=true;break;}
        }
        if (duplicate) continue;
        if (capacity > 0 && static_cast<int>(kept.size()) >= capacity) {
            limit_hit = true;
            break;
        }
        if(indexed){
            const auto cell=bucket(static_cast<std::int64_t>(std::floor(p.x/2)),static_cast<std::int64_t>(std::floor(p.y/2)));
            links.push_back(heads[cell]);heads[cell]=static_cast<int>(kept.size());
        }
        kept.push_back(p);
    }
    return kept;
}

Pose refine(const Pose& initial, const std::vector<Feature>& features,
            const Gradient& field, const SearchDomain& domain, Polarity polarity,
            double angle_step, double scale_step, detail::ScoreFunction scoreAt,
            bool continuous=true, int discrete_stages=1) {
    Pose best = initial;
    auto best_features = transform(features, best.angle, best.scale);
    detail::Transformed candidate_features(static_cast<int>(features.size()));
    best.score = scoreAt(field.field, best_features, best.x, best.y, polarity, -2, 0);
    const double initial_step=continuous?0.5:1;
    double steps[4] = {initial_step, initial_step, angle_step * initial_step, scale_step * initial_step};
    for (int stage = 0; stage < (continuous?7:discrete_stages); ++stage) {
        for (int sweep = 0; sweep < 5; ++sweep) {
            bool changed = false;
            for (int axis = 0; axis < 4; ++axis) {
                if (steps[axis] <= 1e-10) continue;
                Pose axis_best = best;
                for (double sign : {-1.0, 1.0}) {
                    Pose q = best;
                    if (axis == 0) q.x = std::clamp(q.x + sign * steps[axis], domain.x_begin, domain.x_end);
                    if (axis == 1) q.y = std::clamp(q.y + sign * steps[axis], domain.y_begin, domain.y_end);
                    if (axis == 2) q.angle = domain.constrainAngle(q.angle + sign * steps[axis]);
                    if (axis == 3) q.scale = std::clamp(q.scale + sign * steps[axis], domain.scale_begin, domain.scale_end);
                    if (axis >= 2) {
                        transformInto(features,q.angle,q.scale,candidate_features);
                        q.score=scoreAt(field.field,candidate_features,q.x,q.y,polarity,axis_best.score,0);
                    } else q.score=scoreAt(field.field,best_features,q.x,q.y,polarity,axis_best.score,0);
                    if (q.score > axis_best.score + 1e-7) axis_best = q;
                }
                if (axis_best.score > best.score + 1e-7) {
                    best = axis_best;
                    if(axis>=2)transformInto(features,best.angle,best.scale,best_features);
                    changed = true;
                }
            }
            if (!changed) break;
        }
        for (int axis=0;axis<4;++axis)if(continuous||axis>=2)steps[axis]*=0.5;
    }
    return best;
}

double overlap(const cv::RotatedRect& a, const cv::RotatedRect& b,OverlapMetric metric) {
    std::vector<cv::Point2f> polygon;
    const int kind = cv::rotatedRectangleIntersection(a, b, polygon);
    if (kind == cv::INTERSECT_NONE || polygon.size() < 3) return 0;
    const double area = std::abs(cv::contourArea(polygon));
    const double denominator = metric==OverlapMetric::SmallerArea ?
        std::min(a.size.area(),b.size.area()):static_cast<double>(a.size.area()) + b.size.area() - area;
    return denominator > 0 ? std::clamp(area / denominator, 0.0, 1.0) : 0;
}
} // namespace

ShapeMatcher::ShapeMatcher(TrainOptions options) : options_(options) { validate(options_); }

TrainOptions fastTrainOptions(){
    TrainOptions options;options.stable_features=true;return options;
}
MatchOptions fastMatchOptions(){
    MatchOptions options;
    options.strategy=SearchStrategy::Adaptive;
    options.min_gradient=5;
    options.max_candidates=200;
    options.overlap_metric=OverlapMetric::SmallerArea;
    return options;
}

void ShapeMatcher::train(const cv::Mat& image, cv::Rect roi, const cv::Mat& mask) {
    const cv::Mat gray = gray8(image);
    roi = checkedRoi(roi, gray.size(), "training ROI must lie inside the image");
    require(roi.width >= 8 && roi.height >= 8, "training ROI must be at least 8x8");
    cv::Mat valid;
    if (!mask.empty()) {
        require(mask.type() == CV_8UC1 && mask.dims == 2, "mask must be CV_8UC1");
        require(mask.size() == image.size() || mask.size() == roi.size(),
                "mask must have the full image size or the training ROI size");
        const auto selected = mask.size() == image.size() ? mask(roi) : mask;
        cv::compare(selected, 0, valid, cv::CMP_GT);
    } else {
        valid = cv::Mat(roi.size(), CV_8UC1, cv::Scalar(255));
    }
    require(cv::countNonZero(valid) > 0, "training mask has no selected pixels");
    cv::Mat level_image = gray(roi).clone();
    const cv::Point2f original_center((roi.width - 1) * 0.5f, (roi.height - 1) * 0.5f);
    std::vector<ModelLevel> new_levels;
    for (int l = 0; l < options_.pyramid_levels; ++l) {
        if (level_image.cols < 8 || level_image.rows < 8) break;
        const double factor = std::ldexp(1.0, l);
        const Gradient g = gradients(level_image, options_.gaussian_sigma, options_.min_gradient);
        cv::Mat edges;
        cv::Canny(g.smoothed, edges, options_.canny_low, options_.canny_high, 3, true);
        cv::Mat level_mask(level_image.size(), CV_8UC1);
        for (int y = 0; y < level_mask.rows; ++y)
            for (int x = 0; x < level_mask.cols; ++x)
                level_mask.at<unsigned char>(y, x) = valid.at<unsigned char>(
                    std::min(static_cast<int>(y * factor), valid.rows - 1),
                    std::min(static_cast<int>(x * factor), valid.cols - 1));
        cv::erode(level_mask, level_mask, cv::Mat());
        const cv::Point2f center = original_center * static_cast<float>(1 / factor);
        std::vector<FeatureCandidate> all;
        for (int y = 1; y < edges.rows - 1; ++y) {
            for (int x = 1; x < edges.cols - 1; ++x) {
                if (!edges.at<unsigned char>(y, x) || !level_mask.at<unsigned char>(y, x) ||
                    g.magnitude(y, x) < options_.min_gradient) continue;
                const cv::Vec2f v(g.field.x(y,x),g.field.y(y,x));
                all.push_back({{{x - center.x, y - center.y}, {v[0], v[1]}}, g.magnitude(y, x)});
            }
        }
        auto fine = selectFeatures(all, options_.max_features,
                                   options_.min_feature_distance / std::sqrt(factor));
        if (static_cast<int>(fine.size()) < options_.min_features) break;
        if(l==0&&options_.stable_features){
            const auto stable=gradients(level_image,std::min(10.0,options_.gaussian_sigma*3),options_.min_gradient);
            std::vector<Feature> persistent;persistent.reserve(fine.size());
            for(const auto& f:fine){
                const int x=cvRound(f.offset.x+center.x),y=cvRound(f.offset.y+center.y);
                const double alignment=f.direction.x*stable.field.x(y,x)+f.direction.y*stable.field.y(y,x);
                if(alignment>=0.9&&stable.magnitude(y,x)>=std::max(options_.min_gradient,options_.canny_low))persistent.push_back(f);
            }
            // Tiny or very thin templates still retain their original contour.
            if(static_cast<int>(persistent.size())>=options_.min_features)fine=std::move(persistent);
        }
        // The coarse contour is a spatially distributed PREFIX of the fine contour.
        // Its score is an approximation, not a mathematical upper bound on fine score.
        std::vector<Feature> coarse(fine.begin(), fine.begin() + std::min<int>(fine.size(), options_.coarse_features));
        new_levels.push_back({std::move(fine), std::move(coarse)});
        if (l + 1 < options_.pyramid_levels) cv::pyrDown(level_image, level_image);
    }
    require(!new_levels.empty(), "template has too few usable edge features; adjust ROI/contrast or provide a textured shape");
    template_size_ = roi.size();
    levels_ = std::move(new_levels); // Commit only on success; a failed retrain preserves the model.
}

// Restore authored pyramid features in the same centered coordinates as train().
void ShapeMatcher::restore(cv::Size size, std::vector<ModelLevel> levels) {
    require(size.width >= 8 && size.height >= 8 && size.width <= 32768 && size.height <= 32768,
            "invalid gradient template dimensions");
    require(!levels.empty() && levels.size() <= 12, "invalid gradient pyramid depth");
    for (size_t i = 0; i < levels.size(); ++i) {
        const float factor = static_cast<float>(1 << i);
        auto& level = levels[i];
        require(level.fine.size() >= 3 && level.fine.size() <= 100000, "invalid gradient feature count");
        for (const auto& feature : level.fine) {
            const auto p = feature.offset;
            const auto d = feature.direction;
            require(finite(p.x) && finite(p.y) && std::abs(p.x) <= size.width / (2 * factor) + 1 &&
                    std::abs(p.y) <= size.height / (2 * factor) + 1 &&
                    finite(d.x) && finite(d.y) && std::abs(d.dot(d) - 1.f) < 0.01f,
                    "invalid gradient feature position or direction");
        }
        level.coarse.assign(level.fine.begin(), level.fine.begin() +
                            std::min<size_t>(level.fine.size(), options_.coarse_features));
    }
    template_size_ = size;
    levels_ = std::move(levels);
}

std::vector<Match> ShapeMatcher::find(const cv::Mat& image, const MatchOptions& options,
                                     Polarity polarity, SearchStats* stats) const {
    const auto begin_time = std::chrono::steady_clock::now();
    if (!trained()) throw std::logic_error("train a template before find()");
    validate(options, polarity);
    const cv::Mat gray = gray8(image);
    const cv::Rect region = checkedRoi(options.search_region, gray.size(),
                                      "search_region must lie inside the image");
    SearchStats state;
    const auto kernels=detail::selectKernels(options.backend);
    const auto scoreAt=kernels.score;
    state.used_avx2=kernels.avx2;
    auto stage_time = begin_time;
    auto lap = [&]() {
        auto now = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(now-stage_time).count();
        stage_time=now; return ms;
    };
    auto finish = [&]() {
        state.elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - begin_time).count();
        if (stats) *stats = state;
    };
    SearchDomain domain{normalizeAngle(options.angle_start), 0, options.scale_min, options.scale_max,
                        static_cast<double>(region.x), static_cast<double>(region.x + region.width - 1),
                        static_cast<double>(region.y), static_cast<double>(region.y + region.height - 1),
                        options.angle_extent >= 360 - 1e-9};
    domain.angle_end = domain.angle_begin + options.angle_extent;
    std::vector<cv::Mat> pyramid{gray};
    for (size_t l = 1; l < levels_.size(); ++l) {
        if (pyramid.back().cols < 16 || pyramid.back().rows < 16) break;
        // Small target instances must still have enough spatial detail at the
        // starting level. More trained levels do not force a tiny target into them.
        if (std::min(template_size_.width, template_size_.height) *
                (options.strategy==SearchStrategy::Adaptive?options.scale_max:options.scale_min) /
                std::ldexp(1.0, static_cast<int>(l)) <
                    (options.strategy!=SearchStrategy::Reference ? 8.0-1e-9 : 12.0)) break;
        cv::Mat next;
        cv::pyrDown(pyramid.back(), next);
        pyramid.push_back(next);
    }
    const int top = static_cast<int>(pyramid.size()) - 1;
    state.pyramid_levels = top + 1;
    std::vector<Gradient> fields(pyramid.size());
    for (int l=0;l<=top;++l)
        fields[l]=gradients(pyramid[l], options_.gaussian_sigma, options.min_gradient,options.backend);
    std::vector<double> radii(top+1,1);
    for(int l=0;l<=top;++l)
        for(const auto& f:levels_[l].fine)radii[l]=std::max(radii[l],static_cast<double>(cv::norm(f.offset)));
    struct Band {int level;double low,high;};
    std::vector<Band> bands;
    if(options.strategy==SearchStrategy::Adaptive){
        std::vector<double> boundaries{options.scale_min};
        for(int l=1;l<=top;++l){
            const double edge=8*std::ldexp(1.0,l)/std::min(template_size_.width,template_size_.height);
            if(edge>options.scale_min+1e-9 && edge<options.scale_max-1e-9)boundaries.push_back(edge);
        }
        boundaries.push_back(options.scale_max);
        for(size_t i=1;i<boundaries.size();++i){
            int level=0;
            for(int l=1;l<=top;++l){
                if(std::min(template_size_.width,template_size_.height)*boundaries[i-1]/std::ldexp(1.0,l)<8-1e-9)break;
                level=l;
            }
            bands.push_back({level,boundaries[i-1],boundaries[i]});
        }
    }else bands.push_back({top,options.scale_min,options.scale_max});
    // All scale bands share image preprocessing. Only the small coarse response
    // maps need padding; dense floating-point search reads the original planes.
    for(int l=0;l<=top;++l){
        if(radii[l]*options.scale_max>2048)continue;
        auto& field=fields[l].field;
        field.padding=static_cast<int>(std::ceil(radii[l]*options.scale_max))+20;
    }
    for(const auto& band:bands){
        auto& field=fields[band.level].field;
        if(field.padding==0)continue;
        if(options.strategy==SearchStrategy::Adaptive && field.responses.empty())detail::prepareResponses(field,field.padding,polarity);
        else if(options.strategy==SearchStrategy::Hierarchical)detail::prepareQuantized(field,field.padding);
    }
    state.preprocess_ms=lap();
    auto search_band=[&](const Band& band){
        const auto coarse_start=std::chrono::steady_clock::now();
        const int top=band.level;
        const double radius=radii[top];
        const double coarse_spacing=options.strategy==SearchStrategy::Adaptive&&!fields[top].field.responses.empty()?1.6:0.8;
        const double angle_step = options.angle_extent == 0 ? 0 :
            (options.angle_step > 0 ? options.angle_step : std::clamp(coarse_spacing / (radius * band.high) * 180 / pi, 0.25, 12.0));
        double scale_step = band.low == band.high ? 0 :
            (options.scale_step > 0 ? options.scale_step : std::min(0.1, 0.8 / radius));
        // Avoid enumerating a fine scale grid over every coarse-level position.
        // Candidates are refined through the pyramid; the requested range is unchanged.
        if(options.strategy!=SearchStrategy::Reference && scale_step>0)
            scale_step=std::max(scale_step,std::min(0.2,coarse_spacing/radius));
        const auto angles = axisSamples(domain.angle_begin, domain.angle_end, angle_step, domain.circular);
        const auto scales = axisSamples(band.low, band.high, scale_step, false);
        require(angles.size() * static_cast<unsigned long long>(scales.size()) <= 200000,
                "too many angle/scale variants; narrow ranges or increase steps");
        const int variant_count=static_cast<int>(angles.size()*scales.size());
        state.pose_variants+=variant_count;
        const double divisor = std::ldexp(1.0, top);
        const int xmin = std::max(0, static_cast<int>(std::floor(domain.x_begin / divisor)));
        const int xmax = std::min(fields[top].field.x.cols - 1, static_cast<int>(std::ceil(domain.x_end / divisor)));
        const int ymin = std::max(0, static_cast<int>(std::floor(domain.y_begin / divisor)));
        const int ymax = std::min(fields[top].field.x.rows - 1, static_cast<int>(std::ceil(domain.y_end / divisor)));
        // Coarse contour and image subsampling can lower scores: reserve a recall margin.
        const double coarse_threshold = options.min_score * (options.strategy==SearchStrategy::Adaptive?0.85:0.65);
        std::vector<std::vector<Pose>> per_variant(variant_count);
        cv::parallel_for_(cv::Range(0, variant_count), [&](const cv::Range& range) {
            detail::Transformed tf(static_cast<int>(levels_[top].coarse.size()));
            cv::Mat_<float> scores(ymax-ymin+1,xmax-xmin+1);
            double cached_angle=std::numeric_limits<double>::quiet_NaN();
            std::vector<int> cached_bins;
            for (int k = range.start; k < range.end; ++k) {
                const double a = angles[k / scales.size()], s = scales[k % scales.size()];
                transformInto(levels_[top].coarse,a,s,tf);
                if(options.strategy==SearchStrategy::Adaptive&&!fields[top].field.responses.empty()){
                    if(a!=cached_angle){detail::prepareResponseBins(tf);cached_bins=tf.response_bins;cached_angle=a;}
                    else tf.response_bins=cached_bins;
                }
                const auto dense=options.strategy==SearchStrategy::Adaptive?kernels.response_dense:
                                 options.strategy!=SearchStrategy::Reference?kernels.fast_dense:kernels.dense;
                dense(fields[top].field, tf, xmin, ymin, scores, polarity, coarse_threshold, options.greediness);
                for (int y = 0; y < scores.rows; ++y) {
                    for (int x = 0; x < scores.cols; ++x) {
                        const float value = scores(y, x);
                        if (value < coarse_threshold) continue;
                        bool maximum = true;
                        for (int dy = -1; dy <= 1 && maximum; ++dy) {
                            for (int dx = -1; dx <= 1; ++dx) {
                                const int xx = x + dx, yy = y + dy;
                                if ((dx == 0 && dy == 0) || xx < 0 || yy < 0 || xx >= scores.cols || yy >= scores.rows) continue;
                                if (scores(yy, xx) > value ||
                                    (scores(yy, xx) == value && (yy < y || (yy == y && xx < x)))) {
                                    maximum = false; break;
                                }
                            }
                        }
                        if (maximum) per_variant[k].push_back({static_cast<double>(x + xmin),
                            static_cast<double>(y + ymin), a, s, value});
                    }
                }
            }
        });
        std::vector<Pose> candidates;
        size_t candidate_count=0;for(const auto& bucket:per_variant)candidate_count+=bucket.size();
        candidates.reserve(candidate_count);
        for (auto& bucket : per_variant) candidates.insert(candidates.end(), bucket.begin(), bucket.end());
        state.coarse_candidates += static_cast<int>(candidates.size());
        candidates = consolidate(std::move(candidates), options.max_candidates,
                                 angle_step, scale_step, domain.circular, state.candidate_limit_hit);
        const auto propagate_start=std::chrono::steady_clock::now();
        state.coarse_ms+=std::chrono::duration<double,std::milli>(propagate_start-coarse_start).count();
        for (int l = top - 1; l >= 0 && !candidates.empty(); --l) {
            const double factor = std::ldexp(1.0, l);
            const double a_step = angle_step / std::ldexp(1.0, top - l);
            const double s_step = scale_step / std::ldexp(1.0, top - l);
            const auto& features = l == 0 && options.strategy==SearchStrategy::Reference ? levels_[l].fine : levels_[l].coarse;
            std::vector<Pose> next(candidates.size());
            cv::parallel_for_(cv::Range(0, static_cast<int>(candidates.size())), [&](const cv::Range& range) {
                detail::Transformed tf(static_cast<int>(features.size()));
                for (int k = range.start; k < range.end; ++k) {
                    const auto& parent = candidates[k];
                    Pose best;
                    if(options.strategy==SearchStrategy::Adaptive){
                        auto spatial=[&](Pose seed,int radius){
                            Pose result=seed;
                            const double margin=l==0?0:1;
                            const int left=std::max({0,static_cast<int>(seed.x)-radius,static_cast<int>(std::ceil(domain.x_begin/factor-margin))});
                            const int right=std::min({fields[l].field.x.cols-1,static_cast<int>(seed.x)+radius,static_cast<int>(std::floor(domain.x_end/factor+margin))});
                            const int upper=std::max({0,static_cast<int>(seed.y)-radius,static_cast<int>(std::ceil(domain.y_begin/factor-margin))});
                            const int lower=std::min({fields[l].field.x.rows-1,static_cast<int>(seed.y)+radius,static_cast<int>(std::floor(domain.y_end/factor+margin))});
                            if(left>right||upper>lower)return result;
                            transformInto(features,seed.angle,seed.scale,tf);
                            float storage[25];cv::Mat_<float> scores(lower-upper+1,right-left+1,storage);
                            kernels.dense(fields[l].field,tf,left,upper,scores,polarity,seed.score,0);
                            for(int yy=0;yy<scores.rows;++yy)for(int xx=0;xx<scores.cols;++xx)
                                if(scores(yy,xx)>result.score)result={static_cast<double>(left+xx),static_cast<double>(upper+yy),seed.angle,seed.scale,scores(yy,xx)};
                            return result;
                        };
                        best=spatial({parent.x*2,parent.y*2,parent.angle,parent.scale,rejected},2);
                        for(int sweep=0;sweep<2;++sweep){
                            const Pose seed=best;
                            for(int ai=(a_step==0?0:-1);ai<=(a_step==0?0:1);++ai)
                                for(int si=(s_step==0?0:-1);si<=(s_step==0?0:1);++si){
                                    if(ai==0&&si==0)continue;
                                    const double a=domain.constrainAngle(seed.angle+ai*a_step);
                                    const double s=std::clamp(seed.scale+si*s_step,domain.scale_begin,domain.scale_end);
                                    transformInto(features,a,s,tf);
                                    const double score=scoreAt(fields[l].field,tf,best.x,best.y,polarity,best.score,0);
                                    if(score>best.score)best={best.x,best.y,a,s,score};
                                }
                            best=spatial(best,1);
                            if(best.score<=seed.score+1e-7)break;
                        }
                        next[k]=best;
                        continue;
                    }
                    for (int ai = (a_step == 0 ? 0 : -1); ai <= (a_step == 0 ? 0 : 1); ++ai) {
                        const double a = domain.constrainAngle(parent.angle + ai * a_step);
                        for (int si = (s_step == 0 ? 0 : -1); si <= (s_step == 0 ? 0 : 1); ++si) {
                            const double s = std::clamp(parent.scale + si * s_step, domain.scale_begin, domain.scale_end);
                            transformInto(features,a,s,tf);
                            if(options.strategy!=SearchStrategy::Reference){
                                const double margin=l==0?0:1;
                                const int left=std::max({0,static_cast<int>(parent.x*2)-2,static_cast<int>(std::ceil(domain.x_begin/factor-margin))});
                                const int right=std::min({fields[l].field.x.cols-1,static_cast<int>(parent.x*2)+2,static_cast<int>(std::floor(domain.x_end/factor+margin))});
                                const int upper=std::max({0,static_cast<int>(parent.y*2)-2,static_cast<int>(std::ceil(domain.y_begin/factor-margin))});
                                const int lower=std::min({fields[l].field.x.rows-1,static_cast<int>(parent.y*2)+2,static_cast<int>(std::floor(domain.y_end/factor+margin))});
                                if(right>=left&&lower>=upper){
                                    float storage[25];
                                    cv::Mat_<float> scores(lower-upper+1,right-left+1,storage);
                                    kernels.dense(fields[l].field,tf,left,upper,scores,polarity,std::max(best.score,coarse_threshold),0);
                                    for(int yy=0;yy<scores.rows;++yy)for(int xx=0;xx<scores.cols;++xx)
                                        if(scores(yy,xx)>best.score)best={static_cast<double>(left+xx),static_cast<double>(upper+yy),a,s,scores(yy,xx)};
                                }
                                continue;
                            }
                            for (int dy = -2; dy <= 2; ++dy) {
                                for (int dx = -2; dx <= 2; ++dx) {
                                    const double x = parent.x * 2 + dx, y = parent.y * 2 + dy;
                                    // Intermediate levels may overhang the ROI by one coarse pixel.
                                    const double margin = l == 0 ? 0 : 1;
                                    if (x < domain.x_begin / factor - margin || x > domain.x_end / factor + margin ||
                                        y < domain.y_begin / factor - margin || y > domain.y_end / factor + margin ||
                                        x < 0 || y < 0 || x > fields[l].field.x.cols - 1 || y > fields[l].field.x.rows - 1) continue;
                                    const double value = scoreAt(fields[l].field, tf, x, y, polarity,
                                                                 std::max(best.score, coarse_threshold),0);
                                    if (value > best.score) best = {x, y, a, s, value};
                                }
                            }
                        }
                    }
                    next[k] = best;
                }
            });
            const double level_threshold = options.strategy==SearchStrategy::Adaptive?
                options.min_score*(0.8+0.15*(top-l)/std::max(1,top)):
                options.strategy!=SearchStrategy::Reference ?
                options.min_score*(0.65+0.25*(top-l)/std::max(1,top)) : coarse_threshold;
            next.erase(std::remove_if(next.begin(), next.end(), [&](const Pose& p) {
                return p.score < level_threshold;
            }), next.end());
            candidates = consolidate(std::move(next), options.max_candidates, a_step, s_step,
                                     domain.circular, state.candidate_limit_hit);
        }
        state.propagate_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-propagate_start).count();
        for(auto& p:candidates){
            p.angle_step=angle_step/std::ldexp(1.0,top);
            p.scale_step=scale_step/std::ldexp(1.0,top);
        }
        return candidates;

    };
    std::vector<Pose> candidates;
    for(const auto& band:bands){
        auto found=search_band(band);
        candidates.insert(candidates.end(),found.begin(),found.end());
    }
    const auto merge_start=std::chrono::steady_clock::now();
    candidates=consolidate(std::move(candidates),options.max_candidates,0,0,domain.circular,state.candidate_limit_hit);
    state.propagate_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-merge_start).count();
    stage_time=std::chrono::steady_clock::now();
    std::vector<Pose> refined(candidates.size());
    cv::parallel_for_(cv::Range(0, static_cast<int>(candidates.size())), [&](const cv::Range& range) {
        for (int k = range.start; k < range.end; ++k) {
            Pose p = candidates[k];
            const double final_angle_step=p.angle_step,final_scale_step=p.scale_step;
            if (p.x < domain.x_begin || p.x > domain.x_end || p.y < domain.y_begin || p.y > domain.y_end) {
                refined[k] = Pose(); continue;
            }
            if(options.strategy!=SearchStrategy::Reference)
                p=refine(p,levels_[0].fine,fields[0],domain,polarity,final_angle_step,final_scale_step,scoreAt,false,
                         options.strategy==SearchStrategy::Adaptive?3:1);
            if (options.subpixel) {
                p = refine(p, levels_[0].fine, fields[0], domain, polarity, final_angle_step, final_scale_step,scoreAt,true);
            } else {
                const auto tf = transform(levels_[0].fine, p.angle, p.scale);
                p.score = scoreAt(fields[0].field, tf, p.x, p.y, polarity, options.min_score,0);
            }
            refined[k] = p;
        }
    });
    state.refine_ms = lap();
    std::sort(refined.begin(), refined.end(), poseOrder);
    std::vector<Match> matches;
    for (const auto& p : refined) {
        if (p.score + 1e-7 < options.min_score) continue;
        ++state.final_candidates;
        const cv::RotatedRect bounds(cv::Point2f(static_cast<float>(p.x), static_cast<float>(p.y)),
            cv::Size2f(static_cast<float>(template_size_.width * p.scale),
                       static_cast<float>(template_size_.height * p.scale)),
            static_cast<float>(normalizeAngle(p.angle)));
        bool suppressed = false;
        for (const auto& kept : matches) {
            if (overlap(bounds, kept.bounds,options.overlap_metric) > options.max_overlap) { suppressed = true; break; }
        }
        if (!suppressed) matches.push_back({{p.x, p.y}, normalizeAngle(p.angle), p.scale, p.score, bounds});
    }
    if (options.max_matches > 0 && static_cast<int>(matches.size()) > options.max_matches)
        matches.resize(options.max_matches);
    state.nms_ms = lap();
    finish();
    return matches;
}

std::vector<cv::Point2f> ShapeMatcher::contour(const Match& match, bool coarse) const {
    if (!trained()) throw std::logic_error("train a template before requesting contours");
    require(finite(match.center.x) && finite(match.center.y) && finite(match.angle) &&
            finite(match.scale) && match.scale > 0 && match.scale <= 100 &&
            std::abs(match.center.x) <= std::numeric_limits<float>::max() / 4.0 &&
            std::abs(match.center.y) <= std::numeric_limits<float>::max() / 4.0,
            "match pose must fit float coordinates with scale in (0,100]");
    const auto tf = transform(coarse ? levels_[0].coarse : levels_[0].fine, match.angle, match.scale);
    std::vector<cv::Point2f> points;
    points.reserve(tf.count);
    for (int i=0;i<tf.count;++i) points.emplace_back(static_cast<float>(match.center.x)+tf.x()[i],
                                                 static_cast<float>(match.center.y)+tf.y()[i]);
    return points;
}

cv::Mat drawMatches(const cv::Mat& image, const ShapeMatcher& model, const std::vector<Match>& matches) {
    const auto gray = gray8(image);
    cv::Mat out;
    if (image.channels() == 3) out = image.clone();
    else if (image.channels() == 4) cv::cvtColor(image, out, cv::COLOR_BGRA2BGR);
    else cv::cvtColor(gray, out, cv::COLOR_GRAY2BGR);
    for (size_t i = 0; i < matches.size(); ++i) {
        const auto& m = matches[i];
        for (auto p : model.contour(m)) cv::circle(out, p, 1, cv::Scalar(40, 220, 40), -1, cv::LINE_AA);
        cv::Point2f corners[4];
        m.bounds.points(corners);
        for (int j = 0; j < 4; ++j) cv::line(out, corners[j], corners[(j + 1) % 4], cv::Scalar(0, 180, 255), 1, cv::LINE_AA);
        cv::drawMarker(out, m.center, cv::Scalar(255, 0, 255), cv::MARKER_CROSS, 12, 1);
        const auto label = cv::format("#%d %.3f %.1fdeg x%.2f", static_cast<int>(i + 1), m.score, m.angle, m.scale);
        cv::putText(out, label, m.center + cv::Point2d(5, -10), cv::FONT_HERSHEY_SIMPLEX, 0.4,
                    cv::Scalar(255, 220, 30), 1, cv::LINE_AA);
    }
    return out;
}

const char* polarityName(Polarity polarity) {
    switch (polarity) {
        case Polarity::Preserve: return "preserve";
        case Polarity::GlobalInversion: return "global";
        case Polarity::LocalInversion: return "local";
    }
    throw std::invalid_argument("invalid polarity");
}
} // namespace shape_match
