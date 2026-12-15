#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <shape_match/shape_match.hpp>

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <stdexcept>

namespace py = pybind11;
namespace sm = shape_match;
using Rect = std::array<int, 4>;
using FeatureLevels = std::vector<std::vector<std::array<float, 4>>>;

namespace {
// Keep the backing array alive even when a strided NumPy view needs a compact copy.
struct Image {
    py::array owner;
    cv::Mat view;

    explicit Image(const py::array& input, bool mask = false) {
        if (!input.dtype().is(py::dtype::of<unsigned char>()))
            throw py::type_error("Expected a uint8 NumPy array.");
        const auto dims = input.ndim();
        if (dims != 2 && (mask || dims != 3 ||
                (input.shape(2) != 3 && input.shape(2) != 4)))
            throw py::value_error(mask ? "Expected a single-channel mask (H,W)."
                                       : "Expected gray (H,W), BGR (H,W,3), or BGRA (H,W,4).");
        const auto h = input.shape(0), w = input.shape(1);
        if (h <= 0 || w <= 0 || h > 32768 || w > 32768 || input.nbytes() > 512LL * 1024 * 1024)
            throw py::value_error("Image exceeds size limits or is empty.");
        owner = py::array::ensure(input, py::array::c_style);
        if (!owner) throw py::value_error("Cannot create a contiguous image.");
        const int channels = dims == 2 ? 1 : static_cast<int>(owner.shape(2));
        view = cv::Mat(static_cast<int>(h), static_cast<int>(w), CV_8UC(channels),
                       const_cast<void*>(owner.data()), static_cast<size_t>(owner.strides(0)));
    }
};

sm::Polarity parsePolarity(const std::string& name) {
    if (name == "sensitive") return sm::Polarity::Preserve;
    if (name == "global") return sm::Polarity::GlobalInversion;
    if (name == "local") return sm::Polarity::LocalInversion;
    throw py::value_error("polarity must be sensitive, global, or local.");
}

class GradientMatcher {
public:
    explicit GradientMatcher(const std::string& backend) {
        if (backend == "scalar") backend_ = sm::Backend::Scalar;
        else if (backend == "avx2") {
            if (!sm::avx2Available())
                throw std::runtime_error("AVX2 is unavailable. Select backend='scalar'.");
            backend_ = sm::Backend::AVX2;
        } else throw py::value_error("backend must be avx2 or scalar.");
    }

    void addTemplate(const py::array& source, std::optional<Rect> roi,
                     const std::optional<py::array>& mask, int num_features, int pyramid_levels,
                     double weak_threshold, double strong_threshold) {
        Image image(source);
        cv::Rect rect(0, 0, image.view.cols, image.view.rows);
        if (roi) {
            auto [x, y, width, height] = *roi;
            if (x < 0 || y < 0 || width <= 0 || height <= 0 ||
                x > image.view.cols - width || y > image.view.rows - height)
                throw py::value_error("roi must lie inside the template image.");
            rect = {x, y, width, height};
        }
        std::optional<Image> training_mask;
        if (mask) {
            training_mask.emplace(*mask, true);
            if (training_mask->view.size() != image.view.size())
                throw py::value_error("mask must match the full template image size.");
        }
        auto options = sm::fastTrainOptions();
        options.max_features = num_features;
        options.coarse_features = std::min(options.coarse_features, num_features);
        options.pyramid_levels = pyramid_levels;
        options.canny_low = weak_threshold;
        options.canny_high = strong_threshold;
        auto next = std::make_shared<sm::ShapeMatcher>(options);
        next->train(image.view, rect, training_mask ? training_mask->view : cv::Mat());
        model_ = std::move(next);
    }

    std::vector<sm::Match> match(const py::array& source, double min_score, double angle_start,
            double angle_extent, double angle_step, double scale_min, double scale_max,
            double scale_step, int max_matches, double max_overlap, const std::string& overlap_metric,
            const std::string& polarity, bool subpixel, double greediness, int max_candidates) const {
        // An in-flight find owns its snapshot if another thread retrains or closes this matcher.
        const auto model = model_;
        if (!model) throw std::runtime_error("Call add_template() before match().");
        Image image(source);
        auto options = sm::fastMatchOptions();
        options.backend = backend_;
        options.min_score = min_score;
        options.angle_start = angle_start;
        options.angle_extent = angle_extent;
        options.angle_step = angle_step;
        options.scale_min = scale_min;
        options.scale_max = scale_max;
        options.scale_step = scale_step;
        options.max_matches = max_matches;
        options.max_overlap = max_overlap;
        if (overlap_metric == "smaller") options.overlap_metric = sm::OverlapMetric::SmallerArea;
        else if (overlap_metric == "iou") options.overlap_metric = sm::OverlapMetric::IoU;
        else throw py::value_error("overlap_metric must be smaller or iou.");
        options.subpixel = subpixel;
        options.greediness = greediness;
        options.max_candidates = max_candidates;
        const auto mode = parsePolarity(polarity);
        py::gil_scoped_release release;
        return model->find(image.view, options, mode);
    }

    FeatureLevels featureLevels() const {
        if (!model_) throw std::runtime_error("No gradient template loaded.");
        FeatureLevels result;
        for (const auto& level : model_->levels()) {
            auto& features = result.emplace_back();
            for (const auto& f : level.fine)
                features.push_back({f.offset.x, f.offset.y, f.direction.x, f.direction.y});
        }
        return result;
    }

    void restoreFeatures(int width, int height, const FeatureLevels& features) {
        std::vector<sm::ModelLevel> levels;
        for (const auto& rows : features) {
            auto& level = levels.emplace_back();
            for (const auto& row : rows)
                level.fine.push_back({{row[0], row[1]}, {row[2], row[3]}});
        }
        auto next = std::make_shared<sm::ShapeMatcher>(sm::fastTrainOptions());
        next->restore({width, height}, std::move(levels));
        model_ = std::move(next);
    }

    void close() { model_.reset(); }

private:
    sm::Backend backend_;
    std::shared_ptr<const sm::ShapeMatcher> model_;
};
}

PYBIND11_MODULE(shape_gradient, module) {
    using namespace pybind11::literals;
    module.doc() = "Gradient-direction template matching for uint8 NumPy images.";
    module.def("avx2_available", &sm::avx2Available);
    py::class_<sm::Match>(module, "Match")
        .def_property_readonly("center", [](const sm::Match& m) {
            return py::make_tuple(m.center.x, m.center.y);
        })
        .def_readonly("angle", &sm::Match::angle, "Clockwise degrees.")
        .def_readonly("scale", &sm::Match::scale)
        .def_readonly("score", &sm::Match::score)
        .def_property_readonly("quad", [](const sm::Match& m) {
            cv::Point2f points[4];
            m.bounds.points(points);
            py::tuple corners(4);
            for (int i = 0; i < 4; ++i) corners[i] = py::make_tuple(points[i].x, points[i].y);
            return corners;
        });
    py::class_<GradientMatcher>(module, "GradientMatcher")
        .def(py::init<const std::string&>(), "backend"_a = "avx2")
        .def("add_template", &GradientMatcher::addTemplate, "image"_a.noconvert(),
             "roi"_a = py::none(), "mask"_a = py::none(), py::kw_only(),
             "num_features"_a = 600, "pyramid_levels"_a = 6,
             "weak_threshold"_a = 30., "strong_threshold"_a = 80.,
             "Train one template, replacing the previous model on success. ROI is (x,y,w,h).")
        .def("match", &GradientMatcher::match, "image"_a.noconvert(), py::kw_only(),
             "min_score"_a = 0.75, "angle_start"_a = -30., "angle_extent"_a = 60.,
             "angle_step"_a = 0., "scale_min"_a = 1., "scale_max"_a = 1., "scale_step"_a = 0.,
             "max_matches"_a = 20, "max_overlap"_a = 0.35, "overlap_metric"_a = "smaller",
             "polarity"_a = "sensitive", "subpixel"_a = true, "greediness"_a = 0.,
             "max_candidates"_a = 200, "Find matches in scene coordinates.")
        .def("feature_levels", &GradientMatcher::featureLevels,
             "Return pyramid features as (centered x, centered y, direction x, direction y).")
        .def("restore_features", &GradientMatcher::restoreFeatures, "width"_a, "height"_a, "levels"_a)
        .def("close", &GradientMatcher::close)
        .def("__enter__", [](GradientMatcher& self) -> GradientMatcher& { return self; },
             py::return_value_policy::reference_internal)
        .def("__exit__", [](GradientMatcher& self, py::object, py::object, py::object) { self.close(); });
}
