#pragma once
#include <shape_match/shape_match.hpp>
#include <vector>

namespace shape_match::detail {
struct Field {
    cv::Mat_<float> x, y;
    cv::Mat_<cv::Vec2s> quantized; // Padded signed directions, magnitude 127.
    std::vector<cv::Mat_<unsigned char>> responses; // Coarse, spatially tolerant orientation responses.
    int padding = 0;
};
struct Transformed {
    std::vector<float> values;
    std::vector<int> response_bins; // Optional directed bins, reusable across scales at one angle.
    int count = 0;
    explicit Transformed(int n = 0) : values(static_cast<size_t>(n)*4), count(n) {}
    float* x() { return values.data(); }
    float* y() { return values.data()+count; }
    float* dx() { return values.data()+2*count; }
    float* dy() { return values.data()+3*count; }
    const float* x() const { return values.data(); }
    const float* y() const { return values.data()+count; }
    const float* dx() const { return values.data()+2*count; }
    const float* dy() const { return values.data()+3*count; }
};
using ScoreFunction = float (*)(const Field&, const Transformed&, double, double,
                                Polarity, double, double);
using DenseFunction = void (*)(const Field&, const Transformed&, int, int,
                                cv::Mat_<float>&, Polarity, double, double);
using NormalizeFunction = void (*)(Field&, cv::Mat_<float>&, double);
using GradientFunction = void (*)(const cv::Mat&,Field&,cv::Mat_<float>&,double);
void scalarNormalize(Field&, cv::Mat_<float>&, double);
void scalarGradient(const cv::Mat&,Field&,cv::Mat_<float>&,double);
float scalarScore(const Field&, const Transformed&, double, double, Polarity, double, double);
void scalarDense(const Field&, const Transformed&, int, int, cv::Mat_<float>&, Polarity, double, double);
void prepareQuantized(Field&, int padding);
void scalarFastDense(const Field&, const Transformed&, int, int, cv::Mat_<float>&, Polarity, double, double);
struct ResponseTap { const unsigned char* positive; const unsigned char* negative; };
void prepareResponses(Field&, int padding, Polarity);
void prepareResponseBins(Transformed&);
std::vector<ResponseTap> responseTaps(const Field&, const Transformed&, Polarity);
void scalarResponseDense(const Field&, const Transformed&, int, int, cv::Mat_<float>&, Polarity, double, double);
#ifdef SM_HAVE_AVX2
void avx2Normalize(Field&, cv::Mat_<float>&, double);
void avx2Gradient(const cv::Mat&,Field&,cv::Mat_<float>&,double);
float avx2Score(const Field&, const Transformed&, double, double, Polarity, double, double);
void avx2Dense(const Field&, const Transformed&, int, int, cv::Mat_<float>&, Polarity, double, double);
void avx2FastDense(const Field&, const Transformed&, int, int, cv::Mat_<float>&, Polarity, double, double);
void avx2ResponseDense(const Field&, const Transformed&, int, int, cv::Mat_<float>&, Polarity, double, double);
#endif
struct Kernels { ScoreFunction score; DenseFunction dense; DenseFunction fast_dense; DenseFunction response_dense; NormalizeFunction normalize; GradientFunction gradient; bool avx2; };
Kernels selectKernels(Backend backend);
} // namespace shape_match::detail
