#include "kernels.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <opencv2/imgproc.hpp>

namespace shape_match {
bool avx2Available() noexcept {
#ifdef SM_HAVE_AVX2
    return cv::checkHardwareSupport(CV_CPU_AVX2);
#else
    return false;
#endif
}
namespace detail {
void scalarNormalize(Field& g,cv::Mat_<float>& magnitude,double minimum){
    magnitude.create(g.x.size());
    for(int y=0;y<g.x.rows;++y){
        auto* gx=g.x.ptr<float>(y);auto* gy=g.y.ptr<float>(y);auto* mag=magnitude.ptr<float>(y);
        for(int x=0;x<g.x.cols;++x){
            const float u=gx[x],v=gy[x],m=std::sqrt(u*u+v*v);
            mag[x]=m;
            const float inverse=m>0&&m>=minimum?1/m:0;
            gx[x]=u*inverse;gy[x]=v*inverse;
        }
    }
}
void scalarGradient(const cv::Mat& smoothed,Field& g,cv::Mat_<float>& magnitude,double minimum){
    cv::Sobel(smoothed,g.x,CV_32F,1,0,3,1,0,cv::BORDER_REFLECT_101|cv::BORDER_ISOLATED);
    cv::Sobel(smoothed,g.y,CV_32F,0,1,3,1,0,cv::BORDER_REFLECT_101|cv::BORDER_ISOLATED);
    scalarNormalize(g,magnitude,minimum);
}
float scalarScore(const Field& g, const Transformed& f, double cx, double cy,
                  Polarity polarity, double threshold, double greediness) {
    double sum=0;
    for (int i=0;i<f.count;++i) {
        const float x=static_cast<float>(cx)+f.x()[i], y=static_cast<float>(cy)+f.y()[i];
        float dot=0;
        if (x>=0 && y>=0 && x<=g.x.cols-1 && y<=g.x.rows-1) {
            const int x0=static_cast<int>(x),y0=static_cast<int>(y);
            const int x1=std::min(x0+1,g.x.cols-1),y1=std::min(y0+1,g.x.rows-1);
            const float ax=x-x0,ay=y-y0;
            const float u=(g.x(y0,x0)*(1-ax)+g.x(y0,x1)*ax)*(1-ay)+(g.x(y1,x0)*(1-ax)+g.x(y1,x1)*ax)*ay;
            const float v=(g.y(y0,x0)*(1-ax)+g.y(y0,x1)*ax)*(1-ay)+(g.y(y1,x0)*(1-ax)+g.y(y1,x1)*ax)*ay;
            dot=std::clamp(f.dx()[i]*u+f.dy()[i]*v,-1.0f,1.0f);
        }
        sum+=polarity==Polarity::LocalInversion?std::abs(dot):dot;
        if (threshold>0 && (i&15)==15) {
            const int j=i+1;
            const double current=polarity==Polarity::GlobalInversion?std::abs(sum):sum;
            const double bound=(1-greediness)*(f.count*threshold-(f.count-j))+greediness*threshold*j;
            if (current+1e-5<bound) return -2;
        }
    }
    if (polarity==Polarity::GlobalInversion) sum=std::abs(sum);
    return static_cast<float>(std::clamp(sum/f.count,-1.0,1.0));
}
void scalarDense(const Field& g,const Transformed& f,int xmin,int ymin,
                 cv::Mat_<float>& out,Polarity p,double t,double greed) {
    for(int y=0;y<out.rows;++y) for(int x=0;x<out.cols;++x)
        out(y,x)=scalarScore(g,f,x+xmin,y+ymin,p,t,greed);
}
void prepareQuantized(Field& g,int padding) {
    g.padding=padding;
    g.quantized=cv::Mat_<cv::Vec2s>(g.x.rows+2*padding,g.x.cols+2*padding,cv::Vec2s(0,0));
    for(int y=0;y<g.x.rows;++y)for(int x=0;x<g.x.cols;++x)
        g.quantized(y+padding,x+padding)=cv::Vec2s(
            static_cast<short>(std::lround(g.x(y,x)*127)),
            static_cast<short>(std::lround(g.y(y,x)*127)));
}
void scalarFastDense(const Field& g,const Transformed& f,int xmin,int ymin,
                     cv::Mat_<float>& out,Polarity p,double threshold,double greed) {
    if(g.quantized.empty()){scalarDense(g,f,xmin,ymin,out,p,threshold,greed);return;}
    struct Tap {int x,y,dx,dy;};
    std::vector<Tap> taps; taps.reserve(f.count);
    for(int i=0;i<f.count;++i)taps.push_back({static_cast<int>(std::floor(f.x()[i]+0.5f)),
        static_cast<int>(std::floor(f.y()[i]+0.5f)),static_cast<int>(std::lround(f.dx()[i]*127)),
        static_cast<int>(std::lround(f.dy()[i]*127))});
    for(int y=0;y<out.rows;++y)for(int x=0;x<out.cols;++x){
        int sum=0;bool rejected=false;
        for(int i=0;i<f.count;++i){
            const float fx=x+xmin+f.x()[i],fy=y+ymin+f.y()[i];
            if(fx>=0&&fy>=0&&fx<=g.x.cols-1&&fy<=g.x.rows-1){
                const auto& t=taps[i];
                const auto v=g.quantized(y+ymin+t.y+g.padding,x+xmin+t.x+g.padding);
                const int dot=std::clamp(v[0]*t.dx+v[1]*t.dy,-16129,16129);
                sum+=p==Polarity::LocalInversion?std::abs(dot):dot;
            }
            if(threshold>0&&(i&15)==15){
                const double bound=16129*((1-greed)*(f.count*threshold-(f.count-i-1))+greed*threshold*(i+1));
                if((p==Polarity::GlobalInversion?std::abs(sum):sum)+1e-4<bound){rejected=true;break;}
            }
        }
        if(p==Polarity::GlobalInversion)sum=std::abs(sum);
        out(y,x)=rejected?-2:static_cast<float>(sum/(16129.0*f.count));
    }
}
void prepareResponses(Field& g,int padding,Polarity polarity){
    g.padding=padding;
    const int count=polarity==Polarity::LocalInversion?16:32;
    g.responses.resize(count);
    for(int bin=0;bin<count;++bin){
        const double angle=bin*3.14159265358979323846/16;
        cv::Mat response=g.x*std::cos(angle)+g.y*std::sin(angle),positive,quantized,spread;
        if(polarity==Polarity::LocalInversion)positive=cv::abs(response);
        else cv::max(response,0,positive);
        cv::min(positive,1,positive);
        positive.convertTo(quantized,CV_8U,127);
        cv::dilate(quantized,spread,cv::Mat(),cv::Point(-1,-1),1,cv::BORDER_CONSTANT,0);
        cv::copyMakeBorder(spread,g.responses[bin],padding,padding,padding,padding,cv::BORDER_CONSTANT|cv::BORDER_ISOLATED,0);
    }
}
void prepareResponseBins(Transformed& f){
    f.response_bins.resize(f.count);
    for(int i=0;i<f.count;++i)
        f.response_bins[i]=static_cast<int>(std::floor(std::atan2(f.dy()[i],f.dx()[i])*16/3.14159265358979323846+0.5));
}
std::vector<ResponseTap> responseTaps(const Field& g,const Transformed& f,Polarity polarity){
    const int count=static_cast<int>(g.responses.size());
    const int stride=static_cast<int>(g.responses[0].step1());
    std::vector<ResponseTap> taps;taps.reserve(f.count);
    for(int i=0;i<f.count;++i){
        int bin=f.response_bins.size()==static_cast<size_t>(f.count)?f.response_bins[i]:
            static_cast<int>(std::floor(std::atan2(f.dy()[i],f.dx()[i])*16/3.14159265358979323846+0.5));
        bin=(bin%count+count)%count;
        const int x=static_cast<int>(std::floor(f.x()[i]+0.5f)),y=static_cast<int>(std::floor(f.y()[i]+0.5f));
        const auto* positive=g.responses[bin].ptr<unsigned char>(g.padding)+g.padding+y*stride+x;
        const auto* negative=polarity==Polarity::GlobalInversion?
            g.responses[(bin+16)%32].ptr<unsigned char>(g.padding)+g.padding+y*stride+x:nullptr;
        taps.push_back({positive,negative});
    }
    return taps;
}
void scalarResponseDense(const Field& g,const Transformed& f,int xmin,int ymin,
                         cv::Mat_<float>& out,Polarity p,double threshold,double greed){
    if(g.responses.empty()){scalarFastDense(g,f,xmin,ymin,out,p,threshold,greed);return;}
    const auto taps=responseTaps(g,f,p);
    const int stride=static_cast<int>(g.responses[0].step1());
    for(int y=0;y<out.rows;++y)for(int x=0;x<out.cols;++x){
        const int offset=(y+ymin)*stride+x+xmin;
        int sum=0,opposite=0;bool rejected=false;
        for(int i=0;i<f.count;++i){
            sum+=taps[i].positive[offset];
            if(p==Polarity::GlobalInversion)opposite+=taps[i].negative[offset];
            if(threshold>0&&(i&15)==15){
                const double bound=127*((1-greed)*(f.count*threshold-(f.count-i-1))+greed*threshold*(i+1));
                if(std::max(sum,opposite)+1e-4<bound){rejected=true;break;}
            }
        }
        out(y,x)=rejected?-2:static_cast<float>(std::max(sum,opposite)/(127.0*f.count));
    }
}
Kernels selectKernels(Backend backend) {
    if (backend!=Backend::Auto && backend!=Backend::Scalar && backend!=Backend::AVX2)
        throw std::invalid_argument("invalid scoring backend");
    if (backend==Backend::AVX2 && !avx2Available())
        throw std::runtime_error("AVX2 requested but unavailable on this build/CPU/OS");
#ifdef SM_HAVE_AVX2
    if (backend!=Backend::Scalar && avx2Available()) return {avx2Score,avx2Dense,avx2FastDense,avx2ResponseDense,avx2Normalize,avx2Gradient,true};
#endif
    return {scalarScore,scalarDense,scalarFastDense,scalarResponseDense,scalarNormalize,scalarGradient,false};
}
} // namespace detail
} // namespace shape_match
