#include "kernels.hpp"
#include <immintrin.h>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace shape_match::detail {
namespace {
inline __m256 absolute(__m256 x) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f),x); }
inline double sum4(__m256d v) {
    const auto pair=_mm_add_pd(_mm256_castpd256_pd128(v),_mm256_extractf128_pd(v,1));
    return _mm_cvtsd_f64(_mm_add_sd(pair,_mm_unpackhi_pd(pair,pair)));
}
inline __m256 interpolate(const float* base,__m256i i00,__m256i i01,
                           __m256i i10,__m256i i11,__m256 ax,__m256 ay) {
    const auto one=_mm256_set1_ps(1);
    const auto bx=_mm256_sub_ps(one,ax),by=_mm256_sub_ps(one,ay);
    const auto a=_mm256_add_ps(_mm256_mul_ps(_mm256_i32gather_ps(base,i00,4),bx),
                              _mm256_mul_ps(_mm256_i32gather_ps(base,i01,4),ax));
    const auto b=_mm256_add_ps(_mm256_mul_ps(_mm256_i32gather_ps(base,i10,4),bx),
                              _mm256_mul_ps(_mm256_i32gather_ps(base,i11,4),ax));
    return _mm256_add_ps(_mm256_mul_ps(a,by),_mm256_mul_ps(b,ay));
}
}

void avx2Normalize(Field& g,cv::Mat_<float>& magnitude,double minimum){
    magnitude.create(g.x.size());
    float rounded=minimum>std::numeric_limits<float>::max()?std::numeric_limits<float>::infinity():static_cast<float>(minimum);
    if(static_cast<double>(rounded)<minimum)rounded=std::nextafter(rounded,std::numeric_limits<float>::infinity());
    const auto threshold=_mm256_set1_ps(rounded),zero=_mm256_setzero_ps(),one=_mm256_set1_ps(1);
    for(int y=0;y<g.x.rows;++y){
        auto* gx=g.x.ptr<float>(y);auto* gy=g.y.ptr<float>(y);auto* mag=magnitude.ptr<float>(y);
        int x=0;
        for(;x+8<=g.x.cols;x+=8){
            const auto u=_mm256_loadu_ps(gx+x),v=_mm256_loadu_ps(gy+x);
            const auto m=_mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(u,u),_mm256_mul_ps(v,v)));
            const auto valid=_mm256_and_ps(_mm256_cmp_ps(m,threshold,_CMP_GE_OQ),_mm256_cmp_ps(m,zero,_CMP_GT_OQ));
            const auto inverse=_mm256_and_ps(valid,_mm256_div_ps(one,_mm256_blendv_ps(one,m,valid)));
            _mm256_storeu_ps(mag+x,m);
            _mm256_storeu_ps(gx+x,_mm256_mul_ps(u,inverse));
            _mm256_storeu_ps(gy+x,_mm256_mul_ps(v,inverse));
        }
        for(;x<g.x.cols;++x){
            const float u=gx[x],v=gy[x],m=std::sqrt(u*u+v*v);
            mag[x]=m;const float inverse=m>0&&m>=minimum?1/m:0;
            gx[x]=u*inverse;gy[x]=v*inverse;
        }
    }
}

// Exact integer 3x3 Sobel, fused with magnitude/threshold/unit normalization.
// REFLECT_101 borders match the scalar OpenCV path, including one-pixel axes.
void avx2Gradient(const cv::Mat& smoothed,Field& g,cv::Mat_<float>& magnitude,double minimum){
    g.x.create(smoothed.size());g.y.create(smoothed.size());magnitude.create(smoothed.size());
    float rounded=minimum>std::numeric_limits<float>::max()?std::numeric_limits<float>::infinity():static_cast<float>(minimum);
    if(static_cast<double>(rounded)<minimum)rounded=std::nextafter(rounded,std::numeric_limits<float>::infinity());
    const auto threshold=_mm256_set1_ps(rounded),zero=_mm256_setzero_ps(),one=_mm256_set1_ps(1);
    auto rows=[&](const cv::Range& range){for(int y=range.start;y<range.end;++y){
        const int upper=y?y-1:std::min(1,smoothed.rows-1);
        const int lower=y+1<smoothed.rows?y+1:std::max(0,smoothed.rows-2);
        const auto* r0=smoothed.ptr<unsigned char>(upper);
        const auto* r1=smoothed.ptr<unsigned char>(y);
        const auto* r2=smoothed.ptr<unsigned char>(lower);
        auto* gx=g.x.ptr<float>(y);auto* gy=g.y.ptr<float>(y);auto* mag=magnitude.ptr<float>(y);
        auto scalarPixel=[&](int x){
            const int left=x?x-1:std::min(1,smoothed.cols-1);
            const int right=x+1<smoothed.cols?x+1:std::max(0,smoothed.cols-2);
            const float u=(r0[right]-r0[left])+2*(r1[right]-r1[left])+(r2[right]-r2[left]);
            const float v=(r2[left]-r0[left])+2*(r2[x]-r0[x])+(r2[right]-r0[right]);
            const float m=std::sqrt(u*u+v*v),inverse=m>0&&m>=minimum?1/m:0;
            mag[x]=m;gx[x]=u*inverse;gy[x]=v*inverse;
        };
        scalarPixel(0);
        int x=1;
        auto load=[](const unsigned char* row){return _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row)));};
        for(;x+16<smoothed.cols;x+=16){
            const auto a=load(r0+x-1),b=load(r0+x),c=load(r0+x+1);
            const auto d=load(r1+x-1),f=load(r1+x+1);
            const auto h=load(r2+x-1),i=load(r2+x),j=load(r2+x+1);
            const auto sx=_mm256_add_epi16(_mm256_add_epi16(_mm256_sub_epi16(c,a),_mm256_sub_epi16(j,h)),
                                           _mm256_slli_epi16(_mm256_sub_epi16(f,d),1));
            const auto sy=_mm256_add_epi16(_mm256_add_epi16(_mm256_sub_epi16(h,a),_mm256_sub_epi16(j,c)),
                                           _mm256_slli_epi16(_mm256_sub_epi16(i,b),1));
            auto store=[&](int offset,__m128i us,__m128i vs){
                const auto u=_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(us));
                const auto v=_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(vs));
                const auto m=_mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(u,u),_mm256_mul_ps(v,v)));
                const auto valid=_mm256_and_ps(_mm256_cmp_ps(m,threshold,_CMP_GE_OQ),_mm256_cmp_ps(m,zero,_CMP_GT_OQ));
                const auto inverse=_mm256_and_ps(valid,_mm256_div_ps(one,_mm256_blendv_ps(one,m,valid)));
                _mm256_storeu_ps(mag+offset,m);
                _mm256_storeu_ps(gx+offset,_mm256_mul_ps(u,inverse));
                _mm256_storeu_ps(gy+offset,_mm256_mul_ps(v,inverse));
            };
            store(x,_mm256_castsi256_si128(sx),_mm256_castsi256_si128(sy));
            store(x+8,_mm256_extracti128_si256(sx,1),_mm256_extracti128_si256(sy,1));
        }
        for(;x<smoothed.cols;++x)scalarPixel(x);
    }};
    if(smoothed.total()>=262144)cv::parallel_for_(cv::Range(0,smoothed.rows),rows,cv::getNumThreads()*4);
    else rows(cv::Range(0,smoothed.rows));
}

float avx2Score(const Field& g,const Transformed& f,double cx,double cy,
                Polarity p,double threshold,double greediness) {
    const auto zero=_mm256_setzero_ps(),one=_mm256_set1_ps(1),negone=_mm256_set1_ps(-1);
    const auto maxx=_mm256_set1_ps(static_cast<float>(g.x.cols-1));
    const auto maxy=_mm256_set1_ps(static_cast<float>(g.x.rows-1));
    const auto sx=_mm256_set1_ps(static_cast<float>(cx)),sy=_mm256_set1_ps(static_cast<float>(cy));
    const auto width=_mm256_set1_epi32(static_cast<int>(g.x.step1()));
    const auto width_y=_mm256_set1_epi32(static_cast<int>(g.y.step1()));
    const auto imaxx=_mm256_set1_epi32(g.x.cols-1),imaxy=_mm256_set1_epi32(g.x.rows-1);
    const float* gx=g.x.ptr<float>();const float* gy=g.y.ptr<float>();
    auto accumulator=_mm256_setzero_pd();
    double sum=0;int i=0;
    for(;i+8<=f.count;i+=8) {
        const auto x=_mm256_add_ps(sx,_mm256_loadu_ps(f.x()+i));
        const auto y=_mm256_add_ps(sy,_mm256_loadu_ps(f.y()+i));
        const auto mask=_mm256_and_ps(_mm256_and_ps(_mm256_cmp_ps(x,zero,_CMP_GE_OQ),_mm256_cmp_ps(x,maxx,_CMP_LE_OQ)),
                                     _mm256_and_ps(_mm256_cmp_ps(y,zero,_CMP_GE_OQ),_mm256_cmp_ps(y,maxy,_CMP_LE_OQ)));
        // Mask invalid coordinates BEFORE converting or gathering. Every gather
        // index is valid, including lanes that contribute zero at image borders.
        const auto xx=_mm256_and_ps(x,mask),yy=_mm256_and_ps(y,mask);
        const auto ix=_mm256_cvttps_epi32(xx),iy=_mm256_cvttps_epi32(yy);
        const auto ix1=_mm256_min_epi32(_mm256_add_epi32(ix,_mm256_set1_epi32(1)),imaxx);
        const auto iy1=_mm256_min_epi32(_mm256_add_epi32(iy,_mm256_set1_epi32(1)),imaxy);
        const auto row0=_mm256_mullo_epi32(iy,width),row1=_mm256_mullo_epi32(iy1,width);
        const auto ax=_mm256_sub_ps(xx,_mm256_cvtepi32_ps(ix)),ay=_mm256_sub_ps(yy,_mm256_cvtepi32_ps(iy));
        const auto i00=_mm256_add_epi32(row0,ix),i01=_mm256_add_epi32(row0,ix1);
        const auto i10=_mm256_add_epi32(row1,ix),i11=_mm256_add_epi32(row1,ix1);
        const auto u=interpolate(gx,i00,i01,i10,i11,ax,ay);
        const auto yr0=_mm256_mullo_epi32(iy,width_y),yr1=_mm256_mullo_epi32(iy1,width_y);
        const auto v=interpolate(gy,_mm256_add_epi32(yr0,ix),_mm256_add_epi32(yr0,ix1),
                                 _mm256_add_epi32(yr1,ix),_mm256_add_epi32(yr1,ix1),ax,ay);
        auto dot=_mm256_add_ps(_mm256_mul_ps(u,_mm256_loadu_ps(f.dx()+i)),_mm256_mul_ps(v,_mm256_loadu_ps(f.dy()+i)));
        dot=_mm256_and_ps(mask,_mm256_min_ps(one,_mm256_max_ps(negone,dot)));
        if(p==Polarity::LocalInversion) dot=absolute(dot);
        // Accumulate in double SIMD lanes; only reduce at pruning checkpoints.
        // This avoids eight serial float-to-double additions per feature batch.
        accumulator=_mm256_add_pd(accumulator,_mm256_cvtps_pd(_mm256_castps256_ps128(dot)));
        accumulator=_mm256_add_pd(accumulator,_mm256_cvtps_pd(_mm256_extractf128_ps(dot,1)));
        const int j=i+8;
        if (threshold>0 && (j&15)==0) {
            sum=sum4(accumulator);
            const double current=p==Polarity::GlobalInversion?std::abs(sum):sum;
            const double bound=(1-greediness)*(f.count*threshold-(f.count-j))+greediness*threshold*j;
            if(current+1e-5<bound)return -2;
        }
    }
    sum=sum4(accumulator);
    for(;i<f.count;++i) {
        // Scalar tail without allocating or reading past the last feature.
        float x=static_cast<float>(cx)+f.x()[i],y=static_cast<float>(cy)+f.y()[i],dot=0;
        if(x>=0&&y>=0&&x<=g.x.cols-1&&y<=g.x.rows-1){
            int x0=static_cast<int>(x),y0=static_cast<int>(y);
            int x1=std::min(x0+1,g.x.cols-1),y1=std::min(y0+1,g.x.rows-1);
            float ax=x-x0,ay=y-y0;
            float u=(g.x(y0,x0)*(1-ax)+g.x(y0,x1)*ax)*(1-ay)+(g.x(y1,x0)*(1-ax)+g.x(y1,x1)*ax)*ay;
            float v=(g.y(y0,x0)*(1-ax)+g.y(y0,x1)*ax)*(1-ay)+(g.y(y1,x0)*(1-ax)+g.y(y1,x1)*ax)*ay;
            dot=std::clamp(u*f.dx()[i]+v*f.dy()[i],-1.0f,1.0f);
        }
        sum+=p==Polarity::LocalInversion?std::abs(dot):dot;
    }
    if(p==Polarity::GlobalInversion)sum=std::abs(sum);
    return static_cast<float>(std::clamp(sum/f.count,-1.0,1.0));
}

// Eight adjacent candidate centers per SIMD vector; contiguous loads in the
// interior and safe clamped gathers only at image borders. The transformed feature's interpolation weights are
// invariant across all integer centers and are calculated once per template.
template<bool Interior,Polarity P>
void denseImpl(const Field& g,const Transformed& f,int xmin,int ymin,
               cv::Mat_<float>& out,double threshold,double greediness) {
    constexpr auto p=P;
    struct Tap {int ix,iy;float ax,ay,wx,wy,dx,dy,x,y,bound;};
    std::array<Tap,128> local_taps;
    std::vector<Tap> overflow(f.count>static_cast<int>(local_taps.size())?f.count:0);
    auto* taps=overflow.empty()?local_taps.data():overflow.data();
    for(int i=0;i<f.count;++i){
        const int ix=static_cast<int>(std::floor(f.x()[i])),iy=static_cast<int>(std::floor(f.y()[i]));
        const float ax=f.x()[i]-ix,ay=f.y()[i]-iy;
        const int j=i+1;
        const float bound=(i&15)==15?static_cast<float>((1-greediness)*(f.count*threshold-(f.count-j))+greediness*threshold*j-1e-4):0;
        taps[i]={ix,iy,ax,ay,1-ax,1-ay,f.dx()[i],f.dy()[i],f.x()[i],f.y()[i],bound};
    }
    const auto one=_mm256_set1_ps(1),zero=_mm256_setzero_ps(),negone=_mm256_set1_ps(-1);
    const auto lane=_mm256_setr_ps(0,1,2,3,4,5,6,7);
    for(int y=0;y<out.rows;++y){
        int x=0;const int cy=y+ymin;
        for(;x<out.cols;x+=8){
            auto sum=zero;
            auto active=_mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(out.cols-x),_mm256_setr_epi32(0,1,2,3,4,5,6,7)));
            const int cx=x+xmin;
            const auto centers=_mm256_add_ps(_mm256_set1_ps(static_cast<float>(cx)),lane);
            for(int i=0;i<f.count;++i){
                const auto& t=taps[i];
                const float fy=cy+t.y;
                if(Interior||(fy>=0&&fy<=g.x.rows-1)){
                    const auto ax=_mm256_set1_ps(t.ax),ay=_mm256_set1_ps(t.ay);
                    const auto wx=_mm256_set1_ps(t.wx),wy=_mm256_set1_ps(t.wy);
                    const int ix=cx+t.ix,y0=cy+t.iy,y1=Interior?y0+1:std::min(y0+1,g.x.rows-1);
                    const float* x0=g.x.ptr<float>(y0);const float* x1=g.x.ptr<float>(y1);
                    const float* y0p=g.y.ptr<float>(y0);const float* y1p=g.y.ptr<float>(y1);
                    __m256 a00,a01,a10,a11,b00,b01,b10,b11;
                    if(Interior||(ix>=0&&ix+8<g.x.cols)){
                        a00=_mm256_loadu_ps(x0+ix);a01=_mm256_loadu_ps(x0+ix+1);
                        a10=_mm256_loadu_ps(x1+ix);a11=_mm256_loadu_ps(x1+ix+1);
                        b00=_mm256_loadu_ps(y0p+ix);b01=_mm256_loadu_ps(y0p+ix+1);
                        b10=_mm256_loadu_ps(y1p+ix);b11=_mm256_loadu_ps(y1p+ix+1);
                    }else{
                        // Only image-border vectors need gathers. Clamping happens
                        // before every access; no full-image padded copy is needed.
                        const auto offsets=_mm256_add_epi32(_mm256_set1_epi32(ix),_mm256_setr_epi32(0,1,2,3,4,5,6,7));
                        const auto maxx=_mm256_set1_epi32(g.x.cols-1),z=_mm256_setzero_si256();
                        const auto i0=_mm256_min_epi32(maxx,_mm256_max_epi32(z,offsets));
                        const auto i1=_mm256_min_epi32(maxx,_mm256_max_epi32(z,_mm256_add_epi32(offsets,_mm256_set1_epi32(1))));
                        a00=_mm256_i32gather_ps(x0,i0,4);a01=_mm256_i32gather_ps(x0,i1,4);
                        a10=_mm256_i32gather_ps(x1,i0,4);a11=_mm256_i32gather_ps(x1,i1,4);
                        b00=_mm256_i32gather_ps(y0p,i0,4);b01=_mm256_i32gather_ps(y0p,i1,4);
                        b10=_mm256_i32gather_ps(y1p,i0,4);b11=_mm256_i32gather_ps(y1p,i1,4);
                    }
                    const auto u0=_mm256_add_ps(_mm256_mul_ps(a00,wx),_mm256_mul_ps(a01,ax));
                    const auto u1=_mm256_add_ps(_mm256_mul_ps(a10,wx),_mm256_mul_ps(a11,ax));
                    const auto v0=_mm256_add_ps(_mm256_mul_ps(b00,wx),_mm256_mul_ps(b01,ax));
                    const auto v1=_mm256_add_ps(_mm256_mul_ps(b10,wx),_mm256_mul_ps(b11,ax));
                    const auto u=_mm256_add_ps(_mm256_mul_ps(u0,wy),_mm256_mul_ps(u1,ay));
                    const auto v=_mm256_add_ps(_mm256_mul_ps(v0,wy),_mm256_mul_ps(v1,ay));
                    auto dot=_mm256_add_ps(_mm256_mul_ps(u,_mm256_set1_ps(t.dx)),_mm256_mul_ps(v,_mm256_set1_ps(t.dy)));
                    dot=_mm256_min_ps(one,_mm256_max_ps(negone,dot));
                    if(p==Polarity::LocalInversion)dot=absolute(dot);
                    if constexpr(!Interior){
                        const auto fx=_mm256_add_ps(centers,_mm256_set1_ps(t.x));
                        const auto valid=_mm256_and_ps(_mm256_cmp_ps(fx,zero,_CMP_GE_OQ),_mm256_cmp_ps(fx,_mm256_set1_ps(static_cast<float>(g.x.cols-1)),_CMP_LE_OQ));
                        dot=_mm256_and_ps(dot,valid);
                    }
                    sum=_mm256_add_ps(sum,dot);
                }
                if((i&15)==15&&threshold>0){
                    auto current=p==Polarity::GlobalInversion?absolute(sum):sum;
                    active=_mm256_and_ps(active,_mm256_cmp_ps(current,_mm256_set1_ps(t.bound),_CMP_GE_OQ));
                    if(!_mm256_movemask_ps(active))break;
                }
            }
            if(p==Polarity::GlobalInversion)sum=absolute(sum);
            sum=_mm256_div_ps(sum,_mm256_set1_ps(static_cast<float>(f.count)));
            sum=_mm256_min_ps(one,_mm256_max_ps(negone,sum));
            const auto values=_mm256_blendv_ps(_mm256_set1_ps(-2),sum,active);
            if(x+8<=out.cols)_mm256_storeu_ps(out.ptr<float>(y)+x,values);
            else {
                alignas(32) float tail[8];_mm256_store_ps(tail,values);
                std::copy_n(tail,out.cols-x,out.ptr<float>(y)+x);
            }
        }
    }
}

template<bool Interior>
void denseDispatch(const Field& g,const Transformed& f,int xmin,int ymin,
                   cv::Mat_<float>& out,Polarity p,double threshold,double greediness){
    switch(p){
        case Polarity::Preserve:return denseImpl<Interior,Polarity::Preserve>(g,f,xmin,ymin,out,threshold,greediness);
        case Polarity::GlobalInversion:return denseImpl<Interior,Polarity::GlobalInversion>(g,f,xmin,ymin,out,threshold,greediness);
        case Polarity::LocalInversion:return denseImpl<Interior,Polarity::LocalInversion>(g,f,xmin,ymin,out,threshold,greediness);
    }
}

void avx2Dense(const Field& g,const Transformed& f,int xmin,int ymin,
               cv::Mat_<float>& out,Polarity p,double threshold,double greediness){
    float radius=0;
    for(int i=0;i<f.count;++i)radius=std::max(radius,std::max(std::abs(f.x()[i]),std::abs(f.y()[i])));
    if(radius>2048){scalarDense(g,f,xmin,ymin,out,p,threshold,greediness);return;}
    // Include every SIMD lane, including the discarded tail, and the bilinear
    // right/bottom neighbor before selecting a branch-free interior kernel.
    const bool interior=xmin>=radius+1&&ymin>=radius+1&&
        xmin+static_cast<double>(out.cols)+7+radius<g.x.cols&&
        ymin+static_cast<double>(out.rows)+radius<g.x.rows;
    if(interior)denseDispatch<true>(g,f,xmin,ymin,out,p,threshold,greediness);
    else denseDispatch<false>(g,f,xmin,ymin,out,p,threshold,greediness);
}

// Coarse proposals only: nearest spatial samples and 127-scale signed
// directions. Each madd evaluates eight independent candidate centers. Final
// scores always use the floating-point bilinear kernel above.
void avx2FastDense(const Field& g,const Transformed& f,int xmin,int ymin,
                   cv::Mat_<float>& out,Polarity p,double threshold,double greed) {
    if(g.quantized.empty()){avx2Dense(g,f,xmin,ymin,out,p,threshold,greed);return;}
    const int stride=static_cast<int>(g.quantized.step1()/2);
    const auto* origin=g.quantized.ptr<cv::Vec2s>(g.padding)+g.padding;
    struct Tap {int offset,packed;float x,y;};
    std::vector<Tap> taps;taps.reserve(f.count);
    for(int i=0;i<f.count;++i){
        const int x=static_cast<int>(std::floor(f.x()[i]+0.5f)),y=static_cast<int>(std::floor(f.y()[i]+0.5f));
        const auto dx=static_cast<unsigned short>(static_cast<short>(std::lround(f.dx()[i]*127)));
        const auto dy=static_cast<unsigned short>(static_cast<short>(std::lround(f.dy()[i]*127)));
        const unsigned packed=static_cast<unsigned>(dx)|(static_cast<unsigned>(dy)<<16);
        taps.push_back({y*stride+x,static_cast<int>(packed),f.x()[i],f.y()[i]});
    }
    const auto zero=_mm256_setzero_si256(),hi=_mm256_set1_epi32(16129),lo=_mm256_set1_epi32(-16129);
    const auto lane=_mm256_setr_ps(0,1,2,3,4,5,6,7);
    for(int y=0;y<out.rows;++y){
        const int cy=y+ymin;
        for(int x=0;x<out.cols;x+=8){
            const int cx=x+xmin;
            const auto centers=_mm256_add_ps(_mm256_set1_ps(static_cast<float>(cx)),lane);
            auto sum=zero,active=_mm256_set1_epi32(-1);
            for(int i=0;i<f.count;++i){
                const auto& t=taps[i];
                const float fy=cy+t.y;
                if(fy>=0&&fy<=g.x.rows-1){
                    const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(origin+cy*stride+cx+t.offset));
                    auto dot=_mm256_madd_epi16(v,_mm256_set1_epi32(t.packed));
                    dot=_mm256_min_epi32(hi,_mm256_max_epi32(lo,dot));
                    if(p==Polarity::LocalInversion)dot=_mm256_abs_epi32(dot);
                    const auto fx=_mm256_add_ps(centers,_mm256_set1_ps(t.x));
                    const auto valid=_mm256_and_ps(_mm256_cmp_ps(fx,_mm256_setzero_ps(),_CMP_GE_OQ),
                        _mm256_cmp_ps(fx,_mm256_set1_ps(static_cast<float>(g.x.cols-1)),_CMP_LE_OQ));
                    sum=_mm256_add_epi32(sum,_mm256_and_si256(dot,_mm256_castps_si256(valid)));
                }
                if(threshold>0&&(i&15)==15){
                    const double bound=16129*((1-greed)*(f.count*threshold-(f.count-i-1))+greed*threshold*(i+1));
                    const int minimum=static_cast<int>(std::ceil(bound-1e-4));
                    const auto current=p==Polarity::GlobalInversion?_mm256_abs_epi32(sum):sum;
                    active=_mm256_and_si256(active,_mm256_cmpgt_epi32(current,_mm256_set1_epi32(minimum-1)));
                    if(!_mm256_movemask_epi8(active))break;
                }
            }
            if(p==Polarity::GlobalInversion)sum=_mm256_abs_epi32(sum);
            // Match scalar rounding by converting the exact integer sum to double.
            alignas(32) int sums[8],masks[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(sums),sum);
            _mm256_store_si256(reinterpret_cast<__m256i*>(masks),active);
            for(int j=0;j<std::min(8,out.cols-x);++j)
                out(y,x+j)=masks[j]?static_cast<float>(sums[j]/(16129.0*f.count)):-2;
        }
    }
}
void avx2ResponseDense(const Field& g,const Transformed& f,int xmin,int ymin,
                       cv::Mat_<float>& out,Polarity p,double threshold,double greed){
    if(g.responses.empty()){avx2FastDense(g,f,xmin,ymin,out,p,threshold,greed);return;}
    if(f.count>256){scalarResponseDense(g,f,xmin,ymin,out,p,threshold,greed);return;}
    const auto taps=responseTaps(g,f,p);
    const int stride=static_cast<int>(g.responses[0].step1());
    std::vector<int> bounds(f.count);
    for(int i=15;i<f.count;i+=16){
        const double bound=127*((1-greed)*(f.count*threshold-(f.count-i-1))+greed*threshold*(i+1));
        bounds[i]=static_cast<int>(std::ceil(bound-1e-4));
    }
    for(int y=0;y<out.rows;++y)for(int x=0;x<out.cols;x+=16){
        const int offset=(y+ymin)*stride+x+xmin;
        auto sum=_mm256_setzero_si256(),opposite=sum,active=_mm256_set1_epi16(-1);
        for(int i=0;i<f.count;++i){
            sum=_mm256_add_epi16(sum,_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(taps[i].positive+offset))));
            if(p==Polarity::GlobalInversion)
                opposite=_mm256_add_epi16(opposite,_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(taps[i].negative+offset))));
            if(threshold>0&&(i&15)==15&&bounds[i]>0){
                const auto current=_mm256_max_epi16(sum,opposite);
                active=_mm256_and_si256(active,_mm256_cmpgt_epi16(current,_mm256_set1_epi16(static_cast<short>(bounds[i]-1))));
                if(!_mm256_movemask_epi8(active))break;
            }
        }
        const auto result=_mm256_max_epi16(sum,opposite);
        alignas(32) short sums[16],masks[16];
        _mm256_store_si256(reinterpret_cast<__m256i*>(sums),result);
        _mm256_store_si256(reinterpret_cast<__m256i*>(masks),active);
        for(int j=0;j<std::min(16,out.cols-x);++j)
            out(y,x+j)=masks[j]?static_cast<float>(sums[j]/(127.0*f.count)):-2;
    }
}
} // namespace shape_match::detail
