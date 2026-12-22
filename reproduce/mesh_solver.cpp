// Small binary pipe for the two public inpaint functions in VILLA PR 3090.
// Compile separately against the unmodified C++ file and its libraries.
#include <vc/core/util/InpaintSurface.hpp>
#include <opencv2/core.hpp>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
int main(int argc,char** argv){
    if(argc!=2)return 1;
    const std::string variant(argv[1]);
    if(variant!="Koiter" && variant!="Inpaint")return 1;
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);
    _setmode(_fileno(stdout),_O_BINARY);
#endif
    cv::setNumThreads(1);
    static_assert(sizeof(cv::Vec3f)==3*sizeof(float));
    std::int32_t shape[2];
    while(std::fread(shape, sizeof(shape), 1, stdin)==1){
        int h=shape[0],w=shape[1];
        if(h<3 || w<3 || h>256 || w>256)return 2;
        cv::Mat_<cv::Vec3f> points(h,w);
        if(!points.isContinuous())return 3;
        auto bytes=std::size_t(h)*w*3*sizeof(float);
        if(std::fread(points.data,1,bytes,stdin)!=bytes)return 4;
        const auto original=points.clone();
        std::int32_t n=variant=="Koiter"
           ? vc::core::util::inpaintSurfaceHolesKoiter(points)
           : vc::core::util::inpaintSurfaceHoles(points);
        int before=0,added=0;
        for(int i=0;i<h;i++)for(int j=0;j<w;j++){
            const auto& p=original(i,j);
            const auto& b=points(i,j);
            if(p[0]!=-1.f && std::memcmp(&p,&b,sizeof(p)))return 5;
            if(p[0]==-1.f){
                before++;
                if(b[0]!=-1.f)added++;
            }
            for(int a=0;a<3;a++)if(!std::isfinite(b[a]))return 6;
        }
        if(n!=added || n<0 || n>before)return 7;
        if(std::fwrite(&n,sizeof(n),1,stdout)!=1)return 8;
        if(std::fwrite(points.data,1,bytes,stdout)!=bytes)return 9;
        if(std::fflush(stdout)!=0)return 10;
    }
    return std::ferror(stdin)?11:0;
}
