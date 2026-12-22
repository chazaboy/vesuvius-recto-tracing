// Exact two-sided intersections for variable normals. No interpolation across missing cells.
// Build in the reproduction directory. Example on Linux
// g++ -std=c++17 -O3 -fPIC -shared normal_hits.cpp -o normal_hits.so
// or MinGW-w64
// g++ -std=c++17 -O3 -shared -static normal_hits.cpp -o normal_hits.dll
#include <array>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <limits>
#include <cstdint>

namespace {
using V = std::array<double,3>;
inline V point(const double* v) {return {v[0],v[1],v[2]};}
inline V sub(V a, V b) {return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
inline V cross(V a,V b) {return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
inline double dot(V a,V b) {return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
struct Triangle {
    V p,u,v,centroid,normal;
    bool warn;
    explicit Triangle(const double* x,bool flag):p(point(x)),u(sub(point(x+3),p)),v(sub(point(x+6),p)),warn(flag) {
        normal=cross(u,v);
        double length=std::sqrt(dot(normal,normal));
        for(int k=0;k<3;++k){
            centroid[k]=(x[k]+x[k+3]+x[k+6])/3.;
            normal[k]/=std::max(1.e-30,length);
        }
    }
};
struct Box {
    V low,high;
    int first,count,left=-1,right=-1;
    Box(int f,int c):low{1.e100,1.e100,1.e100},high{-1.e100,-1.e100,-1.e100},first(f),count(c) {}
    bool reaches(V a,V n,V inv,double limit) const {
        double lo=-limit, hi=limit;
        for(int k=0;k<3;++k){
            if(std::abs(n[k])<1.e-15){
                if(a[k]<low[k]||a[k]>high[k])return false;
            } else {
                double t0=(low[k]-a[k])*inv[k],t1=(high[k]-a[k])*inv[k];
                lo=std::max(lo,std::min(t0,t1));
                hi=std::min(hi,std::max(t0,t1));
                if(lo>hi)return false;
            }
        }
        return true;
    }
};
struct Ray {
    V p,d,inv;
    double limit,other;
    double near=std::numeric_limits<double>::infinity(),far=0.,cosine=1.;
    double tmin=1.e100,tmax=-1.e100,other_dist=1.e100;
    bool warn=false;
    Ray(V a,V b,double l,double reference):p(a),d(b),limit(l),other(reference){
        for(int k=0;k<3;++k)inv[k]=(std::abs(d[k])>1.e-16)?1./d[k]:0.;
    }
    void visit(const Triangle& t) {
        const V h=cross(d,t.v);
        const double det=dot(t.u,h);
        if(std::abs(det)<1.e-12)return;
        V v=sub(p,t.p);
        const double s=1./det;
        const double x=dot(v,h)*s;
        if(x < -1.e-8 || x > 1.+1.e-8)return;
        const V w=cross(v,t.u);
        const double y=dot(d,w)*s;
        if(y < -1.e-8 || x+y > 1.+1.e-8)return;
        const double z=dot(t.v,w)*s;
        if(std::abs(z)>limit+1.e-8)return;
        if(std::abs(z)<std::abs(near))near=z;
        tmin=std::min(z,tmin);tmax=std::max(z,tmax);
        far=std::max(std::abs(z),far);
        cosine=std::min(cosine,std::abs(dot(t.normal,d)));
        if(std::isfinite(other))other_dist=std::min(other_dist,std::abs(z-other));
        warn|=t.warn;
    }
    void export_values(double* out) const {
        out[0]=near;
        out[1]=far;
        out[2]=(tmax-tmin>1.e-4)?1.:0.;
        out[3]=cosine;
        out[4]=other_dist;
        out[5]=warn?1.:0.;
    }
};
struct Index {
    std::vector<Triangle> tri;
    std::vector<Box> boxes;
    std::vector<int> order;
    int split(int a,int b) {
        int id=static_cast<int>(boxes.size());
        Box box(a,b-a);
        for(int j=a;j<b;++j){
            const Triangle& t=tri[order[j]];
            for(int k=0;k<3;++k){
                double p=t.p[k],u=p+t.u[k],v=p+t.v[k];
                box.low[k]=std::min(box.low[k],std::min({p,u,v})-2.e-7);
                box.high[k]=std::max(box.high[k],std::max({p,u,v})+2.e-7);
            }
        }
        boxes.push_back(box);
        if(b-a>8){
            V diff=sub(box.high,box.low);
            int k=static_cast<int>(std::max_element(diff.begin(),diff.end())-diff.begin());
            int m=(a+b)/2;
            std::nth_element(order.begin()+a,order.begin()+m,order.begin()+b,
               [this,k](int u,int v){return tri[u].centroid[k]<tri[v].centroid[k];});
            int left=split(a,m),right=split(m,b);
            boxes[id].left=left;boxes[id].right=right;
        }
        return id;
    }
    void test(int id,Ray& r)const {
        const Box& b=boxes[id];
        if(!b.reaches(r.p,r.d,r.inv,r.limit))return;
        if(b.left<0){
            for(int j=b.first;j<b.first+b.count;++j)r.visit(tri[order[j]]);
        } else {
            test(b.left,r);
            test(b.right,r);
        }
    }
};
}
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
API int normal_hits(int m,const double* faces,const std::uint8_t* flags,int n,
                  const double* base,const double* norms,const double* reference,double limit,double* values) {
    if(m<0||n<0||m>4000000||n>12000000||!(limit>0.))return 1;
    try {
        Index idx;
        idx.tri.reserve(m);
        for(int j=0;j<m;++j)idx.tri.emplace_back(faces+9*j,flags[j]!=0);
        idx.order.resize(m);
        std::iota(idx.order.begin(),idx.order.end(),0);
        if(m)idx.split(0,m);
        for(int j=0;j<n;++j) {
            Ray r(point(base+3*j),point(norms+3*j),limit,reference[j]);
            if(m)idx.test(0,r);
            r.export_values(values+6*j);
        }
    }catch(...){return 2;}
    return 0;
}
