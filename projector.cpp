// Offline projective point rendering. Point radiance comes from up to six
// observations of the same 3-D point. Occluded observations are rejected.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;
struct Ray {float u,v,z;};
static const int W=800,H=600,S=W*H;
extern "C" void project(int N,const float *x,const float *P,float *out,float *zbuf,float *mass){
 for(int j=0;j<6;++j){
  const float *m=P+12*j;
  for(int i=0;i<N;i++){
   const float *s=x+i*3;float q[3];
   for(int k=0;k<3;k++){auto b=m+k*4;q[k]=b[0]*s[0]+b[1]*s[1]+b[2]*s[2]+b[3];}
   auto a=out+(j*N+i)*3;
   a[0]=-1.f; a[1]=-1.f; a[2]=q[2];
   if (!(q[2] > 0.f) || !isfinite(q[2])) continue;
   const float u0=q[0]/q[2]-.5f, v0=q[1]/q[2]-.5f;
   if (!isfinite(u0) || !isfinite(v0) || u0<.5f || u0>=W-1.5f || v0<.5f || v0>=H-1.5f) continue;
   a[0]=u0; a[1]=v0;
   int u=int(round(a[0])),v=int(round(a[1]));
   if(u<1||u>=W-1||v<1||v>=H-1)continue;
   int p=j*S+v*W+u;
   zbuf[p]=min(zbuf[p],q[2]);mass[p]+=1;
  }
 }
}
static inline float read(const uint8_t *rgb, float u,float v,int c){
 int x=int(u),y=int(v);float r=u-x,s=v-y;
 auto a=rgb+3*(W*y+x)+c;
 return (1-s)*((1-r)*a[0]+r*a[3])+s*((1-r)*a[W*3]+r*a[W*3+3]);
}
extern "C" void render(int N,const float *out,const float *zbuf,const float *mass,
  const float *cam,const uint8_t *rgb,const float *reg,float *image,float *weight,float share){
 const auto proj=reinterpret_cast<const Ray*>(out);
 for(int i=0;i<N;i++){
  float color[6][3]={},seen[6]={},avail[6]={};
  for(int j=0;j<6;j++){
   Ray a=proj[j*N+i];int u=lroundf(a.u),v=lroundf(a.v);
   if(u<1||u>=W-1||v<1||v>=H-1)continue;
   int p=j*S+v*W+u;
   float dz=a.z-zbuf[p];
   if(dz>.08f||mass[p]<1.0f)continue;
   seen[j]=expf(-dz*dz*1600.f);
   auto A=reg+j*6;
   float hx=A[0]*a.u+A[1]*a.v+A[2],hy=A[3]*a.u+A[4]*a.v+A[5];
   if(!isfinite(hx)||!isfinite(hy)||hx<1||hy<1||hx>W-2||hy>H-2)continue;
   for(int k=0;k<3;k++)color[j][k]=read(rgb+3*j*S,hx,hy,k);
   avail[j]=seen[j];
  }
  for(int j=0;j<6;j++)if(seen[j]>0 && (share<0 || avail[j]>0)){
   Ray a=proj[j*N+i];
   float col[3]={},den=0.f;
   for(int l=0;l<6;l++)if(avail[l]>0){
    float c=0.f;for(int k=0;k<3;k++)c+=cam[3*j+k]*cam[3*l+k];
    if(share<0.f && (l==j || c<.15f))continue;
    float w=seen[l]*(l==j?1.f:abs(share)*powf(max(c,0.f),3.f));
    for(int k=0;k<3;k++)col[k]+=w*color[l][k];
    den+=w;
   }
   if(den<.01f)continue;
   int u=lroundf(a.u),v=lroundf(a.v);
   for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
    int p=j*S+(v+dy)*W+(u+dx);
    float r2=powf(a.u-u-dx,2)+powf(a.v-v-dy,2);
    if(r2>2.4f||a.z-zbuf[p]>.12f)continue;
    float w=seen[j]*expf(-r2*2.0f);
    for(int c=0;c<3;c++)image[p*3+c]+=w*col[c]/den;
    weight[p]+=w;
   }
  }
 }
}
