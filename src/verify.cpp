// Decodes an AV1 IVF with an independent decoder (dav1d.dll), compares bit-exactly with the encoder's
// reconstruction, and measures PSNR/SSIM against the source. usage: verify out.ivf src.y4m [recon.yuv]
#include <windows.h>
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <string>
typedef struct { const uint8_t*data; size_t sz; void*pad[16]; } Data;
typedef struct { void*seq,*frame; void*data[3]; ptrdiff_t stride[2]; struct{int w,h,layout,bpc;}p; void*pad[64]; } Pic;
static std::vector<uint8_t> slurp(const char*p){ FILE*f=fopen(p,"rb"); if(!f){ printf("cannot open %s\n",p); exit(1);} _fseeki64(f,0,SEEK_END); std::vector<uint8_t> v(_ftelli64(f)); _fseeki64(f,0,SEEK_SET); fread(v.data(),1,v.size(),f); fclose(f); return v; }
template<class T> static double ssimP(const T*a,int as,const T*b,int bs,int w,int h,double k){ double t=0; int n=0; for(int y=0;y+8<=h;y+=4)for(int x=0;x+8<=w;x+=4){ int sa=0,sb=0,aa=0,bb=0,ab=0; for(int j=0;j<8;j++)for(int i=0;i<8;i++){ int p=a[(y+j)*as+x+i],q=b[(y+j)*bs+x+i]; sa+=p;sb+=q;aa+=p*p;bb+=q*q;ab+=p*q; } double c1=26634*k,c2=239708*k,va=64.0*aa-(double)sa*sa,vb=64.0*bb-(double)sb*sb,cv=64.0*ab-(double)sa*sb; t+=(2.0*sa*sb+c1)*(2*cv+c2)/(((double)sa*sa+(double)sb*sb+c1)*(va+vb+c2)); n++; } return t/n; }
int main(int c,char**v){
    if(c<3) return 1; HMODULE m=LoadLibraryA(getenv("DAV1D_DLL")); if(!m){ printf("set DAV1D_DLL\n"); return 1; }
#define G(r,n,a) auto n=(r(*)a)GetProcAddress(m,#n); if(!n){ printf("no %s\n",#n); return 1; }
    G(const char*,dav1d_version,(void)) G(void,dav1d_default_settings,(void*)) G(int,dav1d_open,(void**,const void*)) G(uint8_t*,dav1d_data_create,(Data*,size_t)) G(int,dav1d_send_data,(void*,Data*)) G(int,dav1d_get_picture,(void*,Pic*)) G(void,dav1d_picture_unref,(Pic*))
    std::vector<uint8_t> ivf=slurp(v[1]),src=slurp(v[2]),rec; if(c>3) rec=slurp(v[3]); size_t hdr=0; while(src[hdr]!='\n') hdr++; hdr++; const bool src10=std::string((char*)src.data(),hdr).find("C420p10")!=std::string::npos; const bool out8=getenv("OUT8")!=0; std::vector<uint16_t> wide,shown; /* 8-bit source, 10-bit stream: compared at 10 bits, or with OUT8 set after rounding the picture to 8 bits */
    static uint8_t set[4096]; dav1d_default_settings(set); ((int*)set)[2]=getenv("GRAIN")!=0; /* film grain is added after decoding and is not part of the check */ void*ctx; if(dav1d_open(&ctx,set)){ printf("open failed\n"); return 1; }
    int W=ivf[12]|ivf[13]<<8,H=ivf[14]|ivf[15]<<8,fn=*(int*)&ivf[16],fd=*(int*)&ivf[20]; size_t fs=(size_t)W*H+2*(size_t)((W+1)/2)*((H+1)/2); int n=0,bad=0,first=-1; double mse[3]={0},av[3]={0},ss=0; size_t pos=32,bytes=0; int err=0;
    auto takeT=[&](Pic&p,auto z){ typedef decltype(z) T; const double pk=sizeof(T)>1?(src10?1023:1020):255; /* widened 8-bit white is 1020 */ const size_t fb=fs*sizeof(T); const bool w8=sizeof(T)>1&&!src10; const T*s=(const T*)(src.data()+hdr+n*((w8?fs:fb)+6)+6); if(w8){ const uint8_t*q=(const uint8_t*)s; wide.resize(fs); for(size_t i=0;i<fs;i++) wide[i]=(uint16_t)(q[i]<<2); s=(const T*)wide.data(); } const T*r=rec.empty()?0:(const T*)(rec.data()+n*fb); bool ok=true; for(int pl=0;pl<3;pl++){ int w=pl?(W+1)/2:W,h=pl?(H+1)/2:H; double e=0; const T*d=(const T*)p.data[pl]; ptrdiff_t st=p.stride[pl?1:0]/(ptrdiff_t)sizeof(T); const T*D=d; ptrdiff_t Ds=st; if(w8&&out8){ shown.resize((size_t)w*h); for(int y=0;y<h;y++) for(int x=0;x<w;x++) shown[(size_t)y*w+x]=(uint16_t)((std::min)((d[y*st+x]+2)>>2,255)<<2); D=(const T*)shown.data(); Ds=w; } for(int y=0;y<h;y++){ for(int x=0;x<w;x++){ int q=D[y*Ds+x]-s[y*w+x]; e+=q*q; } if(r&&memcmp(d+y*st,r+y*w,w*sizeof(T))&&ok){ ok=false; if(first<0){ first=n; int x=0; while(d[y*st+x]==r[y*w+x]) x++; printf("MISMATCH frame %d plane %d x %d y %d dec %d rec %d\n",n,pl,x,y,d[y*st+x],r[y*w+x]); } } }
            e/=(double)w*h; mse[pl]+=e; av[pl]+=e>0?10*log10(pk*pk/e):100; if(!pl) ss+=ssimP<T>(D,(int)Ds,s,w,w,h,pk*pk/65025); if(r) r+=w*h; s+=w*h; } if(!ok) bad++; n++; };
    auto take=[&](Pic&p){ if(p.p.bpc>8) takeT(p,(uint16_t)0); else takeT(p,(uint8_t)0); };
    while(pos+12<=ivf.size()||1){ bool more=pos+12<=ivf.size(); if(more){ uint32_t sz=*(uint32_t*)&ivf[pos]; pos+=12; Data d; memset(&d,0,sizeof d); uint8_t*b=dav1d_data_create(&d,sz); memcpy(b,&ivf[pos],sz); pos+=sz; bytes+=sz; while(d.sz){ int r=dav1d_send_data(ctx,&d); if(r&&r!=-EAGAIN&&r!=-11){ printf("DECODE ERROR %d at tu before output frame %d\n",r,n); err=1; break; } Pic p; memset(&p,0,sizeof p); if(!dav1d_get_picture(ctx,&p)){ take(p); dav1d_picture_unref(&p); } } if(err) break; }
        else { Pic p; memset(&p,0,sizeof p); int r; int tries=0; while(tries<3){ r=dav1d_get_picture(ctx,&p); if(!r){ take(p); dav1d_picture_unref(&p); memset(&p,0,sizeof p); } else { if(r!=-EAGAIN&&r!=-11){ printf("DECODE ERROR %d\n",r); err=1; } tries++; } } break; } }
    if(!n) { printf("no frames decoded\n"); return 1; }
    printf("dav1d %s frames %d kbps %.2f ypsnr %.2f upsnr %.2f vpsnr %.2f ssim %.5f%s\n",dav1d_version(),n,bytes*8.0*fn/fd/n/1000,av[0]/n,av[1]/n,av[2]/n,ss/n,rec.empty()?"":bad?" BITEXACT-FAIL":" bitexact-ok"); if(bad) printf("mismatching frames: %d\n",bad); return err||bad;
}
