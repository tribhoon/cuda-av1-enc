// AV1 encoder GPU side: motion search, RD decisions, transforms, reconstruction, in-loop filters.
#include "shared.h"
#include "dev_tables.h"
#define SYNC __syncthreads()
typedef unsigned char u8; typedef unsigned int u32;
#define DI __device__ __forceinline__
DI int iclamp(int v,int a,int b){return v<a?a:v>b?b:v;}
DI u8 px8(int v){return (u8)iclamp(v,0,255);}
#define HS (BD-8)
#define PMAX ((1<<BD)-1)
#define RCL ((1<<(BD+7))-1) // clamp of row transforms
DI PX pxc(int v){return (PX)iclamp(v,0,PMAX);}
DI u32 ld4(const u8*p){ size_t a=(size_t)p; const u32*q=(const u32*)(a&~(size_t)3); int s=(a&3)*8; return s?__funnelshift_r(q[0],q[1],s):q[0]; }
DI void rd8(const u8*p,u32&u,u32&v){ size_t a=(size_t)p; const u32*q=(const u32*)(a&~(size_t)3); int s=(a&3)*8; u32 m=q[1]; u=__funnelshift_r(q[0],m,s); v=__funnelshift_r(m,q[2],s); } // 8 unaligned bytes with three loads
DI int part1(int v){v&=7;return (v&1)|((v&2)<<1)|((v&4)<<2);}
DI int zidx(int x,int y){return part1(x)|(part1(y)<<1);}
typedef long long i64;
DI i64 fx(float v){ return (i64)rintf(v*64.f); } // order-independent accumulation
DI float fl(i64 v){ return (float)v*(1.f/64); }
DI MV mk(int x,int y){ MV m; m.x=(short)x; m.y=(short)y; return m; }

// ---------- source / reference preparation ----------
#define P8 32
#define P4 64
extern "C" __global__ void k_ds(const u8*s,int st,int W,int H,u8*d4,u8*d8,int S4,int S8,int H8P){ // padded 1/4 and 1/8 pyramids; d4,d8: origins
    int X=blockIdx.x*blockDim.x+threadIdx.x,Y=blockIdx.y*blockDim.y+threadIdx.y; if(X>=S8||Y>=H8P) return; int x=X-P8,y=Y-P8,t8=0;
    for(int j=0;j<2;j++)for(int i=0;i<2;i++){ int t=0; for(int v=0;v<4;v++){int yy=iclamp(y*8+j*4+v,0,H-1); for(int u=0;u<4;u++) t+=s[(size_t)yy*st+iclamp(x*8+i*4+u,0,W-1)];} d4[(ptrdiff_t)(y*2+j)*S4+x*2+i]=(t+8)>>4; t8+=t; }
    d8[(ptrdiff_t)y*S8+x]=(t8+32)>>6;
}
// Packed dot products. All interpolation weights are even, so half of each fits a signed byte and sum((2w)p)+2r>>n+1 = sum(wp)+r>>n.
#if __CUDA_ARCH__>=610 // the instructions exist from the later Pascal cards on
DI int dp4(u32 w,u32 px,int acc){ int o; asm("dp4a.s32.u32 %0,%1,%2,%3;":"=r"(o):"r"(w),"r"(px),"r"(acc)); return o; } // 4 signed byte weights, 4 unsigned pixels
DI int dp2l(u32 v,u32 w,int acc){ int o; asm("dp2a.lo.s32.s32 %0,%1,%2,%3;":"=r"(o):"r"(v),"r"(w),"r"(acc)); return o; } // two 16-bit values, weight bytes 0 and 1
DI int dp2h(u32 v,u32 w,int acc){ int o; asm("dp2a.hi.s32.s32 %0,%1,%2,%3;":"=r"(o):"r"(v),"r"(w),"r"(acc)); return o; } // weight bytes 2 and 3
#else
DI int dp4(u32 w,u32 px,int acc){
    #pragma unroll
    for(int i=0;i<4;i++) acc+=(int)(signed char)(w>>(8*i))*(int)(px>>(8*i)&255);
    return acc; }
DI int dp2l(u32 v,u32 w,int acc){ return acc+(int)(short)v*(int)(signed char)w+((int)v>>16)*(int)(signed char)(w>>8); }
DI int dp2h(u32 v,u32 w,int acc){ return dp2l(v,w>>16,acc); }
#endif
DI u32 packW(const short*f){ return (u32)(f[0]>>1&255)|(u32)(f[1]>>1&255)<<8|(u32)(f[2]>>1&255)<<16|(u32)(f[3]>>1&255)<<24; }
DI u32 lo16(u32 a,u32 b){ return __byte_perm(a,b,0x5410); } DI u32 hi16(u32 a,u32 b){ return __byte_perm(a,b,0x7632); }
// Sub-pixel planes (half: only the half-pel ones) in one pass, so no intermediate image goes through video memory. Each thread walks 16 rows down a 4-pixel column.
DI void hrow(const u8*s,int st,int W,int H,int x,int y,u32 f0,u32 f1,u32*w){ const u8*r=s+(size_t)iclamp(y,0,H-1)*st; u32 a,b,c;
    if(x>=4&&x+8<=W){ const u32*q=(const u32*)(r+x-4); a=q[0]; b=q[1]; c=q[2]; }
    else { a=b=c=0; for(int k=0;k<4;k++){ a|=(u32)r[iclamp(x-4+k,0,W-1)]<<(8*k); b|=(u32)r[iclamp(x+k,0,W-1)]<<(8*k); c|=(u32)r[iclamp(x+4+k,0,W-1)]<<(8*k); } }
    int o[4];
    #pragma unroll
    for(int i=0;i<4;i++){ const u32 l=i<3?__funnelshift_r(a,b,8*(i+1)):b,h=i<3?__funnelshift_r(b,c,8*(i+1)):c; o[i]=dp4(f1,h,dp4(f0,l,2))>>2; }
    w[0]=(o[0]&0xffff)|(u32)o[1]<<16; w[1]=(o[2]&0xffff)|(u32)o[3]<<16; }
extern "C" __global__ void __launch_bounds__(64,12) k_sub(const u8*s,int st,int W,int H,u8*o,int SY,int HP,int half){
    int X=(blockIdx.x*blockDim.x+threadIdx.x)*4,Y0=blockIdx.y*16,x=X-PAD; if(X>=SY) return; size_t P=(size_t)SY*HP;
    u32 f0[4],f1[4];
    #pragma unroll
    for(int i=0;i<4;i++){ f0[i]=packW(F8[i*4]); f1[i]=packW(F8[i*4]+4); }
    #pragma unroll
    for(int fx=0;fx<4;fx++) if(!half||!(fx&1)){ u32 w[8][2];
        #pragma unroll
        for(int k=0;k<7;k++) hrow(s,st,W,H,x,Y0+k-3-PAD,f0[fx],f1[fx],w[k]);
        for(int Y=Y0;Y<Y0+16&&Y<HP;Y++){ hrow(s,st,W,H,x,Y+4-PAD,f0[fx],f1[fx],w[7]);
            u32 q[4][4]; // pixel i of rows 2k and 2k+1 in one word
            #pragma unroll
            for(int k=0;k<4;k++){ q[0][k]=lo16(w[2*k][0],w[2*k+1][0]); q[1][k]=hi16(w[2*k][0],w[2*k+1][0]); q[2][k]=lo16(w[2*k][1],w[2*k+1][1]); q[3][k]=hi16(w[2*k][1],w[2*k+1][1]); }
            #pragma unroll
            for(int fy=0;fy<4;fy++) if(!half||!(fy&1)){ u32 v=0;
                #pragma unroll
                for(int i=0;i<4;i++) v|=(u32)px8(dp2h(q[i][3],f1[fy],dp2l(q[i][2],f1[fy],dp2h(q[i][1],f0[fy],dp2l(q[i][0],f0[fy],512))))>>10)<<(8*i);
                *(u32*)(o+(fy*4+fx)*P+(size_t)Y*SY+X)=v; }
            #pragma unroll
            for(int k=0;k<7;k++){ w[k][0]=w[k+1][0]; w[k][1]=w[k+1][1]; } } }
}
// 8-bit copy of a 10-bit luma plane
extern "C" __global__ void k_to8(const PX*s,u8*d,int n){ int k=(blockIdx.x*blockDim.x+threadIdx.x)*4; if(k<n) *(u32*)(d+k)=(u32)px8((s[k]+2)>>2)|(u32)px8((s[k+1]+2)>>2)<<8|(u32)px8((s[k+2]+2)>>2)<<16|(u32)px8((s[k+3]+2)>>2)<<24; }
extern "C" __global__ void k_gain(const u8*s,u8*d,int n,float a,float b){ int k=(blockIdx.x*blockDim.x+threadIdx.x)*4; if(k<n){ const u32 w=*(const u32*)(s+k); u32 o=0; for(int i=0;i<32;i+=8) o|=(u32)iclamp((int)floorf(a*(w>>i&255)+b+0.5f),0,255)<<i; *(u32*)(d+k)=o; } } // the source at the brightness of a reference, for motion search in fades
extern "C" __global__ void k_padc(const PX*s,int st,int W,int H,PX*o,int SC,int HP,int pad){
    int X=blockIdx.x*blockDim.x+threadIdx.x,Y=blockIdx.y*blockDim.y+threadIdx.y; if(X>=SC||Y>=HP) return;
    o[(size_t)Y*SC+X]=s[(size_t)iclamp(Y-pad,0,H-1)*st+iclamp(X-pad,0,W-1)];
}

// Copy between host and device memory inside the compute queue: the copy engine is one queue for all streams, so a copy that waits there would hold up the other lane.
extern "C" __global__ void k_copy(u32*d,const u32*s,int n){ int i=(blockIdx.x*blockDim.x+threadIdx.x)*2; if(i<n) d[i]=s[i]; if(i+1<n) d[i+1]=s[i+1]; }

// ---------- hierarchical motion estimation ----------
__shared__ u32 s_best[8];
extern "C" __global__ void k_hme(FP P){ // one group per 32x32 block and ref, full search at 1/8 resolution
    int gw=P.WA/32,bx=(blockIdx.x%P.sbW)*2,by=(blockIdx.x/P.sbW)*2,b=by*gw+bx,r=blockIdx.y,t=threadIdx.x,S=P.S8; __shared__ u32 cur[16]; const int RX=P.hrx[r],RY=P.hry[r];
    int ox=bx*4,oy=by*4; if(t<16) cur[t]=ld4(P.s8+(oy+(t>>1))*S+ox+(t&1)*4); if(!t) s_best[0]=0xffffffff;
    SYNC;
    const u8*R=P.r8[r]+oy*S+ox; u32 best=0xffffffff; int n=(2*RX+1)*(2*RY+1);
    for(int c=t;c<n;c+=blockDim.x){ int dx=c%(2*RX+1)-RX,dy=c/(2*RX+1)-RY; u32 a=0; const u8*q=R+dy*S+dx;
        #pragma unroll
        for(int i=0;i<8;i++){ u32 q0,q1; rd8(q,q0,q1); a+=__vsadu4(cur[2*i],q0)+__vsadu4(cur[2*i+1],q1); q+=S; }
        u32 k=((a*2+abs(dx)+abs(dy))<<12)|c; if(k<best) best=k; }
    atomicMin(&s_best[0],best); SYNC;
    if(!t){ int c=s_best[0]&4095; MV v=mk((c%(2*RX+1)-RX)*2,(c/(2*RX+1)-RY)*2); P.hme[r][b]=P.hme[r][b+1]=P.hme[r][b+gw]=P.hme[r][b+gw+1]=v; }
}
extern "C" __global__ void k_hme2(FP P,MV*o){ // refine at 1/4 resolution around own + neighbour candidates
    int gw=P.WA/32,gh=P.HA/32,b=blockIdx.x,bx=b%gw,by=b/gw,r=blockIdx.y,t=threadIdx.x,S=P.S4; __shared__ u32 cur[36]; __shared__ MV cc[6]; __shared__ int ncc[1]; int ox=bx*8-2,oy=by*8-2;
    if(t<36) cur[t]=ld4(P.s4+(oy+t/3)*S+ox+(t%3)*4);
    if(!t){ s_best[0]=0xffffffff; MV*h=P.hme[r]; cc[0]=h[b]; cc[1]=bx>1?h[b-2]:h[b]; cc[2]=bx<gw-2?h[b+2]:h[b]; cc[3]=by>1?h[b-2*gw]:h[b]; cc[4]=by<gh-2?h[b+2*gw]:h[b]; cc[5]=mk(0,0); int n=1; for(int i=1;i<6;i++){ bool d=false; for(int j=0;j<n;j++) d|=cc[j].x==cc[i].x&&cc[j].y==cc[i].y; if(!d) cc[n++]=cc[i]; } ncc[0]=n; }
    SYNC; const int n49=ncc[0]*49; u32 best=0xffffffff; const u8*R=P.r4[r]+oy*S+ox;
    for(int c=t;c<n49;c+=blockDim.x){ MV m=cc[c/49]; int q=c%49,dx=m.x+q%7-3,dy=m.y+q/7-3; u32 a=0; const u8*w=R+dy*S+dx; for(int i=0;i<12;i++){ size_t z=(size_t)w; const u32*wq=(const u32*)(z&~(size_t)3); int sh=(z&3)*8; u32 w0=wq[0],w1=wq[1],w2=wq[2],w3=wq[3]; a+=__vsadu4(cur[3*i],__funnelshift_r(w0,w1,sh))+__vsadu4(cur[3*i+1],__funnelshift_r(w1,w2,sh))+__vsadu4(cur[3*i+2],__funnelshift_r(w2,w3,sh)); w+=S; }
        u32 k=((a*2+abs(dx)+abs(dy))<<10)|c; if(k<best) best=k; }
    atomicMin(&s_best[0],best); SYNC;
    if(!t){ int c=s_best[0]&1023; MV m=cc[c/49]; int q=c%49; o[r*gw*gh+b]=mk((m.x+q%7-3)*4,(m.y+q/7-3)*4); }
}
DI bool mvok(const FP&P,int x,int y,int n,int mx,int my){ int a=x+(mx>>3),b=y+(my>>3); return a>=-(PAD-12)&&b>=-(PAD-12)&&a+n<=P.WA+PAD-12&&b+n<=P.HA+PAD-12; }
DI int mvlen(int d){ d=abs(d); return d?2*(32-__clz(d)):0; }
DI int fidx(const FP&P,int s,int x,int y){ return P.fofs[s]+(y>>s)*(P.WA/8>>s)+(x>>s); }

extern "C" __global__ void k_int(FP P,MV*hm){ // full-pel search per 32x32; SADs aggregated for 8/16/32
    int gw=P.WA/32,gh=P.HA/32,b=blockIdx.x,bx=b%gw,by=b/gw,r=blockIdx.y,t=threadIdx.x; const int R=P.ir,D=2*R+1;
    __shared__ u32 cs[25*21]; MV c=hm[r*gw*gh+b]; int x0=bx*32,y0=by*32;
    c.x=iclamp(c.x,-(x0+PAD-32),P.WA-x0+PAD-64); c.y=iclamp(c.y,-(y0+PAD-32),P.HA-y0+PAD-64);
    // The source block and the whole search window are copied to shared memory first: one slow memory trip instead of one per row and candidate.
    const u8*S=P.src8+(size_t)y0*P.WA+x0,*Q=P.refY[r]+(y0+c.y-R)*P.SY+x0+c.x-R; const int T=blockDim.x,sk=(int)((size_t)Q&3),NR=32+2*R,NW=9+((3+2*R)>>2); __shared__ u32 sw[32*8],rw[46*13]; const u32*qa=(const u32*)(Q-sk);
    for(int k=t;k<256;k+=T) sw[k]=((const u32*)(S+(k>>3)*P.WA))[k&7];
    for(int k=t;k<NR*13;k+=T) if(k%13<NW) rw[k]=*(const u32*)((const u8*)qa+(ptrdiff_t)(k/13)*P.SY+(k%13)*4); // fixed pitch: no real division per word; odd: rows on different banks
    SYNC;
    for(int k=t;k<D*D;k+=T){ const int dx=k%D-R,dy=k/D-R,o=sk+dx+R,sh=(o&3)*8; const int pen=(int)(P.lamSad*(mvlen(dx)+mvlen(dy))); u32 s32=0,h[2]={0,0};
        for(int v=0;v<4;v++){ u32 a[4]={0,0,0,0}; for(int j=0;j<8;j+=1+P.isub){ const u32*q=rw+(dy+R+v*8+j)*13+(o>>2),*z=sw+(v*8+j)*8; u32 w0=q[0];
                #pragma unroll
                for(int n=0;n<8;n++){ const u32 w1=q[n+1]; a[n>>1]+=__vsadu4(z[n],__funnelshift_r(w0,w1,sh)); w0=w1; } }
            #pragma unroll
            for(int n=0;n<4;n++){ const u32 e=a[n]<<P.isub; h[n>>1]+=e; cs[k*21+(v>>1)*8+(n>>1)*4+(v&1)*2+(n&1)]=((e+pen)<<8)|k; }
            if(v&1){
                #pragma unroll
                for(int n=0;n<2;n++){ s32+=h[n]; cs[k*21+16+(v>>1)*2+n]=((h[n]+pen)<<8)|k; h[n]=0; } } }
        cs[k*21+20]=((s32+pen)<<8)|k; }
    SYNC;
    if(t<21){ u32 m0=0xffffffff; for(int i=0;i<D*D;i++) m0=min(m0,cs[i*21+t]); const int k=m0&255; MV v=mk((c.x+k%D-R)*8,(c.y+k/D-R)*8); int X=bx*4,Y=by*4; auto put=[&](int i){ P.mvA[r][i]=v; P.mvB[r][i]=v; }; /* both: refinement may read sizes it has not searched yet */
        if(t<16){ int m=t>>2,n=t&3; put(fidx(P,0,X+(m&1)*2+(n&1),Y+(m>>1)*2+(n>>1))); } else if(t<20){ int m=t-16; put(fidx(P,1,X+(m&1)*2,Y+(m>>1)*2)); }
        else { put(fidx(P,2,X,Y)); if(!(bx&1)&&!(by&1)) put(fidx(P,3,X,Y)); } }
}
extern "C" __global__ void k_hwmv(FP P,const int*hw,int r){ // vectors from the video chip (one per 16x16, quarter pel, 6 ints each) become the starting point of every block size
    int sb=blockIdx.x,t=threadIdx.x,SX=(sb%P.sbW)*8,SYy=(sb/P.sbW)*8; __shared__ MV m[16],q[5];
    auto put=[&](int s,int x,int y,MV v){ const int n=8<<s; v.x=(short)iclamp(v.x,-(x*8+PAD-12)*8,(P.WA+PAD-12-n-x*8)*8); v.y=(short)iclamp(v.y,-(y*8+PAD-12)*8,(P.HA+PAD-12-n-y*8)*8); int i=fidx(P,s,x,y); P.mvA[r][i]=v; P.mvB[r][i]=v; };
    if(t<16){ int w=hw[(((SYy>>1)+(t>>2))*(P.WA/16)+(SX>>1)+(t&3))*6]; m[t]=mk((short)(w&0xffff)*2,(w>>16)*2); }
    SYNC;
    if(t<5){ int n=t<4?4:16,b=0,bd=1<<30; auto id=[&](int i){ return t<4?(t>>1)*8+(t&1)*2+(i>>1)*4+(i&1):i; }; for(int i=0;i<n;i++){ int d=0; MV a=m[id(i)]; for(int j=0;j<n;j++){ MV c=m[id(j)]; d+=abs(a.x-c.x)+abs(a.y-c.y); } if(d<bd){ bd=d; b=i; } } q[t]=m[id(b)]; } // the most typical one
    SYNC;
    put(0,SX+(t&7),SYy+(t>>3),m[(t>>4)*4+((t&7)>>1)]); if(t<16) put(1,SX+(t&3)*2,SYy+(t>>2)*2,m[t]); if(t<4) put(2,SX+(t&1)*4,SYy+(t>>1)*4,q[t]); if(!t) put(3,SX,SYy,q[4]);
}
DI int med3(int a,int b,int c){ return max(min(a,b),min(max(a,b),c)); }
extern "C" __global__ void k_refine(FP P,int pass,int s0,int ns,int gated){ // candidate merge + subpel refinement; id = (sb*ns + size-s0)*2 + ref
    int sb=(blockIdx.x>>1)/ns,s=s0+(blockIdx.x>>1)%ns,r=blockIdx.x&1,t=threadIdx.x,T=blockDim.x; if(r>=P.nref) return;
    int SX=(sb%P.sbW)*8,SYy=(sb/P.sbW)*8; MV*in=(pass&1)?P.mvB[r]:P.mvA[r],*out=(pass&1)?P.mvA[r]:P.mvB[r];
    __shared__ int cost[64]; __shared__ MV cur[64]; __shared__ u32 sc8[12][64]; __shared__ int cst[12*64]; __shared__ __align__(4) MV cv[12*64]; __shared__ u32 dm[64]; __shared__ MV prd[64]; __shared__ int nu[1];
    int n=8>>s,nb=n*n,gw=P.WA/8>>s,gh=P.HA/8>>s; MV*f=in+P.fofs[s]; size_t PS=P.planeSz;
    if(t<nb){ int x=(SX>>s)+t%n,y=(SYy>>s)+t/n; MV z=mk(0,0),L=x?f[y*gw+x-1]:z,T2=y?f[(y-1)*gw+x]:L,Q=(y&&x<gw-1)?f[(y-1)*gw+x+1]:T2; if(!x) L=T2; prd[t]=mk(med3(L.x,T2.x,Q.x),med3(L.y,T2.y,Q.y)); cost[t]=1<<30; cur[t]=f[y*gw+x]; }
    int cx=t&7,cy=(t>>3)&7,bi=(cy>>s)*n+(cx>>s),q4=t>>6; const u8*S=P.src8+(size_t)(SYy*8+cy*8)*P.WA+SX*8+cx*8; u32 src[16];
    SYNC;
    if((gated&&!P.act[sb])||(P.plan&&!(P.pm[sb]>>s&1))){ if(t<nb&&!(pass&1)) out[P.fofs[s]+((SYy>>s)+t/n)*gw+(SX>>s)+t%n]=cur[t]; return; } // not searched, but neighbours read these vectors
    #pragma unroll
    for(int i=0;i<8;i++){ const uint2 w=*(const uint2*)(S+i*P.WA); src[2*i]=w.x; src[2*i+1]=w.y; }
    auto use=[&](int b)->bool{ if(!P.plan) return true; const int x=SX+((b%n)<<s),y=SYy+((b/n)<<s); return x<P.W8&&y<P.H8&&P.blk[y*P.W8+x].sw==s; }; const bool mine=use(bi); // leaf frames: only blocks of the chosen partition
    for(int bt=0;bt<3;bt++){ int c0=bt==0?0:bt==1?11:19,nc=bt==0?(pass==1?7:(s?11:8)):8; if((pass==0&&bt==2)||(pass==1&&(bt==1||P.hpel))&&bt||(pass==2&&bt==2&&P.hpel)||(bt==1&&P.nohalf)) continue; /* pass 2: both in one */
        for(int i=t;i<nc*nb;i+=T){ int c=c0+i/nb,b=i%nb,bx=(b%n)<<s,by=(b/n)<<s,x=(SX+bx)>>s,y=(SYy+by)>>s; MV v; // candidate vectors
            if(c<11){ switch(c){ case 0:v=f[y*gw+x];break; case 1:v=f[y*gw+max(x-1,0)];break; case 2:v=f[y*gw+min(x+1,gw-1)];break; case 3:v=f[max(y-1,0)*gw+x];break; case 4:v=f[min(y+1,gh-1)*gw+x];break; case 5:v=prd[b];break;
                    case 6:v=s<3?in[fidx(P,s+1,SX+bx,SYy+by)]:mk(0,0);break; default: if(s>0){ int q=c-7,h=1<<(s-1); v=in[fidx(P,s-1,SX+bx+(q&1)*h,SYy+by+(q>>1)*h)]; } else v=mk(0,0); } }
            else { int st=c<19?4:2,k=(c-11)&7; if(k>=4)k++; v=mk(cur[b].x+(k%3-1)*st,cur[b].y+(k/3-1)*st); }
            if(!mvok(P,(SX+bx)*8,(SYy+by)*8,8<<s,v.x,v.y)||!use(b)) v=mk(-32768,0); cv[i]=v; }
        SYNC;
        if(!bt){ if(!t) nu[0]=0; if(t<nb) dm[t]=0; SYNC; // neighbours often agree: test each vector once. dm: bit c set = first occurrence of candidate c
            for(int i=t;i<nc*nb;i+=T){ int c=i/nb,b=i%nb; const u32 v=*(u32*)&cv[i]; bool dup=cv[i].x==-32768; for(int j=0;j<c&&!dup;j++) dup=*(u32*)&cv[j*nb+b]==v; if(!dup) atomicOr(&dm[b],1u<<c); }
            SYNC; if(t<nb){ int u=0; for(u32 m=dm[t];m;m&=m-1){ int c=__ffs(m)-1; if(u!=c) cv[u*nb+t]=cv[c*nb+t]; u++; } for(int c=u;c<nc;c++) cv[c*nb+t]=mk(-32768,0); atomicMax(&nu[0],u); } SYNC; nc=nu[0]; SYNC; }
        if(bt==1&&!mine) ; else if(bt==1){ // the half-pel ring: left/right neighbours are one pixel apart in the same plane, up/down one row, so each thread reads once for two candidates
            const MV m=cur[bi]; const int vx=q4==3?m.x:m.x-4,vy=q4==1?m.y:q4==2?m.y+4:m.y-4; static const u8 ca[4]={0,3,5,1},cb[4]={2,4,7,6}; u32 a=0,b=0;
            const u8*q=P.refY[r]+PS*(((vy&7)>>1)*4+((vx&7)>>1))+(ptrdiff_t)((SYy+cy)*8+(vy>>3))*P.SY+(SX+cx)*8+(vx>>3); const u32*w=(const u32*)((size_t)q&~(size_t)3); const int h=((size_t)q&3)*8,step=s?2:1; auto row=[&](int y)->const u32*{ return (const u32*)((const u8*)w+(ptrdiff_t)y*P.SY); };
            if(q4<3){
                #pragma unroll
                for(int i=0;i<8;i+=2){ const u32*z=row(i); u32 x0=z[0],x1=z[1],x2=z[2]; a+=__vsadu4(src[2*i],__funnelshift_r(x0,x1,h))+__vsadu4(src[2*i+1],__funnelshift_r(x1,x2,h)); b+=__vsadu4(src[2*i],__funnelshift_rc(x0,x1,h+8))+__vsadu4(src[2*i+1],__funnelshift_rc(x1,x2,h+8));
                    if(!s){ z=row(i+1); x0=z[0]; x1=z[1]; x2=z[2]; a+=__vsadu4(src[2*i+2],__funnelshift_r(x0,x1,h))+__vsadu4(src[2*i+3],__funnelshift_r(x1,x2,h)); b+=__vsadu4(src[2*i+2],__funnelshift_rc(x0,x1,h+8))+__vsadu4(src[2*i+3],__funnelshift_rc(x1,x2,h+8)); } } }
            else {
                #pragma unroll
                for(int i=0;i<=8;i++){ if(s&&i==8) continue; const u32*z=row(i); const u32 x0=z[0],x1=z[1],x2=z[2],u=__funnelshift_r(x0,x1,h),v=__funnelshift_r(x1,x2,h); if(i<8&&!(i&(step-1))) a+=__vsadu4(src[2*(i&7)],u)+__vsadu4(src[2*(i&7)+1],v); if(i&&!((i-1)&(step-1))) b+=__vsadu4(src[2*(i-1)],u)+__vsadu4(src[2*(i-1)+1],v); } }
            if(s){ a*=2; b*=2; } sc8[ca[q4]][cy*8+cx]=a; sc8[cb[q4]][cy*8+cx]=b; }
        else for(int c=q4;c<nc;c+=4){ MV v=cv[c*nb+bi]; u32 a=1<<20; if(v.x!=-32768){ a=0; const u8*q=P.refY[r]+PS*(((v.y&7)>>1)*4+((v.x&7)>>1))+(ptrdiff_t)((SYy+cy)*8+(v.y>>3))*P.SY+(SX+cx)*8+(v.x>>3);
                #pragma unroll
                for(int i=0;i<8;i+=2){ u32 q0,q1; rd8(q,q0,q1); a+=__vsadu4(src[2*i],q0)+__vsadu4(src[2*i+1],q1); if(s==0){ rd8(q+P.SY,q0,q1); a+=__vsadu4(src[2*i+2],q0)+__vsadu4(src[2*i+3],q1); } q+=2*P.SY; } if(s) a*=2; } sc8[c][cy*8+cx]=a; }
        SYNC;
        for(int i=t;i<nc*nb;i+=T){ int c=i/nb,b=i%nb,bx=(b%n)<<s,by=(b/n)<<s; u32 a=0; for(int v=0;v<(1<<s);v++)for(int u=0;u<(1<<s);u++) a+=sc8[c][(by+v)*8+bx+u]; MV v=cv[i],p=prd[b]; int d=(v.x!=p.x||v.y!=p.y)?3+mvlen((v.x-p.x)>>1)+mvlen((v.y-p.y)>>1):0; cst[i]=(int)a+(int)(P.lamSad*d); }
        SYNC;
        if(t<nb){ int bk=cost[t]; MV bv=cur[t]; for(int c=0;c<nc;c++){ int k=cst[c*nb+t]; if(k<bk&&cv[c*nb+t].x!=-32768){ bk=k; bv=cv[c*nb+t]; } } cost[t]=bk; cur[t]=bv; }
        SYNC; }
    if(t<nb) out[P.fofs[s]+((SYy>>s)+t/n)*gw+(SX>>s)+t%n]=cur[t];
}

extern "C" __global__ void k_stat(FP P,int*o){ // motion-compensated residual energy per 16x16 (source vs source)
    int g=blockIdx.x,t=threadIdx.x,gw=P.WA/16,x=g%gw,y=g/gw; __shared__ int a[1]; if(!t) a[0]=0; SYNC; MV v=P.mvA[0][P.fofs[1]+g]; int e=0;
    for(int k=t;k<256;k+=blockDim.x){ int X=x*16+(k&15),Y=y*16+(k>>4); int d=(int)P.src8[(size_t)Y*P.WA+X]-P.refY[0][(ptrdiff_t)((size_t)P.planeSz*(((v.y&7)>>1)*4+((v.x&7)>>1)))+(ptrdiff_t)(Y+(v.y>>3))*P.SY+X+(v.x>>3)]; e+=d*d; }
    atomicAdd(&a[0],e); SYNC; if(!t) o[g]=a[0];
}

// ---------- transforms ----------
template<int N> struct Dct { DI static void run(float*x){ // DCT-II, Lee recursion
    float a[N/2],b[N/2];
    #pragma unroll
    for(int i=0;i<N/2;i++){ a[i]=x[i]+x[N-1-i]; b[i]=(x[i]-x[N-1-i])*LEE[N/2+i]; }
    Dct<N/2>::run(a); Dct<N/2>::run(b);
    #pragma unroll
    for(int i=0;i<N/2-1;i++){ x[2*i]=a[i]; x[2*i+1]=b[i]+b[i+1]; }
    x[N-2]=a[N/2-1]; x[N-1]=b[N/2-1]; } };
template<> struct Dct<1>{ DI static void run(float*){} };
template<int N> DI void fdct(float*x){ Dct<N>::run(x); float s=sqrtf(2.f/N); x[0]*=sqrtf(1.f/N);
    #pragma unroll
    for(int i=1;i<N;i++) x[i]*=s; }
template<int N> DI int iscan(int r,int c){ int d=r+c; if(d<N) return d*(d+1)/2+((d&1)?r:c); int k=2*N-1-d; return N*N-k*(k+1)/2+((d&1)?r-(d-N+1):N-1-r); }
template<int N> struct Idct;
template<> struct Idct<4>{ DI static void run(const int*i,int*o,int m){idct4(i,1,o,m);} }; template<> struct Idct<8>{ DI static void run(const int*i,int*o,int m){idct8(i,1,o,m);} };
template<> struct Idct<16>{ DI static void run(const int*i,int*o,int m){idct16(i,1,o,m);} }; template<> struct Idct<32>{ DI static void run(const int*i,int*o,int m){idct32(i,1,o,m);} };
template<> struct Idct<64>{ DI static void run(const int*i,int*o,int m){idct64(i,1,o,m);} };
template<int N> struct LG{ enum{v=1+LG<N/2>::v}; }; template<> struct LG<1>{ enum{v=0}; };

// separable transform kinds: 0 DCT, 1 ADST, 2 flipped ADST, 3 identity
__constant__ unsigned char TYV[10]={0,1,0,1,2,0,2,1,2,3},TYH[10]={0,0,1,1,0,2,2,2,1,3};
template<int N> DI float txm(int a,int i){ return N==4?TXM4[a][i&15]:N==8?TXM8[a][i&63]:TXM16[a][i&255]; }
template<int N> DI float f1(const float*p,int st,int a,int k){ if(a==3) return p[k*st]; float s=0; p+=a==2?(N-1)*st:0; int d=a==2?-st:st; a=a!=0;
    #pragma unroll
    for(int n=0;n<N;n++) s+=txm<N>(a,k*N+n)*p[n*d];
    return s; }
template<int N> struct I1{ DI static void run(int a,const int*in,int*o,int m){ Idct<N>::run(in,o,m); } };
#define I1D(N,ID) template<> struct I1<N>{ DI static void run(int a,const int*in,int*o,int m){ if(!a) Idct<N>::run(in,o,m); else if(a==3){ for(int i=0;i<N;i++){ int x=in[i]; o[i]=ID; } } else iadst##N(in,o,m); } };
I1D(4,(5793*x+2048)>>12) I1D(8,x*2) I1D(16,(11586*x+2048)>>12)

template<int W,int H> DI int iscanR(int r,int c){ if(W==H) return iscan<W>(r,c); const int a=W<H?W:H,b=W<H?H:W; int d=r+c,k=W+H-1-d,p=d<a?d*(d+1)/2:d<b?a*(a+1)/2+(d-a)*a:W*H-k*(k+1)/2; return p+(H>W?r-max(0,d-(W-1)):min(d,H-1)-r); }
template<int W,int H> struct TX{ enum{ lw=LG<W>::v-2,lh=LG<H>::v-2,T=(lw+lh+1)/2,KW=W<32?W:32,KH=H<32?H:32,ms=LG<KW>::v+LG<KH>::v-4,SH=W==H?0:W<H?1:2,px=W*H,dsh=px>1024?2:px>256?1:0,sh=px<64?0:W==H?(W==8?1:2):1 }; }; // transform-size constants
template<int W,int H> DI int lvAt(const u8*lv,int st,int r,int c){ return r<H&&c<W?lv[r*st+c]:0; }
// bits of coefficient (r,c) at level L given neighbours' first-pass levels; L1 cost returned via *lo for L-1
struct CB { const float*b,*br; bool last; };
template<int W,int H,int SH> DI CB cbase(const Rates*R,const u8*lv,int st,int T,int pt,int r,int c,int si,int eob){
    int a=lvAt<W,H>(lv,st,r,c+1),b=lvAt<W,H>(lv,st,r+1,c),d=lvAt<W,H>(lv,st,r+1,c+1); CB o; int tb=min(T,3); o.last=si==eob-1;
    if(o.last){ int cx=si==0?0:si<=W*H/8?1:si<=W*H/4?2:3; o.b=R->beob[T][pt][cx]-1; }
    else { int cx=0; if(r+c){ int m=min(a,3)+min(b,3)+min(d,3)+min(lvAt<W,H>(lv,st,r,c+2),3)+min(lvAt<W,H>(lv,st,r+2,c),3); cx=min((m+1)>>1,4)+(SH==1&&r<2?11:SH==2&&c<2?16:r+c<2?1:r+c<4?6:21); } o.b=R->base[T][pt][cx]; }
    int m=min((a+b+d+1)>>1,6); if(r+c) m+=(r<2&&c<2)?7:14; o.br=R->br[tb][pt][m]; return o;
}
DI float cbits(const CB&k,int L){ float b=k.b[min(L,3)]; if(L){ b+=1; if(L>2){ b+=k.br[min(L-3,12)]; if(L>14) b+=2*(31-__clz(L-14))+1; } } return b; }
DI float eobBits(const Rates*R,int ms,int pt,int eob){ int k=eob<3?eob:33-__clz(eob-1); return R->eob[ms][pt][k-1]; }

// The 64x64 coefficient buffer in shared memory. Its 32 banks are one word wide: an odd number of words per row keeps the threads of a row transform on different banks.
// Coefficients are 16-bit fixed point so that three superblocks fit into a multiprocessor's shared memory. fxs: the largest scale at which a full-range residual cannot overflow.
template<int M> struct Fxs { enum { v=M<=16?8:M<=32?4:1 }; }; template<int M> struct CT { typedef short t; enum { BP=66 }; }; template<> struct CT<64> { typedef float t; enum { BP=65 }; }; // 64x64 is faster with floats
DI float s2f(short v){ return __int_as_float((int)v+0x4B400000)-12582912.f; } // integer <-> float by bit tricks, the conversion instructions are slow
DI short f2s(float v){ return (short)__float_as_int(v+12582912.f); }
DI float s2f(float v){ return v; } DI void sto(short&d,float v){ d=f2s(v); } DI void sto(float&d,float v){ d=v; }
template<int W,int H,class BT> DI void sbDct(BT*buf,int t,int T){ const int BP=CT<(W>H?W:H)>::BP;
    { const int L=4096/W; float v[W]; for(int l=t;l<L;l+=T){ int y=l/(64/W),x=(l%(64/W))*W;
        #pragma unroll
        for(int i=0;i<W;i++) v[i]=s2f(buf[y*BP+x+i]); fdct<W>(v);
        #pragma unroll
        for(int i=0;i<W;i++) sto(buf[y*BP+x+i],v[i]); } }
    SYNC;
    { const int L=4096/H; float v[H]; for(int l=t;l<L;l+=T){ int x=l/(64/H),y=(l%(64/H))*H;
        #pragma unroll
        for(int i=0;i<H;i++) v[i]=s2f(buf[(y+i)*BP+x]); fdct<H>(v);
        #pragma unroll
        for(int i=0;i<H;i++) sto(buf[(y+i)*BP+x],v[i]); } }
    SYNC;
}
DI int satd8(const short*p){ // 8x8 Hadamard, sum|H|/8, two 16-bit lanes per register
    int a[8][4];
    #pragma unroll
    for(int y=0;y<8;y++){
        #pragma unroll
        for(int x=0;x<4;x++) a[y][x]=p[y*64+x]+((int)p[y*64+x+4]<<16); }
    #pragma unroll
    for(int x=0;x<4;x++){
        #pragma unroll
        for(int h=1;h<8;h*=2){
            #pragma unroll
            for(int i=0;i<8;i++) if(!(i&h)){ int u=a[i][x],v=a[i+h][x]; a[i][x]=u+v; a[i+h][x]=u-v; } } }
    int sum=0;
    #pragma unroll
    for(int y=0;y<8;y++){ int v[8];
        #pragma unroll
        for(int x=0;x<4;x++){ int lo=(short)a[y][x],hi=(a[y][x]-lo)>>16; v[x]=lo+hi; v[x+4]=lo-hi; }
        #pragma unroll
        for(int h=0;h<8;h+=4){ int b0=v[h]+v[h+1],b1=v[h]-v[h+1],b2=v[h+2]+v[h+3],b3=v[h+2]-v[h+3]; sum+=abs(b0+b2)+abs(b0-b2)+abs(b1+b3)+abs(b1-b3); } }
    return (sum+4)>>3; }
DI void had8(int*v){
    #pragma unroll
    for(int h=1;h<8;h*=2){
        #pragma unroll
        for(int i=0;i<8;i++) if(!(i&h)){ int a=v[i],b=v[i+h]; v[i]=a+b; v[i+h]=a-b; } } }
// 8x8 Hadamard costs of two 64x64 difference maps whose rows are already transformed; every thread takes an equal share. add(map,cell,cost) receives sum|H|/8.
template<class F> DI void satdCols(short*df,int n,int t,int T,F add){
    for(int k=t;k<512*n;k+=T){ short*p=df+(k>>9)*4096+((k>>6)&7)*512+(k&63); int v[8],a=0;
        #pragma unroll
        for(int i=0;i<8;i++) v[i]=p[i*64];
        had8(v);
        #pragma unroll
        for(int i=0;i<8;i++) a+=abs(v[i]);
        *(unsigned short*)p=(unsigned short)a; }
    SYNC; for(int k=t;k<64*n;k+=T){ const unsigned short*p=(const unsigned short*)df+(k>>6)*4096+((k>>3)&7)*512+(k&7)*8; int a=4;
        #pragma unroll
        for(int i=0;i<8;i++) a+=p[i];
        add(k>>6,k&63,a>>3); } }
// The same cost for one 8x8 cell, completely in registers: a = source rows, p = prediction rows, two words each. One thread per cell, no barriers.
DI int satdCell(const u32*a,const u32*p){ int v[8][4],e=2; // two 16-bit lanes per value: columns x and x+4
    #pragma unroll
    for(int y=0;y<8;y++){
        #pragma unroll
        for(int x=0;x<4;x++) v[y][x]=((int)(a[2*y]>>(8*x)&255)-(int)(p[2*y]>>(8*x)&255))+(((int)(a[2*y+1]>>(8*x)&255)-(int)(p[2*y+1]>>(8*x)&255))<<16); }
    #pragma unroll
    for(int h=1;h<8;h*=2)
        #pragma unroll
        for(int y=0;y<8;y++) if(!(y&h))
            #pragma unroll
            for(int x=0;x<4;x++){ const int b=v[y][x],c=v[y+h][x]; v[y][x]=b+c; v[y+h][x]=b-c; }
    #pragma unroll
    for(int y=0;y<8;y++){ int*w=v[y];
        #pragma unroll
        for(int h=1;h<4;h*=2)
            #pragma unroll
            for(int x=0;x<4;x++) if(!(x&h)){ const int b=w[x],c=w[x+h]; w[x]=b+c; w[x+h]=b-c; }
        #pragma unroll
        for(int x=0;x<4;x++){ const int lo=(short)w[x],hi=(w[x]-lo)>>16; e+=max(abs(lo),abs(hi)); } } // |lo+hi|+|lo-hi| = 2*max
    return e>>2; }
DI void cellSrc(const FP&P,int X,int Y,u32*a){ const u32*S=(const u32*)(P.src8+(size_t)Y*P.WA+X); const int W4=P.WA/4;
    #pragma unroll
    for(int i=0;i<8;i++){ a[2*i]=S[i*W4]; a[2*i+1]=S[i*W4+1]; } }
DI void cellRef(const FP&P,int r,MV m,int X,int Y,u32*p){ const u8*q=P.refY[r]+(ptrdiff_t)((size_t)P.planeSz*(((m.y&7)>>1)*4+((m.x&7)>>1)))+(ptrdiff_t)(Y+(m.y>>3))*P.SY+X+(m.x>>3);
    #pragma unroll
    for(int i=0;i<8;i++) rd8(q+(ptrdiff_t)i*P.SY,p[2*i],p[2*i+1]); }
DI void avg8(u32*p,const u32*q){
    #pragma unroll
    for(int i=0;i<16;i++) p[i]=(p[i]|q[i])-(((p[i]^q[i])>>1)&0x7f7f7f7f); }
DI int ipred(int mode,int N,int x,int y,int ab,int lf,int abN,int lfN,int tl,int dc){
    switch(mode){ case 0:return dc; case 1:return ab; case 2:return lf;
        case 9:{ int wy=SMW[N+y],wx=SMW[N+x]; return (wy*ab+(256-wy)*lfN+wx*lf+(256-wx)*abN+256)>>9; }
        case 10:{ int wy=SMW[N+y]; return (wy*ab+(256-wy)*lfN+128)>>8; } case 11:{ int wx=SMW[N+x]; return (wx*lf+(256-wx)*abN+128)>>8; }
        default:{ int b=ab+lf-tl,pl=abs(b-lf),pt=abs(b-ab),pq=abs(b-tl); return pl<=pt&&pl<=pq?lf:pt<=pq?ab:tl; } } }
DI int ipred3(int mode,int N,int x,int y,int ab,int lf,int abN,int lfN,int tl,int dc){ // only DC, SMOOTH and PAETH
    if(!mode) return dc; if(mode==9){ const int wy=SMW[N+y],wx=SMW[N+x]; return (wy*ab+(256-wy)*lfN+wx*lf+(256-wx)*abN+256)>>9; }
    const int b=ab+lf-tl,pl=abs(b-lf),pt=abs(b-ab),pq=abs(b-tl); return pl<=pt&&pl<=pq?lf:pt<=pq?ab:tl; }
__constant__ int IM[13]={0,9,12,1,2,10,11,4,5,6,3,8,7}; // candidate order: DC SMOOTH PAETH V H SMOOTH_V SMOOTH_H D135 D113 D157 D45 D67 D203
__constant__ short ANG[9]={0,90,180,45,135,113,157,203,67}; __constant__ signed char ADL[6]={-3,-2,-1,1,2,3};
__device__ const short DRD[90]={0,0,0,1023,0,0,547,0,0,372,0,0,0,0,273,0,0,215,0,0,178,0,0,151,0,0,132,0,0,116,0,0,102,0,0,0,90,0,0,80,0,0,71,0,0,64,0,0,57,0,0,51,0,0,45,0,0,0,40,0,0,35,0,0,31,0,0,27,0,0,23,0,0,19,0,0,15,0,0,0,0,11,0,0,7,0,0,3,0,0}; // derivative by angle
DI int drv(int a){ return DRD[a]; }
DI bool avTR(const FP&P,int x,int y,int n){ if(!y||x+n>=P.W8) return false; if(!(y&7)) return true; if((x&7)+n>=8) return false; return zidx(x+n,y-1)<zidx(x,y); } // 8x8 units: is the block above-right / below-left already decoded
DI bool avBL(const FP&P,int x,int y,int n){ if(!x||y+n>=P.H8) return false; if((y&7)+n>=8) return false; if(!(x&7)) return true; return zidx(x-1,y+n)<zidx(x,y); }
template<class FA,class FL> DI int dirPred(int ang,int N,int x,int y,FA A,FL L){ // A(-1)=L(-1)=corner, valid to 2N-1
    const int mb=2*N-1; if(ang==90) return A(x); if(ang==180) return L(y); int b,s;
    if(ang<90){ int i=(y+1)*drv(ang); b=(i>>6)+x; s=(i>>1)&31; return b<mb?(A(b)*(32-s)+A(b+1)*s+16)>>5:A(mb); }
    if(ang>180){ int i=(x+1)*drv(270-ang); b=(i>>6)+y; s=(i>>1)&31; return b<mb?(L(b)*(32-s)+L(b+1)*s+16)>>5:L(mb); }
    int i=(x<<6)-(y+1)*drv(180-ang); b=i>>6; s=(i>>1)&31; if(b>=-1) return (A(b)*(32-s)+A(b+1)*s+16)>>5;
    i=(y<<6)-(x+1)*drv(ang-90); b=i>>6; s=(i>>1)&31; return (L(b)*(32-s)+L(b+1)*s+16)>>5; }

DI void sbq(FP&P,int sb){ const SQ z=P.sq[sb]; P.qdc=z.qdc; P.qac=z.qac; P.lam=z.lam; P.lamSad=z.lamSad; P.idc=z.idc; P.iac=z.iac; }
// ---------- per-size RD decision: group = SB, all blocks of size N in it ----------
#define GS 4.f
template<int NB,int NK> struct RdMem { int acE[NB],gB[NB*NK]; float acZ[NB],acJ[NB],Jr[NB]; union{ u8 lv[4096]; float part[2][256]; }; u8 zr[NB]; }; // zr: all-zero residual was best
template<int W,int H,class RM_,class BT> DI void rdSB(const FP&P,BT*buf,RM_&M){ const int BP=CT<(W>H?W:H)>::BP; const float IS=1.f/Fxs<(W>H?W:H)>::v; const int NK=sizeof(M.gB)/sizeof(M.acE); // in: residual in buf; out: M.Jr = distortion + lambda*(coefficient bits), best of coded and all-zero
    typedef TX<W,H> X; const int KW=X::KW,KH=X::KH,nbx=64/W,nb=nbx*(64/H),TT=X::T; int t=threadIdx.x,T=blockDim.x; const Rates*R=P.rates; float q1=P.qac,iq1=1/q1,iq0=1/P.qdc;
    for(int i=t;i<NK*nb;i+=T) M.gB[i]=0; if(t<nb) M.acE[t]=0; SYNC;
    sbDct<W,H>(buf,t,T);
    int cx=(t&7)*8,cy=(t>>3)*2,cb_=(cy/H)*nbx+cx/W,me=0; // cell column, first row, block
    for(int h=0;h<16;h++){ int x=cx+(h&7),y=cy+(h>>3),k=y*64+x,u=x%W,v=y%H; int L=0; if(u<KW&&v<KH){ float a=fabsf(s2f(buf[y*BP+x])*IS)*((u|v)?iq1:iq0); L=min((int)(a+0.5f),127); if(L) me=max(me,1+iscanR<KW,KH>(v,u)); } M.lv[k]=(u8)L; }
    if(me) atomicMax(&M.acE[cb_],me);
    SYNC;
    { float J=0,Z=0; int eob=M.acE[cb_];
        for(int h=0;h<16;h++){ int x=cx+(h&7),y=cy+(h>>3),k=y*64+x,u=x%W,v=y%H;
            float c0=s2f(buf[y*BP+x])*IS; Z+=c0*c0; int si=0; if(u>=KW||v>=KH||(si=iscanR<KW,KH>(v,u))>=eob){ J+=c0*c0; continue; }
            float q=(u|v)?q1:P.qdc,a=fabsf(c0); int L=M.lv[k]; CB cb=cbase<KW,KH,X::SH>(R,M.lv+(y-v)*64+x-u,64,TT,0,v,u,si,eob);
            float b0=cbits(cb,L),e=a-L*q,j=e*e+P.lam*b0; if(L&&!cb.last){ float b1=cbits(cb,L-1),e1=a-(L-1)*q; j=min(j,e1*e1+P.lam*b1); }
            J+=j; int e1=si+1; if(P.trunc){ const int g=(int)rintf((c0*c0-j)*GS); if(g) atomicAdd(&M.gB[cb_*NK+(e1<3?e1:33-__clz(e1-1))-1],g); } }
        SYNC; M.part[0][t]=J; M.part[1][t]=Z; } // the level map is no longer needed
    SYNC;
    for(int i=t;i<2*nb;i+=T){ int w=i/nb,b=i%nb,bx=(b%nbx)*(W/8),by=(b/nbx)*(H/2); float a=0; for(int y=0;y<H/2;y++) for(int x=0;x<W/8;x++) a+=M.part[w][(by+y)*8+bx+x]; (w?M.acZ:M.acJ)[b]=a; }
    SYNC;
    for(int i=t;i<nb;i+=T){ int e1=M.acE[i]; float J=M.acZ[i]+P.lam*R->skip[TT][1]; const float Jz0=J; if(e1){ float sk=P.lam*R->skip[TT][0]; J=min(J,M.acJ[i]+sk+P.lam*eobBits(R,X::ms,0,e1));
            if(P.trunc){ float a=M.acZ[i]+sk; int kk=e1<3?e1:33-__clz(e1-1); for(int k=0;k<kk;k++){ a-=M.gB[i*NK+k]*(1.f/GS); J=min(J,a+P.lam*R->eob[X::ms][0][k]); } } } M.Jr[i]=J; M.zr[i]=J>=Jz0; }
    SYNC;
}
template<int N,int IO> DI void decide(const FP&P){ /* IO: intra modes on this frame, 0 none, 1 the three non-directional ones, 2 all. Separate kernels, because unused code crowds the instruction cache */ const int SC=Fxs<N>::v,BP=CT<N>::BP; typedef typename CT<N>::t BT;
    const int s=LG<N>::v-3,nb=64/N; int t=threadIdx.x,T=blockDim.x,sb=blockIdx.x; int SX=(sb%P.sbW)*64,SYy=(sb/P.sbW)*64;
    __shared__ BT buf[64*BP]; __shared__ union{ RdMem<nb*nb,2*LG<(N<32?N:32)>::v+1> rd; struct{ int sad[22][nb*nb]; u8 er[nb][68+N],ec[nb][68+N]; } s; } scr; auto&RM=scr.rd; auto&sad=scr.s.sad; auto&er=scr.s.er; auto&ec=scr.s.ec; // er/ec: the source row above each block row and the column left of each block column, starting one pixel early
    /* 8x8 must stay within 24 KB in total so two groups fit per multiprocessor */ __shared__ u8 dcs[nb*nb]; __shared__ float bc[nb*nb]; __shared__ int bd[nb*nb];
    const u8*S=P.src8+(size_t)SYy*P.WA+SX; const Rates*R=P.rates;
    int ninter=IO==2&&P.intraOnly?0:P.nref==2?3:1,nc1=ninter+(IO==2?13:IO?3:0),nc=nc1+(IO==2?6:0); 
    auto edges=[&]{ const int M1=65+N; for(int k=t;k<2*nb*M1;k+=T){ const int g=k/M1,v=k%M1-1; if(g<nb){ const int y=g*N-1,x=min(v,P.WA-1-SX); er[g][v+1]=SYy+y<0||SX+x<0?0:S[(ptrdiff_t)y*P.WA+x]; } else { const int x=(g-nb)*N-1,y=min(v,P.HA-1-SYy); ec[g-nb][v+1]=SX+x<0||SYy+y<0?0:S[(ptrdiff_t)y*P.WA+x]; } } };
    const bool ED=true; const bool anyI=IO!=0; if(ED&&anyI){ edges(); SYNC; }
    for(int i=t;i<nb*nb;i+=T){ bc[i]=1e30f; bd[i]=0; if(!anyI) continue; int bx=i%nb,by=i/nb,sum=0,n=0; if(SYy+by){ for(int k=0;k<N;k++) sum+=ED?er[by][bx*N+k+1]:S[(ptrdiff_t)(by*N-1)*P.WA+bx*N+k]; n+=N; } if(SX+bx){ for(int k=0;k<N;k++) sum+=ED?ec[bx][by*N+k+1]:S[(ptrdiff_t)(by*N+k)*P.WA+bx*N-1]; n+=N; } dcs[i]=n?(sum+n/2)/n:128; }
    SYNC;
    __shared__ u8 am[nb*nb]; __shared__ u8 sel[4][nb*nb]; const int M=min(min(P.rounds,nc),4);
    for(int i=t;i<22*nb*nb;i+=T) sad[i/(nb*nb)][i%(nb*nb)]=0;
    auto imode=[&](int c,int b,int&dl)->int{ dl=0; if(c<nc1) return IM[c-ninter]; dl=ADL[c-nc1]; return am[b]; };
    auto predAt=[&](int c,int k)->int{ int x=k&63,y=k>>6,bx=x/N,by=y/N,b=by*nb+bx,X=SX+x,Y=SYy+y,p;
            if(IO&&c>=ninter){ int ux=bx*N,uy=by*N; bool ha=SYy+uy>0,hl=SX+ux>0; int ab,lf,abN,lfN,tl; auto A=[&](int i)->int{ return ED?er[by][i+1]:S[(ptrdiff_t)(uy-1)*P.WA+i]; }; auto L=[&](int i)->int{ return ED?ec[bx][uy+i+1]:S[(ptrdiff_t)(uy+i)*P.WA+ux-1]; }; // above (by column in the superblock), left (by row in the block)
                ab=ha?A(x):hl?L(0):127; abN=ha?A(ux+N-1):ab; lf=hl?L(y-uy):ha?A(ux):129; lfN=hl?L(N-1):lf; tl=ha&&hl?A(ux-1):ha?A(ux):hl?L(0):128;
                int dl,md=imode(c,b,dl); if(IO==2&&md&&md<9){ int X8=(SX+ux)>>3,Y8=(SYy+uy)>>3,n8=N>>3,mx=P.W8*8-1-SX,my=P.H8*8-1-SYy; bool tr=avTR(P,X8,Y8,n8),bl=avBL(P,X8,Y8,n8);
                    auto fa=[&](int i)->int{ return i<0?tl:!ha?ab:A(min(ux+(i<N||tr?i:N-1),mx)); }; auto fl=[&](int i)->int{ return i<0?tl:!hl?lf:L(min(uy+(i<N||bl?i:N-1),my)-uy); };
                    return dirPred(ANG[md]+3*dl,N,x-ux,y-uy,fa,fl); }
                return IO==1?ipred3(md,N,x-ux,y-uy,ab,lf,abN,lfN,tl,dcs[b]):ipred(md,N,x-ux,y-uy,ab,lf,abN,lfN,tl,dcs[b]); }
            int f=fidx(P,s,(SX+bx*N)>>3,(SYy+by*N)>>3); size_t PS=P.planeSz; p=0;
            if(c!=1){ MV v=P.mvA[0][f]; p=P.refY[0][(ptrdiff_t)(PS*(((v.y&7)>>1)*4+((v.x&7)>>1)))+(ptrdiff_t)(Y+(v.y>>3))*P.SY+X+(v.x>>3)]; }
            if(c!=0){ MV v=P.mvA[1][f]; int q=P.refY[1][(ptrdiff_t)(PS*(((v.y&7)>>1)*4+((v.x&7)>>1)))+(ptrdiff_t)(Y+(v.y>>3))*P.SY+X+(v.x>>3)]; p=c==2?(p+q+1)>>1:q; }
            return p; };
    auto seg=[&](int c,int sg,int*o){ // source minus prediction for an 8-pixel run; sg = row*8 + col/8
            int y=sg>>3,x=(sg&7)*8,b=(y/N)*nb+x/N; const u8*s0=S+(size_t)y*P.WA+x; u32 a0=((const u32*)s0)[0],a1=((const u32*)s0)[1],p0,p1;
            if(IO&&c>=ninter){
                #pragma unroll
                for(int i=0;i<8;i++) o[i]=(int)((i<4?a0>>(8*i):a1>>(8*i-32))&255)-predAt(c,y*64+x+i);
                return; }
            int f=fidx(P,s,(SX+(x/N)*N)>>3,(SYy+(y/N)*N)>>3); auto rd=[&](int r,u32&u,u32&v){ MV m=P.mvA[r][f]; const u8*q=P.refY[r]+(ptrdiff_t)((size_t)P.planeSz*(((m.y&7)>>1)*4+((m.x&7)>>1)))+(ptrdiff_t)(SYy+y+(m.y>>3))*P.SY+SX+x+(m.x>>3); rd8(q,u,v); };
            if(c!=1) rd(0,p0,p1); if(c){ u32 q0,q1; rd(1,q0,q1); if(c==1){ p0=q0; p1=q1; } else { p0=(p0|q0)-(((p0^q0)>>1)&0x7f7f7f7f); p1=(p1|q1)-(((p1^q1)>>1)&0x7f7f7f7f); } }
            #pragma unroll
            for(int i=0;i<4;i++){ o[i]=(int)((a0>>(8*i))&255)-(int)((p0>>(8*i))&255); o[i+4]=(int)((a1>>(8*i))&255)-(int)((p1>>(8*i))&255); } };
    auto mbits=[&](int c,int i)->float{ if(IO&&c>=ninter){ int dl,md=imode(c,i,dl); return R->ymode[s][md]+R->uvdc[s][md]+(md&&md<9?R->angle[md-1][dl+3]:0.f)+(P.intraOnly?0.f:R->intra); } int X=(SX>>3)+((i%nb)<<s),Y=(SYy>>3)+((i/nb)<<s),f=fidx(P,s,X,Y),gw=P.WA/8>>s; float mb=0;
            for(int r=0;r<2;r++) if(c==2||c==r){ MV*F=P.mvA[r]; MV v=F[f]; bool xl=X>0,yt=Y>0; MV l=xl?F[f-1]:mk(0,0),u=yt?F[f-gw]:l; if(!xl) l=u; if((v.x==l.x&&v.y==l.y)||(v.x==u.x&&v.y==u.y)) mb+=1.5f; else mb+=4.f+0.8f*min(mvlen((v.x-l.x)>>1)+mvlen((v.y-l.y)>>1),mvlen((v.x-u.x)>>1)+mvlen((v.y-u.y)>>1)); }
            return mb+(c==2?1.f:1.5f); };
    SYNC;
    auto satd=[&](int from,int to){ _Pragma("unroll 1") for(int c=from;c<to;c++){ for(int k=t;k<512;k+=T){ int o[8]; seg(c,k,o); had8(o);
            #pragma unroll
            for(int i=0;i<8;i++) ((short*)buf)[k*8+i]=(short)o[i]; }
        SYNC; satdCols((short*)buf,1,t,T,[&](int m,int cl,int v){ int x=(cl&7)*8,y=(cl>>3)*8; atomicAdd(&sad[c][(y/N)*nb+x/N],v); });
        SYNC; } };
    for(int k=t;k<64*ninter;k+=T){ const int c=k>>6,x=(k&7)*8,y=(k>>3&7)*8,f=fidx(P,s,(SX+(x/N)*N)>>3,(SYy+(y/N)*N)>>3); u32 a[16],p[16]; cellSrc(P,SX+x,SYy+y,a); cellRef(P,c==1,P.mvA[c==1][f],SX+x,SYy+y,p); if(c==2){ u32 q[16]; cellRef(P,1,P.mvA[1][f],SX+x,SYy+y,q); avg8(p,q); } atomicAdd(&sad[c][(y/N)*nb+x/N],satdCell(a,p)); }
    if(IO){ SYNC;
        _Pragma("unroll 1") for(int ph=0;ph<(IO==2?2:1);ph++){ // one copy of the scoring code for both rounds
            if(ph){ for(int i=t;i<nb*nb;i+=T){ int bk=1<<30,bm=1; for(int c=ninter;c<nc1;c++){ int m=IM[c-ninter]; if(m&&m<9&&sad[c][i]<bk){ bk=sad[c][i]; bm=m; } } am[i]=(u8)bm; } SYNC; }
            satd(ph?nc1:ninter,ph?nc:nc1); } }
    SYNC;
    for(int i=t;i<nb*nb;i+=T){ int k[6],w[6]; for(int a=0;a<6;a++){ k[a]=1<<30; w[a]=0; } for(int c=0;c<nc;c++){ int v=sad[c][i]+(int)(P.lamSad*mbits(c,i)); int id=c; bool ins=false;
        #pragma unroll
        for(int a=0;a<6;a++) if(ins||v<k[a]){ ins=true; const int x=k[a],y=w[a]; k[a]=v; w[a]=id; v=x; id=y; } } for(int a=0;a<4;a++) sel[a][i]=(u8)w[a]; }
    SYNC;
    _Pragma("unroll 1") for(int rd=0;rd<M;rd++){ if(ED&&rd&&anyI){ edges(); SYNC; } // the cost tables have overwritten them
        for(int k=t;k<512;k+=T){ int b=((k>>3)/N)*nb+(k&7)*8/N,o[8]; seg(sel[rd][b],k,o);
            #pragma unroll
            for(int i=0;i<8;i++) buf[(k>>3)*BP+(k&7)*8+i]=(BT)(o[i]*SC); }
        SYNC; rdSB<N,N>(P,buf,RM);
        for(int i=t;i<nb*nb;i+=T){ int c=sel[rd][i]; bool isI=c>=ninter; int dl=0,mode=isI?imode(c,i,dl):0; float J=RM.Jr[i]+P.lam*mbits(c,i);
            if(J<bc[i]){ bc[i]=J; bd[i]=(isI?REF_INTRA:c)|(mode<<4)|((dl+3)<<8)|(RM.zr[i]<<12); } }
        SYNC;
    }
    for(int i=t;i<nb*nb;i+=T){ int X=(SX>>3)+((i%nb)<<s),Y=(SYy>>3)+((i/nb)<<s),g=(Y>>s)*(P.WA/8>>s)+(X>>s),f=fidx(P,s,X,Y); Blk B; B.ref=bd[i]&3; B.ymode=(bd[i]>>4)&15; B.ang=((bd[i]>>8)&15)-3; B.uvmode=0; B.txt=0; B.cflU=B.cflV=0; B.skip=bd[i]>>12; B.sw=B.sh=s; B.eob[0]=B.eob[1]=B.eob[2]=0; B.mv0=B.mv1=mk(0,0);
        if(!P.intraOnly){ B.mv0=P.mvA[0][f]; if(P.nref==2) B.mv1=P.mvA[1][f]; }
        P.cost[s][g]=bc[i]; P.dec[s][g]=B; }
}
extern "C" __global__ void k_dec8(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<8,2>(P);}
extern "C" __global__ void k_dec8s(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<8,1>(P);}
extern "C" __global__ void k_dec8n(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<8,0>(P);}
extern "C" __global__ void k_dec16(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<16,2>(P);}
extern "C" __global__ void k_dec16s(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<16,1>(P);}
extern "C" __global__ void k_dec16n(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<16,0>(P);}
extern "C" __global__ void k_dec32(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<32,2>(P);}
extern "C" __global__ void k_dec32s(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<32,1>(P);}
extern "C" __global__ void k_dec32n(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<32,0>(P);}
extern "C" __global__ void __launch_bounds__(256,3) k_dec64(FP P){sbq(P,blockIdx.x);decide<64,2>(P);}
extern "C" __global__ void __launch_bounds__(256,3) k_dec64s(FP P){sbq(P,blockIdx.x);decide<64,1>(P);}
extern "C" __global__ void __launch_bounds__(256,3) k_dec64n(FP P){sbq(P,blockIdx.x);decide<64,0>(P);}

// ---------- rectangular inter blocks: motion taken from the enclosing square and the two squares inside ----------
__constant__ unsigned char RO[6]={0,32,64,72,80,82}; // first entry of each shape in costR/decR: 16x8 8x16 32x16 16x32 64x32 32x64
template<int W,int H> DI void decideR(const FP&P,int shp){ const int SC=Fxs<(W>H?W:H)>::v,BP=CT<(W>H?W:H)>::BP; typedef typename CT<(W>H?W:H)>::t BT;
    const int nbx=64/W,nb=nbx*(64/H),S0=LG<(W>H?W:H)>::v-3,hc=(W<H?W:H)/8; int t=threadIdx.x,T=blockDim.x,sb=blockIdx.x,SX=(sb%P.sbW)*64,SYy=(sb/P.sbW)*64; const u8*S=P.src8+(size_t)SYy*P.WA+SX; const Rates*R=P.rates;
    __shared__ BT buf[64*BP]; __shared__ RdMem<nb,LG<(W<32?W:32)>::v+LG<(H<32?H:32)>::v+1> RM; __shared__ MV cm[6][nb]; __shared__ int sad[7][nb]; __shared__ u8 b0[2][nb],sel[2][nb]; __shared__ float bc[nb]; __shared__ u8 bd[nb];
    for(int i=t;i<nb;i+=T){ bc[i]=1e30f; bd[i]=0; int X=(SX+(i%nbx)*W)>>3,Y=(SYy+(i/nbx)*H)>>3; for(int r=0;r<P.nref;r++){ MV p=P.mvA[r][fidx(P,S0,X,Y)]; cm[r*3][i]=p; for(int k=0;k<2;k++){ MV v=P.mvA[r][fidx(P,S0-1,X+(W>H?k*hc:0),Y+(W>H?0:k*hc))]; if(!mvok(P,X*8,Y*8,W>H?W:H,v.x,v.y)) v=p; cm[r*3+1+k][i]=v; } } }
    for(int i=t;i<7*nb;i+=T) sad[i/nb][i%nb]=0;
    SYNC;
    auto mvb=[&](int r,int i,MV v)->float{ int X=(SX+(i%nbx)*W)>>3,Y=(SYy+(i/nbx)*H)>>3,gw=P.WA/8>>S0,x=X>>S0,y=Y>>S0; MV*F=P.mvA[r]+P.fofs[S0]+y*gw+x; MV l=x?F[-1]:mk(0,0),u=y?F[-gw]:l; if(!x) l=u; if((v.x==l.x&&v.y==l.y)||(v.x==u.x&&v.y==u.y)||(v.x==F[0].x&&v.y==F[0].y&&((W>H?Y:X)&hc))) return 1.5f; return 4.f+0.8f*min(mvlen((v.x-l.x)>>1)+mvlen((v.y-l.y)>>1),mvlen((v.x-u.x)>>1)+mvlen((v.y-u.y)>>1)); };
    auto seg=[&](int c,int sg,int*o){ int y=sg>>3,x=(sg&7)*8,b=(y/H)*nbx+x/W; const u8*s0=S+(size_t)y*P.WA+x; u32 a0=((const u32*)s0)[0],a1=((const u32*)s0)[1],p0,p1;
        auto rd=[&](int k,u32&u,u32&v){ MV m=cm[k][b]; const u8*q=P.refY[k/3]+(ptrdiff_t)((size_t)P.planeSz*(((m.y&7)>>1)*4+((m.x&7)>>1)))+(ptrdiff_t)(SYy+y+(m.y>>3))*P.SY+SX+x+(m.x>>3); rd8(q,u,v); };
        if(c<6) rd(c,p0,p1); else { u32 q0,q1; rd(b0[0][b],p0,p1); rd(b0[1][b],q0,q1); p0=(p0|q0)-(((p0^q0)>>1)&0x7f7f7f7f); p1=(p1|q1)-(((p1^q1)>>1)&0x7f7f7f7f); }
        #pragma unroll
        for(int i=0;i<4;i++){ o[i]=(int)((a0>>(8*i))&255)-(int)((p0>>(8*i))&255); o[i+4]=(int)((a1>>(8*i))&255)-(int)((p1>>(8*i))&255); } };
    auto satd=[&](int from,int to){ _Pragma("unroll 1") for(int c=from;c<to;c++){ for(int k=t;k<512;k+=T){ int o[8]; seg(c,k,o); had8(o); // row by row: measured faster here than whole cells in registers
            #pragma unroll
            for(int i=0;i<8;i++) ((short*)buf)[k*8+i]=(short)o[i]; }
        SYNC; satdCols((short*)buf,1,t,T,[&](int m,int cl,int v){ int x=(cl&7)*8,y=(cl>>3)*8; atomicAdd(&sad[c][(y/H)*nbx+x/W],v); });
        SYNC; } };
    _Pragma("unroll 1") for(int ph=0;ph<P.nref;ph++){ satd(ph?6:0,ph?7:3*P.nref); if(ph) break; // one copy of the scoring code for single and averaged prediction
    for(int i=t;i<nb;i+=T) for(int r=0;r<P.nref;r++){ int bk=1<<30,bi=0; for(int k=0;k<3;k++){ int v=sad[r*3+k][i]+(int)(P.lamSad*mvb(r,i,cm[r*3+k][i])); if(v<bk){ bk=v; bi=k; } } b0[r][i]=(u8)(r*3+bi); }
    SYNC; }
    auto mb=[&](int c,int i)->float{ return c<6?1.5f+mvb(c/3,i,cm[c][i]):1.f+mvb(0,i,cm[b0[0][i]][i])+mvb(1,i,cm[b0[1][i]][i]); };
    const int M=P.nref==2?P.rect:1;
    for(int i=t;i<nb;i+=T){ int k0=1<<30,k1=1<<30,w0=b0[0][i],w1=w0; for(int j=0;j<(P.nref==2?3:1);j++){ int c=j<2?b0[j][i]:6; int v=sad[c][i]+(int)(P.lamSad*mb(c,i)); if(v<k0){ k1=k0; w1=w0; k0=v; w0=c; } else if(v<k1){ k1=v; w1=c; } } sel[0][i]=(u8)w0; sel[1][i]=(u8)w1; }
    SYNC;
    _Pragma("unroll 1") for(int rd=0;rd<min(M,2);rd++){ // unroll 1: one copy of this large body, for the instruction cache
        for(int k=t;k<512;k+=T){ int b=((k>>3)/H)*nbx+(k&7)*8/W,o[8]; seg(sel[rd][b],k,o);
            #pragma unroll
            for(int i=0;i<8;i++) buf[(k>>3)*BP+(k&7)*8+i]=(BT)(o[i]*SC); }
        SYNC; rdSB<W,H>(P,buf,RM);
        for(int i=t;i<nb;i+=T){ int c=sel[rd][i]; float J=RM.Jr[i]+P.lam*mb(c,i); if(J<bc[i]){ bc[i]=J; bd[i]=(u8)(c|(RM.zr[i]<<4)); } }
        SYNC; }
    for(int i=t;i<nb;i+=T){ int c=bd[i]&15,g=sb*84+RO[shp]+i; Blk B; B.ref=c==6?REF_BI:c/3; B.ymode=B.uvmode=0; B.txt=0; B.cflU=B.cflV=0; B.skip=bd[i]>>4; B.ang=0; B.sw=LG<W>::v-3; B.sh=LG<H>::v-3; B.eob[0]=B.eob[1]=B.eob[2]=0; B.mv0=c==6?cm[b0[0][i]][i]:c<3?cm[c][i]:mk(0,0); B.mv1=c==6?cm[b0[1][i]][i]:c>=3?cm[c][i]:mk(0,0); P.costR[g]=bc[i]; P.decR[g]=B; }
}
extern "C" __global__ void k_decr0(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decideR<16,8>(P,0);}
extern "C" __global__ void k_decr1(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decideR<8,16>(P,1);}
extern "C" __global__ void k_decr2(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decideR<32,16>(P,2);}
extern "C" __global__ void k_decr3(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decideR<16,32>(P,3);}
extern "C" __global__ void k_decr4(FP P){sbq(P,blockIdx.x);decideR<64,32>(P,4);}
extern "C" __global__ void k_decr5(FP P){sbq(P,blockIdx.x);decideR<32,64>(P,5);}

// After 64x64 alone: a superblock whose 64x64 prediction leaves nothing to code needs no smaller sizes at all.
extern "C" __global__ void k_gate64(FP P){
    int sb=blockIdx.x,t=threadIdx.x; sbq(P,sb); int SX=(sb%P.sbW)*8,SYy=(sb/P.sbW)*8,gw=P.WA/8,g3=(SYy>>3)*(gw>>3)+(SX>>3); bool in=SX+8<=P.W8&&SYy+8<=P.H8; bool stop=in&&P.dec[3][g3].skip&&P.dec[3][g3].ref!=REF_INTRA&&P.cost[3][g3]<P.gt64*4096*P.qac*P.qac; if(!t) P.act[sb]=!stop;
    if(stop&&t<4){ int X=SX+(t&1)*4,Y=SYy+(t>>1)*4; P.cost[2][(Y>>2)*(gw>>2)+(X>>2)]=1e30f; for(int r=0;r<P.nref;r++) P.mvA[r][fidx(P,2,X,Y)]=P.mvA[r][fidx(P,3,X,Y)]; }
}
// After 16x16: where four 16x16 blocks are nowhere close to beating their 32x32 block, 8x8 is not tried.
extern "C" __global__ void k_szmap(FP P,u8*o){ // block sizes present in each superblock
    int sb=blockIdx.x,t=threadIdx.x,x=(sb%P.sbW)*8+(t&7),y=(sb/P.sbW)*8+(t>>3); __shared__ u32 m[1]; if(!t) m[0]=0; SYNC; if(x<P.W8&&y<P.H8) atomicOr(&m[0],1u<<P.blk[y*P.W8+x].sw); SYNC; if(!t) o[sb]=(u8)m[0]; }
extern "C" __global__ void k_gate8(FP P,int*a8){
    int sb=blockIdx.x,t=threadIdx.x; if(!P.act[sb]){ if(!t) a8[sb]=0; return; } sbq(P,sb); int SX=(sb%P.sbW)*8,SYy=(sb/P.sbW)*8,gw=P.WA/8; bool act=!(SX+8<=P.W8&&SYy+8<=P.H8); const bool none=!act&&P.szm[0]&&!((P.szm[0][sb]|P.szm[1][sb])&1);
    for(int q=0;q<4;q++){ int X=SX+(q&1)*4,Y=SYy+(q>>1)*4; float u=P.lam*P.rates->part[2][3]; for(int i=0;i<4;i++) u+=P.cost[1][((Y>>1)+(i>>1))*(gw>>1)+(X>>1)+(i&1)]+P.lam*P.rates->part[1][0]; act|=u<(P.cost[2][(Y>>2)*(gw>>2)+(X>>2)]+P.lam*P.rates->part[2][0])*P.g8; }
    if(none) act=false; if(!t) a8[sb]=act; if(act) return; int x=SX+(t&7),y=SYy+(t>>3); P.cost[0][y*gw+x]=1e30f; for(int r=0;r<P.nref;r++) P.mvA[r][fidx(P,0,x,y)]=P.mvA[r][fidx(P,1,x,y)];
}
extern "C" __global__ void k_gate(FP P){ // after 64x64 and 32x32: mark superblocks where smaller blocks might still win
    int sb=blockIdx.x,t=threadIdx.x; sbq(P,sb); int SX=(sb%P.sbW)*8,SYy=(sb/P.sbW)*8,gw=P.WA/8; float*c2=P.cost[2]; int g2=(SYy>>2)*(gw>>2)+(SX>>2),g3=(SYy>>3)*(gw>>3)+(SX>>3); bool in=SX+6<P.W8&&SYy+6<P.H8; float e=0,sum=P.lam*P.rates->part[3][3]; bool z=true;
    for(int i=0;i<4;i++){ int g=g2+(i>>1)*(gw>>2)+(i&1); sum+=c2[g]+P.lam*P.rates->part[2][0]; e=max(e,c2[g]); z=z&&P.dec[2][g].skip; } float J64=P.cost[3][g3]+P.lam*P.rates->part[3][0];
    bool act=!in||!((z&&e<P.gt*1024*P.qac*P.qac)||J64<=sum*P.gk||(P.szm[0]&&!((P.szm[0][sb]|P.szm[1][sb])&3))); if(!t) P.act[sb]=act; if(act) return;
    int x=SX+(t&7),y=SYy+(t>>3); P.cost[0][y*gw+x]=1e30f; if(t<16) P.cost[1][((SYy>>1)+(t>>2))*(gw>>1)+(SX>>1)+(t&3)]=1e30f; for(int i=t;i<80;i+=64) P.costR[sb*84+i]=1e30f;
    for(int r=0;r<P.nref;r++){ P.mvA[r][fidx(P,0,x,y)]=P.mvA[r][fidx(P,2,x,y)]; if(t<16){ int X=SX+(t&3)*2,Y=SYy+(t>>2)*2; P.mvA[r][fidx(P,1,X,Y)]=P.mvA[r][fidx(P,2,X,Y)]; } }
}
extern "C" __global__ void k_part(FP P){ // bottom-up partition decision
    int sb=blockIdx.x*blockDim.x+threadIdx.x; if(sb>=P.sbW*P.sbH) return; sbq(P,sb); int SX=(sb%P.sbW)*8,SYy=(sb/P.sbW)*8; float J[64]; u8 sz[64]; const Rates*R=P.rates; auto CO=[&](int i)->float*{ return P.plan?P.pc[i]:P.cost[i]; }; // sz: 0-3 square, 4+ rectangular shape
    for(int i=0;i<64;i++){ int x=SX+(i&7),y=SYy+(i>>3); J[i]=x<P.W8&&y<P.H8?CO(0)[y*(P.WA/8)+x]+P.lam*R->part[0][0]:0; sz[i]=0; }
    for(int s=1;s<4;s++){ int n=1<<s,h=n/2; for(int y=0;y<8;y+=n)for(int x=0;x<8;x+=n){ int X=SX+x,Y=SYy+y; float best=J[y*8+x]+J[y*8+x+h]+J[(y+h)*8+x]+J[(y+h)*8+x+h]; int code=-1;
        if(X+h<P.W8&&Y+h<P.H8){ best+=P.lam*R->part[s][3]; float w=CO(s)[(Y>>s)*(P.WA/8>>s)+(X>>s)]+P.lam*R->part[s][0]; if(w<=best){ best=w; code=s; }
            if(P.rect&&!P.intraOnly&&!P.plan) for(int v=0;v<2;v++){ int sh=(s-1)*2+v,i0=v?(y>>s)*(16>>s)+x/h:(y/h)*(8>>s)+(x>>s),i1=v?i0+1:i0+(8>>s); const float*c=P.costR+sb*84+RO[sh]; float w=c[i0]+c[i1]+P.lam*R->part[s][1+v]; if(w<best){ best=w; code=4+sh; } } }
        J[y*8+x]=best; if(code>=0) for(int j=0;j<n;j++)for(int i=0;i<n;i++) sz[(y+j)*8+x+i]=code; } }
    if(P.plan){ int m=0; for(int i=0;i<64;i++) if(SX+(i&7)<P.W8&&SYy+(i>>3)<P.H8) m|=1<<sz[i]; P.pm[sb]=(u8)m; }
    for(int i=0;i<64;i++){ int lx=i&7,ly=i>>3,x=SX+lx,y=SYy+ly; if(x>=P.W8||y>=P.H8) continue; int c=sz[i]; if(c<4) P.blk[y*P.W8+x]=P.dec[c][(y>>c)*(P.WA/8>>c)+(x>>c)]; else { int sh=c-4,s=sh/2+1,v=sh&1; P.blk[y*P.W8+x]=P.decR[sb*84+RO[sh]+(v?(ly>>s)*(16>>s)+(lx>>(s-1)):(ly>>(s-1))*(8>>s)+(lx>>s))]; } }
}

// ---------- final reconstruction of one block ----------
DI int interp(const u8*R,int st,int x,int y,int fx,int fy,bool small,int sh2){
    const short*hx=small?F4[fx]:F8[fx],*hy=small?F4[fy]:F8[fy]; int t=0;
    for(int j=0;j<8;j++){ if(!hy[j]) continue; const u8*p=R+(ptrdiff_t)(y+j-3)*st+x-3; int h=0; for(int i=0;i<8;i++) h+=hx[i]*p[i]; t+=hy[j]*((h+4)>>3); }
    return (t+(1<<(sh2-1)))>>sh2; }
#if BD==8
#define PXI(i) (int)((a>>(8*(i)))&255)
#else
#define PXI(i) (int)q[i]
#endif
DI int interp4(const PX*R,int st,int x,int y,int fx,int fy){ // 4-tap blocks: same result as interp(small)
    int t=0;
    #pragma unroll
    for(int j=2;j<6;j++){ const PX*q=R+(ptrdiff_t)(y+j-3)*st+x-1;
#if BD==8
        u32 a=ld4(q);
#endif
        int h=0;
        #pragma unroll
        for(int i=0;i<4;i++) h+=F4[fx][i+2]*PXI(i);
        t+=F4[fy][j]*((h+4)>>3); }
    return (t+1024)>>11; }
DI float total(float*p,int t,int T){ if(t<T/8){ float a=0; _Pragma("unroll 1") for(int i=0;i<8;i++) a+=p[t+i*(T/8)]; p[t]=a; } SYNC; float a=0; if(!t) _Pragma("unroll 1") for(int i=0;i<T/8;i++) a+=p[i]; return a; } // sum of one value per thread, valid in thread 0
// Same with the matrices copied to shared memory by loadTxm, stored by input so that neighbouring outputs lie on different banks.
template<int N> DI float f1s(const float*p,int st,int a,int k,const float*m){ if(a==3) return p[k*st]; float s=0; p+=a==2?(N-1)*st:0; const int d=a==2?-st:st; if(a) m+=N*N;
    #pragma unroll
    for(int n=0;n<N;n++) s+=m[n*N+k]*p[n*d];
    return s; }
template<int N> DI void loadTxm(float*m,int t,int T){ for(int i=t;i<2*N*N;i+=T){ const int a=i/(N*N),j=i%(N*N); m[i]=txm<N>(a,(j%N)*N+j/N); } }
template<int W,int H> DI int pickTx(const FP&P,const float*buf,u8*lv,float*sc,float*part,int*sE,bool intra,int ymode){ // full rate-distortion cost of each transform type on the luma residual
    typedef TX<W,H> X; const int TT=X::T,TY=X::lw<X::lh?X::lw:X::lh,n2=W*H; int t=threadIdx.x,T=blockDim.x; const Rates*R=P.rates; float*cf=sc+3*n2; const float q1=P.qac,iq1=1/q1,iq0=1/P.qdc; __shared__ float bj[1]; float lam=P.lam; float*mW=sc+4*n2,*mH=W==H?mW:mW+2*W*W; loadTxm<W>(mW,t,T); if(W!=H) loadTxm<H>(mH,t,T); SYNC; const int NC=intra?5:10;
    for(int i=t;i<3*n2;i+=T){ int k=i%n2; sc[i]=f1s<W>(buf+(k/W)*(W+1),1,i/n2,k%W,mW); } if(!t){ sE[0]=0; sE[1]=0; bj[0]=1e30f; }
    SYNC;
    for(int c=0;c<NC;c++){ const int ty=intra&&c==4?9:c,v=TYV[ty],h=TYH[ty]; int me=0;
        _Pragma("unroll 1") for(int k=t;k<n2;k+=T){ float x=ty==9?buf[k/W*(W+1)+k%W]:f1s<H>(sc+h*n2+k%W,W,v,k/W,mH); cf[k]=x; int L=min((int)(fabsf(x)*(k?iq1:iq0)+0.5f),127); lv[k]=(u8)L; if(L) me=max(me,1+iscanR<W,H>(k/W,k%W)); }
        if(me) atomicMax(&sE[0],me); SYNC;
        int eob=sE[0]; float J=0; _Pragma("unroll 1") for(int k=t;k<n2;k+=T){ float a=fabsf(cf[k]); int si=iscanR<W,H>(k/W,k%W); if(si>=eob){ J+=a*a; continue; } float q=k?q1:P.qdc; int L=lv[k]; CB cb=cbase<W,H,X::SH>(R,lv,W,TT,0,k/W,k%W,si,eob); float b=cbits(cb,L),e=a-L*q,j=e*e+lam*b; if(L&&!cb.last){ float b1=cbits(cb,L-1),e1=a-(L-1)*q; j=min(j,e1*e1+lam*b1); } J+=j; }
        part[t]=J; SYNC;
        { float a=total(part,t,T); if(!t){ a+=lam*(eob?eobBits(R,X::ms,0,eob)+R->skip[TT][0]+(intra?R->txI[TY][ymode][ty]:R->txP[TY][ty]):R->skip[TT][1]); if(a<bj[0]){ bj[0]=a; sE[1]=ty; } sE[0]=0; } }
        SYNC; if(!c&&!eob) break; }
    int b=sE[1]; SYNC; return b;
}
template<int W,int H,bool ok> struct Pick{ DI static int run(const FP&P,const float*b,u8*lv,float*sc,float*pa,int*sE,bool in,int m){ return 0; } };
template<int W,int H> struct Pick<W,H,true>{ DI static int run(const FP&P,const float*b,u8*lv,float*sc,float*pa,int*sE,bool in,int m){ return pickTx<W,H>(P,b,lv,sc,pa,sE,in,m); } };
// PAIR: two planes side by side, each half of the group has its own arrays (sE: own, oE: the other plane's results); `on`: this plane needs coding.
// Every barrier is then reached by both halves, whatever each plane needs. The final end-of-block position is left in sE[0].
template<int W,int H,bool IN,bool PAIR> __device__ int codeTx( /* inter blocks: the prediction is already in rec */ const FP&P,int ty,float*sc,float*buf,u8*lv,short*ib,int*sE,float*part,const short*pred,short*q,PX*rec,int rst,int pt,int t,int T,const int*oE,bool on){
    typedef TX<W,H> X; const int KW=X::KW,KH=X::KH,TT=X::T,K2=KW*KH; const Rates*R=P.rates; float lam=pt?P.lam*P.clam:P.lam;
    if(!t){ sE[0]=0; sE[1]=0; }
    if(!on) T=1<<20,t=1<<19; /* no work, only barriers */ const int tv=TYV[ty],th=TYH[ty]; if(W<=16&&H<=16&&ty){ if(ty!=9){ _Pragma("unroll 1") for(int k=t;k<W*H;k+=T) sc[k]=f1<W>(buf+(k/W)*(W+1),1,th,k%W); SYNC; _Pragma("unroll 1") for(int k=t;k<W*H;k+=T) buf[k/W*(W+1)+k%W]=f1<H>(sc+k%W,W,tv,k/W); } SYNC; }
    else {
    for(int y=t;y<H;y+=T){ float v[W];
        #pragma unroll
        for(int i=0;i<W;i++) v[i]=buf[y*(W+1)+i]; fdct<W>(v);
        #pragma unroll
        for(int i=0;i<W;i++) buf[y*(W+1)+i]=v[i]; }
    SYNC;
    for(int x=t;x<W;x+=T){ float v[H];
        #pragma unroll
        for(int i=0;i<H;i++) v[i]=buf[i*(W+1)+x]; fdct<H>(v);
        #pragma unroll
        for(int i=0;i<H;i++) buf[i*(W+1)+x]=v[i]; }
    SYNC;
    }
    int me=0; _Pragma("unroll 1") for(int k=t;k<K2;k+=T){ int c=k%KW,r=k/KW; float a=__fdividef(fabsf(buf[r*(W+1)+c]),k?P.qac:P.qdc); int L=min((int)(a+0.5f),127); lv[k]=(u8)L; if(L) me=max(me,1+iscanR<KW,KH>(r,c)); }
    if(me) atomicMax(&sE[0],me); SYNC;
    int eob=sE[0]; float G=0; me=0; float*gv=W>=64?(float*)ib:sc; /* free at this point */
    _Pragma("unroll 1") for(int k=t;k<K2;k+=T){ int c=k%KW,r=k/KW,si=iscanR<KW,KH>(r,c); short o=0; if(si<eob){ float co=buf[r*(W+1)+c],qq=k?P.qac:P.qdc,a=fabsf(co); int L=min((int)(__fdividef(a,qq)+0.5f),32000); CB cb=cbase<KW,KH,X::SH>(R,lv,KW,TT,pt,r,c,si,eob);
            float b0=cbits(cb,L),e=a-L*qq,J=e*e+lam*b0; if(L&&!cb.last){ float b1=cbits(cb,L-1),e1=a-(L-1)*qq,J1=e1*e1+lam*b1; if(J1<J){ J=J1; L--; } } G+=a*a-J; gv[k]=a*a-J;
            o=(short)(co<0?-L:L); if(L) me=max(me,si+1); } else gv[k]=0; q[k]=o; }
    if(P.trunc&&(eob>1||(PAIR&&oE[0]>1))){ const bool mt=eob>1; SYNC; if(mt) _Pragma("unroll 1") for(int k=t;k<K2;k+=T) buf[iscanR<KW,KH>(k/KW,k%KW)]=gv[k];
        SYNC; const int ch=(eob+min(T,K2)-1)/min(T,K2),nt=mt?(eob+ch-1)/ch:0; float su=0; /* nt: threads that have a piece of the scan */ if(mt&&t<nt){ _Pragma("unroll 1") for(int i=t*ch;i<min(eob,(t+1)*ch);i++) su+=buf[i]; part[t]=su; }
        SYNC; float pre=0,bv=-1e30f; int be=0; if(mt&&t<nt){ _Pragma("unroll 1") for(int i=0;i<t;i++) pre+=part[i]; _Pragma("unroll 1") for(int i=t*ch;i<min(eob,(t+1)*ch);i++){ pre+=buf[i]; float v=pre-lam*eobBits(R,X::ms,pt,i+1); if(v>bv){ bv=v; be=i+1; } } }
        SYNC; if(mt&&t<nt){ part[t]=bv; ib[t]=(short)be; }
        SYNC; if(mt&&t<8&&t<nt){ int b=t; _Pragma("unroll 1") for(int i=t+8;i<nt;i+=8) if(part[i]>part[b]) b=i; part[t]=part[b]; ib[t]=ib[b]; } // best of every 8th, then of those; equal: the earlier position
        SYNC; if(mt&&!t){ int b=0; _Pragma("unroll 1") for(int i=1;i<min(nt,8);i++) if(part[i]>part[b]||(part[i]==part[b]&&ib[i]<ib[b])) b=i; sE[0]=ib[b]; }
        SYNC; if(mt){ int cut=sE[0]; G=0; me=0; _Pragma("unroll 1") for(int k=t;k<K2;k+=T){ int si=iscanR<KW,KH>(k/KW,k%KW); if(si>=cut) q[k]=0; else { G+=buf[si]; if(q[k]) me=max(me,si+1); } } } SYNC; }
    if(on) part[t]=G; if(me) atomicMax(&sE[1],me); SYNC; { float a=total(part,t,T); if(!t) part[0]=a; } SYNC;
    eob=sE[1]; float g=part[0]-(eob?lam*(eobBits(R,X::ms,pt,eob)+R->skip[TT][0]-R->skip[TT][1]):0); if(g<=0||!on) eob=0;
    SYNC; if(PAIR){ if(!t||t==1<<19) sE[0]=eob; SYNC; if(!IN&&P.norec) return eob; if(!eob&&oE[0]){ if(IN&&on){ _Pragma("unroll 1") for(int k=t;k<W*H;k+=T) rec[(size_t)(k/W)*rst+k%W]=(PX)pred[k]; } SYNC; SYNC; return 0; } }
    if(!IN&&P.norec) return eob; // the coefficients are all that is needed
    if(!eob){ if(PAIR&&!on){ if(IN) SYNC; return 0; } if(IN){ _Pragma("unroll 1") for(int k=t;k<W*H;k+=T) rec[(size_t)(k/W)*rst+k%W]=(PX)pred[k]; SYNC; } return 0; }
    const int sh=X::sh,dsh=X::dsh;
    for(int y=t;y<KH;y+=T){ int in[W],o[W]; for(int c=0;c<W;c++){ int l=c<KW?q[y*KW+c]:0; int d=(abs(l)*((y|c)?P.iac:P.idc)&0xFFFFFF)>>dsh; d=iclamp(l<0?-d:d,-RCL-1,RCL); if(W!=H) d=iclamp((d*2896+2048)>>12,-RCL-1,RCL); in[c]=d; } I1<W>::run(th,in,o,RCL); for(int c=0;c<W;c++) ib[y*W+(th==2?W-1-c:c)]=(short)c16(sh?(o[c]+((1<<sh)>>1))>>sh:o[c]); }
    SYNC;
    for(int x=t;x<W;x+=T){ int in[H],o[H]; for(int y=0;y<H;y++) in[y]=y<KH?ib[y*W+x]:0; I1<H>::run(tv,in,o,32767); for(int y=0;y<H;y++) rec[(size_t)y*rst+x]=pxc((IN?(int)pred[y*W+x]:(int)rec[(size_t)y*rst+x])+(((tv==2?o[H-1-y]:o[y])+8)>>4)); }
    SYNC;
    return eob;
}
DI void waitCell(const FP&P,int x,int y,int&bad,int o=0){ int g=y*P.W8+x; if(P.blk[g].ref!=REF_INTRA) return; volatile int*d=P.done+g+o; int n=0; while(*d!=P.stamp) if(++n>20000000){ bad=1; return; } }
DI void markCells(const FP&P,int x,int y,int n,int o){ __threadfence(); SYNC; const int k=threadIdx.x; if(k<n*n&&y+k/n<P.H8&&x+k%n<P.W8) *(volatile int*)(P.done+o+(y+k/n)*P.W8+x+k%n)=P.stamp; }
template<int W,int H,bool IN=true> struct RecMem { int sC[4]; float buf[(W+1)*H],part[128],sc[W<=16&&H<=16?4*W*H+2*W*W+(W==H?0:2*H*H):W>=64?1:W*(H<32?H:32)]; int sE[4],tlv[1],dcv[2],aS[2]; short pred[IN?W*H:1]; __align__(4) short ib[W*(H<32?H:32)]; short ab[IN&&W==H?2*W:1],lf[IN&&W==H?2*W:1],ac[IN&&W==H?W*W/4:1]; u8 lv[(W<32?W:32)*(H<32?H:32)*(W*H>1024?2:1)]; }; // scratch of one block
// IN: intra or inter blocks, PK: search the transform type. Separate kernels keep each one small enough for the instruction cache.
template<int W,int H,bool IN,bool PK> DI void recon(const FP&P,int off,void*mem){ if(!IN&&P.blk[(P.list[off+blockIdx.x]>>16)*P.W8+(P.list[off+blockIdx.x]&0xffff)].skip==3) return; // finished by k_empty
    const int CW=W/2,CH=H/2,N=W,C=W/2,MX=(W>H?W:H)/8; int t=threadIdx.x,T=blockDim.x; u32 e=P.list[off+blockIdx.x]; int X8=e&0xffff,Y8=e>>16,X=X8*8,Y=Y8*8; Blk B=P.blk[Y8*P.W8+X8]; const bool intra=IN;
    RecMem<W,H,IN>&Q=*(RecMem<W,H,IN>*)mem; float*buf=Q.buf,*part=Q.part,*sc=Q.sc; short*pred=Q.pred,*ib=Q.ib,*ab=Q.ab,*lf=Q.lf,*ac=Q.ac; u8*lv=Q.lv; int*sE=Q.sE,*tlv=Q.tlv,*dcv=Q.dcv,*aS=Q.aS; int*sC=Q.sC;
    int sb=(Y8>>3)*P.sbW+(X8>>3),xo=X8&~(MX-1),yo=Y8&~(MX-1),z=zidx(xo,yo)+((xo!=X8||yo!=Y8)?MX*MX/2:0); size_t nsb=P.sbW*P.sbH; int eobs[3]={0,0,0},uvm=0,alU=0,alV=0,ty=0; int WA=P.WA; const bool typed=W<=16&&H<=16;
    if(!t){ aS[0]=0; sC[0]=sC[1]=sC[2]=sC[3]=0; }
    do { const int pl=0,MW=W,MH=H,st=WA,px=X,py=Y,maxY=P.H8*8-1; const PX*S=P.src[0]+(size_t)py*st+px; PX*D=P.rec[0]+(size_t)py*st+px; // luma
        if(intra){ bool ha=Y>0,hl=X>0; const int M=MW;
            int maxX=P.W8*8-1,n8=N/8; bool tr=avTR(P,X8,Y8,n8),bl=avBL(P,X8,Y8,n8),dir=B.ymode&&B.ymode<9;
            for(int i=t;i<(dir?2*M:M);i+=T){ int lx=min(i<M||tr?i:M-1,maxX-px),ly=min(i<M||bl?i:M-1,maxY-py); ab[i]=ha?D[lx-st]:hl?D[-1]:(128<<HS)-1; lf[i]=hl?D[(ptrdiff_t)ly*st-1]:ha?D[-st]:(128<<HS)+1; }
            if(!t) dcv[1]=0; if(!t) tlv[0]=ha&&hl?D[-st-1]:ha?D[-st]:hl?D[-1]:128<<HS;
            SYNC;
            if(t<8){ int q=0; _Pragma("unroll 1") for(int i=t;i<M;i+=8) q+=(ha?ab[i]:0)+(hl?lf[i]:0); atomicAdd(&dcv[1],q); } SYNC; if(!t){ const int n=(ha+hl)*M; dcv[0]=n?(dcv[1]+n/2)/n:128<<HS; }
            SYNC; int dc=dcv[0],tl=tlv[0];
            if(dir){ int an=ANG[B.ymode]+3*B.ang; auto fa=[&](int i)->int{ return i<0?tl:ab[i]; }; auto fl=[&](int i)->int{ return i<0?tl:lf[i]; }; _Pragma("unroll 1") for(int k=t;k<N*N;k+=T) pred[k]=(short)dirPred(an,N,k%N,k/N,fa,fl); }
            else for(int k=t;k<N*N;k+=T){ int x=k%N,y=k/N; pred[k]=(short)ipred(B.ymode,N,x,y,ab[x],lf[y],ab[N-1],lf[N-1],tl,dc); } }
        SYNC; if(B.skip&&P.zf&&!intra){ eobs[0]=0; break; } // decision already found luma empty
        auto prd=[&](int k)->int{ return IN?(int)pred[k]:(int)D[(size_t)(k/MW)*st+k%MW]; }; // k_mc left the inter prediction in the frame
        _Pragma("unroll 1") for(int k=t;k<MW*MH;k+=T) buf[k/MW*(MW+1)+k%MW]=(float)((int)S[(size_t)(k/MW)*st+k%MW]-prd(k));
        SYNC;
        short*qc=P.coef+(size_t)sb*4096+z*64;
        if(PK&&typed&&P.txs) ty=Pick<W,H,(PK&&W<=16&&H<=16)>::run(P,buf,lv,sc,part,sE,intra,B.ymode); eobs[0]=codeTx<W,H,IN,false>(P,ty,sc,buf,lv,ib,sE,part,pred,qc,D,st,0,t,T,sE,true); if(!eobs[0]) ty=0; } while(0);
    { // both chroma planes at once: U on the first half of the threads, V on the second; every array is split the same way
        if(intra&&W<=32){ // neighbours may start on this block's luma now; chroma needs only the chroma above and to the left
            markCells(P,X8,Y8,W/8,0); if(t<W/4){ int bad=0,o=P.W8*P.H8,k=t%(W/8); if(t<W/8){ if(X8&&Y8+k<P.H8) waitCell(P,X8-1,Y8+k,bad,o); } else if(Y8&&X8+k<P.W8) waitCell(P,X8+k,Y8-1,bad,o); if(bad) atomicAdd(P.done-1,1); } SYNC; __threadfence(); SYNC; }
        const int T2=T/2,v=t>=T2,u=t-v*T2,cs=CW*CH,st=WA/2,pb=v*64; const size_t po=(size_t)(Y/2)*st+X/2; const PX*S=P.src[1+v]+po; PX*D=P.rec[1+v]+po; float*cb=buf+v*(CW+1)*CH; short*cp=pred+(IN?v*cs:0); const int lvn=(CW<32?CW:32)*(CH<32?CH:32);
        if(intra){ const bool ha=Y>0,hl=X>0; const int maxX=P.W8*4-1,maxY=P.H8*4-1; short*a=ab+v*C,*l=lf+v*C;
            for(int i=u;i<C;i+=T2){ int lx=min(i,maxX-X/2),ly=min(i,maxY-Y/2); a[i]=ha?D[lx-st]:hl?D[-1]:(128<<HS)-1; l[i]=hl?D[(ptrdiff_t)ly*st-1]:ha?D[-st]:(128<<HS)+1; }
            SYNC;
            if(!u){ int q=0,n=0; if(ha){ _Pragma("unroll 1") for(int i=0;i<C;i++) q+=a[i]; n+=C; } if(hl){ _Pragma("unroll 1") for(int i=0;i<C;i++) q+=l[i]; n+=C; } dcv[v]=n?(q+n/2)/n:128<<HS; }
            SYNC; const int dc=dcv[v]; int al=0;
            if(N<=32){ { const PX*L=P.rec[0]+(size_t)Y*WA+X; int q=0; _Pragma("unroll 1") for(int k=t;k<C*C;k+=T){ int x=(k%C)*2,y=(k/C)*2; int w=(L[(size_t)y*WA+x]+L[(size_t)y*WA+x+1]+L[(size_t)(y+1)*WA+x]+L[(size_t)(y+1)*WA+x+1])*2; ac[k]=(short)w; q+=w; } atomicAdd(&aS[0],q); SYNC; int av=(aS[0]+C*C/2)/(C*C); _Pragma("unroll 1") for(int k=t;k<C*C;k+=T) ac[k]-=av; SYNC; }
                int n=0,d=0; _Pragma("unroll 1") for(int k=u;k<C*C;k+=T2){ int w=ac[k]>>HS; n+=w*((int)S[(size_t)(k/C)*st+k%C]-dc); d+=w*w; } atomicAdd(&sC[v*2],n); atomicAdd(&sC[v*2+1],d); SYNC;
                auto alpha=[&](int i)->int{ return sC[i*2+1]>0?iclamp((int)rintf((HS?16.f:64.f)*(float)sC[i*2]/(float)sC[i*2+1]),-16,16):0; }; alU=alpha(0); alV=alpha(1); al=v?alV:alU; }
            _Pragma("unroll 1") for(int k=u;k<C*C;k+=T2){ int p=dc; if(al){ int w=al*ac[k]; p=pxc(dc+(w<0?-((-w+32)>>6):(w+32)>>6)); } cp[k]=(short)p; } }
        auto prd=[&](int k)->int{ return IN?(int)cp[k]:(int)D[(size_t)(k/CW)*st+k%CW]; }; bool on=true; if(t<4) sE[t]=0; SYNC;
        if(P.zf&&!intra&&!eobs[0]){ int se=0,sm=0; _Pragma("unroll 1") for(int k=u;k<cs;k+=T2){ int d=(int)S[(size_t)(k/CW)*st+k%CW]-prd(k); se+=d*d; sm+=d; } atomicAdd(&sE[v*2],se); atomicAdd(&sE[v*2+1],sm); SYNC;
            auto need=[&](int i)->bool{ float z=sE[i*2],dc=sE[i*2+1]; return !(z<1.5f*P.qac*P.qac&&dc*dc<0.2f*P.qdc*P.qdc*cs); }; const bool nu=need(0),nv=need(1); on=v?nv:nu; SYNC; if(t<4) sE[t]=0; SYNC; if(!nu&&!nv){ eobs[1]=eobs[2]=0; goto done; } }
        if(on){ _Pragma("unroll 1") for(int k=u;k<cs;k+=T2) cb[k/CW*(CW+1)+k%CW]=(float)((int)S[(size_t)(k/CW)*st+k%CW]-prd(k)); }
        SYNC;
        codeTx<CW,CH,IN,true>(P,intra?0:ty,(W>=64?buf+2*(CW+1)*CH:sc)+v*cs,cb,lv+v*lvn,ib+v*cs,sE+v*2,part+pb,cp,P.coef+(v?nsb*5120:nsb*4096)+(size_t)sb*1024+z*16,D,st,1,u,T2,sE+(1-v)*2,on); eobs[1]=sE[0]; eobs[2]=sE[2]; SYNC; }
    done:;
    int skip=!(eobs[0]|eobs[1]|eobs[2]); if(alU|alV) uvm=13;
    _Pragma("unroll 1") for(int k=t;k<W*H/64;k+=T){ int x=X8+k%(W/8),y=Y8+k/(W/8); if(x<P.W8&&y<P.H8){ Blk*o=&P.blk[y*P.W8+x]; o->eob[0]=eobs[0]; o->eob[1]=eobs[1]; o->eob[2]=eobs[2]; o->skip=skip; o->txt=ty; o->uvmode=uvm; o->cflU=alU; o->cflV=alV; } }
}
// Leaf frames (never referenced): block sizes and motion from estimated coding cost instead of full pricing.
// mode 0: all four sizes with the vectors of the full-pel search -> P.pc, P.dec. mode 1: the blocks of the chosen partition with their refined vectors -> P.blk.
// Each of 256 threads measures one 8x8 cell for one block size: list 0, list 1 and their average.
DI void cellCost(const u32*a,const u32*p,float iq,float lq,float&J,float&Z){ int v[8][4]; // two 16-bit lanes per value: columns x and x+4
    #pragma unroll
    for(int y=0;y<8;y++){
        #pragma unroll
        for(int x=0;x<4;x++) v[y][x]=((int)(a[2*y]>>(8*x)&255)-(int)(p[2*y]>>(8*x)&255))+(((int)(a[2*y+1]>>(8*x)&255)-(int)(p[2*y+1]>>(8*x)&255))<<16); }
    #pragma unroll
    for(int h=1;h<8;h*=2)
        #pragma unroll
        for(int y=0;y<8;y++) if(!(y&h))
            #pragma unroll
            for(int x=0;x<4;x++){ const int b=v[y][x],c=v[y+h][x]; v[y][x]=b+c; v[y+h][x]=b-c; }
    float j=0,z=0;
    #pragma unroll
    for(int y=0;y<8;y++){ int*w=v[y];
        #pragma unroll
        for(int h=1;h<4;h*=2)
            #pragma unroll
            for(int x=0;x<4;x++) if(!(x&h)){ const int b=w[x],c=w[x+h]; w[x]=b+c; w[x+h]=b-c; }
        #pragma unroll
        for(int x=0;x<4;x++){ const int lo=(short)w[x],hi=(w[x]-lo)>>16;
            #pragma unroll
            for(int k=0;k<2;k++){ const float c=fabsf(__int_as_float((k?lo-hi:lo+hi)+0x4B400000)-12582912.f)*iq,e=c*c; z+=e; /* integer to float and log2 by bit tricks: the real ones are slow */ j+=c<0.6f?e:fminf(e,lq*(5.f+2.f*(__int2float_rn(__float_as_int(c*(1.f/0.6f)))*1.1920929e-7f-126.9427f))); } } }
    J=j; Z=z; }
DI int zx(int c){ return (c&1)|(c>>1&2)|(c>>2&4); } // column of cell c in Z order; row: zx(c>>1)
extern "C" __global__ void k_leaf(FP P,int mode){ // cells in Z order: a block of size s is 4^s consecutive cells. No array here may be indexed by a variable, or it ends up in slow stack memory.
    const int sb=blockIdx.x,t=threadIdx.x,T=blockDim.x,SX=(sb%P.sbW)*8,SYy=(sb/P.sbW)*8,gw=P.WA/8; const bool two=P.nref==2; sbq(P,sb); __shared__ float SJ[3][256],SZ[3][256];
    if(mode) for(int i=t;i<256;i+=T) for(int c=0;c<3;c++) SJ[c][i]=SZ[c][i]=0;
    SYNC;
    { const int cl=t&63,x=SX+zx(cl),y=SYy+zx(cl>>1); const bool in=x<P.W8&&y<P.H8; const int s=mode?(in?P.blk[y*P.W8+x].sw:0):t>>6,f=fidx(P,s,x,y),o=s*64+cl,W4=P.WA/4; const float iq=0.125f/P.qac,lq=P.lam/(P.qac*P.qac);
      if(in){ u32 a[16],p0[16],p1[16]; const u32*S=(const u32*)(P.src8+(size_t)(y*8)*P.WA+x*8); float J,Z;
        #pragma unroll
        for(int i=0;i<8;i++){ a[2*i]=S[i*W4]; a[2*i+1]=S[i*W4+1]; }
        #pragma unroll
        for(int r=0;r<2;r++) if(!r||two){ const MV m=P.mvA[r][f]; const u8*q=P.refY[r]+(ptrdiff_t)((size_t)P.planeSz*(((m.y&7)>>1)*4+((m.x&7)>>1)))+(ptrdiff_t)(y*8+(m.y>>3))*P.SY+x*8+(m.x>>3); u32*d=r?p1:p0;
            #pragma unroll
            for(int i=0;i<8;i++) rd8(q+(ptrdiff_t)i*P.SY,d[2*i],d[2*i+1]);
            cellCost(a,d,iq,lq,J,Z); SJ[r][o]=J; SZ[r][o]=Z; }
        if(two){
            #pragma unroll
            for(int i=0;i<16;i++) p0[i]=(p0[i]|p1[i])-(((p0[i]^p1[i])>>1)&0x7f7f7f7f);
            cellCost(a,p0,iq,lq,J,Z); SJ[2][o]=J; SZ[2][o]=Z; } }
      else if(!mode) for(int c=0;c<3;c++) SJ[c][o]=SZ[c][o]=0; }
    SYNC;
    for(int k=1;k<4;k++){ const int n=64>>(2*k),h=1<<(2*k-2); for(int i=t;i<(4-k)*n;i+=T){ const int b=(k+i/n)*64+(i%n)*4*h; for(int c=0;c<(two?3:1);c++){ SJ[c][b]+=SJ[c][b+h]+SJ[c][b+2*h]+SJ[c][b+3*h]; SZ[c][b]+=SZ[c][b+h]+SZ[c][b+2*h]+SZ[c][b+3*h]; } } SYNC; }
    { int s,z; if(mode){ z=t; const int x=SX+zx(z),y=SYy+zx(z>>1); if(z>63||x>=P.W8||y>=P.H8) return; s=P.blk[y*P.W8+x].sw; if(z&((1<<(2*s))-1)) return; } else { if(t>=85) return; s=t<64?0:t<80?1:t<84?2:3; z=(t-(s==0?0:s==1?64:s==2?80:84))<<(2*s); }
        const int X=SX+zx(z),Y=SYy+zx(z>>1),g=(Y>>s)*(gw>>s)+(X>>s),f=P.fofs[s]+g,o=s*64+z;
        const float q2=P.qac*P.qac; float best=1e30f,m0=0,m1=0; int br=0; bool bs=false; const MV v0=P.mvA[0][f],v1=two?P.mvA[1][f]:mk(0,0); const bool xl=X>0,yt=Y>0;
        #pragma unroll
        for(int r=0;r<2;r++) if(!r||two){ const MV*F=P.mvA[r]; const MV v=r?v1:v0; MV l=xl?F[f-1]:mk(0,0),u=yt?F[f-(gw>>s)]:l; if(!xl) l=u; const float b=(v.x==l.x&&v.y==l.y)||(v.x==u.x&&v.y==u.y)?1.5f:4.f+0.8f*min(mvlen((v.x-l.x)>>1)+mvlen((v.y-l.y)>>1),mvlen((v.x-u.x)>>1)+mvlen((v.y-u.y)>>1)); if(r) m1=b; else m0=b; }
        #pragma unroll
        for(int c=0;c<3;c++) if(!c||two){ const float jc=SJ[c][o]*q2+P.lam*5.f,jz=SZ[c][o]*q2,j=fminf(jc,jz)+P.lam*((c==2?1.f+m0+m1:1.5f+(c?m1:m0))+P.planb); if(j<best){ best=j; br=c; bs=jz<=jc; } }
        Blk B; memset(&B,0,sizeof B); B.sw=B.sh=s; B.mv0=v0; B.mv1=v1; B.ref=br; B.skip=bs;
        if(!mode){ if(!s&&P.g8<0&&SX+8<=P.W8&&SYy+8<=P.H8) best=1e30f; P.pc[s][g]=best; P.dec[s][g]=B; }
        else for(int j=0;j<(1<<s)&&Y+j<P.H8;j++) for(int i=0;i<(1<<s)&&X+i<P.W8;i++) P.blk[(Y+j)*P.W8+X+i]=B; }
}
// Merge step after the partition is known: every inter block also tries the exact motion of its neighbours, which the bitstream can signal almost for free.
// Reads one block map and writes another, so the result does not depend on execution order.
struct MR { MV mv0,mv1; int ref; }; // only the motion of a block: complete records would leave room for two superblocks per multiprocessor instead of four
DI MR mrOf(const Blk&b){ MR m; m.mv0=b.mv0; m.mv1=b.mv1; m.ref=b.ref; return m; }
DI bool sameMv(const MR&a,const MR&b){ return a.ref==b.ref&&(a.ref==1||(a.mv0.x==b.mv0.x&&a.mv0.y==b.mv0.y))&&(a.ref==0||(a.mv1.x==b.mv1.x&&a.mv1.y==b.mv1.y)); }
// ci/co: superblocks changed by the previous/this pass. Where nothing a superblock reads has changed, both maps already agree and the pass can be skipped.
extern "C" __global__ void k_merge(FP P,const Blk*in,Blk*out,const int*ci,int*co,const u8*mi,u8*mo){ // mi/mo: the same per 8x8 cell
    { int sb=blockIdx.x,x=sb%P.sbW,y=sb/P.sbW; if(ci&&!ci[sb]&&!(x&&ci[sb-1])&&!(y&&(ci[sb-P.sbW]||(x&&ci[sb-P.sbW-1])||(x+1<P.sbW&&ci[sb-P.sbW+1])))){ if(!threadIdx.x) co[sb]=0; return; } } __shared__ int chg[1]; __shared__ u8 cc[64]; if(!threadIdx.x) chg[0]=0; if(threadIdx.x<64) cc[threadIdx.x]=0;
    int sb=blockIdx.x,t=threadIdx.x,T=blockDim.x,SX=(sb%P.sbW)*8,SYy=(sb/P.sbW)*8; sbq(P,sb); __shared__ MR cd[6][64]; __shared__ int sse[6][64]; __shared__ u8 org[64],nc[64]; __shared__ float bits[6][64]; __shared__ MR nb5[5][64];
    for(int i=t;i<384;i+=T) sse[i>>6][i&63]=0;
    if(t<64){ int x=SX+(t&7),y=SYy+(t>>3); nc[t]=0; org[t]=255; if(x<P.W8&&y<P.H8){ Blk B=in[y*P.W8+x]; int n=1<<B.sw,m=1<<B.sh,x0=x&~(n-1),y0=y&~(m-1); org[t]=(u8)((y0&7)*8+(x0&7));
        if(x==x0&&y==y0&&B.ref!=REF_INTRA){ int k=0; bool mv=!ci||mi[y*P.W8+x]; auto nb=[&](int X,int Y){ if(X<0||Y<0||X>=P.W8||Y>=P.H8) return; if(ci) mv|=mi[Y*P.W8+X]!=0; Blk b=in[Y*P.W8+X]; if(b.ref!=REF_INTRA) nb5[k++][t]=mrOf(b); };
            nb(x-1,y); nb(x,y-1); nb(x-1,y+m-1); nb(x+n-1,y-1); if(avTR(P,x,y,n)) nb(x+n,y-1);
            const MR M0=mrOf(B); auto cost=[&](const MR&b)->float{ int c=0; for(int i=0;i<k;i++) c+=sameMv(b,nb5[i][t]); if(c) return (b.ref==REF_BI&&B.skip&&P.skm?0.5f:3.5f)+0.3f*(k-c); // signalled as a neighbour's motion, or with one skip-mode flag
                float s=4.f; for(int r=0;r<2;r++) if(b.ref==REF_BI||b.ref==r){ MV v=r?b.mv1:b.mv0; float q=99; for(int i=0;i<k;i++) if(nb5[i][t].ref==REF_BI||nb5[i][t].ref==r){ MV u=r?nb5[i][t].mv1:nb5[i][t].mv0; q=min(q,(v.x==u.x&&v.y==u.y)?0.5f:3.f+0.8f*(mvlen((v.x-u.x)>>1)+mvlen((v.y-u.y)>>1))); } if(q==99) q=3.f+0.8f*(mvlen(v.x>>1)+mvlen(v.y>>1)); s+=q; } return s; };
            cd[0][t]=M0; int c=1; if(mv){ bits[0][t]=cost(M0); for(int i=0;i<k;i++){ const MR b=nb5[i][t]; bool dup=false; for(int j=0;j<c;j++) dup|=sameMv(b,cd[j][t]); if(dup) continue; bool ok=true; for(int r=0;r<2;r++) if(b.ref==REF_BI||b.ref==r){ MV v=r?b.mv1:b.mv0; ok&=mvok(P,x*8,y*8,8*max(n,m),v.x,v.y); } if(!ok) continue; cd[c][t]=b; bits[c][t]=cost(b); c++; } } nc[t]=(u8)c; } } }
    SYNC;
    for(int j=t;j<384;j+=T){ int c=j>>6,q=j&63,o=org[q]; if(o==255||c>=nc[o]||nc[o]<2) continue; const MR b=cd[c][o]; int X=(SX+(q&7))*8,Y=(SYy+(q>>3))*8,e=0; // squared error of one 8x8 cell
        const u8*R[2]; for(int r=0;r<2;r++){ MV v=r?b.mv1:b.mv0; R[r]=P.refY[r]+(ptrdiff_t)((size_t)P.planeSz*(((v.y&7)>>1)*4+((v.x&7)>>1)))+(ptrdiff_t)(Y+(v.y>>3))*P.SY+X+(v.x>>3); }
        u32 w[8][3],z[8][2]; const int k0=b.ref==1; const u32*q0=(const u32*)((size_t)R[k0]&~(size_t)3); const int h0=((size_t)R[k0]&3)*8; const u8*S=P.src8+(size_t)Y*P.WA+X; // all rows are requested at once, then used
        #pragma unroll
        for(int y=0;y<8;y++){ const u32*q=(const u32*)((const u8*)q0+y*P.SY),*a=(const u32*)(S+y*P.WA); w[y][0]=q[0]; w[y][1]=q[1]; w[y][2]=h0?q[2]:0; z[y][0]=a[0]; z[y][1]=a[1]; }
        u32 v[8][3]; const int h1=((size_t)R[1]&3)*8; const bool bi=b.ref==REF_BI; if(bi){ const u32*q1=(const u32*)((size_t)R[1]&~(size_t)3);
            #pragma unroll
            for(int y=0;y<8;y++){ const u32*q=(const u32*)((const u8*)q1+y*P.SY); v[y][0]=q[0]; v[y][1]=q[1]; v[y][2]=h1?q[2]:0; } }
        #pragma unroll
        for(int y=0;y<8;y++){ u32 p[2]={__funnelshift_r(w[y][0],w[y][1],h0),__funnelshift_r(w[y][1],w[y][2],h0)}; if(bi){ u32 q0=__funnelshift_r(v[y][0],v[y][1],h1),q1=__funnelshift_r(v[y][1],v[y][2],h1); p[0]=(p[0]|q0)-(((p[0]^q0)>>1)&0x7f7f7f7f); p[1]=(p[1]|q1)-(((p[1]^q1)>>1)&0x7f7f7f7f); }
            #pragma unroll
            for(int i=0;i<4;i++){ int d=(int)((z[y][0]>>(8*i))&255)-(int)((p[0]>>(8*i))&255),f=(int)((z[y][1]>>(8*i))&255)-(int)((p[1]>>(8*i))&255); e+=d*d+f*f; } }
        atomicAdd(&sse[c][o],e); }
    SYNC;
    if(t<64&&nc[t]>1){ float bj=sse[0][t]+P.lam*bits[0][t]; int b=0; for(int c=1;c<nc[t];c++){ float j=sse[c][t]+P.lam*bits[c][t]; if(j<bj){ bj=j; b=c; } } if(b){ cd[0][t]=cd[b][t]; chg[0]=1; cc[t]=1; } }
    SYNC; if(!t) co[sb]=chg[0];
    if(t<64&&org[t]!=255){ int x=SX+(t&7),y=SYy+(t>>3),g=y*P.W8+x; Blk O=in[g]; if(nc[org[t]]){ const MR m=cd[0][org[t]]; O.mv0=m.mv0; O.mv1=m.mv1; O.ref=(u8)m.ref; } out[g]=O; mo[g]=cc[org[t]]; }
}
// Inter prediction of the whole frame, straight into the reconstruction: a group handles four 8x8 cells, 16 threads each (one filtered row per thread).
#if BD==8
DI short fir(const u32*f,u32 a,u32 b){ return (short)(dp4(f[1],b,dp4(f[0],a,2))>>2); }
#else
DI short fir(const short*f,const int*c){ int h=4;
    #pragma unroll
    for(int i=0;i<8;i++) h+=f[i]*c[i];
    return (short)(h>>3); }
#endif
extern "C" __global__ void k_mc(FP P){
    int t=threadIdx.x&15,ci=threadIdx.x>>4,g=blockIdx.x*4+ci,x=g%(P.WA/8),y=g/(P.WA/8); __shared__ __align__(4) short tb[4][15][8]; short(*b)[8]=tb[ci]; if(g>=P.WA/8*(P.HA/8)) x=y=1<<20;
    int xc=min(x,P.W8-1),yc=min(y,P.H8-1); Blk B=P.blk[yc*P.W8+xc]; bool on=x<(1<<20)&&B.ref!=REF_INTRA&&x<(xc&~((1<<B.sw)-1))+(1<<B.sw)&&y<(yc&~((1<<B.sh)-1))+(1<<B.sh); bool bi=B.ref==REF_BI; int X=x*8,Y=y*8; // cells outside the frame belong to the block at its edge
#if BD==8
    if(on&&!bi&&t<8){ MV v=B.ref?B.mv1:B.mv0; u32 u,w; rd8(P.refY[B.ref]+(ptrdiff_t)((size_t)P.planeSz*(((v.y&7)>>1)*4+((v.x&7)>>1)))+(ptrdiff_t)(Y+t+(v.y>>3))*P.SY+X+(v.x>>3),u,w); u32*d=(u32*)(P.rec[0]+(size_t)(Y+t)*P.WA+X); d[0]=u; d[1]=w; } // quarter-pel planes already hold the exact prediction
#endif
    for(int pl=0;pl<3;pl++){ int n=pl?4:8,px=pl?X/2:X,py=pl?Y/2:Y,p0[4]={0,0,0,0}; bool go=on&&(pl||bi||BD>8);
        for(int r=0;r<2;r++){ bool me=go&&(bi||r==B.ref); MV v=r?B.mv1:B.mv0; int rs=pl?P.SC:P.SY,fx=pl?v.x&15:(v.x&7)*2,fy=pl?v.y&15:(v.y&7)*2; const short*hx=pl&&!B.sw?F4[fx]:F8[fx],*hy=pl&&!B.sh?F4[fy]:F8[fy]; const u32 wx[2]={packW(hx),packW(hx+4)},wy[2]={packW(hy),packW(hy+4)};
#if BD==8
            if(me&&t<n+7){ const u8*p=(pl?P.refC[r][pl-1]:P.refY[r])+(ptrdiff_t)(py+t+(pl?v.y>>4:v.y>>3)-3)*rs+px+(pl?v.x>>4:v.x>>3)-3; size_t a=(size_t)p; const u32*q=(const u32*)(a&~(size_t)3); int s=(a&3)*8; u32 q1=q[1],q2=q[2],q3=q[3],a0=__funnelshift_r(q[0],q1,s),a1=__funnelshift_r(q1,q2,s),a2=__funnelshift_r(q2,q3,s),a3=n==8?__funnelshift_r(q3,q[4],s):0;
                b[t][0]=fir(wx,a0,a1);
                #pragma unroll
                for(int i=1;i<4;i++) b[t][i]=fir(wx,__funnelshift_r(a0,a1,8*i),__funnelshift_r(a1,a2,8*i));
                if(n==8){ b[t][4]=fir(wx,a1,a2);
                    #pragma unroll
                    for(int i=1;i<4;i++) b[t][4+i]=fir(wx,__funnelshift_r(a1,a2,8*i),__funnelshift_r(a2,a3,8*i)); } }
#else
            if(me&&t<n+7){ const PX*p=(pl?P.refC[r][pl-1]:P.refH[r])+(ptrdiff_t)(py+t+(pl?v.y>>4:v.y>>3)-3)*rs+px+(pl?v.x>>4:v.x>>3)-3; int c[15];
                #pragma unroll
                for(int i=0;i<11;i++) c[i]=p[i];
                #pragma unroll
                for(int i=0;i<4;i++) b[t][i]=fir(hx,c+i);
                if(n==8){
                    #pragma unroll
                    for(int i=11;i<15;i++) c[i]=p[i];
                    #pragma unroll
                    for(int i=4;i<8;i++) b[t][i]=fir(hx,c+i); } }
#endif
            SYNC;
            int cx=n==8?(t&1)*4:0,cy=n==8?t>>1:t; if(me&&cy<n){
                u32 q[4][4]; // pixel k of rows 2i and 2i+1 in one word
                #pragma unroll
                for(int i=0;i<4;i++){ const u32*e=(const u32*)&b[cy+2*i][cx],*o=(const u32*)&b[cy+2*i+1][cx]; const u32 e0=e[0],e1=e[1],o0=o[0],o1=o[1]; q[0][i]=lo16(e0,o0); q[1][i]=hi16(e0,o0); q[2][i]=lo16(e1,o1); q[3][i]=hi16(e1,o1); }
                #pragma unroll
                for(int k=0;k<4;k++){ const int h=dp2h(q[k][3],wy[1],dp2l(q[k][2],wy[1],dp2h(q[k][1],wy[0],dp2l(q[k][0],wy[0],0)))); // half of the usual sum
                    p0[k]=!bi?pxc((h+512)>>10):r?pxc((p0[k]+((h+32)>>6)+16)>>5):(h+32)>>6; }
                if(!bi||r){ int st=pl?P.WA/2:P.WA; u32*d=(u32*)(P.rec[pl]+(size_t)(py+cy)*st+px+cx); if(BD==8) d[0]=p0[0]|p0[1]<<8|p0[2]<<16|p0[3]<<24; else { d[0]=p0[0]|p0[1]<<16; d[1]=p0[2]|p0[3]<<16; } } }
            SYNC; } }
}
DI void lsq(FP&P,int o){ u32 e=P.list[o+blockIdx.x]; sbq(P,(int)(e>>19)*P.sbW+(int)((e&0xffff)>>3)); if(BD>8){ P.qdc*=1<<HS; P.qac*=1<<HS; P.lam*=1<<(2*HS); } } // the host gives quantiser steps in 8-bit units
// Blocks whose luma the decision found empty: if the predicted chroma is good enough too, nothing is left to code and the big kernels can skip them.
extern "C" __global__ void k_empty(FP P,int o){ lsq(P,o); u32 e=P.list[o+blockIdx.x]; int X8=e&0xffff,Y8=e>>16,t=threadIdx.x; Blk B=P.blk[Y8*P.W8+X8]; int MW=4<<B.sw,MH=4<<B.sh,n=MW*MH/4,st=P.WA/2; __shared__ int a[4]; if(t<4) a[t]=0; SYNC;
    int q[4]={0,0,0,0}; for(int k=t;k<2*n;k+=64){ int pl=k/n,w=k%n; size_t p=(size_t)(Y8*4+w/(MW/4))*st+X8*4+(w%(MW/4))*4; const PX*S=P.src[1+pl]+p,*D=P.rec[1+pl]+p;
#if BD==8
        u32 s=*(const u32*)S,r=*(const u32*)D;
#endif
        #pragma unroll
        for(int i=0;i<4;i++){ 
#if BD==8
            int d=(int)((s>>(8*i))&255)-(int)((r>>(8*i))&255);
#else
            int d=(int)S[i]-(int)D[i];
#endif
             q[pl*2]+=d*d; q[pl*2+1]+=d; } }
    for(int i=0;i<4;i++) if(q[i]) atomicAdd(&a[i],q[i]); SYNC;
    bool ok=true; for(int pl=0;pl<2;pl++){ float z=a[pl*2],dc=a[pl*2+1]; ok&=z<1.5f*P.qac*P.qac&&dc*dc<0.2f*P.qdc*P.qdc*(MW*MH); }
    if(ok) for(int k=t;k<MW*MH/16;k+=64){ int x=X8+k%(MW/4),y=Y8+k/(MW/4); if(x<P.W8&&y<P.H8){ Blk*b=&P.blk[y*P.W8+x]; b->eob[0]=b->eob[1]=b->eob[2]=0; b->skip=3; b->txt=0; b->uvmode=0; b->cflU=b->cflV=0; } }
}
extern "C" __global__ void k_rec8(FP P,int o){lsq(P,o);__shared__ RecMem<8,8,false> m;recon<8,8,false,true>(P,o,&m);}
extern "C" __global__ void k_rec16(FP P,int o){lsq(P,o);__shared__ RecMem<16,16,false> m;recon<16,16,false,true>(P,o,&m);}
extern "C" __global__ void k_rec32(FP P,int o){lsq(P,o);__shared__ RecMem<32,32,false> m;recon<32,32,false,false>(P,o,&m);}
extern "C" __global__ void k_rec64(FP P,int o){lsq(P,o);__shared__ RecMem<64,64,false> m;recon<64,64,false,false>(P,o,&m);}
extern "C" __global__ void k_rec64i(FP P,int o){lsq(P,o);__shared__ RecMem<64,64> m;recon<64,64,true,false>(P,o,&m); __threadfence(); SYNC; u32 e=P.list[o+blockIdx.x]; int x=e&0xffff,y=e>>16,t=threadIdx.x,g=y*P.W8+x; if(t<64&&P.blk[g].ref==REF_INTRA&&x+(t&7)<P.W8&&y+(t>>3)<P.H8) P.done[g+(t>>3)*P.W8+(t&7)]=P.done[P.W8*P.H8+g+(t>>3)*P.W8+(t&7)]=P.stamp; }

extern "C" __global__ void k_recr0(FP P,int o){lsq(P,o);__shared__ RecMem<16,8,false> m;recon<16,8,false,true>(P,o,&m);}
extern "C" __global__ void k_recr1(FP P,int o){lsq(P,o);__shared__ RecMem<8,16,false> m;recon<8,16,false,true>(P,o,&m);}
extern "C" __global__ void k_recr2(FP P,int o){lsq(P,o);__shared__ RecMem<32,16,false> m;recon<32,16,false,false>(P,o,&m);}
extern "C" __global__ void k_recr3(FP P,int o){lsq(P,o);__shared__ RecMem<16,32,false> m;recon<16,32,false,false>(P,o,&m);}
extern "C" __global__ void k_recr4(FP P,int o){lsq(P,o);__shared__ RecMem<64,32,false> m;recon<64,32,false,false>(P,o,&m);}
extern "C" __global__ void k_recr5(FP P,int o){lsq(P,o);__shared__ RecMem<32,64,false> m;recon<32,64,false,false>(P,o,&m);}
// Intra blocks up to 32x32, many dependency waves per launch. The list is in dependency order and groups start in list order, so every block only waits for blocks already running.
template<bool PK> DI void recmix(FP&P,int o){ lsq(P,o); u32 e=P.list[o+blockIdx.x]; int x=e&0xffff,y=e>>16,t=threadIdx.x,g=y*P.W8+x; Blk B=P.blk[g]; int n=1<<B.sw;
    if(t<4*n+1){ int bad=0,k=t%n,cx=-1,cy=-1; // one thread per neighbouring cell: left, above, corner, then what steep angles read
        if(t<n){ if(y+k<P.H8) cx=x-1,cy=y+k; } else if(t<2*n){ if(x+k<P.W8) cx=x+k,cy=y-1; } else if(t==4*n) cx=x-1,cy=y-1;
        else if(B.ymode&&B.ymode<9){ int a=ANG[B.ymode]+3*B.ang; if(t<3*n){ if(a<90&&x+n+k<P.W8&&avTR(P,x,y,n)) cx=x+n+k,cy=y-1; } else if(a>180&&y+n+k<P.H8&&avBL(P,x,y,n)) cx=x-1,cy=y+n+k; }
        if(cx>=0&&cy>=0) waitCell(P,cx,cy,bad); if(bad) atomicAdd(P.done-1,1); }
    SYNC; __threadfence(); SYNC;
    __shared__ union{ char a[sizeof(RecMem<8,8>)],b[sizeof(RecMem<16,16>)],c[sizeof(RecMem<32,32>)]; i64 d; } m; switch(B.sw){ case 0:recon<8,8,true,PK>(P,o,&m);break; case 1:recon<16,16,true,PK>(P,o,&m);break; default:recon<32,32,true,PK>(P,o,&m); } // 64x64 is launched on its own
    markCells(P,x,y,n,P.W8*P.H8);
}
extern "C" __global__ void k_recmix(FP P,int o){ recmix<true>(P,o); }
extern "C" __global__ void k_recmixn(FP P,int o){ recmix<false>(P,o); } // no transform search
// ---------- temporal filter: group of 64 threads per 8x8, weights per 4x4 ----------
extern "C" __global__ void k_tf(FP P,float*acc,float*cnt,float n2){
    int g=blockIdx.x,t=threadIdx.x,gw=P.WA/8,x8=g%gw,y8=g/gw; __shared__ int d2[144]; __shared__ u32 rw[36]; __shared__ float w[4]; MV v=P.mvA[0][g]; int X=x8*8,Y=y8*8;
    const u8*R=P.refY[0]+(ptrdiff_t)((size_t)P.planeSz*(((v.y&7)>>1)*4+((v.x&7)>>1)))+(ptrdiff_t)(Y+(v.y>>3))*P.SY+X+(v.x>>3);
    const bool in=x8>0&&y8>0&&X+10<=P.WA&&Y+10<=P.HA; // whole 12x12 window inside the picture: four pixels at a time
    if(in){ if(t<36){ int x=t%3*4-2,y=t/3-2; u32 a=ld4(P.src8+(size_t)(Y+y)*P.WA+X+x),b=ld4(R+(ptrdiff_t)y*P.SY+x); rw[t]=b; int e=0; for(int i=0;i<32;i+=8){ int d=(int)(a>>i&255)-(int)(b>>i&255); e+=d*d; } d2[t]=e; } }
    else for(int k=t;k<144;k+=64){ int x=k%12-2,y=k/12-2,sx=iclamp(X+x,0,P.WA-1)-X,sy=iclamp(Y+y,0,P.HA-1)-Y; int d=(int)P.src8[(size_t)(Y+sy)*P.WA+X+sx]-R[(ptrdiff_t)sy*P.SY+sx]; d2[k]=d*d; }
    SYNC; if(t<4){ int e=0,x0=(t&1)*4,y0=(t>>1)*4; if(in) for(int y=0;y<8;y++) e+=d2[(y0+y)*3+(t&1)]+d2[(y0+y)*3+(t&1)+1]; else for(int y=0;y<8;y++)for(int x=0;x<8;x++) e+=d2[(y0+y)*12+x0+x]; float r=e/64.f/n2; w[t]=expf(-2.f*fmaxf(0.f,r-1.f)); if(w[t]<0.02f) w[t]=0; }
    SYNC; if(w[0]+w[1]+w[2]+w[3]==0.f) return; // nothing to add
    int x=t&7,y=t>>3; size_t nl=(size_t)P.WA*P.HA; float q=w[(y>>2)*2+(x>>2)]; if(t<4) cnt[(size_t)(Y/4+(t>>1))*(P.WA/4)+X/4+(t&1)]+=w[t]; 
#if BD==8
    if(q>0) acc[(size_t)(Y+y)*P.WA+X+x]+=q*(in?(int)(rw[(y+2)*3+(x+2)/4]>>(x+2&3)*8&255):(int)R[(ptrdiff_t)y*P.SY+x]);
#else
    { __shared__ short tb[15][8]; const short*hx=F8[(v.x&7)*2],*hy=F8[(v.y&7)*2]; const PX*H=P.refH[0]+(ptrdiff_t)(Y+(v.y>>3)-3)*P.SY+X+(v.x>>3)-3; // exact prediction
      for(int k=t;k<120;k+=64){ const PX*p=H+(k>>3)*P.SY+(k&7); int h=4;
        #pragma unroll
        for(int i=0;i<8;i++) h+=hx[i]*p[i];
        tb[k>>3][k&7]=(short)(h>>3); }
      SYNC; int h=1024;
      #pragma unroll
      for(int j=0;j<8;j++) h+=hy[j]*tb[y+j][x];
      acc[(size_t)(Y+y)*P.WA+X+x]+=q*pxc(h>>11); }
#endif

    if(t<32){ int pl=t>>4,cx=t&3,cy=(t>>2)&3,st=P.WA/2; float c=w[(cy>>1)*2+(cx>>1)]; if(c>0) acc[nl+pl*(nl/4)+(size_t)(Y/2+cy)*st+X/2+cx]+=c*interp4(P.refC[0][pl],P.SC,X/2+cx+(v.x>>4),Y/2+cy+(v.y>>4),v.x&15,v.y&15); }
}
extern "C" __global__ void k_tfio(PX*src,float*acc,float*cnt,int WA,int HA,int fin){ // begin: load centre frame; end: write filtered source
    size_t k=(size_t)blockIdx.x*blockDim.x+threadIdx.x,nl=(size_t)WA*HA; if(k>=nl*3/2) return; int pl=k<nl?0:1; size_t o=pl?(k-nl)%(nl/4):k; int st=pl?WA/2:WA,x=o%st,y=o/st,c=pl?(y>>1)*(WA/4)+(x>>1):(y>>2)*(WA/4)+(x>>2);
    if(!fin){ acc[k]=src[k]; if(k<nl/16) cnt[k]=1.f; } else src[k]=(PX)(acc[k]/cnt[c]+0.5f);
}

// ---------- deblocking ----------
DI int sc(int v){return iclamp(v,-(128<<HS),(128<<HS)-1);}
DI void flt4(PX*p,ptrdiff_t d,int hev,int p1,int p0,int q0,int q1){ int a=p1-(128<<HS),b=p0-(128<<HS),c=q0-(128<<HS),e=q1-(128<<HS); int f=hev?sc(a-e):0; f=sc(f+3*(c-b)); int f1=sc(f+4)>>3,f2=sc(f+3)>>3; p[0]=sc(c-f1)+(128<<HS); p[-d]=sc(b+f2)+(128<<HS); if(!hev){ f=(f1+1)>>1; p[d]=sc(e-f)+(128<<HS); p[-2*d]=sc(a+f)+(128<<HS); } }
DI void lpf(PX*p,ptrdiff_t d,int len,int lvl){ // p: first sample after the edge, d: step across the edge
    int lim=max(lvl,1),bl=(2*(lvl+2)+lim)<<HS,th=(lvl>>4)<<HS; lim<<=HS; const int F1=1<<HS; int p0=p[-d],p1=p[-2*d],q0=p[0],q1=p[d];
    if(abs(p1-p0)>lim||abs(q1-q0)>lim||abs(p0-q0)*2+abs(p1-q1)/2>bl) return; int hev=abs(p1-p0)>th||abs(q1-q0)>th; if(len==4){ flt4(p,d,hev,p1,p0,q0,q1); return; }
    int p2=p[-3*d],q2=p[2*d]; if(abs(p2-p1)>lim||abs(q2-q1)>lim) return; bool flat=abs(p1-p0)<=F1&&abs(q1-q0)<=F1&&abs(p2-p0)<=F1&&abs(q2-q0)<=F1;
    if(len==6){ if(!flat){ flt4(p,d,hev,p1,p0,q0,q1); return; } p[-2*d]=(p2*3+p1*2+p0*2+q0+4)>>3; p[-d]=(p2+p1*2+p0*2+q0*2+q1+4)>>3; p[0]=(p1+p0*2+q0*2+q1*2+q2+4)>>3; p[d]=(p0+q0*2+q1*2+q2*3+4)>>3; return; }
    int p3=p[-4*d],q3=p[3*d]; if(abs(p3-p2)>lim||abs(q3-q2)>lim) return; flat=flat&&abs(p3-p0)<=F1&&abs(q3-q0)<=F1; if(!flat){ flt4(p,d,hev,p1,p0,q0,q1); return; }
    if(len==14){ int p4=p[-5*d],p5=p[-6*d],p6=p[-7*d],q4=p[4*d],q5=p[5*d],q6=p[6*d]; if(abs(p4-p0)<=F1&&abs(q4-q0)<=F1&&abs(p5-p0)<=F1&&abs(q5-q0)<=F1&&abs(p6-p0)<=F1&&abs(q6-q0)<=F1){
        p[-6*d]=(p6*7+p5*2+p4*2+p3+p2+p1+p0+q0+8)>>4; p[-5*d]=(p6*5+p5*2+p4*2+p3*2+p2+p1+p0+q0+q1+8)>>4; p[-4*d]=(p6*4+p5+p4*2+p3*2+p2*2+p1+p0+q0+q1+q2+8)>>4;
        p[-3*d]=(p6*3+p5+p4+p3*2+p2*2+p1*2+p0+q0+q1+q2+q3+8)>>4; p[-2*d]=(p6*2+p5+p4+p3+p2*2+p1*2+p0*2+q0+q1+q2+q3+q4+8)>>4; p[-d]=(p6+p5+p4+p3+p2+p1*2+p0*2+q0*2+q1+q2+q3+q4+q5+8)>>4;
        p[0]=(p5+p4+p3+p2+p1+p0*2+q0*2+q1*2+q2+q3+q4+q5+q6+8)>>4; p[d]=(p4+p3+p2+p1+p0+q0*2+q1*2+q2*2+q3+q4+q5+q6*2+8)>>4; p[2*d]=(p3+p2+p1+p0+q0+q1*2+q2*2+q3*2+q4+q5+q6*3+8)>>4;
        p[3*d]=(p2+p1+p0+q0+q1+q2*2+q3*2+q4*2+q5+q6*4+8)>>4; p[4*d]=(p1+p0+q0+q1+q2+q3*2+q4*2+q5*2+q6*5+8)>>4; p[5*d]=(p0+q0+q1+q2+q3+q4*2+q5*2+q6*7+8)>>4; return; } }
    p[-3*d]=(3*p3+2*p2+p1+p0+q0+4)>>3; p[-2*d]=(2*p3+p2+2*p1+p0+q0+q1+4)>>3; p[-d]=(p3+p2+p1+2*p0+q0+q1+q2+4)>>3; p[0]=(p2+p1+p0+2*q0+q1+q2+q3+4)>>3; p[d]=(p1+p0+q0+2*q1+q2+2*q3+4)>>3; p[2*d]=(p0+q0+q1+2*q2+3*q3+4)>>3;
}
extern "C" __global__ void k_dbk(FP P,int dir){ // 16 threads per 8x8: 8 luma lines + 4 U + 4 V
    int g=blockIdx.x*(blockDim.x/16)+threadIdx.x/16,t=threadIdx.x&15; if(g>=P.W8*P.H8) return; int x=g%P.W8,y=g/P.W8; const Blk*B=&P.blk[g]; int c=dir?y:x; if(!c) return; int n=1<<(dir?B->sh:B->sw); if(c&(n-1)) return;
    const Blk*A=B-(dir?P.W8:1); int m=dir?min((int)A->sh,(int)B->sh):min((int)A->sw,(int)B->sw); int pl=t<8?0:t<12?1:2,lv=P.lf[pl?pl+1:dir]; if(!lv) return; if(!pl&&(dir?x*8+(t&4)>=P.W:y*8+(t&4)>=P.H)) return; /* 4x4 units outside the cropped frame are not filtered, but CDEF still reads them */ int l=pl?(t&3):t,st=pl?P.WA/2:P.WA,k=pl?4:8; PX*p=P.rec[pl]+(size_t)y*k*st+x*k+(dir?l:l*st);
    lpf(p,dir?st:1,pl?(m?6:4):(m?14:8),lv);
}

// ---------- CDEF ----------
__constant__ int DV[9]={0,840,420,280,210,168,140,120,105};
__constant__ signed char CD[8][2][2]={{{-1,1},{-2,2}},{{0,1},{-1,2}},{{0,1},{0,2}},{{0,1},{1,2}},{{1,1},{2,2}},{{1,0},{2,1}},{{1,0},{2,0}},{{1,0},{2,-1}}};
DI int cons(int d,int th,int sh){ int a=abs(d); a=min(a,max(0,th-(a>>sh))); return d<0?-a:a; } // sh: shOf(th,damping)
DI int shOf(int th,int dm){ return th?max(0,dm-(31-__clz(th))):0; }
extern "C" __global__ void k_cdef(FP P){ // 64 threads per 8x8
    int g=blockIdx.x,t=threadIdx.x; int x8=g%P.W8,y8=g/P.W8; const Blk*B=&P.blk[g]; int WA=P.WA; bool on=!B->skip&&(P.cdefY|P.cdefUV);
    if(!on){ if(t>15) return; int pl=t<8?0:t<12?1:2,l=pl?t&3:t,k=pl?4:8,st=pl?WA/2:WA; size_t o=(size_t)(y8*k+l)*st+x8*k; const u32*a=(const u32*)(P.rec[pl]+o); u32*d=(u32*)(P.out[pl]+o); // not filtered: copy rows
        #pragma unroll
        for(int i=0;i<2*(int)sizeof(PX);i++) if(!pl||i<(int)sizeof(PX)) d[i]=a[i];
        return; }
    __shared__ int dv[2]; __shared__ int cost[8];
    const PX*I=P.rec[0]+(size_t)y8*8*WA+x8*8; int x=t&7,y=t>>3;
    if(on){ __shared__ int pa[8][16]; pa[t>>3][(t&7)*2]=0; pa[t>>3][(t&7)*2+1]=0; SYNC;
        int v=(I[y*WA+x]>>HS)-128; atomicAdd(&pa[0][y+x],v); atomicAdd(&pa[1][y+x/2],v); atomicAdd(&pa[2][y],v); atomicAdd(&pa[3][3+y-x/2],v); atomicAdd(&pa[4][7+y-x],v); atomicAdd(&pa[5][3-y/2+x],v); atomicAdd(&pa[6][x],v); atomicAdd(&pa[7][y/2+x],v); SYNC;
        if(t<8){ const int*q=pa[t]; int c=0; if(t==2||t==6){ for(int i=0;i<8;i++) c+=q[i]*q[i]; c*=105; } else if(!(t&1)){ for(int i=0;i<7;i++) c+=(q[i]*q[i]+q[14-i]*q[14-i])*DV[i+1]; c+=q[7]*q[7]*105; } else { for(int j=0;j<5;j++) c+=q[3+j]*q[3+j]; c*=105; for(int j=0;j<3;j++) c+=(q[j]*q[j]+q[10-j]*q[10-j])*DV[2*j+2]; } cost[t]=c; } }
    SYNC; if(on&&!t){ int b=0,bd=0; for(int i=0;i<8;i++) if(cost[i]>b){ b=cost[i]; bd=i; } dv[0]=bd; dv[1]=(b-cost[(bd+4)&7])>>10; }
    SYNC;
    for(int pl=0;pl<3;pl++){ int k=pl?4:8,st=pl?WA/2:WA,tt=t-pl*16; if(pl&&(tt<0||tt>15)) continue; int lx=pl?tt&3:x,ly=pl?tt>>2:y; int X=x8*k+lx,Y=y8*k+ly,W=P.W8*k,H=P.H8*k; const PX*R=P.rec[pl]; int v=R[(size_t)Y*st+X]; int str=pl?P.cdefUV:P.cdefY;
        if(on&&str){ int ps=str>>2,ss=str&3; ss+=ss==3; ps<<=HS; ss<<=HS; int dir=ps?dv[0]:0,dm=P.cdefDamp+HS-(pl!=0); if(!pl){ int vr=dv[1]; int i=(vr>>6)?min(31-__clz(vr>>6),12):0; ps=vr?(ps*(4+i)+8)>>4:0; }
            const int shp=shOf(ps,dm),shs=shOf(ss,dm); const PX*cp=R+((size_t)Y*st+X); int sum=0,mx=v,mn=v; for(int q=0;q<2;q++){ int pt=((ps>>HS)&1)?3:(q?2:4),stp=q?1:2; for(int h=0;h<6;h++){ int dd=h<2?dir:h<4?(dir+2)&7:(dir+6)&7,sg=(h&1)?-1:1; const int oy=sg*CD[dd][q][0],ox=sg*CD[dd][q][1]; if((unsigned)(Y+oy)>=(unsigned)H||(unsigned)(X+ox)>=(unsigned)W) continue; int w=cp[oy*st+ox]; mx=max(mx,w); mn=min(mn,w); sum+=h<2?pt*cons(w-v,ps,shp):stp*cons(w-v,ss,shs); } }
            v=iclamp(v+((8+sum-(sum<0))>>4),mn,mx); }
        P.out[pl][(size_t)Y*st+X]=v; }
}

// ---------- loop restoration (Wiener filter) ----------
// One group per 64x64 tile of a plane. Rows are offset by 8 luma lines; above and below each 64-line stripe (32 in chroma) the filter sees the picture before CDEF.
// pass 0: find, judge and apply the filter of every unit; pass 1: tiles beyond the last unit reuse that unit's filter.
DI void lrSolve(const float*m,bool chroma,signed char*c){ // m: sums f1f1 f1f2 f1f3 f2f2 f2f3 f3f3 | f1r f2r f3r; c: outer..inner
    double a=m[0],b=m[1],d=m[3],x=m[6],y=m[7],t1=0,t2=0,t3=0; double g=1e-3*(m[0]+m[3]+m[5])+1; a+=g; d+=g;
    if(chroma){ double q=a*d-b*b; t1=(x*d-y*b)/q; t2=(a*y-b*x)/q; }
    else { double e=m[2],f=m[4],h=m[5]+g,z=m[8]; double c11=d*h-f*f,c12=e*f-b*h,c13=b*f-d*e,q=a*c11+b*c12+e*c13; t1=(x*c11+y*c12+z*c13)/q; t2=(x*c12+y*(a*h-e*e)+z*(b*e-a*f))/q; t3=(x*c13+y*(b*e-a*f)+z*(a*d-b*b))/q; }
    c[2]=(signed char)iclamp((int)rint(fmax(-200.,fmin(200.,t1*128))),-17,46); c[1]=(signed char)iclamp((int)rint(fmax(-200.,fmin(200.,t2*128))),-23,8); c[0]=(signed char)iclamp((int)rint(fmax(-200.,fmin(200.,t3*128))),-5,10); }
extern "C" __global__ void k_lr(FP P,int pl,int pass,LrUnit*U){
    const int c=pl?1:0,W=(P.W+c)>>c,H=(P.H+c)>>c,st=P.WA>>c,off=8>>c,sh=64>>c,NS=1+c,t=threadIdx.x,T=blockDim.x; const int tw=(W+63)/64,cols=max((W+32)/64,1),rows=max((H+32)/64,1),i=blockIdx.x%tw,j=blockIdx.x/tw;
    const bool mainT=i<cols&&j<rows; if(mainT!=(pass==0)) return; LrUnit&u=U[(pl*(P.sbH+1)+min(j,rows-1))*P.sbW+min(i,cols-1)]; const int X=i*64,w=min(64,W-X),Y0=j*64-off,y0=max(Y0,0),y1=min(Y0+64,H); if(y1<=y0) return;
    __shared__ short raw[76*70]; __shared__ union{ short tb[76*64]; float ac[128][10]; } m; __shared__ float sum[10]; __shared__ LrUnit f; __shared__ unsigned sse[2]; const PX*S=P.src[pl],*C=P.out[pl],*D=P.rec[pl]; PX*O=P.fin[pl];
    if(!t){ f=u; f.pad=0; sse[0]=sse[1]=0; }
    SYNC;
    if(pass==0||f.on){
        for(int k=t;k<NS*(sh+6)*70;k+=T){ int r=k/70,x=X+k%70-3,s=r/(sh+6),a=Y0+s*sh,y=a+r%(sh+6)-3; x=iclamp(x,0,W-1); y=iclamp(y,0,H-1); if(y<a) raw[k]=D[(size_t)max(a-2,y)*st+x]; else if(y>=a+sh) raw[k]=D[(size_t)min(a+sh+1,y)*st+x]; else raw[k]=C[(size_t)y*st+x]; }
        SYNC;
        auto inside=[&](int r)->int{ int s=r/(sh+6),y=Y0+s*sh+r%(sh+6)-3; return r%(sh+6)>=3&&r%(sh+6)<sh+3&&y>=0&&y<H?y:-1; };
        if(pass==0){ float a[10]; for(int q=0;q<10;q++) a[q]=0;
            for(int k=t;k<NS*(sh+6)*64;k+=T){ int r=k/64,x=k%64,y=inside(r); if(y<0||x>=w) continue; const short*q=raw+r*70+x+3; int x0=q[0]; float f1=q[-1]+q[1]-2*x0,f2=q[-2]+q[2]-2*x0,f3=q[-3]+q[3]-2*x0,e=(int)S[(size_t)y*st+X+x]-x0; a[0]+=f1*f1; a[1]+=f1*f2; a[2]+=f1*f3; a[3]+=f2*f2; a[4]+=f2*f3; a[5]+=f3*f3; a[6]+=f1*e; a[7]+=f2*e; a[8]+=f3*e; a[9]+=e*e; }
            for(int q=0;q<10;q++) m.ac[t][q]=a[q]; SYNC; if(t<10){ float b=0; for(int q=0;q<T;q++) b+=m.ac[q][t]; sum[t]=b; } SYNC; if(!t) lrSolve(sum,pl>0,f.h); SYNC; }
        { const int h0=f.h[0],h1=f.h[1],h2=f.h[2],hc=128-2*(h0+h1+h2),lo=-(1<<(BD+3)),hi=(1<<(BD+5))-1+lo; for(int k=t;k<NS*(sh+6)*64;k+=T){ const short*q=raw+k/64*70+k%64+3; int v=h0*(q[-3]+q[3])+h1*(q[-2]+q[2])+h2*(q[-1]+q[1])+hc*q[0]; m.tb[k]=(short)iclamp((v+4)>>3,lo,hi); } }
        SYNC;
        if(pass==0){ float a[10]; for(int q=0;q<10;q++) a[q]=0;
            for(int k=t;k<NS*(sh+6)*64;k+=T){ int r=k/64,x=k%64,y=inside(r); if(y<0||x>=w) continue; const short*q=m.tb+k; int x0=q[0]; float f1=q[-64]+q[64]-2*x0,f2=q[-128]+q[128]-2*x0,f3=q[-192]+q[192]-2*x0,e=(int)S[(size_t)y*st+X+x]*16-x0; a[0]+=f1*f1; a[1]+=f1*f2; a[2]+=f1*f3; a[3]+=f2*f2; a[4]+=f2*f3; a[5]+=f3*f3; a[6]+=f1*e; a[7]+=f2*e; a[8]+=f3*e; }
            float*ra=(float*)raw; SYNC; for(int q=0;q<9;q++) ra[q*128+t]=a[q]; SYNC; if(t<9){ float b=0; for(int q=0;q<T;q++) b+=ra[t*128+q]; sum[t]=b; } SYNC; if(!t) lrSolve(sum,pl>0,f.v); SYNC; }
        { const int v0=f.v[0],v1=f.v[1],v2=f.v[2],vc=128-2*(v0+v1+v2); unsigned e0=0,e1=0; for(int k=t;k<NS*(sh+6)*64;k+=T){ int r=k/64,x=k%64,y=inside(r); if(y<0||x>=w) continue; const short*q=m.tb+k; int v=pxc((v0*(q[-192]+q[192])+v1*(q[-128]+q[128])+v2*(q[-64]+q[64])+vc*q[0]+1024)>>11); size_t o=(size_t)y*st+X+x; O[o]=(PX)v; if(pass==0){ int a=(int)S[o]-(int)C[o],b=(int)S[o]-v; e0+=a*a; e1+=b*b; } } if(pass==0){ atomicAdd(&sse[0],e0); atomicAdd(&sse[1],e1); } }
        SYNC;
        if(pass==0&&!t){ f.on=(float)sse[1]+P.lam*(1<<(2*HS))*P.lrb<(float)sse[0]; u=f; }
        SYNC; }
    if(!f.on) for(int k=t;k<64*64;k+=T){ int x=k%64,y=Y0+k/64; if(x<w&&y>=0&&y<H){ size_t o=(size_t)y*st+X+x; O[o]=C[o]; } }
}
