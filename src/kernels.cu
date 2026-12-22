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
DI void rd8w(const u8*p,u32&u,u32&v){ const size_t a=(size_t)p; const uint2*q=(const uint2*)(a&~(size_t)7); const uint2 x=q[0],y=q[1]; const int s=(a&3)*8; const bool o=a&4; const u32 m0=o?x.y:x.x,m1=o?y.x:x.y,m2=o?y.y:y.x; u=__funnelshift_r(m0,m1,s); v=__funnelshift_r(m1,m2,s); } // the same with two loads: faster where memory is the limit, but takes more registers
DI int part1(int v){v&=7;return (v&1)|((v&2)<<1)|((v&4)<<2);}
DI int zidx(int x,int y){return part1(x)|(part1(y)<<1);}
typedef long long i64; typedef unsigned long long u64;
DI i64 fx(float v){ return (i64)rintf(v*64.f); } // order-independent accumulation
DI float fl(i64 v){ return (float)v*(1.f/64); }
DI MV mk(int x,int y){ MV m; m.x=(short)x; m.y=(short)y; return m; }

// ---------- source / reference preparation ----------
#define P8 32
#define P4 64
__constant__ short F8S[16][8]={{0,0,0,128,0,0,0,0},{-2,2,-6,126,8,-2,2,0},{-2,6,-12,124,16,-6,4,-2},{-2,8,-18,120,26,-10,6,-2},{-4,10,-22,116,38,-14,6,-2},{-4,10,-22,108,48,-18,8,-2},{-4,10,-24,100,60,-20,8,-2},{-4,10,-24,90,70,-22,10,-2},{-4,12,-24,80,80,-24,12,-4},{-2,10,-22,70,90,-24,10,-4},{-2,8,-20,60,100,-24,10,-4},{-2,8,-18,48,108,-22,10,-4},{-2,6,-14,38,116,-22,10,-4},{-2,6,-10,26,120,-18,8,-2},{-2,4,-6,16,124,-12,6,-2},{0,2,-2,8,126,-6,2,-2}};
extern "C" __global__ void k_ds(const u8*s,int st,int W,int H,u8*d4,u8*d8,int S4,int S8,int H8P){ // padded 1/4 and 1/8 pyramids; d4,d8: origins
    int X=blockIdx.x*blockDim.x+threadIdx.x,Y=blockIdx.y*blockDim.y+threadIdx.y; if(X>=S8||Y>=H8P) return; int x=X-P8,y=Y-P8,t8=0;
    for(int j=0;j<2;j++)for(int i=0;i<2;i++){ int t=0; for(int v=0;v<4;v++){int yy=iclamp(y*8+j*4+v,0,H-1); for(int u=0;u<4;u++) t+=s[(size_t)yy*st+iclamp(x*8+i*4+u,0,W-1)];} d4[(ptrdiff_t)(y*2+j)*S4+x*2+i]=(t+8)>>4; t8+=t; }
    d8[(ptrdiff_t)y*S8+x]=(t8+32)>>6;
}
// Packed dot products. All interpolation weights are even, so half of each fits a signed byte and sum((2w)p)+2r>>n+1 = sum(wp)+r>>n.
#if __CUDA_ARCH__>=610 // the instructions exist from the later Pascal cards on
DI int dp4(u32 w,u32 px,int acc){ int o; asm("dp4a.s32.u32 %0,%1,%2,%3;":"=r"(o):"r"(w),"r"(px),"r"(acc)); return o; } // 4 signed byte weights, 4 unsigned pixels
DI int dp2l(u32 v,u32 w,int acc){ int o; asm("dp2a.lo.s32.s32 %0,%1,%2,%3;":"=r"(o):"r"(v),"r"(w),"r"(acc)); return o; } // two 16-bit values, weight bytes 0 and 1
DI u32 sq4(u32 a,u32 b,u32 acc){ const u32 d=__vabsdiffu4(a,b); u32 o; asm("dp4a.u32.u32 %0,%1,%1,%2;":"=r"(o):"r"(d),"r"(acc)); return o; } // acc + squared differences of four pixels
DI int dp2h(u32 v,u32 w,int acc){ int o; asm("dp2a.hi.s32.s32 %0,%1,%2,%3;":"=r"(o):"r"(v),"r"(w),"r"(acc)); return o; } // weight bytes 2 and 3
#else
DI int dp4(u32 w,u32 px,int acc){
    #pragma unroll
    for(int i=0;i<4;i++) acc+=(int)(signed char)(w>>(8*i))*(int)(px>>(8*i)&255);
    return acc; }
DI int dp2l(u32 v,u32 w,int acc){ return acc+(int)(short)v*(int)(signed char)w+((int)v>>16)*(int)(signed char)(w>>8); }
DI int dp2h(u32 v,u32 w,int acc){ return dp2l(v,w>>16,acc); }
DI u32 sq4(u32 a,u32 b,u32 acc){ const u32 d=__vabsdiffu4(a,b),x=d&255,y=d>>8&255,z=d>>16&255,w=d>>24; return acc+x*x+y*y+z*z+w*w; }
#endif
// Sub-pixel planes of reference frames are stored in tiles of 8x4 pixels, 32 bytes, the least the GPU fetches from memory; an 8x8 block touches about half as many of them as rows would. The four rows of a tile are of one parity (even rows in the first half of a plane), because larger blocks only look at every other row.
#define TILEF 1
DI size_t tof(int SY,size_t PZ,int xt,int y){ return TILEF?(size_t)(y&1)*(PZ/2)+(size_t)(y>>3)*(SY*4)+xt*32+(y>>1&3)*8:(size_t)(y>>2)*(SY*4)+xt*32+(y&3)*8; } // byte offset of the 8 pixels from column 8*xt on; x and y count from the padded corner
struct TP{ const u8*b; int x,y; }; // plane and position of a block
DI TP tpos(const FP&P,int r,MV v,int X,int Y){ TP q; q.b=P.refT[r]+(size_t)P.planeSz*(((v.y&7)>>1)*4+((v.x&7)>>1)); q.x=X+(v.x>>3)+PAD; q.y=Y+(v.y>>3)+PAD; return q; }
DI void tld(const FP&P,const TP&q,int i,uint2&u,uint2&v){ const uint2*k=(const uint2*)(q.b+tof(P.SY,P.planeSz,q.x>>3,q.y+i)); u=k[0]; v=k[4]; } // row i: the two aligned runs that contain it
struct TR{ const u8*p; int z; }; // the rows of one parity: f, f+2, f+4, ...
DI TR trb(const FP&P,const TP&q,int f){ const int y=q.y+f; TR e; e.p=q.b+((y&1)?P.planeSz>>1:0)+(q.x>>3)*32; e.z=y>>1; return e; }
DI void trl(const FP&P,const TR&e,int k,uint2&u,uint2&v){ const int z=e.z+k; const uint2*a=(const uint2*)(e.p+(z>>2)*(P.SY*4)+(z&3)*8); u=a[0]; v=a[4]; }
DI void tw3(int x,const uint2&u,const uint2&v,u32&m0,u32&m1,u32&m2){ const bool o=x&4; m0=o?u.y:u.x; m1=o?v.x:u.y; m2=o?v.y:v.x; } // three words from the one that holds pixel x on
DI void tal(int x,const uint2&u,const uint2&v,u32&a,u32&b){ u32 m0,m1,m2; tw3(x,u,v,m0,m1,m2); const int h=(x&3)*8; a=__funnelshift_r(m0,m1,h); b=__funnelshift_r(m1,m2,h); }
DI TP tposq(const FP&P,int r,MV v,int X,int Y){ TP q; q.b=P.refT[r]+(size_t)P.planeSz*((v.y&4)>>1|(v.x&4)>>2); q.x=X+(v.x>>3)+PAD; q.y=Y+(v.y>>3)+PAD; return q; } // the noise filter keeps only the four half-pel planes
DI int tpixq(const FP&P,int r,MV v,int X,int Y){ const TP q=tposq(P,r,v,X,Y); return q.b[tof(P.SY,P.planeSz,q.x>>3,q.y)+(q.x&7)]; }
DI int tpix(const FP&P,int r,MV v,int X,int Y){ const TP q=tpos(P,r,v,X,Y); return q.b[tof(P.SY,P.planeSz,q.x>>3,q.y)+(q.x&7)]; }
DI void trow(const FP&P,const TP&q,int i,u32&a,u32&b){ uint2 u,v; tld(P,q,i,u,v); tal(q.x,u,v,a,b); }
// the filters as packW gives them: halved, a byte each
__constant__ uint2 F8P[16]={{0x40000000u,0x00000000u},{0x3ffd0100u,0x0000ff04u},{0x3dfb0100u,0x0000fe09u},{0x3afa0100u,0x0001fc0eu},{0x37f90100u,0x0001fb13u},{0x33f90100u,0x0001fa18u},{0x2ff80100u,0x0001fa1du},{0x2af90100u,0x0001fa21u},{0x26f90100u,0x0001f926u},{0x21fa0100u,0x0001f92au},{0x1dfa0100u,0x0001f82fu},{0x18fa0100u,0x0001f933u},{0x13fb0100u,0x0001f937u},{0x0efc0100u,0x0001fa3au},{0x09fe0000u,0x0001fb3du},{0x04ff0000u,0x0001fd3fu}};
__constant__ uint2 F4P[16]={{0x40000000u,0x00000000u},{0x3ffe0000u,0x0000ff04u},{0x3dfc0000u,0x0000fe09u},{0x3afb0000u,0x0000fd0eu},{0x37fa0000u,0x0000fc13u},{0x33fa0000u,0x0000fb18u},{0x2ff90000u,0x0000fb1du},{0x2afa0000u,0x0000fb21u},{0x26fa0000u,0x0000fa26u},{0x21fb0000u,0x0000fa2au},{0x1dfb0000u,0x0000f92fu},{0x18fb0000u,0x0000fa33u},{0x13fc0000u,0x0000fa37u},{0x0efd0000u,0x0000fb3au},{0x09fe0000u,0x0000fc3du},{0x04ff0000u,0x0000fe3fu}};
__constant__ uint2 F8SP[16]={{0x40000000u,0x00000000u},{0x3ffd01ffu,0x0001ff04u},{0x3efa03ffu,0xff02fd08u},{0x3cf704ffu,0xff03fb0du},{0x3af505feu,0xff03f913u},{0x36f505feu,0xff04f718u},{0x32f405feu,0xff04f61eu},{0x2df405feu,0xff05f523u},{0x28f406feu,0xfe06f428u},{0x23f505ffu,0xfe05f42du},{0x1ef604ffu,0xfe05f432u},{0x18f704ffu,0xfe05f536u},{0x13f903ffu,0xfe05f53au},{0x0dfb03ffu,0xff04f73cu},{0x08fd02ffu,0xff03fa3eu},{0x04ff0100u,0xff01fd3fu}};
DI u32 packW(const short*f){ return (u32)(f[0]>>1&255)|(u32)(f[1]>>1&255)<<8|(u32)(f[2]>>1&255)<<16|(u32)(f[3]>>1&255)<<24; }
DI u32 lo16(u32 a,u32 b){ return __byte_perm(a,b,0x5410); } DI u32 hi16(u32 a,u32 b){ return __byte_perm(a,b,0x7632); } DI u32 hl16(u32 a,u32 b){ return __byte_perm(a,b,0x5432); }
// Sub-pixel planes (half: only the half-pel ones) in one pass, so no intermediate image goes through video memory. Each thread walks 16 rows down a 4-pixel column.
DI void hrow(const u8*s,int st,int W,int H,int x,int y,u32 f0,u32 f1,u32*w){ const u8*r=s+(size_t)iclamp(y,0,H-1)*st; u32 a,b,c;
    if(x>=4&&x+8<=W){ const u32*q=(const u32*)(r+x-4); a=q[0]; b=q[1]; c=q[2]; }
    else { a=b=c=0; for(int k=0;k<4;k++){ a|=(u32)r[iclamp(x-4+k,0,W-1)]<<(8*k); b|=(u32)r[iclamp(x+k,0,W-1)]<<(8*k); c|=(u32)r[iclamp(x+4+k,0,W-1)]<<(8*k); } }
    int o[4];
    #pragma unroll
    for(int i=0;i<4;i++){ const u32 l=i<3?__funnelshift_r(a,b,8*(i+1)):b,h=i<3?__funnelshift_r(b,c,8*(i+1)):c; o[i]=dp4(f1,h,dp4(f0,l,2))>>2; }
    w[0]=(o[0]&0xffff)|(u32)o[1]<<16; w[1]=(o[2]&0xffff)|(u32)o[3]<<16; }
extern "C" __global__ void __launch_bounds__(64,10) k_sub(const u8*s,int st,int W,int H,u8*o,int SY,int HP,int half){
    int X=(blockIdx.x*blockDim.x+threadIdx.x)*4,Y0=blockIdx.y*16,x=X-PAD; if(X>=SY) return; size_t P=(size_t)SY*HP;
    u32 f0[4],f1[4];
    #pragma unroll
    for(int i=0;i<4;i++){ const short*w=half&2?F8S[i*4]:F8[i*4]; f0[i]=packW(w); f1[i]=packW(w+4); }
    #pragma unroll
    for(int fx=0;fx<4;fx++) if(!(half&1)||!(fx&1)){ u32 w[8][2];
        #pragma unroll
        for(int k=0;k<7;k++) hrow(s,st,W,H,x,Y0+k-3-PAD,f0[fx],f1[fx],w[k]);
        for(int Y1=Y0;Y1<Y0+16;Y1+=8){ u32 kp[4][8];
          #pragma unroll
          for(int yy=0;yy<8;yy++){ const int Y=Y1+yy; hrow(s,st,W,H,x,Y+4-PAD,f0[fx],f1[fx],w[7]);
            u32 q[4][4]; // pixel i of rows 2k and 2k+1 in one word
            #pragma unroll
            for(int k=0;k<4;k++){ q[0][k]=lo16(w[2*k][0],w[2*k+1][0]); q[1][k]=hi16(w[2*k][0],w[2*k+1][0]); q[2][k]=lo16(w[2*k][1],w[2*k+1][1]); q[3][k]=hi16(w[2*k][1],w[2*k+1][1]); }
            #pragma unroll
            for(int fy=0;fy<4;fy++) if(!(half&1)||!(fy&1)){ u32 v=0;
                #pragma unroll
                for(int i=0;i<4;i++) v|=(u32)px8(dp2h(q[i][3],f1[fy],dp2l(q[i][2],f1[fy],dp2h(q[i][1],f0[fy],dp2l(q[i][0],f0[fy],512))))>>10)<<(8*i);
                kp[fy][yy]=v; if(!fx&&!fy) *(u32*)(o+(half&1?4:16)*P+(size_t)Y*SY+X)=v; } // full-pel also in rows
            #pragma unroll
            for(int k=0;k<7;k++){ w[k][0]=w[k+1][0]; w[k][1]=w[k+1][1]; } }
          { const int od=threadIdx.x&1; // two threads share a tile: they swap halves, so that each writes two whole rows of it, 16 bytes at once
            #pragma unroll
            for(int fy=0;fy<4;fy++) if(!(half&1)||!(fy&1))
                #pragma unroll
                for(int f=0;f<2;f++){ const u32*k=kp[fy]+f; const u32 a0=od?k[4]:k[0],a1=od?k[6]:k[2],b0=__shfl_xor_sync(0xffffffffu,od?k[0]:k[4],1),b1=__shfl_xor_sync(0xffffffffu,od?k[2]:k[6],1);
                    *(uint4*)(o+(half&1?fy+(fx>>1):fy*4+fx)*P+tof(SY,P,X>>3,Y1+f)+od*16)=od?make_uint4(b0,a0,b1,a1):make_uint4(a0,b0,a1,b1); } } } }
}

DI u32 to8x4(u32 a,u32 b){ const u32 m=0x01ff01ff; a=(a+0x00020002)>>2&m; b=(b+0x00020002)>>2&m; a-=a>>8&0x00010001; b-=b>>8&0x00010001; return __byte_perm(a,b,0x6420); } // rounded to 8 bits; only 256 is out of range
extern "C" __global__ void k_to8(const PX*s,u8*d,int n){ const int k=(blockIdx.x*blockDim.x+threadIdx.x)*16; if(k>=n||BD==8) return; const uint4 a=((const uint4*)(s+k))[0],b=((const uint4*)(s+k))[1]; *(uint4*)(d+k)=make_uint4(to8x4(a.x,a.y),to8x4(a.z,a.w),to8x4(b.x,b.y),to8x4(b.z,b.w)); }
extern "C" __global__ void k_gain(const u8*s,u8*d,int n,float a,float b){ int k=(blockIdx.x*blockDim.x+threadIdx.x)*4; if(k<n){ const u32 w=*(const u32*)(s+k); u32 o=0; for(int i=0;i<32;i+=8) o|=(u32)iclamp((int)floorf(a*(w>>i&255)+b+0.5f),0,255)<<i; *(u32*)(d+k)=o; } } // the source at the brightness of a reference, for motion search in fades
extern "C" __global__ void k_padc(const PX*s,int st,int W,int H,PX*o,int SC,int HP,int pad){ // 16 bytes per thread
    const int N=16/(int)sizeof(PX),X=(blockIdx.x*blockDim.x+threadIdx.x)*N,Y=blockIdx.y*blockDim.y+threadIdx.y,x=X-pad; if(X>=SC||Y>=HP) return; const PX*q=s+(size_t)iclamp(Y-pad,0,H-1)*st; PX*d=o+(size_t)Y*SC+X;
    if(x>=0&&x+N<=W) *(uint4*)d=*(const uint4*)(q+x); else for(int i=0;i<N;i++) d[i]=q[iclamp(x+i,0,W-1)];
}

// Copy between host and device memory inside the compute queue: the copy engine is one queue for all streams, so a copy that waits there would hold up the other lane.
extern "C" __global__ void k_copy(u32*d,const u32*s,int n){ const int i=(blockIdx.x*blockDim.x+threadIdx.x)*4; if(i+4<=n&&!(((size_t)d|(size_t)s)&15)) *(uint4*)(d+i)=*(const uint4*)(s+i); else for(int k=i;k<i+4&&k<n;k++) d[k]=s[k]; }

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
    int gw=P.WA/32,gh=P.HA/32,b=blockIdx.x,bx=b%gw,by=b/gw,r=blockIdx.y,t=threadIdx.x,S=P.S4; __shared__ __align__(16) u32 cur[48]; __shared__ MV cc[6]; __shared__ int ncc[1]; int ox=bx*8-2,oy=by*8-2;
    if(t<36) cur[t/3*4+t%3]=ld4(P.s4+(oy+t/3)*S+ox+(t%3)*4);
    if(!t){ s_best[0]=0xffffffff; MV*h=P.hme[r]; cc[0]=h[b]; cc[1]=bx>1?h[b-2]:h[b]; cc[2]=bx<gw-2?h[b+2]:h[b]; cc[3]=by>1?h[b-2*gw]:h[b]; cc[4]=by<gh-2?h[b+2*gw]:h[b]; cc[5]=mk(0,0); int n=1; for(int i=1;i<6;i++){ bool d=false; for(int j=0;j<n;j++) d|=cc[j].x==cc[i].x&&cc[j].y==cc[i].y; if(!d) cc[n++]=cc[i]; } ncc[0]=n; }
    SYNC; const int n7=ncc[0]*7; u32 best=0xffffffff; const u8*R=P.r4[r]+oy*S+ox;
    for(int c=t;c<n7;c+=blockDim.x){ const MV m=cc[c/7]; const int dy=m.y+c%7-3; const size_t z=(size_t)(R+dy*S+m.x-3); const u8*w=(const u8*)(z&~(size_t)7); const bool o=z&4; const int sh=(z&3)*8; u32 a[7]={0,0,0,0,0,0,0}; // a thread takes the seven positions of one row: they share their pixels
        #pragma unroll
        for(int i=0;i<12;i++){ const uint2*q=(const uint2*)(w+i*S); const uint2 q0=q[0],q1=q[1],q2=q[2],q3=q[3]; const uint4 e=*(const uint4*)(cur+4*i);
            const u32 w0=o?q0.y:q0.x,w1=o?q1.x:q0.y,w2=o?q1.y:q1.x,w3=o?q2.x:q1.y,w4=o?q2.y:q2.x,w5=o?q3.x:q2.y; const u32 p[5]={__funnelshift_r(w0,w1,sh),__funnelshift_r(w1,w2,sh),__funnelshift_r(w2,w3,sh),__funnelshift_r(w3,w4,sh),__funnelshift_r(w4,w5,sh)};
            #pragma unroll
            for(int k=0;k<7;k++){ const u32*v=p+(k>>2); const int h=(k&3)*8; a[k]+=__vsadu4(e.x,__funnelshift_r(v[0],v[1],h))+__vsadu4(e.y,__funnelshift_r(v[1],v[2],h))+__vsadu4(e.z,__funnelshift_r(v[2],v[3],h)); } }
        #pragma unroll
        for(int k=0;k<7;k++){ const u32 v=((a[k]*2+abs(m.x+k-3)+abs(dy))<<10)|(c/7*49+c%7*7+k); if(v<best) best=v; } }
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
    const u8*S=P.src8+(size_t)y0*P.WA+x0,*Q=P.refY[r]+(y0+c.y-R)*P.SY+x0+c.x-R; const int T=blockDim.x,sk=(int)((size_t)Q&3),NR=32+2*R,NW=9+((3+2*R)>>2); __shared__ __align__(8) u32 sw[32*8]; __shared__ u32 rw[46*13]; const u32*qa=(const u32*)(Q-sk);
    for(int k=t;k<256;k+=T) sw[k]=((const u32*)(S+(k>>3)*P.WA))[k&7];
    for(int k=t;k<NR*13;k+=T) if(k%13<NW) rw[k]=*(const u32*)((const u8*)qa+(ptrdiff_t)(k/13)*P.SY+(k%13)*4); // fixed pitch: no real division per word; odd: rows on different banks
    SYNC;
    for(int k=t;k<D*4;k+=T){ const int dy=k>>2,v=k&3; u32 a[5][4];
        #pragma unroll
        for(int d=0;d<5;d++)
            #pragma unroll
            for(int n=0;n<4;n++) a[d][n]=0;
        for(int j=0;j<8;j+=1+P.isub){ const u32*q=rw+(dy+v*8+j)*13; const uint2*z=(const uint2*)(sw+(v*8+j)*8); u32 w[10];
            #pragma unroll
            for(int n=0;n<10;n++) w[n]=q[n];
            const uint2 z4[4]={z[0],z[1],z[2],z[3]};
            #pragma unroll
            for(int d=0;d<5;d++) if(d<D){ const int o=sk+d,h=(o&3)*8; const bool f=o>3; u32 w0=f?w[1]:w[0];
                #pragma unroll
                for(int n=0;n<4;n++){ const u32 w1=f?w[2*n+2]:w[2*n+1],w2=f?w[2*n+3]:w[2*n+2]; a[d][n]+=__vsadu4(z4[n].x,__funnelshift_r(w0,w1,h))+__vsadu4(z4[n].y,__funnelshift_r(w1,w2,h)); w0=w2; } } }
        #pragma unroll
        for(int d=0;d<5;d++) if(d<D)
            #pragma unroll
            for(int n=0;n<4;n++) cs[(dy*D+d)*21+(v>>1)*8+(n>>1)*4+(v&1)*2+(n&1)]=a[d][n]<<P.isub; }
    SYNC;
    for(int k=t;k<D*D;k+=T){ u32*q=cs+k*21; const int pen=(int)(P.lamSad*(mvlen(k%D-R)+mvlen(k/D-R))); u32 s32=0;
        #pragma unroll
        for(int m=0;m<4;m++){ u32 h=0;
            #pragma unroll
            for(int n=0;n<4;n++){ const u32 e=q[m*4+n]; h+=e; q[m*4+n]=((e+pen)<<8)|k; }
            s32+=h; q[16+m]=((h+pen)<<8)|k; }
        q[20]=((s32+pen)<<8)|k; }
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
// The noise filter only has the half-pel planes: quarter positions are averages of two of them, as in H.264. qpair: the two positions
DI bool qpair(MV v,MV&a,MV&b){ const int x=(v.x&7)>>1,y=(v.y&7)>>1; a=b=v; if(!((x|y)&1)) return false; if(x&y&1){ a=mk(v.x+(2-x)*2,v.y+(y==1?-2:2)); b=mk(v.x+(x==1?-2:2),v.y+(2-y)*2); } else if(x&1){ a.x-=2; b.x+=2; } else { a.y-=2; b.y+=2; } return true; }
DI u32 avg4(u32 a,u32 b){ return (a|b)-(((a^b)>>1)&0x7f7f7f7f); }
// Launch bounds here and below: groups that should fit on a multiprocessor at once. The compiler then uses fewer registers; steps that wait for memory gain 4 to 18 %, measured one by one.
extern "C" __global__ void __launch_bounds__(256,4) k_refine(FP P,int pass,int s0,int ns,int gated){ // candidate merge + subpel refinement; id = (sb*ns + size-s0)*2 + ref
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
    __shared__ MV cen[64]; __shared__ u8 dg[64]; for(int bt=0;bt<4;bt++){ int c0=bt==0?0:bt==1?11:19,nc=bt==0?(pass==1?7:(s?11:8)):bt==1?8:bt==2?4:1; if((pass==0&&bt>=2)||(pass==1&&(bt==1||P.hpel))&&bt||(pass==2&&bt>=2&&P.hpel)||(bt==1&&P.nohalf)||(pass==4&&bt&&(bt<2||!P.q64))) continue; /* pass 4: 64x64 takes the best finished vector of its quarters */ /* quarter-pel: the four straight neighbours, then the diagonal between the better ones */ /* pass 2: both in one */
        for(int i=t;i<nc*nb;i+=T){ int c=c0+i/nb,b=i%nb,bx=(b%n)<<s,by=(b/n)<<s,x=(SX+bx)>>s,y=(SYy+by)>>s; MV v; // candidate vectors
            if(c<11){ switch(c){ case 0:v=f[y*gw+x];break; case 1:v=f[y*gw+max(x-1,0)];break; case 2:v=f[y*gw+min(x+1,gw-1)];break; case 3:v=f[max(y-1,0)*gw+x];break; case 4:v=f[min(y+1,gh-1)*gw+x];break; case 5:v=prd[b];break;
                    case 6:v=s<3?in[fidx(P,s+1,SX+bx,SYy+by)]:mk(0,0);break; default: if(s>0){ int q=c-7,h=1<<(s-1); v=in[fidx(P,s-1,SX+bx+(q&1)*h,SYy+by+(q>>1)*h)]; } else v=mk(0,0); } }
            else if(bt==2){ const int k=c-19; v=mk(cur[b].x+(k==1?-2:k==2?2:0),cur[b].y+(k==0?-2:k==3?2:0)); if(!k) cen[b]=cur[b]; } else if(bt==3) v=mk(cen[b].x+(dg[b]&1?2:-2),cen[b].y+(dg[b]&2?2:-2));
            else { int st=c<19?4:2,k=(c-11)&7; if(k>=4)k++; v=mk(cur[b].x+(k%3-1)*st,cur[b].y+(k/3-1)*st); }
            if(!mvok(P,(SX+bx)*8,(SYy+by)*8,8<<s,v.x,v.y)||!use(b)) v=mk(-32768,0); cv[i]=v; }
        SYNC;
        if(!bt){ if(!t) nu[0]=0; if(t<nb) dm[t]=0; SYNC; // neighbours often agree: test each vector once. dm: bit c set = first occurrence of candidate c
            for(int i=t;i<nc*nb;i+=T){ int c=i/nb,b=i%nb; const u32 v=*(u32*)&cv[i]; bool dup=cv[i].x==-32768; for(int j=0;j<c&&!dup;j++) dup=*(u32*)&cv[j*nb+b]==v; if(!dup) atomicOr(&dm[b],1u<<c); }
            SYNC; if(t<nb){ int u=0; for(u32 m=dm[t];m;m&=m-1){ int c=__ffs(m)-1; if(u!=c) cv[u*nb+t]=cv[c*nb+t]; u++; } for(int c=u;c<nc;c++) cv[c*nb+t]=mk(-32768,0); atomicMax(&nu[0],u); } SYNC; nc=nu[0]; SYNC; }
        if(bt==1&&!mine) ; else if(bt==1){ // the half-pel ring: left/right neighbours are one pixel apart in the same plane, up/down one row, so each thread reads once for two candidates
            const MV m=cur[bi]; const int vx=q4==3?m.x:m.x-4,vy=q4==1?m.y:q4==2?m.y+4:m.y-4; static const u8 ca[4]={0,3,5,1},cb[4]={2,4,7,6}; u32 a=0,b=0;
            const TP q=tpos(P,r,mk(vx,vy),(SX+cx)*8,(SYy+cy)*8); const int h=(q.x&3)*8,step=s?2:1; auto row=[&](int y,u32&x0,u32&x1,u32&x2){ uint2 u,v; tld(P,q,y,u,v); tw3(q.x,u,v,x0,x1,x2); };
            if(q4<3){
                #pragma unroll
                for(int i=0;i<8;i+=2){ u32 x0,x1,x2; row(i,x0,x1,x2); a+=__vsadu4(src[2*i],__funnelshift_r(x0,x1,h))+__vsadu4(src[2*i+1],__funnelshift_r(x1,x2,h)); b+=__vsadu4(src[2*i],__funnelshift_rc(x0,x1,h+8))+__vsadu4(src[2*i+1],__funnelshift_rc(x1,x2,h+8));
                    if(!s){ row(i+1,x0,x1,x2); a+=__vsadu4(src[2*i+2],__funnelshift_r(x0,x1,h))+__vsadu4(src[2*i+3],__funnelshift_r(x1,x2,h)); b+=__vsadu4(src[2*i+2],__funnelshift_rc(x0,x1,h+8))+__vsadu4(src[2*i+3],__funnelshift_rc(x1,x2,h+8)); } } }
            else {
                #pragma unroll
                for(int i=0;i<=8;i++){ if(s&&i==8) continue; u32 x0,x1,x2; row(i,x0,x1,x2); const u32 u=__funnelshift_r(x0,x1,h),v=__funnelshift_r(x1,x2,h); if(i<8&&!(i&(step-1))) a+=__vsadu4(src[2*(i&7)],u)+__vsadu4(src[2*(i&7)+1],v); if(i&&!((i-1)&(step-1))) b+=__vsadu4(src[2*(i-1)],u)+__vsadu4(src[2*(i-1)+1],v); } }
            if(s){ a*=2; b*=2; } sc8[ca[q4]][cy*8+cx]=a; sc8[cb[q4]][cy*8+cx]=b; }
        else for(int c=q4;c<nc;c+=4){ MV v=cv[c*nb+bi]; u32 a=1<<20; if(v.x!=-32768){ a=0; const TP q=tpos(P,r,v,(SX+cx)*8,(SYy+cy)*8);
{ const TR e=trb(P,q,0); uint2 x[4],w[4];
                    #pragma unroll
                    for(int i=0;i<4;i++) trl(P,e,i,x[i],w[i]);
                    #pragma unroll
                    for(int i=0;i<4;i++){ u32 k0,k1; tal(q.x,x[i],w[i],k0,k1); a+=__vsadu4(src[4*i+0],k0)+__vsadu4(src[4*i+1],k1); } } if(s) a*=2; else { const TR e=trb(P,q,1); uint2 x[4],w[4];
                    #pragma unroll
                    for(int i=0;i<4;i++) trl(P,e,i,x[i],w[i]);
                    #pragma unroll
                    for(int i=0;i<4;i++){ u32 k0,k1; tal(q.x,x[i],w[i],k0,k1); a+=__vsadu4(src[4*i+2],k0)+__vsadu4(src[4*i+3],k1); } } } sc8[c][cy*8+cx]=a; }
        SYNC;
        const int e=s>1?1<<s:0; if(e){ for(int i=t;i<nc*8*n;i+=T){ const int k=i%(8*n); u32*q=&sc8[i/(8*n)][(k>>(3-s))*8+(k&(n-1))*e]; u32 a=q[0]+q[1]+q[2]+q[3]; if(s==3) a+=q[4]+q[5]+q[6]+q[7]; q[0]=a; } SYNC; }
        for(int i=t;i<nc*nb;i+=T){ int c=i/nb,b=i%nb,bx=(b%n)<<s,by=(b/n)<<s; u32 a=0; const u32*q=&sc8[c][by*8+bx]; if(e) for(int v=0;v<e;v++) a+=q[v*8]; else if(s) a=q[0]+q[1]+q[8]+q[9]; else a=q[0]; MV v=cv[i],p=prd[b]; int d=(v.x!=p.x||v.y!=p.y)?3+mvlen((v.x-p.x)>>1)+mvlen((v.y-p.y)>>1):0; cst[i]=(int)a+(int)(P.lamSad*d); }
        SYNC;
        if(t<nb){ if(bt==2) dg[t]=(u8)((cst[2*nb+t]<cst[nb+t])|(cst[3*nb+t]<cst[t])<<1); int bk=cost[t]; MV bv=cur[t]; for(int c=0;c<nc;c++){ int k=cst[c*nb+t]; if(k<bk&&cv[c*nb+t].x!=-32768){ bk=k; bv=cv[c*nb+t]; } } cost[t]=bk; cur[t]=bv; }
        SYNC; }
    if(t<nb) out[P.fofs[s]+((SYy>>s)+t/n)*gw+(SX>>s)+t%n]=cur[t];
}

extern "C" __global__ void __launch_bounds__(256,4) k_refineq(FP P,int pass,int s0,int ns,int gated){ // candidate merge + subpel refinement; id = (sb*ns + size-s0)*2 + ref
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
    __shared__ MV cen[64]; __shared__ u8 dg[64]; for(int bt=0;bt<4;bt++){ int c0=bt==0?0:bt==1?11:19,nc=bt==0?(pass==1?7:(s?11:8)):bt==1?8:bt==2?4:1; if((pass==0&&bt>=2)||(pass==1&&(bt==1||P.hpel))&&bt||(pass==2&&bt>=2&&P.hpel)||(bt==1&&P.nohalf)||(pass==4&&bt&&(bt<2||!P.q64))) continue; /* pass 4: 64x64 takes the best finished vector of its quarters */ /* quarter-pel: the four straight neighbours, then the diagonal between the better ones */ /* pass 2: both in one */
        for(int i=t;i<nc*nb;i+=T){ int c=c0+i/nb,b=i%nb,bx=(b%n)<<s,by=(b/n)<<s,x=(SX+bx)>>s,y=(SYy+by)>>s; MV v; // candidate vectors
            if(c<11){ switch(c){ case 0:v=f[y*gw+x];break; case 1:v=f[y*gw+max(x-1,0)];break; case 2:v=f[y*gw+min(x+1,gw-1)];break; case 3:v=f[max(y-1,0)*gw+x];break; case 4:v=f[min(y+1,gh-1)*gw+x];break; case 5:v=prd[b];break;
                    case 6:v=s<3?in[fidx(P,s+1,SX+bx,SYy+by)]:mk(0,0);break; default: if(s>0){ int q=c-7,h=1<<(s-1); v=in[fidx(P,s-1,SX+bx+(q&1)*h,SYy+by+(q>>1)*h)]; } else v=mk(0,0); } }
            else if(bt==2){ const int k=c-19; v=mk(cur[b].x+(k==1?-2:k==2?2:0),cur[b].y+(k==0?-2:k==3?2:0)); if(!k) cen[b]=cur[b]; } else if(bt==3) v=mk(cen[b].x+(dg[b]&1?2:-2),cen[b].y+(dg[b]&2?2:-2));
            else { int st=c<19?4:2,k=(c-11)&7; if(k>=4)k++; v=mk(cur[b].x+(k%3-1)*st,cur[b].y+(k/3-1)*st); }
            if(!mvok(P,(SX+bx)*8,(SYy+by)*8,8<<s,v.x,v.y)||!use(b)) v=mk(-32768,0); cv[i]=v; }
        SYNC;
        if(!bt){ if(!t) nu[0]=0; if(t<nb) dm[t]=0; SYNC; // neighbours often agree: test each vector once. dm: bit c set = first occurrence of candidate c
            for(int i=t;i<nc*nb;i+=T){ int c=i/nb,b=i%nb; const u32 v=*(u32*)&cv[i]; bool dup=cv[i].x==-32768; for(int j=0;j<c&&!dup;j++) dup=*(u32*)&cv[j*nb+b]==v; if(!dup) atomicOr(&dm[b],1u<<c); }
            SYNC; if(t<nb){ int u=0; for(u32 m=dm[t];m;m&=m-1){ int c=__ffs(m)-1; if(u!=c) cv[u*nb+t]=cv[c*nb+t]; u++; } for(int c=u;c<nc;c++) cv[c*nb+t]=mk(-32768,0); atomicMax(&nu[0],u); } SYNC; nc=nu[0]; SYNC; }
        if(bt==1&&!mine) ; else if(bt==1){ // the half-pel ring: left/right neighbours are one pixel apart in the same plane, up/down one row, so each thread reads once for two candidates
            const MV m=cur[bi]; const int vx=q4==3?m.x:m.x-4,vy=q4==1?m.y:q4==2?m.y+4:m.y-4; static const u8 ca[4]={0,3,5,1},cb[4]={2,4,7,6}; u32 a=0,b=0;
            const TP q=tposq(P,r,mk(vx,vy),(SX+cx)*8,(SYy+cy)*8); const int h=(q.x&3)*8,step=s?2:1; auto row=[&](int y,u32&x0,u32&x1,u32&x2){ uint2 u,v; tld(P,q,y,u,v); tw3(q.x,u,v,x0,x1,x2); };
            if(q4<3){
                #pragma unroll
                for(int i=0;i<8;i+=2){ u32 x0,x1,x2; row(i,x0,x1,x2); a+=__vsadu4(src[2*i],__funnelshift_r(x0,x1,h))+__vsadu4(src[2*i+1],__funnelshift_r(x1,x2,h)); b+=__vsadu4(src[2*i],__funnelshift_rc(x0,x1,h+8))+__vsadu4(src[2*i+1],__funnelshift_rc(x1,x2,h+8));
                    if(!s){ row(i+1,x0,x1,x2); a+=__vsadu4(src[2*i+2],__funnelshift_r(x0,x1,h))+__vsadu4(src[2*i+3],__funnelshift_r(x1,x2,h)); b+=__vsadu4(src[2*i+2],__funnelshift_rc(x0,x1,h+8))+__vsadu4(src[2*i+3],__funnelshift_rc(x1,x2,h+8)); } } }
            else {
                #pragma unroll
                for(int i=0;i<=8;i++){ if(s&&i==8) continue; u32 x0,x1,x2; row(i,x0,x1,x2); const u32 u=__funnelshift_r(x0,x1,h),v=__funnelshift_r(x1,x2,h); if(i<8&&!(i&(step-1))) a+=__vsadu4(src[2*(i&7)],u)+__vsadu4(src[2*(i&7)+1],v); if(i&&!((i-1)&(step-1))) b+=__vsadu4(src[2*(i-1)],u)+__vsadu4(src[2*(i-1)+1],v); } }
            if(s){ a*=2; b*=2; } sc8[ca[q4]][cy*8+cx]=a; sc8[cb[q4]][cy*8+cx]=b; }
        else for(int c=q4;c<nc;c+=4){ MV v=cv[c*nb+bi]; u32 a=1<<20; if(v.x!=-32768){ a=0; MV va,vb; const bool two=qpair(v,va,vb); const TP qa=tposq(P,r,va,(SX+cx)*8,(SYy+cy)*8),qb=tposq(P,r,vb,(SX+cx)*8,(SYy+cy)*8);
                { const TR ea=trb(P,qa,0),eb=trb(P,qb,0);
                    #pragma unroll
                    for(int i=0;i<4;i++){ uint2 u,w; u32 k0,k1; trl(P,ea,i,u,w); tal(qa.x,u,w,k0,k1); if(two){ u32 l0,l1; trl(P,eb,i,u,w); tal(qb.x,u,w,l0,l1); k0=avg4(k0,l0); k1=avg4(k1,l1); } a+=__vsadu4(src[4*i+0],k0)+__vsadu4(src[4*i+1],k1); } } if(s) a*=2; else { const TR ea=trb(P,qa,1),eb=trb(P,qb,1);
                    #pragma unroll
                    for(int i=0;i<4;i++){ uint2 u,w; u32 k0,k1; trl(P,ea,i,u,w); tal(qa.x,u,w,k0,k1); if(two){ u32 l0,l1; trl(P,eb,i,u,w); tal(qb.x,u,w,l0,l1); k0=avg4(k0,l0); k1=avg4(k1,l1); } a+=__vsadu4(src[4*i+2],k0)+__vsadu4(src[4*i+3],k1); } } } sc8[c][cy*8+cx]=a; }
        SYNC;
        const int e=s>1?1<<s:0; if(e){ for(int i=t;i<nc*8*n;i+=T){ const int k=i%(8*n); u32*q=&sc8[i/(8*n)][(k>>(3-s))*8+(k&(n-1))*e]; u32 a=q[0]+q[1]+q[2]+q[3]; if(s==3) a+=q[4]+q[5]+q[6]+q[7]; q[0]=a; } SYNC; }
        for(int i=t;i<nc*nb;i+=T){ int c=i/nb,b=i%nb,bx=(b%n)<<s,by=(b/n)<<s; u32 a=0; const u32*q=&sc8[c][by*8+bx]; if(e) for(int v=0;v<e;v++) a+=q[v*8]; else if(s) a=q[0]+q[1]+q[8]+q[9]; else a=q[0]; MV v=cv[i],p=prd[b]; int d=(v.x!=p.x||v.y!=p.y)?3+mvlen((v.x-p.x)>>1)+mvlen((v.y-p.y)>>1):0; cst[i]=(int)a+(int)(P.lamSad*d); }
        SYNC;
        if(t<nb){ if(bt==2) dg[t]=(u8)((cst[2*nb+t]<cst[nb+t])|(cst[3*nb+t]<cst[t])<<1); int bk=cost[t]; MV bv=cur[t]; for(int c=0;c<nc;c++){ int k=cst[c*nb+t]; if(k<bk&&cv[c*nb+t].x!=-32768){ bk=k; bv=cv[c*nb+t]; } } cost[t]=bk; cur[t]=bv; }
        SYNC; }
    if(t<nb) out[P.fofs[s]+((SYy>>s)+t/n)*gw+(SX>>s)+t%n]=cur[t];
}

extern "C" __global__ void k_stat(FP P,int*o){ // motion-compensated residual energy per 16x16 (source vs source)
    int g=blockIdx.x,t=threadIdx.x,gw=P.WA/16,x=g%gw,y=g/gw; __shared__ int a[1]; if(!t) a[0]=0; SYNC; MV v=P.mvA[0][P.fofs[1]+g]; MV va,vb; const bool two=P.tfq&&qpair(v,va,vb); int e=0;
    for(int k=t;k<256;k+=blockDim.x){ int X=x*16+(k&15),Y=y*16+(k>>4); const int p=two?(tpixq(P,0,va,X,Y)+tpixq(P,0,vb,X,Y)+1)>>1:tpixq(P,0,v,X,Y),d=(int)P.src8[(size_t)Y*P.WA+X]-p; e+=d*d; }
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
DI float psi(float c,float lq){ const float e=c*c; return c<0.6f?e:fminf(e,lq*(5.f+2.f*(__int2float_rn(__float_as_int(c*(1.f/0.6f)))*1.1920929e-7f-126.9427f))); } // estimated distortion + rate of one coefficient, both in units of the squared quantiser step
DI int sseCell(const u32*a,const u32*p){ int s=0;
    #pragma unroll
    for(int i=0;i<16;i++) s=(int)sq4(a[i],p[i],s);
    return s; }
// As satdCols, but also the energy; add(cell,sum|H|/8,sum of squared differences)
template<class F> DI void estCols(short*df,int t,int T,float iq,float lq,F add){
    for(int k=t;k<512;k+=T){ short*p=df+(k>>6)*512+(k&63); int v[8],a=0,z=0;
        #pragma unroll
        for(int i=0;i<8;i++) v[i]=p[i*64];
        had8(v);
        #pragma unroll
        for(int i=0;i<8;i++){ const int c=abs(v[i]); a+=c; z+=c*c; }
        ((unsigned short*)p)[0]=(unsigned short)a; ((unsigned short*)p)[64]=(unsigned short)min((z+32)>>6,65535); }
    SYNC; for(int k=t;k<64;k+=T){ const unsigned short*p=(const unsigned short*)df+(k>>3)*512+(k&7)*8; int j=4,z=0;
        #pragma unroll
        for(int i=0;i<8;i++){ j+=p[i]; z+=p[64+i]; }
        add(k,j>>3,z); } }
DI void cellSrc(const FP&P,int X,int Y,u32*a){ const u32*S=(const u32*)(P.src8+(size_t)Y*P.WA+X); const int W4=P.WA/4;
    #pragma unroll
    for(int i=0;i<8;i++){ a[2*i]=S[i*W4]; a[2*i+1]=S[i*W4+1]; } }
DI void cellRef(const FP&P,int r,MV m,int X,int Y,u32*p){ const TP q=tpos(P,r,m,X,Y);
    #pragma unroll
    for(int f=0;f<2;f++){ const TR e=trb(P,q,f);
        #pragma unroll
        for(int i=0;i<4;i++){ uint2 u,v; trl(P,e,i,u,v); tal(q.x,u,v,p[4*i+2*f],p[4*i+2*f+1]); } } }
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
// ---------- global motion: one zoom-and-rotate model per reference ----------
DI MV gmv(const Gm&g,int x,int y,int w,int h){ // vector of the model at the centre of a block (luma pixels)
    if(!g.on) return mk(0,0); x+=w/2-1; y+=h/2-1; const int a=(g.m[2]-65536)*x+g.m[3]*y+g.m[0],b=g.m[4]*x+(g.m[5]-65536)*y+g.m[1]; auto r=[](int v){ return (v<0?-((-v+8192)>>14):(v+8192)>>14)*2; }; return mk(r(a),r(b)); }
extern "C" __global__ void k_gmfit(FP P){ // robust least squares over the vectors of the 32x32 blocks
    const int r=blockIdx.x,t=threadIdx.x,T=blockDim.x,gw=P.WA/32,nx=P.W/32,ny=P.H/32,n=nx*ny; __shared__ float a[128][8],m[4]; Gm G; memset(&G,0,sizeof G); G.m[2]=G.m[5]=65536; if(!t&&P.nref==1) P.gm[1]=G; /* or a model from an older frame would stay there */ if(n<16){ if(!t) P.gm[r]=G; return; }
    const MV*F=P.mvA[r]+P.fofs[2]; const float cx=P.W*.5f,cy=P.H*.5f; if(t<4) m[t]=0; SYNC;
    _Pragma("unroll 1") for(int it=0;it<18;it++){ const float s=it==0?1e9f:it<8?64.f/(1<<(it-1)):it<12?.75f:.5f; float z[8]={0,0,0,0,0,0,0,0};
        for(int i=t;i<n;i+=T){ const MV v=F[i/nx*gw+i%nx]; const float X=i%nx*32+15.5f-cx,Y=i/nx*32+15.5f-cy,u=v.x*.125f,w=v.y*.125f,e=u-(m[0]*X+m[1]*Y+m[2]),f=w-(m[0]*Y-m[1]*X+m[3]),d=e*e+f*f; if(it==17){ z[0]+=d<.36f; continue; } float q=1/(1+d/(s*s)); q*=q; z[0]+=q; z[1]+=q*X; z[2]+=q*Y; z[3]+=q*u; z[4]+=q*w; z[5]+=q*(X*X+Y*Y); z[6]+=q*(X*u+Y*w); z[7]+=q*(Y*u-X*w); }
        #pragma unroll
        for(int i=0;i<8;i++) a[t][i]=z[i];
        SYNC; if(t<8) for(int i=1;i<T;i++) a[0][t]+=a[i][t]; SYNC;
        if(!t&&it<17){ const float*b=a[0],w=1/fmaxf(b[0],1e-6f),X=b[1]*w,Y=b[2]*w,u=b[3]*w,v=b[4]*w,S=b[5]-b[0]*(X*X+Y*Y); float p=0,q=0; if(it>1&&S>b[0]*2000){ p=(b[6]-b[0]*(X*u+Y*v))/S; q=(b[7]-b[0]*(Y*u-X*v))/S; } m[0]=p; m[1]=q; m[2]=u-p*X-q*Y; m[3]=v-p*Y+q*X; } SYNC; }
    if(t) return; const float p=m[0],q=m[1],bend=fabsf(p)*cx+fabsf(q)*cy,tx=m[2]-p*cx-q*cy,ty=m[3]-p*cy+q*cx; bool ok=a[0][0]>=P.gmi*n&&bend>P.gmb&&fabsf(m[2])+fabsf(m[3])+bend<100.f&&fabsf(tx)<60.f&&fabsf(ty)<60.f&&fabsf(p)<.1f&&fabsf(q)<.1f;
    if(ok){ G.on=1; G.m[2]=G.m[5]=65536+2*(int)rintf(p*32768); G.m[3]=2*(int)rintf(q*32768); G.m[4]=-G.m[3]; G.m[0]=1024*(int)rintf(tx*64); G.m[1]=1024*(int)rintf(ty*64);
        const int D=G.m[2],sh0=31-__clz(D),e=D-(1<<sh0),f=sh0>8?(e+(1<<(sh0-9)))>>(sh0-8):e<<(8-sh0),sh=sh0+14; const i64 y=DIVL[f]; auto rs=[&](i64 v)->int{ return (int)(v<0?-((-v+((i64)1<<(sh-1)))>>sh):(v+((i64)1<<(sh-1)))>>sh); }; auto rd=[](int v){ v=iclamp(v,-32768,32767); return (v<0?-((-v+32)>>6):(v+32)>>6)*64; };
        G.al=rd(G.m[2]-65536); G.be=rd(G.m[3]); G.ga=rd(rs((i64)G.m[4]*65536*y)); G.de=rd(G.m[5]-rs((i64)G.m[3]*G.m[4]*y)-65536);
        if(4*abs(G.al)+7*abs(G.be)>=65536||4*abs(G.ga)+4*abs(G.de)>=65536) G.on=0; }
    if(!G.on){ memset(&G,0,sizeof G); G.m[2]=G.m[5]=65536; } P.gm[r]=G;
}
extern "C" __global__ void k_warp(FP P,int ch){ // the whole reference seen through the model, 8x8 by 8x8; ch 0: luma, 1: chroma
    const int r=ch?blockIdx.y>>1:blockIdx.y,pl=ch?1+(blockIdx.y&1):0,t=threadIdx.x,st=P.WA>>ch; if(!P.gmz&&!(P.gm[0].on|P.gm[1].on)) return; const Gm G=P.gm[r]; const int X=blockIdx.x%(st/8)*8,Y=blockIdx.x/(st/8)*8,rs=ch?P.SC:P.SY,xm=((P.W+ch)>>ch)-1,ym=((P.H+ch)>>ch)-1; const PX*R=ch?P.refC[r][pl-1]:P.refH[r];
    if(ch){ bool use=false; for(int i=0;i<4;i++){ const Blk&B=P.blk[min(Y/4+(i>>1),P.H8-1)*P.W8+min(X/4+(i&1),P.W8-1)]; use|=B.ref!=REF_INTRA&&B.ymode&&(B.ref==r||B.ref==REF_BI); } if(!use) return; } // colour only where a block uses it
    PX*o=P.wP[r]+(pl?(size_t)P.WA*P.HA/4*(3+pl):0); short*oc=P.wC[r]+(pl?(size_t)P.WA*P.HA/4*(3+pl):0); const int ox=X+(t&7),oy=Y+(t>>3); const size_t g=(size_t)oy*st+ox;
    if(!G.on){ const int v=R[(ptrdiff_t)min(oy,ym)*rs+min(ox,xm)]; o[g]=v; oc[g]=v<<4;
#if BD>8
        if(!ch) P.w8[r][g]=px8((v+2)>>2);
#endif
        return; }
    __shared__ int tb[15][8]; const int sx=(X+4)<<ch,sy=(Y+4)<<ch,x4=(G.m[2]*sx+G.m[3]*sy+G.m[0])>>ch,y4=(G.m[4]*sx+G.m[5]*sy+G.m[1])>>ch,ix=x4>>16,iy=y4>>16; int fx=(x4&65535)-4*G.al-4*G.be,fy=(y4&65535)-4*G.ga-4*G.de; fx&=~63; fy&=~63;
    for(int i=t;i<120;i+=64){ const int k=i>>3,l=i&7; const short*f=WF[((fx+G.be*(k-3)+G.al*l+512)>>10)+64]; const PX*q=R+(ptrdiff_t)iclamp(iy+k-7,0,ym)*rs; int s=4;
        #pragma unroll
        for(int m=0;m<8;m++) s+=f[m]*q[iclamp(ix+l-7+m,0,xm)];
        tb[k][l]=s>>3; }
    SYNC; const int k=t>>3,l=t&7; const short*f=WF[((fy+G.de*k+G.ga*l+512)>>10)+64]; int s=0;
    #pragma unroll
    for(int m=0;m<8;m++) s+=f[m]*tb[k+m][l];
    const int v=pxc((s+1024)>>11); o[g]=v; oc[g]=(short)((s+64)>>7);
#if BD>8
    if(!ch) P.w8[r][g]=px8((v+2)>>2);
#endif
}
template<int N,int IO,int X=0> DI void decide(const FP&P){ /* X: with global motion and ranking by estimated cost; also separate kernels */ /* IO: intra modes on this frame, 0 none, 1 the three non-directional ones, 2 all. Separate kernels, because unused code crowds the instruction cache */ const int SC=Fxs<N>::v,BP=CT<N>::BP; typedef typename CT<N>::t BT;
    const int s=LG<N>::v-3,nb=64/N; int t=threadIdx.x,T=blockDim.x,sb=blockIdx.x; int SX=(sb%P.sbW)*64,SYy=(sb/P.sbW)*64;
    __shared__ BT buf[64*BP]; __shared__ union{ RdMem<nb*nb,2*LG<(N<32?N:32)>::v+1> rd; struct{ int sad[22][nb*nb]; u8 er[nb][68+N],ec[nb][68+N]; } s; } scr; auto&RM=scr.rd; auto&sad=scr.s.sad; auto&er=scr.s.er; auto&ec=scr.s.ec; // er/ec: the source row above each block row and the column left of each block column, starting one pixel early
    /* 8x8 must stay within 24 KB in total so two groups fit per multiprocessor */ __shared__ u8 dcs[nb*nb]; __shared__ float bc[nb*nb]; __shared__ int bd[nb*nb];
    const u8*S=P.src8+(size_t)SYy*P.WA+SX; const Rates*R=P.rates;
    int ninter=IO==2&&P.intraOnly?0:P.nref==2?3:1,nc1=ninter+(IO==2?13:IO?3:0),nc=nc1+(IO==2?6:0); 
    auto edges=[&]{ const int M1=65+N; for(int k=t;k<2*nb*M1;k+=T){ const int g=k/M1,v=k%M1-1; if(g<nb){ const int y=g*N-1,x=min(v,P.WA-1-SX); er[g][v+1]=SYy+y<0||SX+x<0?0:S[(ptrdiff_t)y*P.WA+x]; } else { const int x=(g-nb)*N-1,y=min(v,P.HA-1-SYy); ec[g-nb][v+1]=SX+x<0||SYy+y<0?0:S[(ptrdiff_t)y*P.WA+x]; } } };
    const bool ED=true; const bool anyI=IO!=0; if(ED&&anyI){ edges(); SYNC; }
    for(int i=t;i<nb*nb;i+=T){ bc[i]=1e30f; bd[i]=0; if(!anyI) continue; int bx=i%nb,by=i/nb,sum=0,n=0; if(SYy+by){ for(int k=0;k<N;k++) sum+=ED?er[by][bx*N+k+1]:S[(ptrdiff_t)(by*N-1)*P.WA+bx*N+k]; n+=N; } if(SX+bx){ for(int k=0;k<N;k++) sum+=ED?ec[bx][by*N+k+1]:S[(ptrdiff_t)(by*N+k)*P.WA+bx*N-1]; n+=N; } dcs[i]=n?(sum+n/2)/n:128; }
    SYNC;
    const bool GM=X&&P.gm&&(P.gmz||P.gm[0].on||P.gm[1].on); __shared__ u8 gf_[X?3:1][X?nb*nb:1]; auto gf=[&](int c,int i)->int{ return X?gf_[X?c:0][X?i:0]:0; }; /* gf: this reference choice uses the global model instead of its vector */ if(X&&t<nb*nb) for(int c=0;c<3;c++) gf_[X?c:0][X?t:0]=0; const bool ES=X&&IO!=2&&P.est; const float iq=0.125f/P.qac,lq=P.lam/(P.qac*P.qac); __shared__ u8 am[nb*nb]; __shared__ u8 sel[4][nb*nb]; const int M=min(min(P.rounds,nc),4);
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
            if(c!=1){ MV v=P.mvA[0][f]; p=tpix(P,0,v,X,Y); }
            if(c!=0){ MV v=P.mvA[1][f]; int q=tpix(P,1,v,X,Y); p=c==2?(p+q+1)>>1:q; }
            return p; };
    auto seg=[&](int c,int sg,int*o){ // source minus prediction for an 8-pixel run; sg = row*8 + col/8
            int y=sg>>3,x=(sg&7)*8,b=(y/N)*nb+x/N; const u8*s0=S+(size_t)y*P.WA+x; u32 a0=((const u32*)s0)[0],a1=((const u32*)s0)[1],p0,p1;
            if(IO&&c>=ninter){
                #pragma unroll
                for(int i=0;i<8;i++) o[i]=(int)((i<4?a0>>(8*i):a1>>(8*i-32))&255)-predAt(c,y*64+x+i);
                return; }
            int f=fidx(P,s,(SX+(x/N)*N)>>3,(SYy+(y/N)*N)>>3); const bool gl=gf(c,b); auto rd=[&](int r,u32&u,u32&v){ if(gl){ const u32*q=(const u32*)(P.w8[r]+(size_t)(SYy+y)*P.WA+SX+x); u=q[0]; v=q[1]; return; } trow(P,tpos(P,r,P.mvA[r][f],SX+x,SYy+y),0,u,v); };
            if(c!=1) rd(0,p0,p1); if(c){ u32 q0,q1; rd(1,q0,q1); if(c==1){ p0=q0; p1=q1; } else { p0=(p0|q0)-(((p0^q0)>>1)&0x7f7f7f7f); p1=(p1|q1)-(((p1^q1)>>1)&0x7f7f7f7f); } }
            #pragma unroll
            for(int i=0;i<4;i++){ o[i]=(int)((a0>>(8*i))&255)-(int)((p0>>(8*i))&255); o[i+4]=(int)((a1>>(8*i))&255)-(int)((p1>>(8*i))&255); } };
    auto mbits=[&](int c,int i)->float{ if(IO&&c>=ninter){ int dl,md=imode(c,i,dl); return R->ymode[s][md]+R->uvdc[s][md]+(md&&md<9?R->angle[md-1][dl+3]:0.f)+(P.intraOnly?0.f:R->intra); } if(gf(c,i)) return c==2?4.5f:3.5f; int X=(SX>>3)+((i%nb)<<s),Y=(SYy>>3)+((i/nb)<<s),f=fidx(P,s,X,Y),gw=P.WA/8>>s; float mb=0;
            for(int r=0;r<2;r++) if(c==2||c==r){ MV*F=P.mvA[r]; MV v=F[f]; bool xl=X>0,yt=Y>0; MV l=xl?F[f-1]:mk(0,0),u=yt?F[f-gw]:l; if(!xl) l=u; if((v.x==l.x&&v.y==l.y)||(v.x==u.x&&v.y==u.y)) mb+=1.5f; else mb+=4.f+0.8f*min(mvlen((v.x-l.x)>>1)+mvlen((v.y-l.y)>>1),mvlen((v.x-u.x)>>1)+mvlen((v.y-u.y)>>1)); }
            return mb+(c==2?1.f:1.5f); };
    SYNC;
    auto satd=[&](int from,int to){ _Pragma("unroll 1") for(int c=from;c<to;c++){ for(int k=t;k<512;k+=T){ int o[8]; seg(c,k,o); had8(o);
            #pragma unroll
            for(int i=0;i<8;i++) ((short*)buf)[k*8+i]=(short)o[i]; }
        SYNC; if(!ES) satdCols((short*)buf,1,t,T,[&](int m,int cl,int v){ int x=(cl&7)*8,y=(cl>>3)*8; atomicAdd(&sad[c][(y/N)*nb+x/N],v); }); else if(IO!=2) estCols((short*)buf,t,T,iq,lq,[&](int cl,int j,int z){ int b=(cl>>3)*8/N*nb+(cl&7)*8/N; atomicAdd(&sad[c][b],j); atomicAdd(&sad[11+c][b],z); });
        SYNC; } };
    for(int k=t;k<64*ninter;k+=T){ const int c=k>>6,x=(k&7)*8,y=(k>>3&7)*8,f=fidx(P,s,(SX+(x/N)*N)>>3,(SYy+(y/N)*N)>>3); u32 a[16],p[16]; cellSrc(P,SX+x,SYy+y,a); cellRef(P,c==1,P.mvA[c==1][f],SX+x,SYy+y,p); if(c==2){ u32 q[16]; cellRef(P,1,P.mvA[1][f],SX+x,SYy+y,q); avg8(p,q); } const int b=(y/N)*nb+x/N; atomicAdd(&sad[c][b],satdCell(a,p)); if(ES) atomicAdd(&sad[11+c][b],sseCell(a,p)); }
    if(GM){ __shared__ int sg[6][nb*nb]; for(int i=t;i<6*nb*nb;i+=T) sg[i/(nb*nb)][i%(nb*nb)]=0; SYNC;
        for(int k=t;k<64*ninter;k+=T){ const int c=k>>6,x=(k&7)*8,y=(k>>3&7)*8; u32 a[16],p[16]; cellSrc(P,SX+x,SYy+y,a); const size_t o=(size_t)(SYy+y)*P.WA+SX+x; auto cell=[&](int r,u32*q){ const u32*w=(const u32*)(P.w8[r]+o);
                #pragma unroll
                for(int i=0;i<8;i++){ q[2*i]=w[i*(P.WA/4)]; q[2*i+1]=w[i*(P.WA/4)+1]; } };
            cell(c==1,p); if(c==2){ u32 q[16]; cell(1,q); avg8(p,q); } const int b=(y/N)*nb+x/N; atomicAdd(&sg[c][b],satdCell(a,p)); if(ES) atomicAdd(&sg[3+c][b],sseCell(a,p)); }
        SYNC; for(int i=t;i<ninter*nb*nb;i+=T){ const int c=i/(nb*nb),b=i%(nb*nb); if(sg[c][b]+(int)(P.lamSad*(c==2?4.5f:3.5f))<sad[c][b]+(int)(P.lamSad*mbits(c,b))){ sad[c][b]=sg[c][b]; if(ES) sad[11+c][b]=sg[3+c][b]; gf_[X?c:0][X?b:0]=1; } } }
    if(IO){ SYNC;
        _Pragma("unroll 1") for(int ph=0;ph<(IO==2?2:1);ph++){ // one copy of the scoring code for both rounds
            if(ph){ for(int i=t;i<nb*nb;i+=T){ int bk=1<<30,bm=1; for(int c=ninter;c<nc1;c++){ int m=IM[c-ninter]; if(m&&m<9&&sad[c][i]<bk){ bk=sad[c][i]; bm=m; } } am[i]=(u8)bm; } SYNC; }
            satd(ph?nc1:ninter,ph?nc:nc1); } }
    SYNC;
    for(int i=t;i<nb*nb;i+=T){ int k[6],w[6]; for(int a=0;a<6;a++){ k[a]=1<<30; w[a]=0; } for(int c=0;c<nc;c++){ int v=!ES?sad[c][i]+(int)(P.lamSad*mbits(c,i)):(int)min((float)(1<<29),fminf(P.lamSad*P.clam*sad[c][i]+P.lam*5.f,(float)sad[11+c][i])+P.lam*mbits(c,i)); int id=c; bool ins=false;
        #pragma unroll
        for(int a=0;a<6;a++) if(ins||v<k[a]){ ins=true; const int x=k[a],y=w[a]; k[a]=v; w[a]=id; v=x; id=y; } } for(int a=0;a<4;a++) sel[a][i]=(u8)w[a]; }
    SYNC;
    _Pragma("unroll 1") for(int rd=0;rd<M;rd++){ if(ED&&rd&&anyI){ edges(); SYNC; } // the cost tables have overwritten them
        for(int k=t;k<512;k+=T){ int b=((k>>3)/N)*nb+(k&7)*8/N,o[8]; seg(sel[rd][b],k,o);
            #pragma unroll
            for(int i=0;i<8;i++) buf[(k>>3)*BP+(k&7)*8+i]=(BT)(o[i]*SC); }
        SYNC; rdSB<N,N>(P,buf,RM);
        for(int i=t;i<nb*nb;i+=T){ int c=sel[rd][i]; bool isI=c>=ninter; int dl=0,mode=isI?imode(c,i,dl):gf(c,i); float J=RM.Jr[i]+P.lam*mbits(c,i);
            if(J<bc[i]){ bc[i]=J; bd[i]=(isI?REF_INTRA:c)|(mode<<4)|((dl+3)<<8)|(RM.zr[i]<<12); } }
        SYNC;
    }
    for(int i=t;i<nb*nb;i+=T){ int X=(SX>>3)+((i%nb)<<s),Y=(SYy>>3)+((i/nb)<<s),g=(Y>>s)*(P.WA/8>>s)+(X>>s),f=fidx(P,s,X,Y); Blk B; B.ref=bd[i]&3; B.ymode=(bd[i]>>4)&15; B.ang=((bd[i]>>8)&15)-3; B.uvmode=0; B.txt=0; B.cflU=B.cflV=0; B.skip=bd[i]>>12; B.sw=B.sh=s; B.eob[0]=B.eob[1]=B.eob[2]=0; B.mv0=B.mv1=mk(0,0);
        if(!P.intraOnly){ B.mv0=P.mvA[0][f]; if(P.nref==2) B.mv1=P.mvA[1][f]; if(B.ref!=REF_INTRA&&B.ymode){ B.mv0=gmv(P.gm[0],X*8,Y*8,N,N); B.mv1=gmv(P.gm[1],X*8,Y*8,N,N); } }
        P.cost[s][g]=bc[i]; P.dec[s][g]=B; }
}
extern "C" __global__ void k_dec8(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<8,2>(P);}
extern "C" __global__ void k_dec8x(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<8,2,1>(P);}
extern "C" __global__ void __launch_bounds__(256,4) k_dec8s(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<8,1>(P);}
extern "C" __global__ void __launch_bounds__(256,3) k_dec8sx(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<8,1,1>(P);}
extern "C" __global__ void __launch_bounds__(256,4) k_dec8n(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<8,0>(P);}
extern "C" __global__ void __launch_bounds__(256,3) k_dec8nx(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<8,0,1>(P);}
extern "C" __global__ void k_dec16(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<16,2>(P);}
extern "C" __global__ void k_dec16x(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<16,2,1>(P);}
extern "C" __global__ void __launch_bounds__(256,4) k_dec16s(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<16,1>(P);}
extern "C" __global__ void __launch_bounds__(256,4) k_dec16sx(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<16,1,1>(P);}
extern "C" __global__ void __launch_bounds__(256,4) k_dec16n(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<16,0>(P);}
extern "C" __global__ void __launch_bounds__(256,4) k_dec16nx(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<16,0,1>(P);}
extern "C" __global__ void k_dec32(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<32,2>(P);}
extern "C" __global__ void k_dec32x(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<32,2,1>(P);}
extern "C" __global__ void __launch_bounds__(256,4) k_dec32s(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<32,1>(P);}
extern "C" __global__ void __launch_bounds__(256,4) k_dec32sx(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<32,1,1>(P);}
extern "C" __global__ void __launch_bounds__(256,4) k_dec32n(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<32,0>(P);}
extern "C" __global__ void __launch_bounds__(256,4) k_dec32nx(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decide<32,0,1>(P);}
extern "C" __global__ void __launch_bounds__(256,3) k_dec64(FP P){sbq(P,blockIdx.x);decide<64,2>(P);}
extern "C" __global__ void __launch_bounds__(256,3) k_dec64x(FP P){sbq(P,blockIdx.x);decide<64,2,1>(P);}
extern "C" __global__ void __launch_bounds__(256,3) k_dec64s(FP P){sbq(P,blockIdx.x);decide<64,1>(P);}
extern "C" __global__ void __launch_bounds__(256,3) k_dec64sx(FP P){sbq(P,blockIdx.x);decide<64,1,1>(P);}
extern "C" __global__ void __launch_bounds__(256,3) k_dec64n(FP P){sbq(P,blockIdx.x);decide<64,0>(P);}
extern "C" __global__ void __launch_bounds__(256,3) k_dec64nx(FP P){sbq(P,blockIdx.x);decide<64,0,1>(P);}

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
        auto rd=[&](int k,u32&u,u32&v){ trow(P,tpos(P,k/3,cm[k][b],SX+x,SYy+y),0,u,v); };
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
extern "C" __global__ void k_decr4(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decideR<64,32>(P,4);}
extern "C" __global__ void k_decr5(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decideR<32,64>(P,5);}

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
// After all square sizes: rectangles of a size are only priced in superblocks where splitting and not splitting cost about the same somewhere.
extern "C" __global__ void k_gater(FP P,int*ar,float th,float td){
    int sb=blockIdx.x*blockDim.x+threadIdx.x,nsb=P.sbW*P.sbH; if(sb>=nsb) return; sbq(P,sb); int SX=(sb%P.sbW)*8,SYy=(sb/P.sbW)*8; const Rates*R=P.rates; float J[64],q[3][16]; int on[3]={0,0,0};
    for(int i=0;i<64;i++){ int x=SX+(i&7),y=SYy+(i>>3); J[i]=x<P.W8&&y<P.H8?P.cost[0][y*(P.WA/8)+x]+P.lam*R->part[0][0]:0; }
    for(int s=1;s<4;s++){ int n=1<<s,h=n/2; for(int y=0;y<8;y+=n)for(int x=0;x<8;x+=n){ int X=SX+x,Y=SYy+y; float sp=J[y*8+x]+J[y*8+x+h]+J[(y+h)*8+x]+J[(y+h)*8+x+h]; float&r=q[s-1][(y>>s)*(8>>s)+(x>>s)]; r=1.f; bool in=X+h<P.W8&&Y+h<P.H8;
        if(in){ sp+=P.lam*R->part[s][3]; float w=P.cost[s][(Y>>s)*(P.WA/8>>s)+(X>>s)]+P.lam*R->part[s][0]; r=sp/w; sp=min(sp,w); } else r=X<P.W8&&Y<P.H8?-1.f:1e9f; J[y*8+x]=sp; } }
    for(int s=1;s<4;s++) for(int i=0;i<(64>>(2*s));i++){ int x=i%(8>>s),y=i/(8>>s); float r=q[s-1][i]; bool c=r>0&&r<th&&r*th>1.f; if(s<3) c=c&&q[s][(y>>1)*(4>>s)+(x>>1)]<td; if(s<2) c=c&&q[2][0]<td; on[s-1]|=c; }
    for(int s=0;s<3;s++){ ar[s*nsb+sb]=on[s]; if(!on[s]) for(int i=RO[2*s];i<(s==2?84:RO[2*s+2]);i++) P.costR[sb*84+i]=1e30f; }
}
extern "C" __global__ void k_sse(const PX*a,const PX*b,int WA,int HA,int W,int H,u64*o){ // squared error of each plane over the visible picture; one group per 64x64
    int t=threadIdx.x,tx=blockIdx.x%(WA/64),ty=blockIdx.x/(WA/64); __shared__ u64 m[3]; if(t<3) m[t]=0; SYNC; size_t ly=(size_t)WA*HA;
    for(int p=0;p<3;p++){ int s=p>0,k=64>>s,w=16>>s,y=t>>2,x=(t&3)*w; if(y>=k) continue; int X=tx*k+x,Y=ty*k+y; if(Y>=(H+s)>>s) continue; const size_t of=(p?ly+(p-1)*(ly/4):0)+(size_t)Y*(WA>>s)+X; u32 e=0; for(int i=0;i<w&&X+i<(W+s)>>s;i++){ int d=(int)a[of+i]-b[of+i]; e+=d*d; } atomicAdd(&m[p],(u64)e); }
    SYNC; if(t<3) atomicAdd(o+t,m[t]); }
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
    typedef TX<W,H> X; const int TT=X::T,TY=X::lw<X::lh?X::lw:X::lh,n2=W*H; int t=threadIdx.x,T=blockDim.x; const Rates*R=P.rates; float*cf=sc+3*n2; const float q1=P.qac,iq1=1/q1,iq0=1/P.qdc; __shared__ float bj[1]; float lam=P.lam; float*mW=sc+4*n2,*mH=W==H?mW:mW+2*W*W; loadTxm<W>(mW,t,T); if(W!=H) loadTxm<H>(mH,t,T); SYNC; const bool few=!intra&&P.txk>0&&P.txk<9; __shared__ int est[10]; __shared__ u8 ord[10];
    for(int i=t;i<3*n2;i+=T){ int k=i%n2; sc[i]=f1s<W>(buf+(k/W)*(W+1),1,i/n2,k%W,mW); } if(!t){ sE[0]=0; sE[1]=0; bj[0]=1e30f; }
    if(few&&t<10){ est[t]=0; ord[t]=0; } int NC=few?1:intra?5:10; SYNC;
    for(int c=0;c<NC;c++){ const int ty=intra&&c==4?9:few?ord[c]:c,v=TYV[ty],h=TYH[ty]; int me=0;
        _Pragma("unroll 1") for(int k=t;k<n2;k+=T){ float x=ty==9?buf[k/W*(W+1)+k%W]:f1s<H>(sc+h*n2+k%W,W,v,k/W,mH); cf[k]=x; int L=min((int)(fabsf(x)*(k?iq1:iq0)+0.5f),127); lv[k]=(u8)L; if(L) me=max(me,1+iscanR<W,H>(k/W,k%W)); }
        if(me) atomicMax(&sE[0],me); SYNC;
        int eob=sE[0]; float J=0; _Pragma("unroll 1") for(int k=t;k<n2;k+=T){ float a=fabsf(cf[k]); int si=iscanR<W,H>(k/W,k%W); if(si>=eob){ J+=a*a; continue; } float q=k?q1:P.qdc; int L=lv[k]; CB cb=cbase<W,H,X::SH>(R,lv,W,TT,0,k/W,k%W,si,eob); float b=cbits(cb,L),e=a-L*q,j=e*e+lam*b; if(L&&!cb.last){ float b1=cbits(cb,L-1),e1=a-(L-1)*q; j=min(j,e1*e1+lam*b1); } J+=j; }
        part[t]=J; SYNC;
        { float a=total(part,t,T); if(!t){ a+=lam*(eob?eobBits(R,X::ms,0,eob)+R->skip[TT][0]+(intra?R->txI[TY][ymode][ty]:R->txP[TY][ty]):R->skip[TT][1]); if(a<bj[0]){ bj[0]=a; sE[1]=ty; } sE[0]=0; } }
        SYNC; if(!c&&!eob) break;
        if(!c&&few){ // rank the other types by estimated cost; only those that look better than DCT are priced
            const float lq=lam*iq1*iq1; _Pragma("unroll 1") for(int c=0;c<10;c++){ float e=0; const int v=TYV[c],h=TYH[c]; _Pragma("unroll 1") for(int k=t;k<n2;k+=T){ const float x=c==9?buf[k/W*(W+1)+k%W]:f1s<H>(sc+h*n2+k%W,W,v,k/W,mH); e+=psi(fabsf(x)*iq1,lq); } atomicAdd(&est[c],(int)min(e*64.f,1e6f)); }
            SYNC; if(t&&t<10){ const int e=est[t]; int r=1; for(int i=1;i<10;i++){ const int f=est[i]; r+=f<e||(f==e&&i<t); } if(r<=P.txk&&e<est[0]*.95f) ord[r]=(u8)t; } SYNC; for(int i=1;i<=P.txk&&ord[i];i++) NC=i+1; SYNC; } }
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
    eob=sE[1]; float g=part[0]-(eob?lam*(eobBits(R,X::ms,pt,eob)+(pt?R->skipC[TT][0]-R->skipC[TT][1]:R->skip[TT][0]-R->skip[TT][1])):0); if(g<=0||!on) eob=0;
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
        for(int r=0;r<2;r++) if(!r||two){ const MV m=P.mvA[r][f]; u32*d=r?p1:p0; const TP q=tpos(P,r,m,x*8,y*8);
            { const TR e0=trb(P,q,0),e1=trb(P,q,1); uint2 u[8],w[8];
                #pragma unroll
                for(int i=0;i<4;i++){ trl(P,e0,i,u[2*i],w[2*i]); trl(P,e1,i,u[2*i+1],w[2*i+1]); }
                #pragma unroll
                for(int i=0;i<8;i++) tal(q.x,u[i],w[i],d[2*i],d[2*i+1]); }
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
extern "C" __global__ void __launch_bounds__(128,6) k_merge(FP P,const Blk*in,Blk*out,const int*ci,int*co,const u8*mi,u8*mo){ // mi/mo: the same per 8x8 cell
    { int sb=blockIdx.x,x=sb%P.sbW,y=sb/P.sbW; if(ci&&!ci[sb]&&!(x&&ci[sb-1])&&!(y&&(ci[sb-P.sbW]||(x&&ci[sb-P.sbW-1])||(x+1<P.sbW&&ci[sb-P.sbW+1])))){ if(!threadIdx.x) co[sb]=0; return; } } __shared__ int chg[1]; __shared__ u8 cc[64]; if(!threadIdx.x) chg[0]=0; if(threadIdx.x<64) cc[threadIdx.x]=0;
    int sb=blockIdx.x,t=threadIdx.x,T=blockDim.x,SX=(sb%P.sbW)*8,SYy=(sb/P.sbW)*8; sbq(P,sb); __shared__ MR cd[6][64]; __shared__ int sse[6][64]; __shared__ u8 org[64],nk[64],skp[64],fr[6][64]; /* fr: not yet tried against the present motion */ __shared__ int any[64]; __shared__ float bits[6][64]; __shared__ int sat[6][64]; // cd: own motion, then the neighbours'; nk: neighbours of a block to try, 0 = none; bits: 1e30 = not tried
    for(int i=t;i<384;i+=T){ sse[i>>6][i&63]=0; sat[i>>6][i&63]=0; }
    if(t<64){ int x=SX+(t&7),y=SYy+(t>>3); nk[t]=0; any[t]=0; org[t]=255; if(x<P.W8&&y<P.H8){ const Blk B=in[y*P.W8+x]; int n=1<<B.sw,m=1<<B.sh,x0=x&~(n-1),y0=y&~(m-1); org[t]=(u8)((y0&7)*8+(x0&7));
        if(x==x0&&y==y0&&B.ref!=REF_INTRA&&!B.ymode){ /* global blocks stay as they are */ int k=0; auto moved=[&](int X,int Y){ return ci[(Y>>3)*P.sbW+(X>>3)]&&mi[Y*P.W8+X]; }; /* a superblock that was skipped keeps old marks in mi */ const bool own=!ci||moved(x,y); bool mv=own; auto nb=[&](int X,int Y){ if(X<0||Y<0||X>=P.W8||Y>=P.H8) return; const bool f=own||moved(X,Y); mv|=f; Blk b=in[Y*P.W8+X]; if(b.ref!=REF_INTRA&&!b.ymode){ cd[++k][t]=mrOf(b); fr[k][t]=f; } };
            nb(x-1,y); nb(x,y-1); nb(x-1,y+m-1); nb(x+n-1,y-1); if(avTR(P,x,y,n)) nb(x+n,y-1);
            cd[0][t]=mrOf(B); skp[t]=B.skip; nk[t]=(u8)(mv?k:0); } } }
    SYNC;
    for(int j=t;j<384;j+=T){ const int c=j>>6,q=j&63,k=nk[q]; float s=1e30f; if(k&&c<=k){ const MR b=cd[c][q]; bool ok=!c||fr[c][q]; int same=0; const Blk&B=in[(SYy+(q>>3))*P.W8+SX+(q&7)]; // signalling cost of every candidate, spread over all threads
            if(c){ const int n=max(1<<B.sw,1<<B.sh); for(int i=0;i<c;i++) if(sameMv(b,cd[i][q])) ok=false; for(int r=0;r<2;r++) if(b.ref==REF_BI||b.ref==r){ const MV v=r?b.mv1:b.mv0; ok&=mvok(P,(SX+(q&7))*8,(SYy+(q>>3))*8,8*n,v.x,v.y); } }
            if(ok){ for(int i=1;i<=k;i++) same+=sameMv(b,cd[i][q]); if(same) s=(b.ref==REF_BI&&skp[q]&&P.skm?0.5f:3.5f)+0.3f*(k-same); // signalled as a neighbour's motion, or with one skip-mode flag
                else { s=4.f; for(int r=0;r<2;r++) if(b.ref==REF_BI||b.ref==r){ const MV v=r?b.mv1:b.mv0; float q9=99; for(int i=1;i<=k;i++){ const MR a=cd[i][q]; if(a.ref==REF_BI||a.ref==r){ const MV u=r?a.mv1:a.mv0; q9=min(q9,(v.x==u.x&&v.y==u.y)?0.5f:3.f+0.8f*(mvlen((v.x-u.x)>>1)+mvlen((v.y-u.y)>>1))); } } if(q9==99) q9=3.f+0.8f*(mvlen(v.x>>1)+mvlen(v.y>>1)); s+=q9; } }
                if(c) any[q]=1; } }
        bits[c][q]=s; }
    SYNC;
    for(int j=t;j<384;j+=T){ int c=j>>6,q=j&63,o=org[q]; if(o==255||!any[o]||bits[c][o]>1e29f) continue; const MR b=cd[c][o]; int X=(SX+(q&7))*8,Y=(SYy+(q>>3))*8,e=0; // squared error of one 8x8 cell
        const int k0=b.ref==1; u32 pa[16],sa[16]; cellSrc(P,X,Y,sa); cellRef(P,k0,k0?b.mv1:b.mv0,X,Y,pa); if(b.ref==REF_BI){ u32 pb[16]; cellRef(P,1,b.mv1,X,Y,pb); avg8(pa,pb); } e=sseCell(sa,pa);
        atomicAdd(&sse[c][o],e); if(P.mest&&!skp[o]) atomicAdd(&sat[c][o],satdCell(sa,pa)); }
    SYNC;
    if(t<64&&any[t]){ auto dist=[&](int c)->float{ const float e=sse[c][t]; return P.mest&&!skp[t]?fminf(P.lamSad*P.clam*sat[c][t]+5.f*P.lam,e):e; }; /* a coded block quantises most of the error away: use the estimate of the block decision */ float bj=dist(0)+P.lam*bits[0][t]; int b=0; for(int c=1;c<=nk[t];c++) if(bits[c][t]<1e29f){ float j=dist(c)+P.lam*bits[c][t]; if(j<bj){ bj=j; b=c; } } if(b){ cd[0][t]=cd[b][t]; chg[0]=1; cc[t]=1; } }
    SYNC; if(!t) co[sb]=chg[0];
    if(t<64&&org[t]!=255){ int x=SX+(t&7),y=SYy+(t>>3),g=y*P.W8+x; Blk O=in[g]; if(any[org[t]]){ const MR m=cd[0][org[t]]; O.mv0=m.mv0; O.mv1=m.mv1; O.ref=(u8)m.ref; } out[g]=O; mo[g]=cc[org[t]]; }
}
// Blocks predicted from two frames: their vectors were found one by one, but only the average counts. Moves one vector at a time by a quarter pel (or st units) and keeps what fits best together.
extern "C" __global__ void k_bi(FP P,const Blk*in,Blk*out,int st,int np){
    const int sb=blockIdx.x,t=threadIdx.x,T=blockDim.x,SX=(sb%P.sbW)*8,SYy=(sb/P.sbW)*8; sbq(P,sb); __shared__ MR cd[6][64]; __shared__ int sse[9][64],sat[9][64]; __shared__ u8 org[64],nk[64],pk[64],mvd[64]; __shared__ int any[1]; if(!t) any[0]=0; SYNC;
    if(t<64){ const int x=SX+(t&7),y=SYy+(t>>3); org[t]=255; nk[t]=0; if(x<P.W8&&y<P.H8){ const Blk B=in[y*P.W8+x]; out[y*P.W8+x]=B; const int n=1<<B.sw,m=1<<B.sh,x0=x&~(n-1),y0=y&~(m-1); if(B.ref==REF_BI&&!B.ymode){ org[t]=(u8)((y0&7)*8+(x0&7)); any[0]=1; pk[t]=1; mvd[t]=0; if(x==x0&&y==y0){ int k=0; cd[0][t]=mrOf(B); auto nb=[&](int X,int Y){ if(X<0||Y<0||X>=P.W8||Y>=P.H8) return; const Blk b=in[Y*P.W8+X]; if(b.ref!=REF_INTRA&&!b.ymode) cd[++k][t]=mrOf(b); };
            nb(x-1,y); nb(x,y-1); nb(x-1,y+m-1); nb(x+n-1,y-1); if(avTR(P,x,y,n)) nb(x+n,y-1); nk[t]=(u8)k; } } } }
    SYNC; if(!any[0]) return;
    auto cand=[&](int c,int o)->MR{ MR b=cd[0][o]; if(c){ const int k=(c-1)&3,dx=k==1?-st:k==2?st:0,dy=k==0?-st:k==3?st:0; MV&v=c<5?b.mv0:b.mv1; v=mk(v.x+dx,v.y+dy); } return b; };
    _Pragma("unroll 1") for(int ps=0;ps<np;ps++){ // blocks that moved are tried again
    for(int i=t;i<576;i+=T){ sse[i>>6][i&63]=0; sat[i>>6][i&63]=0; } SYNC;
    // a thread takes one 8x8 cell and one of the two vectors: the other prediction stays, five positions of this one
    for(int j=t;j<128;j+=T){ const int q=j&63,o=org[q],r=j>>6; if(o==255||!pk[o]) continue; const int X=(SX+(q&7))*8,Y=(SYy+(q>>3))*8; u32 a[16],f[16]; cellSrc(P,X,Y,a); cellRef(P,1-r,r?cd[0][o].mv0:cd[0][o].mv1,X,Y,f);
        _Pragma("unroll 1") for(int k=r;k<5;k++){ const int c=k?r*4+k:0; const MR b=cand(c,o); u32 p[16]; cellRef(P,r,r?b.mv1:b.mv0,X,Y,p); avg8(p,f); atomicAdd(&sse[c][o],sseCell(a,p)); atomicAdd(&sat[c][o],satdCell(a,p)); } }
    SYNC;
    if(!t) any[0]=0; SYNC; if(t<64&&org[t]==t&&pk[t]){ const Blk B=in[(SYy+(t>>3))*P.W8+SX+(t&7)]; const int k=nk[t],n=max(1<<B.sw,1<<B.sh); float bj=1e30f; int bc=0; for(int c=0;c<9;c++){ const MR b=cand(c,t); const MV w=c<5?b.mv0:b.mv1; if(c&&!mvok(P,(SX+(t&7))*8,(SYy+(t>>3))*8,8*n,w.x,w.y)) continue; int same=0; for(int i=1;i<=k;i++) same+=sameMv(b,cd[i][t]); float z;
            if(same) z=3.5f+0.3f*(k-same); else { z=4.f; for(int r=0;r<2;r++){ const MV v=r?b.mv1:b.mv0; float q9=99; for(int i=1;i<=k;i++){ const MR a=cd[i][t]; if(a.ref==REF_BI||a.ref==r){ const MV u=r?a.mv1:a.mv0; q9=min(q9,(v.x==u.x&&v.y==u.y)?0.5f:3.f+0.8f*(mvlen((v.x-u.x)>>1)+mvlen((v.y-u.y)>>1))); } } if(q9==99) q9=3.f+0.8f*(mvlen(v.x>>1)+mvlen(v.y>>1)); z+=q9; } }
            const float e=sse[c][t],j=(B.skip?e:fminf(P.lamSad*P.clam*sat[c][t]+5.f*P.lam,e))+P.lam*z; if(j<bj){ bj=j; bc=c; } } pk[t]=bc!=0; if(bc){ cd[0][t]=cand(bc,t); mvd[t]=1; any[0]=1; } }
    SYNC; const int more=any[0]; SYNC; if(!more) break; }
    if(t<64&&org[t]!=255&&mvd[org[t]]){ const MR b=cd[0][org[t]]; Blk&O=out[(SYy+(t>>3))*P.W8+SX+(t&7)]; O.mv0=b.mv0; O.mv1=b.mv1; }
}
DI u32 pk16(int a,int b){ return ((u32)a&0xffff)|(u32)b<<16; }
DI void put8(short*o,int n,const short*b){ if(n==8) *(uint4*)o=make_uint4(pk16(b[0],b[1]),pk16(b[2],b[3]),pk16(b[4],b[5]),pk16(b[6],b[7])); else *(uint2*)o=make_uint2(pk16(b[0],b[1]),pk16(b[2],b[3])); } // one store: shared memory shares its port with the caches
// One horizontally filtered row: n = 4 or 8 results from the pixels p[0..n+6]; f: weights, halved and packed. Few wide loads instead of one per pixel.
#if BD==8
DI short fir(const u32*f,u32 a,u32 b){ return (short)(dp4(f[1],b,dp4(f[0],a,2))>>2); }
DI void frow(const PX*p,int n,const u32*wx,short*out){ short b[8]; size_t a=(size_t)p; const uint4*q=(const uint4*)(a&~(size_t)15); const uint4 e=q[0],g=q[1]; const bool o2=a&8,o1=a&4; const int s=(a&3)*8; const u32 z0=o2?e.z:e.x,z1=o2?e.w:e.y,z2=o2?g.x:e.z,z3=o2?g.y:e.w,z4=o2?g.z:g.x,z5=o2?g.w:g.y,w0=o1?z1:z0,w1=o1?z2:z1,w2=o1?z3:z2,w3=o1?z4:z3,w4=o1?z5:z4; const u32 a0=__funnelshift_r(w0,w1,s),a1=__funnelshift_r(w1,w2,s),a2=__funnelshift_r(w2,w3,s),a3=__funnelshift_r(w3,w4,s);
    b[0]=fir(wx,a0,a1);
    #pragma unroll
    for(int i=1;i<4;i++) b[i]=fir(wx,__funnelshift_r(a0,a1,8*i),__funnelshift_r(a1,a2,8*i));
    if(n==8){ b[4]=fir(wx,a1,a2);
        #pragma unroll
        for(int i=1;i<4;i++) b[4+i]=fir(wx,__funnelshift_r(a1,a2,8*i),__funnelshift_r(a2,a3,8*i)); } put8(out,n,b); }
#else
DI short fir(const u32*f,u32 a,u32 b,u32 c,u32 d){ return (short)(dp2h(d,f[1],dp2l(c,f[1],dp2h(b,f[0],dp2l(a,f[0],2))))>>2); }
DI void frow(const PX*p,int n,const u32*wx,short*out){ short b[8]; size_t a=(size_t)p; const uint4*z=(const uint4*)(a&~(size_t)15); const bool o2=a&8,o1=a&4; const int s=(a&2)*8; const uint4 e=z[0],g=z[1],l=n==8||(a&15)>10?z[2]:make_uint4(0,0,0,0); const u32 r[12]={e.x,e.y,e.z,e.w,g.x,g.y,g.z,g.w,l.x,l.y,l.z,l.w}; u32 m[10],w[9],v[8];
    #pragma unroll
    for(int i=0;i<10;i++) m[i]=o2?r[i+2]:r[i];
    #pragma unroll
    for(int i=0;i<9;i++) w[i]=o1?m[i+1]:m[i];
    #pragma unroll
    for(int i=0;i<8;i++) v[i]=__funnelshift_r(w[i],w[i+1],s);
    #pragma unroll
    for(int i=0;i<2;i++){ b[2*i]=fir(wx,v[i],v[i+1],v[i+2],v[i+3]); b[2*i+1]=fir(wx,hl16(v[i],v[i+1]),hl16(v[i+1],v[i+2]),hl16(v[i+2],v[i+3]),hl16(v[i+3],v[i+4])); }
    if(n==8)
        #pragma unroll
        for(int i=2;i<4;i++){ b[2*i]=fir(wx,v[i],v[i+1],v[i+2],v[i+3]); b[2*i+1]=fir(wx,hl16(v[i],v[i+1]),hl16(v[i+1],v[i+2]),hl16(v[i+2],v[i+3]),hl16(v[i+3],v[i+4>7?7:i+4])); } put8(out,n,b); }
#endif
// Vertical counterpart: four results of one row from eight filtered rows, half of the usual sum.
DI void fcol(const short(*b)[8],int cy,int cx,const u32*wy,int*h){ u32 q[4][4]; // pixel k of rows 2i and 2i+1 in one word
    #pragma unroll
    for(int i=0;i<4;i++){ const uint2 e=*(const uint2*)&b[cy+2*i][cx],o=*(const uint2*)&b[cy+2*i+1][cx]; const u32 e0=e.x,e1=e.y,o0=o.x,o1=o.y; q[0][i]=lo16(e0,o0); q[1][i]=hi16(e0,o0); q[2][i]=lo16(e1,o1); q[3][i]=hi16(e1,o1); }
    #pragma unroll
    for(int k=0;k<4;k++) h[k]=dp2h(q[k][3],wy[1],dp2l(q[k][2],wy[1],dp2h(q[k][1],wy[0],dp2l(q[k][0],wy[0],0)))); }
// Inter prediction of the whole frame, straight into the reconstruction: a group handles four 8x8 cells, 16 threads each (one filtered row per thread).
extern "C" __global__ void k_mc(FP P){
    int t=threadIdx.x&15,ci=threadIdx.x>>4,g=blockIdx.x*4+ci,x=g%(P.WA/8),y=g/(P.WA/8); __shared__ __align__(16) short tb[4][15][8]; short(*b)[8]=tb[ci]; if(g>=P.WA/8*(P.HA/8)) x=y=1<<20;
    int xc=min(x,P.W8-1),yc=min(y,P.H8-1); Blk B=P.blk[yc*P.W8+xc]; bool on=x<(1<<20)&&B.ref!=REF_INTRA&&x<(xc&~((1<<B.sw)-1))+(1<<B.sw)&&y<(yc&~((1<<B.sh)-1))+(1<<B.sh); bool bi=B.ref==REF_BI; int X=x*8,Y=y*8; // cells outside the frame belong to the block at its edge
    const bool gb=on&&B.ymode;
#if BD==8
    if(on&&!bi&&!gb&&t<8){ MV v=B.ref?B.mv1:B.mv0; u32 u,w; trow(P,tpos(P,B.ref,v,X,Y),t,u,w); u32*d=(u32*)(P.rec[0]+(size_t)(Y+t)*P.WA+X); d[0]=u; d[1]=w; } // quarter-pel planes already hold the exact prediction
#endif
    for(int pl=0;pl<3;pl++){ int n=pl?4:8,px=pl?X/2:X,py=pl?Y/2:Y,p0[4]={0,0,0,0}; const bool wp=gb&&(!pl||(B.sw&&B.sh)); bool go=on&&(pl||bi||BD>8)&&!wp; if(wp&&t<n){ const int st=pl?P.WA/2:P.WA; const size_t z=(size_t)(py+t)*st+px,q=z+(pl?(size_t)P.WA*P.HA/4*(3+pl):0); for(int i=0;i<n;i++) P.rec[pl][z+i]=bi?pxc((P.wC[0][q+i]+P.wC[1][q+i]+16)>>5):P.wP[B.ref][q+i]; }
        for(int r=0;r<2;r++){ bool me=go&&(bi||r==B.ref); MV v=r?B.mv1:B.mv0; int rs=pl?P.SC:P.SY,fx=pl?v.x&15:(v.x&7)*2,fy=pl?v.y&15:(v.y&7)*2; const uint2 hx=pl&&!B.sw?F4P[fx]:P.shp?F8SP[fx]:F8P[fx],hy=pl&&!B.sh?F4P[fy]:P.shp?F8SP[fy]:F8P[fy]; const u32 wx[2]={hx.x,hx.y},wy[2]={hy.x,hy.y};
            if(me&&t<n+7) frow((pl?P.refC[r][pl-1]:P.refH[r])+(ptrdiff_t)(py+t+(pl?v.y>>4:v.y>>3)-3)*rs+px+(pl?v.x>>4:v.x>>3)-3,n,wx,b[t]);
            SYNC;
            int cx=n==8?(t&1)*4:0,cy=n==8?t>>1:t; if(me&&cy<n){
                int hs[4]; fcol(b,cy,cx,wy,hs);
                #pragma unroll
                for(int k=0;k<4;k++){ const int h=hs[k]; // half of the usual sum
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
// ---------- temporal filter: a group handles four 8x8 cells, 16 threads each; weights per 4x4 ----------
// AV1 sharp filter: keeps more detail when neighbours are blended (P.tfsh 1: luma, 2: also chroma, and no rounding before the blend)
extern "C" __global__ void k_tf(FP P,float*acc,float*cnt,float n2){
    const int t=threadIdx.x&15,ci=threadIdx.x>>4,g=blockIdx.x*4+ci,gw=P.WA/8,x8=g%gw,y8=g/gw,X=x8*8,Y=y8*8; __shared__ int d2[4][12][2]; __shared__ float ws[4][4]; __shared__ __align__(16) short tb[4][15][8]; int(*d)[2]=d2[ci]; float*w=ws[ci]; short(*b)[8]=tb[ci];
    bool on=g<gw*(P.HA/8); const MV v=on?P.mvA[0][g]:mk(0,0); // on: this cell has something to add
    if(on&&t<12){ MV va=v,vb=v; const bool two=P.tfq&&qpair(v,va,vb); const TP qa=tposq(P,0,va,X-2,Y-2),qb=tposq(P,0,vb,X-2,Y-2); auto win=[&](const TP&q,u32*c){ const uint2*k=(const uint2*)(q.b+tof(P.SY,P.planeSz,q.x>>3,q.y+t)); const uint2 k0=k[0],k1=k[4],k2=k[8]; const bool o=q.x&4; const int h=(q.x&3)*8; const u32 m0=o?k0.y:k0.x,m1=o?k1.x:k0.y,m2=o?k1.y:k1.x,m3=o?k2.x:k1.y; c[0]=__funnelshift_r(m0,m1,h); c[1]=__funnelshift_r(m1,m2,h); c[2]=__funnelshift_r(m2,m3,h); }; int e[3]={0,0,0}; const int y=t-2; // squared error of the 12x12 window around the cell, by columns of four pixels
        if(x8>0&&y8>0&&X+10<=P.WA&&Y+10<=P.HA){ const u32*S=(const u32*)(P.src8+(size_t)(Y+y)*P.WA+X-4); u32 s0=S[0],s1=S[1],s2=S[2],s3=X+12<=P.WA?S[3]:0;
            const u32 a[3]={__funnelshift_r(s0,s1,16),__funnelshift_r(s1,s2,16),__funnelshift_r(s2,s3,16)}; u32 c[3]; win(qa,c); if(two){ u32 c2[3]; win(qb,c2); c[0]=avg4(c[0],c2[0]); c[1]=avg4(c[1],c2[1]); c[2]=avg4(c[2],c2[2]); }
            #pragma unroll
            for(int i=0;i<3;i++) e[i]=(int)sq4(a[i],c[i],0); }
        else { const int sy=iclamp(Y+y,0,P.HA-1)-Y; const u8*S=P.src8+(size_t)(Y+sy)*P.WA+X; _Pragma("unroll 1") for(int x=0;x<12;x++){ const int sx=iclamp(X+x-2,0,P.WA-1)-X,k=(int)S[sx]-(two?(tpixq(P,0,va,X+sx,Y+sy)+tpixq(P,0,vb,X+sx,Y+sy)+1)>>1:tpixq(P,0,v,X+sx,Y+sy)); const int kk=k*k; if(x<4) e[0]+=kk; else if(x<8) e[1]+=kk; else e[2]+=kk; } }
        d[t][0]=e[0]+e[1]; d[t][1]=e[1]+e[2]; }
    SYNC; if(on&&t<4){ int e=0,y0=(t>>1)*4; for(int y=0;y<8;y++) e+=d[y0+y][t&1]; const float r=e/64.f/n2; float z=expf(-2.f*fmaxf(0.f,r-1.f)); w[t]=z<0.02f?0:z; }
    SYNC; on=on&&w[0]+w[1]+w[2]+w[3]!=0.f; if(on&&t<4&&w[t]>0) cnt[(size_t)(Y/4+(t>>1))*(P.WA/4)+X/4+(t&1)]+=w[t];
    const size_t nl=(size_t)P.WA*P.HA;
    for(int pl=0;pl<3;pl++){ const int n=pl?4:8,st=pl?P.WA/2:P.WA,rs=pl?P.SC:P.SY,px=pl?X/2:X,py=pl?Y/2:Y,fx=pl?v.x&15:(v.x&7)*2,fy=pl?v.y&15:(v.y&7)*2; const uint2 hx=pl?(P.tfsh>1?F8SP:F4P)[fx]:(P.tfsh?F8SP:F8P)[fx],hy=pl?(P.tfsh>1?F8SP:F4P)[fy]:(P.tfsh?F8SP:F8P)[fy]; const u32 wx[2]={hx.x,hx.y},wy[2]={hy.x,hy.y};
        if(on&&t<n+7) frow((pl?P.refC[0][pl-1]:P.refH[0])+(ptrdiff_t)(py+t+(pl?v.y>>4:v.y>>3)-3)*rs+px+(pl?v.x>>4:v.x>>3)-3,n,wx,b[t]);
        SYNC; const int cx=n==8?(t&1)*4:0,cy=n==8?t>>1:t; if(on&&cy<n){ int h[4]; fcol(b,cy,cx,wy,h); const float q0=pl?w[(cy>>1)*2]:w[(cy>>2)*2+(cx>>2)],q1=pl?w[(cy>>1)*2+1]:q0;
            if(q0+q1>0){ float4*o=(float4*)(acc+(pl?nl+(pl-1)*(nl/4):0)+(size_t)(py+cy)*st+px+cx); float4 a=*o; auto val=[&](int k)->float{ return P.tfsh>1?fminf(fmaxf(h[k]*(1.f/1024),0.f),(float)PMAX):(float)pxc((h[k]+512)>>10); }; a.x+=q0*val(0); a.y+=q0*val(1); a.z+=q1*val(2); a.w+=q1*val(3); *o=a; } }
        SYNC; }
}
extern "C" __global__ void k_tfio(PX*src,float*acc,float*cnt,int WA,int HA,int fin){ // begin: load centre frame; end: write filtered source. Four pixels per thread
    const size_t k=((size_t)blockIdx.x*blockDim.x+threadIdx.x)*4,nl=(size_t)WA*HA; if(k>=nl*3/2) return; const int pl=k<nl?0:1; const size_t o=pl?(k-nl)%(nl/4):k; const int st=pl?WA/2:WA,x=o%st,y=o/st,c=pl?(y>>1)*(WA/4)+(x>>1):(y>>2)*(WA/4)+(x>>2); u32*q=(u32*)(src+k);
    if(!fin){ const u32 a=q[0]; float4 f;
#if BD==8
        f=make_float4(a&255,a>>8&255,a>>16&255,a>>24);
#else
        const u32 b=q[1]; f=make_float4(a&0xffff,a>>16,b&0xffff,b>>16);
#endif
        *(float4*)(acc+k)=f; if(k<nl/16) *(float4*)(cnt+k)=make_float4(1.f,1.f,1.f,1.f); }
    else { const float4 f=*(const float4*)(acc+k); const float c0=cnt[c],c1=pl?cnt[c+1]:c0; const u32 v0=(PX)(f.x/c0+0.5f),v1=(PX)(f.y/c0+0.5f),v2=(PX)(f.z/c1+0.5f),v3=(PX)(f.w/c1+0.5f);
#if BD==8
        q[0]=v0|v1<<8|v2<<16|v3<<24;
#else
        q[0]=v0|v1<<16; q[1]=v2|v3<<16;
#endif
    }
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
    const Blk*A=B-(dir?P.W8:1); int m=dir?min((int)A->sh,(int)B->sh):min((int)A->sw,(int)B->sw); int pl=t<8?0:t<12?1:2,lv=P.pick?P.flt->lf[pl?pl+1:dir]:P.lf[pl?pl+1:dir]; if(!lv) return; if(!pl&&(dir?x*8+(t&4)>=P.W:y*8+(t&4)>=P.H)) return; /* 4x4 units outside the cropped frame are not filtered, but CDEF still reads them */ int l=pl?(t&3):t,st=pl?P.WA/2:P.WA,k=pl?4:8; PX*p=P.rec[pl]+(size_t)y*k*st+x*k+(dir?l:l*st);
    lpf(p,dir?st:1,pl?(m?6:4):(m?14:8),lv);
}

// ---------- CDEF ----------
__constant__ int DV[9]={0,840,420,280,210,168,140,120,105};
__constant__ signed char CD[8][2][2]={{{-1,1},{-2,2}},{{0,1},{-1,2}},{{0,1},{0,2}},{{0,1},{1,2}},{{1,1},{2,2}},{{1,0},{2,1}},{{1,0},{2,0}},{{1,0},{2,-1}}};
DI int cons(int d,int th,int sh){ int a=abs(d); a=min(a,max(0,th-(a>>sh))); return d<0?-a:a; } // sh: shOf(th,damping)
DI int shOf(int th,int dm){ return th?max(0,dm-(31-__clz(th))):0; }
DI void cdefSums(int pa[8][16],int v,int x,int y){ atomicAdd(&pa[0][y+x],v); atomicAdd(&pa[1][y+x/2],v); atomicAdd(&pa[2][y],v); atomicAdd(&pa[3][3+y-x/2],v); atomicAdd(&pa[4][7+y-x],v); atomicAdd(&pa[5][3-y/2+x],v); atomicAdd(&pa[6][x],v); atomicAdd(&pa[7][y/2+x],v); }
DI int cdefCost(const int*q,int t){ int c=0; if(t==2||t==6){ for(int i=0;i<8;i++) c+=q[i]*q[i]; c*=105; } else if(!(t&1)){ for(int i=0;i<7;i++) c+=(q[i]*q[i]+q[14-i]*q[14-i])*DV[i+1]; c+=q[7]*q[7]*105; } else { for(int j=0;j<5;j++) c+=q[3+j]*q[3+j]; c*=105; for(int j=0;j<3;j++) c+=(q[j]*q[j]+q[10-j]*q[10-j])*DV[2*j+2]; } return c; }
// Lines of each direction after the shifts in cdefDir: weight<<8 | pixels in the line; for straight, half and full slope
__constant__ u32 CLN[3][15]={
#define L_(w,n) ((w)<<8|(n))
{L_(105,8),L_(105,8),L_(105,8),L_(105,8),L_(105,8),L_(105,8),L_(105,8),L_(105,8),0,0,0,0,0,0,0},
{L_(420,2),L_(210,4),L_(140,6),L_(105,8),L_(105,8),L_(105,8),L_(105,8),L_(105,8),L_(140,6),L_(210,4),L_(420,2),0,0,0,0},
{L_(840,1),L_(420,2),L_(280,3),L_(210,4),L_(168,5),L_(140,6),L_(120,7),L_(105,8),L_(120,7),L_(140,6),L_(168,5),L_(210,4),L_(280,3),L_(420,2),L_(840,1)}};
#undef L_
DI void tr4(u32&a,u32&b,u32&c,u32&d){ const u32 e=__byte_perm(a,b,0x5140),f=__byte_perm(a,b,0x7362),g=__byte_perm(c,d,0x5140),h=__byte_perm(c,d,0x7362); a=lo16(e,g); b=hi16(e,g); c=lo16(f,h); d=hi16(f,h); } // 4x4 bytes, rows and columns swapped
// Strength of direction d of an 8x8 block, in registers. Every direction is the sum of the eight rows, each moved by 0, y/2 or y pixels, of the block itself, mirrored or with rows and columns swapped.
DI int cdefDir(const PX*I,int st,int d){ u32 a[8],b[8];
    #pragma unroll
    for(int y=0;y<8;y++){
#if BD==8
        const uint2 q=*(const uint2*)(I+y*st); a[y]=q.x; b[y]=q.y;
#else
        const uint4 q=*(const uint4*)(I+y*st); const u32 m=0x00ff00ff; a[y]=__byte_perm(q.x>>HS&m,q.y>>HS&m,0x6420); b[y]=__byte_perm(q.z>>HS&m,q.w>>HS&m,0x6420);
#endif
    }
    const bool vf=d==3||d==5; const int k=d==2||d==6?0:d&1?1:2;
    if(d>=1&&d<=3){ tr4(a[0],a[1],a[2],a[3]); tr4(b[0],b[1],b[2],b[3]); tr4(a[4],a[5],a[6],a[7]); tr4(b[4],b[5],b[6],b[7]);
        #pragma unroll
        for(int i=0;i<4;i++){ const u32 z=b[i]; b[i]=a[4+i]; a[4+i]=z; } }
    if(d==4)
        #pragma unroll
        for(int i=0;i<8;i++){ const u32 z=__byte_perm(a[i],0,0x0123); a[i]=__byte_perm(b[i],0,0x0123); b[i]=z; }
    u32 s[8]={0,0,0,0,0,0,0,0}; const int so=k?16:0,se=k==2?16:0; // two 16-bit sums per word
    #pragma unroll
    for(int y=7;y>=0;y--){ const u32 e=vf?a[7-y]:a[y],f=vf?b[7-y]:b[y]; const int sh=y&1?so:se;
        if(y<7){
            #pragma unroll
            for(int i=7;i>0;i--) s[i]=__funnelshift_l(s[i-1],s[i],sh);
            s[0]<<=sh; }
        s[0]+=__byte_perm(e,0,0x4140); s[1]+=__byte_perm(e,0,0x4342); s[2]+=__byte_perm(f,0,0x4140); s[3]+=__byte_perm(f,0,0x4342); }
    int c=0;
    #pragma unroll
    for(int i=0;i<15;i++){ const u32 l=CLN[k][i]; const int q=(int)(s[i>>1]>>(16*(i&1))&0xffff)-(int)(l&255)*128; c+=q*q*(int)(l>>8); }
    return c; }
// Four pixels from x0 on, x0 from -2 to W-2; those outside 0..W-1 are undefined. Only words inside the row are read
DI void cdefTap(const PX*row,int x0,int W,int*w){ const int n=4/(int)sizeof(PX),xa=x0&~(n-1),h=(x0-xa)*(int)sizeof(PX)*8; const u32*q=(const u32*)(row+xa);
#if BD==8
    const u32 a=xa>=0?q[0]:0,b=h&&xa+4<W?q[1]:0,v=__funnelshift_r(a,b,h);
    #pragma unroll
    for(int k=0;k<4;k++) w[k]=v>>(8*k)&255;
#else
    const u32 a=xa>=0?q[0]:0,b=xa+2<W?q[1]:0,c=h&&xa+4<W?q[2]:0,v0=__funnelshift_r(a,b,h),v1=__funnelshift_r(b,c,h); w[0]=v0&0xffff; w[1]=v0>>16; w[2]=v1&0xffff; w[3]=v1>>16;
#endif
}
extern "C" __global__ void k_cdef(FP P){ // four 8x8 cells, 16 threads each; a thread filters four pixels at a time
    if(P.pick){ P.cdefY=P.flt->cy; P.cdefUV=P.flt->cu; }
    const int ci=threadIdx.x>>4,g=blockIdx.x*4+ci,t=threadIdx.x&15,WA=P.WA; if(g>=P.W8*P.H8) return; const int x8=g%P.W8,y8=g/P.W8; const bool on=!P.blk[g].skip&&(P.cdefY|P.cdefUV);
    __shared__ int cost[4][8]; __shared__ int dv[4][2];
    if(!on){ int pl=t<8?0:t<12?1:2,l=pl?t&3:t,k=pl?4:8,st=pl?WA/2:WA; size_t o=(size_t)(y8*k+l)*st+x8*k; const u32*a=(const u32*)(P.rec[pl]+o); u32*d=(u32*)(P.out[pl]+o); // not filtered: copy rows
        #pragma unroll
        for(int i=0;i<2*(int)sizeof(PX);i++) if(!pl||i<(int)sizeof(PX)) d[i]=a[i];
        return; }
    if(t<8) cost[ci][t]=cdefDir(P.rec[0]+(size_t)y8*8*WA+x8*8,WA,t);
    SYNC; if(!t){ const int*c=cost[ci]; int b=0,bd=0; for(int i=0;i<8;i++) if(c[i]>b){ b=c[i]; bd=i; } dv[ci][0]=bd; dv[ci][1]=(b-c[(bd+4)&7])>>10; }
    SYNC; const int d0=dv[ci][0],vr=dv[ci][1]; const bool ex=x8==0||x8==P.W8-1;
    for(int c=0;c<2;c++){ if(c&&t>7) break; const int pl=c?1+(t>>2):0,k=c?4:8,st=c?WA/2:WA,X=x8*k+(c?0:(t&1)*4),Y=y8*k+(c?t&3:t>>1),W=P.W8*k,H=P.H8*k,str=c?P.cdefUV:P.cdefY; const PX*row=P.rec[pl]+(size_t)Y*st; const u32*in=(const u32*)(row+X); u32*out=(u32*)(P.out[pl]+(size_t)Y*st+X);
        if(!str){ out[0]=in[0]; if(BD>8) out[1]=in[1]; continue; }
        int ps=str>>2,ss=str&3; ss+=ss==3; ps<<=HS; ss<<=HS; const int dir=ps?d0:0,dm=P.cdefDamp+HS-(c!=0); if(!c){ const int i=(vr>>6)?min(31-__clz(vr>>6),12):0; ps=vr?(ps*(4+i)+8)>>4:0; }
        const int shp=shOf(ps,dm),shs=shOf(ss,dm); int v[4],sum[4]={0,0,0,0},mx[4],mn[4]; cdefTap(row,X,W,v);
        #pragma unroll
        for(int i=0;i<4;i++) mx[i]=mn[i]=v[i];
        for(int h=ps?0:2;h<(ss?6:2);h++) for(int q=0;q<2;q++){ // a filter of strength 0 adds nothing and cannot reach the limits
            const int pt=((ps>>HS)&1)?3:(q?2:4),wt=h<2?pt:q?1:2,th=h<2?ps:ss,sh=h<2?shp:shs,dd=h<2?dir:h<4?(dir+2)&7:(dir+6)&7,sg=(h&1)?-1:1,oy=sg*CD[dd][q][0],ox=sg*CD[dd][q][1]; if((unsigned)(Y+oy)>=(unsigned)H) continue; int w[4]; cdefTap(row+(ptrdiff_t)oy*st,X+ox,W,w);
            #pragma unroll
            for(int i=0;i<4;i++) if(!ex||(unsigned)(X+ox+i)<(unsigned)W){ mx[i]=max(mx[i],w[i]); mn[i]=min(mn[i],w[i]); sum[i]+=wt*cons(w[i]-v[i],th,sh); } }
        #pragma unroll
        for(int i=0;i<4;i++) v[i]=iclamp(v[i]+((8+sum[i]-(sum[i]<0))>>4),mn[i],mx[i]);
        if(BD==8) out[0]=v[0]|v[1]<<8|v[2]<<16|v[3]<<24; else { out[0]=v[0]|v[1]<<16; out[1]=v[2]|v[3]<<16; } }
}

// ---------- choosing the filter strengths of a frame on a sample of its superblocks (P.pick: one of so many per row) ----------
DI int pickSb(const FP&P,int i){ int nx=(P.sbW+P.pick-1)/P.pick,y=i/nx,x=(i%nx)*P.pick+(y*3)%P.pick; return y<P.sbH&&x<P.sbW?y*P.sbW+x:-1; }
DI float structErr(int n,int ss,int sd,float s2,float d2,float e){ const float q=1.f/(1<<(2*HS)),vs=(s2-ss*(float)ss/n)*q,vd=(d2-sd*(float)sd/n)*q; return e*q*.5f*(vs+vd+400.f)/sqrtf(20000.f+vs*vd); } // squared error, weighted higher where detail is lost (as in libaom)
#define NLF 7
__constant__ float LFM[NLF]={.15f,.3f,.5f,.75f,1.f,1.3f,1.7f};
#define NCP 7
#define NCS 4
__constant__ unsigned char CPV[NCP]={0,1,2,3,5,8,12};
DI int lfCand(int lfl,int c){ return min(63,(int)(lfl*LFM[c]+.5f)); }
template<int K> DI void lfTile(const FP&P,int sb,int pl,int lfl,u64*tab,PX*T,const u8*el,int*er){ // K: samples per 8x8 cell; T: tile with one cell of margin
    const int N=10*K,M=8*K,st=pl?P.WA/2:P.WA,t=threadIdx.x,TT=blockDim.x,X0=(sb%P.sbW)*M-K,Y0=(sb/P.sbW)*M-K,XM=P.WA/8*K-1,YM=P.HA/8*K-1,W=pl?(P.W+1)/2:P.W,H=pl?(P.H+1)/2:P.H; const PX*R=P.rec[pl],*S=P.src[pl]; int last=-1;
    _Pragma("unroll 1") for(int c=0;c<NLF;c++){ const int lv=lfCand(lfl,c); if(lv==last) continue; last=lv; SYNC;
        _Pragma("unroll 1") for(int i=t;i<N*N;i+=TT) T[i]=R[(size_t)iclamp(Y0+i/N,0,YM)*st+iclamp(X0+i%N,0,XM)];
        SYNC;
        _Pragma("unroll 1") for(int d=0;d<2;d++){ _Pragma("unroll 1") for(int i=t;i<9*N;i+=TT){ const int e=i/N,l=i%N,f=el[d*90+e*10+l/K]; if(f&&lv) lpf(T+(d?(e+1)*K*N+l:l*N+(e+1)*K),d?N:1,f==1?(pl?4:8):(pl?6:14),lv); } SYNC; }
        for(int i=t;i<64;i+=TT) er[i]=0; SYNC;
        _Pragma("unroll 1") for(int b=t;b<64;b+=TT){ const int x=(b&7)*K,y=(b>>3)*K; if(X0+K+x+K>W||Y0+K+y+K>H) continue; int ss=0,sd=0,s2=0,d2=0,e=0; _Pragma("unroll 1") for(int j=0;j<K;j++) _Pragma("unroll 1") for(int i=0;i<K;i++){ int s=S[(size_t)(Y0+K+y+j)*st+X0+K+x+i],v=T[(K+y+j)*N+K+x+i]; ss+=s; sd+=v; s2+=s*s; d2+=v*v; e+=(s-v)*(s-v); } er[b]=pl?e:(int)structErr(64,ss,sd,s2,d2,e); }
        SYNC; if(!t){ u64 a=0; _Pragma("unroll 1") for(int i=0;i<64;i++) a+=er[i]; atomicAdd(tab+c*3+pl,a); } }
}
extern "C" __global__ void k_lfpick(FP P,int lfl,u64*tab){
    const int sb=pickSb(P,blockIdx.x),t=threadIdx.x; if(sb<0) return; __shared__ PX T[80*80]; __shared__ u8 el[180]; __shared__ int er[64]; const int SX=(sb%P.sbW)*8,SYy=(sb/P.sbW)*8;
    for(int i=t;i<180;i+=blockDim.x){ const int d=i/90,e=i%90/10,l=i%10-1,x=SX+(d?l:e),y=SYy+(d?e:l),c=d?y:x; u8 f=0; if(c>0&&x>=0&&y>=0&&x<P.W8&&y<P.H8){ const Blk*B=&P.blk[y*P.W8+x],*A=B-(d?P.W8:1); const int n=1<<(d?B->sh:B->sw); if(!(c&(n-1))) f=1+(d?min((int)A->sh,(int)B->sh)>0:min((int)A->sw,(int)B->sw)>0); } el[i]=f; }
    SYNC; lfTile<8>(P,sb,0,lfl,tab,T,el,er); SYNC; _Pragma("unroll 1") for(int pl=1;pl<3;pl++){ lfTile<4>(P,sb,pl,lfl,tab,T,el,er); SYNC; }
}
extern "C" __global__ void k_cdpick(FP P,u64*tab){ // 64 threads per 8x8; every strength pair from sums shared between them
    const int sb=pickSb(P,blockIdx.x>>6),t=threadIdx.x; if(sb<0) return; const int x8=(sb%P.sbW)*8+(blockIdx.x&7),y8=(sb/P.sbW)*8+(blockIdx.x>>3&7); if((x8+1)*8>P.W||(y8+1)*8>P.H) return; const int g=y8*P.W8+x8,WA=P.WA; if(P.blk[g].skip) return;
    __shared__ int dv[2],cost[8]; __shared__ PX val[NCP*NCS][64]; __shared__ PX org[64]; const int x=t&7,y=t>>3; const PX*I=P.rec[0]+(size_t)y8*8*WA+x8*8;
    { __shared__ int pa[8][16]; pa[t>>3][(t&7)*2]=0; pa[t>>3][(t&7)*2+1]=0; SYNC; cdefSums(pa,(I[y*WA+x]>>HS)-128,x,y); SYNC; if(t<8) cost[t]=cdefCost(pa[t],t); }
    SYNC; if(!t){ int b=0,bd=0; for(int i=0;i<8;i++) if(cost[i]>b){ b=cost[i]; bd=i; } dv[0]=bd; dv[1]=(b-cost[(bd+4)&7])>>10; } SYNC;
    _Pragma("unroll 1") for(int ph=0;ph<2;ph++){ const int k=ph?4:8,st=ph?WA/2:WA; const bool on=!ph||t<32; const int pl=ph?1+(t>>4):0,lx=ph?t&3:x,ly=ph?t>>2&3:y,X=x8*k+lx,Y=y8*k+ly,W=P.W8*k,H=P.H8*k;
        if(on){ const PX*cp=P.rec[pl]+(size_t)Y*st+X; const int v=*cp,dm=P.cdefDamp+HS-ph; org[t]=P.src[pl][(size_t)Y*st+X]; int mx=v,mn=v,mx0=v,mn0=v,ps[NCP],sc[NCS],s0[NCS],pa_[NCP],ph_[NCP]; const int vr=dv[1],vi=(vr>>6)?min(31-__clz(vr>>6),12):0;
            _Pragma("unroll 1") for(int a=0;a<NCP;a++){ int s=CPV[a]<<HS; if(!ph) s=vr?(s*(4+vi)+8)>>4:0; ps[a]=0; pa_[a]=s; ph_[a]=shOf(s,dm); } for(int a=0;a<NCS;a++) sc[a]=s0[a]=0;
            _Pragma("unroll 1") for(int q=0;q<2;q++) _Pragma("unroll 1") for(int h=0;h<6;h++) _Pragma("unroll 1") for(int z=0;z<2;z++){ const int dir=z?0:dv[0],dd=h<2?dir:h<4?(dir+2)&7:(dir+6)&7,sg=(h&1)?-1:1,oy=sg*CD[dd][q][0],ox=sg*CD[dd][q][1]; if((unsigned)(Y+oy)>=(unsigned)H||(unsigned)(X+ox)>=(unsigned)W) continue; const int w=cp[oy*st+ox]; if(z){ mx0=max(mx0,w); mn0=min(mn0,w); } else { mx=max(mx,w); mn=min(mn,w); }
                if(h<2){ if(!z) _Pragma("unroll 1") for(int a=1;a<NCP;a++) ps[a]+=(((pa_[a]>>HS)&1)?3:(q?2:4))*cons(w-v,pa_[a],ph_[a]); } else _Pragma("unroll 1") for(int a=1;a<NCS;a++){ const int s=(a+(a==3))<<HS,e=(q?1:2)*cons(w-v,s,shOf(s,dm)); if(z) s0[a]+=e; else sc[a]+=e; } }
            _Pragma("unroll 1") for(int a=0;a<NCP;a++) _Pragma("unroll 1") for(int b=0;b<NCS;b++){ const bool z=!pa_[a]; const int sum=z?s0[b]:ps[a]+sc[b]; val[a*NCS+b][t]=iclamp(v+((8+sum-(sum<0))>>4),z?mn0:mn,z?mx0:mx); } }
        SYNC;
        if(t<NCP*NCS){ int ss=0,sd=0,s2=0,d2=0,e=0; _Pragma("unroll 1") for(int i=0;i<(ph?32:64);i++){ const int s=org[i],v=val[t][i]; ss+=s; sd+=v; s2+=s*s; d2+=v*v; e+=(s-v)*(s-v); } atomicAdd(tab+(NLF*3)+ph*NCP*NCS+t,(u64)(ph?e:(int)structErr(64,ss,sd,s2,d2,e))); }
        SYNC; }
}
// Turns the sums into this frame's strengths. mode 0: deblocking, 1: CDEF, 2: a frame nobody measures takes them over from its reference, 3: formula only
extern "C" __global__ void k_fltset(FP P,int mode,int lfl,u64*tab,const Flt*ref){
    if(threadIdx.x) return; Flt F=*P.flt;
    if(mode==0||mode==3){ F.lfl=lfl; for(int i=0;i<4;i++) F.lf[i]=lfl; F.cy=P.cdefY; F.cu=P.cdefUV; }
    if(!mode&&lfl) for(int p=0;p<3;p++){ u64 b=~0ull; int k=lfl,last=-1; _Pragma("unroll 1") for(int c=0;c<NLF;c++){ int l=lfCand(lfl,c); if(l==last) continue; last=l; const u64 v=tab[c*3+p]; if(v<b){ b=v; k=l; } } if(!p){ F.lf[0]=F.lf[1]=max(k,1); } else F.lf[p+1]=k; }
    if(mode==1) for(int h=0;h<2;h++){ u64 b=~0ull; int k=0; _Pragma("unroll 1") for(int c=0;c<NCP*NCS;c++){ const u64 v0=tab[NLF*3+h*NCP*NCS+c],v=v0+(u64)((double)v0*(h?0.f:P.pkb)*(CPV[c/NCS]+3*(c%NCS))); if(v<b){ b=v; k=c; } } const int s=CPV[k/NCS]*4+k%NCS; if(b) (h?F.cu:F.cy)=s; }
    if(mode==2){ const Flt R=*ref; F.lfl=lfl; for(int i=0;i<4;i++) F.lf[i]=R.lfl?iclamp((R.lf[i]*lfl*2+R.lfl)/(2*R.lfl),i<2,63):lfl; if(!lfl) for(int i=0;i<4;i++) F.lf[i]=0; F.cy=R.cy; F.cu=R.cu; }
    *P.flt=F; }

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
