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
DI void trq(const FP&P,const TR&e,uint2*u,uint2*v){ // four rows of one parity: 16 bytes at a time, two rows of a tile. An even start takes two reads per tile column instead of four, an odd one three
    const int o=e.z&1,z=e.z-o,H=P.SY*4; const u8*p0=e.p+(z>>2)*H+(z&2)*8,*p1=e.p+((z+2)>>2)*H+((z+2)&2)*8,*p2=p0+H; const uint4 a=*(const uint4*)p0,b=*(const uint4*)(p0+32),c=*(const uint4*)p1,d=*(const uint4*)(p1+32); uint4 f=c,g=d; if(o){ f=*(const uint4*)p2; g=*(const uint4*)(p2+32); }
    u[0]=o?make_uint2(a.z,a.w):make_uint2(a.x,a.y); u[1]=o?make_uint2(c.x,c.y):make_uint2(a.z,a.w); u[2]=o?make_uint2(c.z,c.w):make_uint2(c.x,c.y); u[3]=o?make_uint2(f.x,f.y):make_uint2(c.z,c.w);
    v[0]=o?make_uint2(b.z,b.w):make_uint2(b.x,b.y); v[1]=o?make_uint2(d.x,d.y):make_uint2(b.z,b.w); v[2]=o?make_uint2(d.z,d.w):make_uint2(d.x,d.y); v[3]=o?make_uint2(g.x,g.y):make_uint2(d.z,d.w); }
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
struct HE{ int a,b,c; u32 sa,sb,sc; }; // columns of the three words around a pixel group and how to spread their bytes: past an edge all four are the edge pixel. Worked out once per thread
DI void hcol(int x,int W,int&b,u32&sel){ b=iclamp(x,0,(W-1)&~3); sel=0;
    #pragma unroll
    for(int k=0;k<4;k++) sel|=(u32)(iclamp(x+k,0,W-1)-b)<<(4*k); } // x is a multiple of 4, W may be any width
DI HE hed(int x,int W){ HE e; hcol(x-4,W,e.a,e.sa); hcol(x,W,e.b,e.sb); hcol(x+4,W,e.c,e.sc); return e; }
DI void hrow(const u8*s,int st,int H,const HE&e,int y,u32 f0,u32 f1,u32*w){ const u8*r=s+(size_t)iclamp(y,0,H-1)*st;
    const u32 a=__byte_perm(*(const u32*)(r+e.a),0,e.sa),b=__byte_perm(*(const u32*)(r+e.b),0,e.sb),c=__byte_perm(*(const u32*)(r+e.c),0,e.sc); int o[4];
    #pragma unroll
    for(int i=0;i<4;i++){ const u32 l=i<3?__funnelshift_r(a,b,8*(i+1)):b,h=i<3?__funnelshift_r(b,c,8*(i+1)):c; o[i]=dp4(f1,h,dp4(f0,l,2))>>2; }
    w[0]=(o[0]&0xffff)|(u32)o[1]<<16; w[1]=(o[2]&0xffff)|(u32)o[3]<<16; }
extern "C" __global__ void __launch_bounds__(64,10) k_sub(const u8*s,int st,int W,int H,u8*o,int SY,int HP,int half){
    int X=(blockIdx.x*blockDim.x+threadIdx.x)*4,Y0=blockIdx.y*16,x=X-PAD; if(X>=SY) return; size_t P=(size_t)SY*HP;
    u32 f0[4],f1[4];
    #pragma unroll
    for(int i=0;i<4;i++){ const short*w=half&2?F8S[i*4]:F8[i*4]; f0[i]=packW(w); f1[i]=packW(w+4); }
    const HE ed=hed(x,W);
    #pragma unroll 1 // one copy of the code: four did not fit the instruction cache
    for(int fx=0;fx<4;fx+=1+(half&1)){ u32 w[8][2]; const uint2 g=half&2?F8SP[fx*4]:F8P[fx*4]; const u32 g0=g.x,g1=g.y;
        #pragma unroll
        for(int k=0;k<7;k++) hrow(s,st,H,ed,Y0+k-3-PAD,g0,g1,w[k]);
        for(int Y1=Y0;Y1<Y0+16;Y1+=8){ u32 kp[4][8];
          #pragma unroll
          for(int yy=0;yy<8;yy++){ const int Y=Y1+yy; hrow(s,st,H,ed,Y+4-PAD,g0,g1,w[7]);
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
                    trq(P,e,x,w);
                    #pragma unroll
                    for(int i=0;i<4;i++){ u32 k0,k1; tal(q.x,x[i],w[i],k0,k1); a+=__vsadu4(src[4*i+0],k0)+__vsadu4(src[4*i+1],k1); } } if(s) a*=2; else { const TR e=trb(P,q,1); uint2 x[4],w[4];
                    trq(P,e,x,w);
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
__constant__ unsigned char TYV[16]={0,1,0,1,2,0,2,1,2,3,0,3,1,3,2,3},TYH[16]={0,0,1,1,0,2,2,2,1,3,3,0,3,1,3,2};
#define SLOW 0
// The host turns SLOW into 1 for the options of preset slow, so that the other presets do not carry their code.
DI int txCls(int ty){ return !SLOW||ty<10?0:(ty&1)+1; } // 0: both directions, 1: only down the columns (scanned row by row), 2: only along the rows (scanned column by column)
template<int N> DI float txm(int a,int i){ return N==4?TXM4[a][i&15]:N==8?TXM8[a][i&63]:TXM16[a][i&255]; }
template<int N> DI float f1(const float*p,int st,int a,int k){ if(a==3) return p[k*st]; float s=0; p+=a==2?(N-1)*st:0; int d=a==2?-st:st; a=a!=0;
    #pragma unroll
    for(int n=0;n<N;n++) s+=txm<N>(a,k*N+n)*p[n*d];
    return s; }
template<int N> struct I1{ DI static void run(int a,const int*in,int*o,int m){ Idct<N>::run(in,o,m); } };
#define I1D(N,ID) template<> struct I1<N>{ DI static void run(int a,const int*in,int*o,int m){ if(!a) Idct<N>::run(in,o,m); else if(a==3){ for(int i=0;i<N;i++){ int x=in[i]; o[i]=ID; } } else iadst##N(in,o,m); } };
I1D(4,(5793*x+2048)>>12) I1D(8,x*2) I1D(16,(11586*x+2048)>>12)

template<int W,int H> DI int iscanR(int r,int c){ if(W==H) return iscan<W>(r,c); const int a=W<H?W:H,b=W<H?H:W; int d=r+c,k=W+H-1-d,p=d<a?d*(d+1)/2:d<b?a*(a+1)/2+(d-a)*a:W*H-k*(k+1)/2; return p+(H>W?r-max(0,d-(W-1)):min(d,H-1)-r); }
template<int W,int H> DI int iscC(int cls,int r,int c){ return !cls?iscanR<W,H>(r,c):cls==1?r*W+c:c*H+r; }
template<int W,int H> struct TX{ enum{ lw=LG<W>::v-2,lh=LG<H>::v-2,T=(lw+lh+1)/2,KW=W<32?W:32,KH=H<32?H:32,ms=LG<KW>::v+LG<KH>::v-4,SH=W==H?0:W<H?1:2,px=W*H,dsh=px>1024?2:px>256?1:0,sh=px<64?0:W==H?(W==8?1:2):1 }; }; // transform-size constants
template<int W,int H> DI int lvAt(const u8*lv,int st,int r,int c){ return r<H&&c<W?lv[r*st+c]:0; }
// bits of coefficient (r,c) at level L given neighbours' first-pass levels; L1 cost returned via *lo for L-1
struct CB { const float*b,*br; bool last; };
template<int W,int H,int SH> DI CB cbase(const Rates*R,const u8*lv,int st,int T,int pt,int r,int c,int si,int eob,int cls=0){
    int a=lvAt<W,H>(lv,st,r,c+1),b=lvAt<W,H>(lv,st,r+1,c),d=!cls?lvAt<W,H>(lv,st,r+1,c+1):cls==1?lvAt<W,H>(lv,st,r+2,c):lvAt<W,H>(lv,st,r,c+2); CB o; int tb=min(T,3); o.last=si==eob-1;
    if(o.last){ int cx=si==0?0:si<=W*H/8?1:si<=W*H/4?2:3; o.b=R->beob[T][pt][cx]-1; }
    else if(cls){ const int m=min(a,3)+min(b,3)+min(d,3)+(cls==1?min(lvAt<W,H>(lv,st,r+3,c),3)+min(lvAt<W,H>(lv,st,r+4,c),3):min(lvAt<W,H>(lv,st,r,c+3),3)+min(lvAt<W,H>(lv,st,r,c+4),3)); o.b=R->base[T][pt][min((m+1)>>1,4)+26+5*min(cls==1?r:c,2)]; }
    else { int cx=0; if(r+c){ int m=min(a,3)+min(b,3)+min(d,3)+min(lvAt<W,H>(lv,st,r,c+2),3)+min(lvAt<W,H>(lv,st,r+2,c),3); cx=min((m+1)>>1,4)+(SH==1&&r<2?11:SH==2&&c<2?16:r+c<2?1:r+c<4?6:21); } o.b=R->base[T][pt][cx]; }
    int m=min((a+b+d+1)>>1,6); if(r+c) m+=(cls?(cls==1?r:c)==0:r<2&&c<2)?7:14; o.br=R->br[tb][pt][m]; return o;
}
DI float cbits(const CB&k,int L){ float b=k.b[min(L,3)]; if(L){ b+=1; if(L>2){ b+=k.br[min(L-3,12)]; if(L>14) b+=2*(31-__clz(L-14))+1; } } return b; }
DI float eobBits(const Rates*R,int ms,int pt,int eob,int cls=0){ int k=eob<3?eob:33-__clz(eob-1); return cls?R->eob1[min(ms,4)][pt][k-1]:R->eob[ms][pt][k-1]; }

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
// log2 of x >= 0.5, near enough, and an integer below 2^22 as a float. No conversion instructions: they run at a quarter of the normal rate
DI float lg2q(float x){ return __int_as_float((__float_as_int(x)>>5)+(0x4B000000-(0x3f000000>>5)))*(1.f/262144)-32.9442259f; }
DI float fi(int v){ return __int_as_float(v+0x4B400000)-12582912.f; }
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
            for(int k=0;k<2;k++){ const float c=fabsf(__int_as_float((k?lo-hi:lo+hi)+0x4B400000)-12582912.f)*iq,e=c*c; z+=e; /* integer to float and log2 by bit tricks: the real ones are slow */ j+=c<0.6f?e:fminf(e,lq*(5.f+2.f*(lg2q(c*(1.f/0.6f))))); } } }
    J=j; Z=z; }
DI float psi(float c,float lq){ const float e=c*c; return c<0.6f?e:fminf(e,lq*(5.f+2.f*(lg2q(c*(1.f/0.6f))))); } // estimated distortion + rate of one coefficient, both in units of the squared quantiser step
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
// Hadamard of one 8x8 cell, halved, kept for joining cells to the size of the block
DI void hadCell(const u32*a,const u32*p,short*o){ int v[8][4];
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
        for(int x=0;x<4;x++){ const int lo=(short)w[x],hi=(w[x]-lo)>>16; o[y*8+x]=(short)((lo+hi)>>1); o[y*8+x+4]=(short)((lo-hi)>>1); } } }
// The same, two results in one number: low + high*65536, so that a plain addition adds both
DI void hadCell2(const u32*a,const u32*p,int*o){ int v[8][4];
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
        for(int x=0;x<4;x++){ const int lo=(short)w[x],hi=(w[x]-lo)>>16; o[y*4+x]=((lo+hi)>>1)+(((lo-hi)>>1)<<16); } } }
DI float psm(const FP&P,float c,float lq){ const float e=c*c; return c<0.6f?e:fminf(e,lq*(P.pa+P.pb*(lg2q(c*(1.f/0.6f))))); } // as psi, prices for the choice of motion
DI void cellCostM(const FP&P,const u32*a,const u32*p,float iq,float lq,float&J){ short o[64]; hadCell(a,p,o); float j=0;
    #pragma unroll
    for(int i=0;i<64;i++) j+=psm(P,fabsf(fi(o[i]))*iq*2.f,lq);
    J=j; }
DI int moCell(const FP&P,const u32*a,const u32*p){ if(!(P.fx&12)) return satdCell(a,p); float J,Z; if(P.fx&2048) cellCostM(P,a,p,0.125f/P.qac,P.lam/(P.qac*P.qac),J); else cellCost(a,p,0.125f/P.qac,P.lam/(P.qac*P.qac),J,Z); return (int)(J*P.qac*P.qac+.5f); }
DI float moDist(const FP&P,float sat,float e,bool skip){ return skip&&!(P.fx&8)?e:P.fx&12?fminf(sat+P.pc0*P.lam,e):fminf(P.lamSad*P.clam*sat+5.f*P.lam,e); }
DI void cellRef(const FP&P,int r,MV m,int X,int Y,u32*p){ const TP q=tpos(P,r,m,X,Y);
    #pragma unroll
    for(int f=0;f<2;f++){ const TR e=trb(P,q,f);
        #pragma unroll
        for(int i=0;i<4;i++){ uint2 u,v; trl(P,e,i,u,v); tal(q.x,u,v,p[4*i+2*f],p[4*i+2*f+1]); } } }
DI void avg8(u32*p,const u32*q){
    #pragma unroll
    for(int i=0;i<16;i++) p[i]=(p[i]|q[i])-(((p[i]^q[i])>>1)&0x7f7f7f7f); }
DI int ipredR(int mode,int W,int H,int x,int y,int ab,int lf,int abN,int lfN,int tl,int dc){
    switch(mode){ case 0:return dc; case 1:return ab; case 2:return lf;
        case 9:{ int wy=SMW[H+y],wx=SMW[W+x]; return (wy*ab+(256-wy)*lfN+wx*lf+(256-wx)*abN+256)>>9; }
        case 10:{ int wy=SMW[H+y]; return (wy*ab+(256-wy)*lfN+128)>>8; } case 11:{ int wx=SMW[W+x]; return (wx*lf+(256-wx)*abN+128)>>8; }
        default:{ int b=ab+lf-tl,pl=abs(b-lf),pt=abs(b-ab),pq=abs(b-tl); return pl<=pt&&pl<=pq?lf:pt<=pq?ab:tl; } } }
DI int ipred(int mode,int N,int x,int y,int ab,int lf,int abN,int lfN,int tl,int dc){ return ipredR(mode,N,N,x,y,ab,lf,abN,lfN,tl,dc); }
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
// 64x64 blocks keep only the 32x32 lowest coefficients. Those are, but for a small term, the 32x32 transform of the residual added up 2x2, times a cosine for each direction: a quarter of the work.
// Four such maps lie side by side in the 64x64 buffer, one for each candidate.
__constant__ float HC[32]={1.00000000f,0.99969882f,0.99879546f,0.99729046f,0.99518473f,0.99247953f,0.98917651f,0.98527764f,0.98078528f,0.97570213f,0.97003125f,0.96377607f,0.95694034f,0.94952818f,0.94154407f,0.93299280f,0.92387953f,0.91420976f,0.90398929f,0.89322430f,0.88192126f,0.87008699f,0.85772861f,0.84485357f,0.83146961f,0.81758481f,0.80320753f,0.78834643f,0.77301045f,0.75720885f,0.74095113f,0.72424708f};
DI void halfDct(short*,int,int){} DI void halfDct(float*buf,int t,int T){ const int BP=CT<64>::BP; float v[32];
    for(int l=t;l<128;l+=T){ float*p=buf+(l>>1)*BP+(l&1)*32;
        #pragma unroll
        for(int i=0;i<32;i++) v[i]=p[i]; fdct<32>(v);
        #pragma unroll
        for(int i=0;i<32;i++) p[i]=v[i]*(HC[i]*.5f); }
    SYNC;
    for(int l=t;l<128;l+=T){ float*p=buf+(l>>6)*32*BP+(l&63);
        #pragma unroll
        for(int i=0;i<32;i++) v[i]=p[i*BP]; fdct<32>(v);
        #pragma unroll
        for(int i=0;i<32;i++) p[i*BP]=v[i]*HC[i]; }
    SYNC; }
// ---------- per-size RD decision: group = SB, all blocks of size N in it ----------
#define GS 4.f
template<int NB,int NK> struct RdMem { int acE[NB],gB[NB*NK]; float acZ[NB],acJ[NB],Jr[NB]; union{ u8 lv[4096]; float part[2][256]; }; u8 zr[NB]; }; // zr: all-zero residual was best
template<int W,int H,int HALF=0,class RM_,class BT> DI void rdSB(const FP&P,BT*buf,RM_&M,const int*ss=0){ const int BP=HALF?CT<64>::BP:CT<(W>H?W:H)>::BP; const float IS=HALF?1.f:1.f/Fxs<(W>H?W:H)>::v; const int NK=sizeof(M.gB)/sizeof(M.acE); // in: residual in buf; out: M.Jr = distortion + lambda*(coefficient bits), best of coded and all-zero
    typedef TX<HALF?64:W,HALF?64:H> X; const int KW=X::KW,KH=X::KH,nbx=64/W,nb=nbx*(64/H),TT=X::T; int t=threadIdx.x,T=blockDim.x; const Rates*R=P.rates; float q1=P.qac,iq1=1/q1,iq0=1/P.qdc;
    for(int i=t;i<NK*nb;i+=T) M.gB[i]=0; if(t<nb) M.acE[t]=0; SYNC;
    if(HALF) halfDct(buf,t,T); else sbDct<W,H>(buf,t,T);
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
    SYNC; if(HALF){ if(t<nb){ int e=0; for(int i=0;i<8;i++) e+=ss[t*8+i]; M.acJ[t]+=max((float)e-M.acZ[t],0.f); M.acZ[t]=(float)e; } SYNC; } /* what the half-size transform cannot see stays as distortion */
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
    __shared__ BT buf[64*BP]; __shared__ union{ RdMem<nb*nb,2*LG<(N<32?N:32)>::v+1> rd; struct{ RdMem<N==64?4:1,11> m; int ss[32]; } h; struct{ int sad[22][nb*nb]; u8 er[nb][68+N],ec[nb][68+N]; } s; } scr; auto&RM=scr.rd; auto&sad=scr.s.sad; auto&er=scr.s.er; auto&ec=scr.s.ec; // er/ec: the source row above each block row and the column left of each block column, starting one pixel early
    /* 8x8 must stay within 24 KB in total so two groups fit per multiprocessor */ __shared__ u8 dcs[nb*nb]; __shared__ float bc[nb*nb]; __shared__ int bd[nb*nb]; __shared__ float ic[IO?nb*nb:1]; __shared__ int ib[IO?nb*nb:1];
    const u8*S=P.src8+(size_t)SYy*P.WA+SX; const Rates*R=P.rates;
    int ninter=IO==2&&P.intraOnly?0:P.nref==2?3:1,nc1=ninter+(IO==2?13:IO?3:0),nc=nc1+(IO==2?6:0); 
    auto edges=[&]{ const int M1=65+N; for(int k=t;k<2*nb*M1;k+=T){ const int g=k/M1,v=k%M1-1; if(g<nb){ const int y=g*N-1,x=min(v,P.WA-1-SX); er[g][v+1]=SYy+y<0||SX+x<0?0:S[(ptrdiff_t)y*P.WA+x]; } else { const int x=(g-nb)*N-1,y=min(v,P.HA-1-SYy); ec[g-nb][v+1]=SX+x<0||SYy+y<0?0:S[(ptrdiff_t)y*P.WA+x]; } } };
    const bool ED=true; const bool anyI=IO!=0; if(ED&&anyI){ edges(); SYNC; }
    for(int i=t;i<nb*nb;i+=T){ bc[i]=1e30f; bd[i]=0; if(IO&&P.iw==1){ ic[IO?i:0]=1e30f; ib[IO?i:0]=REF_INTRA; } if(!IO&&P.iw==2){ const int g=P.fofs[s]+(((SYy>>3)+((i/nb)<<s))>>s)*(P.WA/8>>s)+(((SX>>3)+((i%nb)<<s))>>s); bc[i]=P.ic[g]; bd[i]=P.ib[g]; } if(!anyI) continue; int bx=i%nb,by=i/nb,sum=0,n=0; if(SYy+by){ for(int k=0;k<N;k++) sum+=ED?er[by][bx*N+k+1]:S[(ptrdiff_t)(by*N-1)*P.WA+bx*N+k]; n+=N; } if(SX+bx){ for(int k=0;k<N;k++) sum+=ED?ec[bx][by*N+k+1]:S[(ptrdiff_t)(by*N+k)*P.WA+bx*N-1]; n+=N; } dcs[i]=n?(sum+n/2)/n:128; }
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
            if(IO&&c>=ninter){ p0=p1=0; // packed, so that a loop can do it: eight copies of the intra prediction did not fit the instruction cache. What the run shares is worked out once
                const int bx=x/N,by=y/N,ux=bx*N,uy=by*N; const bool ha=SYy+uy>0,hl=SX+ux>0; auto A=[&](int i)->int{ return ED?er[by][i+1]:S[(ptrdiff_t)(uy-1)*P.WA+i]; }; auto L=[&](int i)->int{ return ED?ec[bx][uy+i+1]:S[(ptrdiff_t)(uy+i)*P.WA+ux-1]; };
                const int l0=hl?L(0):127,abN=ha?A(ux+N-1):l0,lf=hl?L(y-uy):ha?A(ux):129,lfN=hl?L(N-1):lf,tl=ha&&hl?A(ux-1):ha?A(ux):hl?L(0):128; int dl; const int md=imode(c,b,dl),dc=dcs[b]; const bool dir=IO==2&&md&&md<9;
                const int X8=(SX+ux)>>3,Y8=(SYy+uy)>>3,n8=N>>3,mx=P.W8*8-1-SX,my=P.H8*8-1-SYy,ang=dir?ANG[md]+3*dl:0; const bool tr=dir&&avTR(P,X8,Y8,n8),bl=dir&&avBL(P,X8,Y8,n8);
                #pragma unroll 1
                for(int i=0;i<8;i++){ const int ab=ha?A(x+i):l0; int v;
                    if(dir){ auto fa=[&](int i)->int{ return i<0?tl:!ha?ab:A(min(ux+(i<N||tr?i:N-1),mx)); }; auto fl=[&](int i)->int{ return i<0?tl:!hl?lf:L(min(uy+(i<N||bl?i:N-1),my)-uy); }; v=dirPred(ang,N,x+i-ux,y-uy,fa,fl); }
                    else v=IO==1?ipred3(md,N,x+i-ux,y-uy,ab,lf,abN,lfN,tl,dc):ipred(md,N,x+i-ux,y-uy,ab,lf,abN,lfN,tl,dc);
                    p0=__funnelshift_r(p0,p1,8); p1=p1>>8|(u32)v<<24; } }
            else { int f=fidx(P,s,(SX+(x/N)*N)>>3,(SYy+(y/N)*N)>>3); const bool gl=gf(c,b); auto rd=[&](int r,u32&u,u32&v){ if(gl){ const u32*q=(const u32*)(P.w8[r]+(size_t)(SYy+y)*P.WA+SX+x); u=q[0]; v=q[1]; return; } trow(P,tpos(P,r,P.mvA[r][f],SX+x,SYy+y),0,u,v); };
            if(c!=1) rd(0,p0,p1); if(c){ u32 q0,q1; rd(1,q0,q1); if(c==1){ p0=q0; p1=q1; } else { p0=(p0|q0)-(((p0^q0)>>1)&0x7f7f7f7f); p1=(p1|q1)-(((p1^q1)>>1)&0x7f7f7f7f); } } }
            #pragma unroll
            for(int i=0;i<4;i++){ o[i]=(int)((a0>>(8*i))&255)-(int)((p0>>(8*i))&255); o[i+4]=(int)((a1>>(8*i))&255)-(int)((p1>>(8*i))&255); } };
    auto mbits=[&](int c,int i)->float{ if(IO&&c>=ninter){ int dl,md=imode(c,i,dl); return R->ymode[s][md]+R->uvdc[s][md]+(md&&md<9?R->angle[md-1][dl+3]:0.f)+(P.intraOnly?0.f:R->intra+P.mi); } if(gf(c,i)) return c==2?4.5f:3.5f; int X=(SX>>3)+((i%nb)<<s),Y=(SYy>>3)+((i/nb)<<s),f=fidx(P,s,X,Y),gw=P.WA/8>>s; float mb=0;
            for(int r=0;r<2;r++) if(c==2||c==r){ MV*F=P.mvA[r]; MV v=F[f]; bool xl=X>0,yt=Y>0; MV l=xl?F[f-1]:mk(0,0),u=yt?F[f-gw]:l; if(!xl) l=u; if((v.x==l.x&&v.y==l.y)||(v.x==u.x&&v.y==u.y)) mb+=P.ma; else mb+=P.mb+P.mc*min(mvlen((v.x-l.x)>>1)+mvlen((v.y-l.y)>>1),mvlen((v.x-u.x)>>1)+mvlen((v.y-u.y)>>1)); }
            return mb+(c==2?P.md:1.5f); };
    SYNC;
    auto satd=[&](int from,int to){ _Pragma("unroll 1") for(int c=from;c<to;c++){ for(int k=t;k<512;k+=T){ int o[8]; seg(c,k,o); had8(o);
            #pragma unroll
            for(int i=0;i<8;i++) ((short*)buf)[k*8+i]=(short)o[i]; }
        SYNC; if(!ES) satdCols((short*)buf,1,t,T,[&](int m,int cl,int v){ int x=(cl&7)*8,y=(cl>>3)*8; atomicAdd(&sad[c][(y/N)*nb+x/N],v); }); else if(IO!=2) estCols((short*)buf,t,T,iq,lq,[&](int cl,int j,int z){ int b=(cl>>3)*8/N*nb+(cl&7)*8/N; atomicAdd(&sad[c][b],j); atomicAdd(&sad[11+c][b],z); });
        SYNC; } };
    for(int k=t;k<64*ninter;k+=T){ const int c=k>>6,x=(k&7)*8,y=(k>>3&7)*8,f=fidx(P,s,(SX+(x/N)*N)>>3,(SYy+(y/N)*N)>>3); u32 a[16],p[16]; cellSrc(P,SX+x,SYy+y,a); cellRef(P,c==1,P.mvA[c==1][f],SX+x,SYy+y,p); if(c==2){ u32 q[16]; cellRef(P,1,P.mvA[1][f],SX+x,SYy+y,q); avg8(p,q); } const int b=(y/N)*nb+x/N,z=satdCell(a,p); atomicAdd(&sad[c][b],z); if(P.ce&&c<2) P.ce[(size_t)(2*s+c)*(P.WA/8*(P.HA/8))+(SYy+y>>3)*(P.WA/8)+(SX+x>>3)]=(unsigned short)z; if(ES) atomicAdd(&sad[11+c][b],sseCell(a,p)); }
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
    __shared__ int more[4]; if(t<4) more[t]=P.rdx<=0; SYNC;
    for(int i=t;i<nb*nb;i+=T){ int k[6],w[6]; for(int a=0;a<6;a++){ k[a]=1<<30; w[a]=0; } for(int c=0;c<nc;c++){ int v=!ES?sad[c][i]+(int)(P.lamSad*mbits(c,i)):(int)min((float)(1<<29),fminf(P.lamSad*P.clam*sad[c][i]+P.lam*5.f,(float)sad[11+c][i])+P.lam*mbits(c,i)); int id=c; bool ins=false;
        #pragma unroll
        for(int a=0;a<6;a++) if(ins||v<k[a]){ ins=true; const int x=k[a],y=w[a]; k[a]=v; w[a]=id; v=x; id=y; } } for(int a=0;a<4;a++){ sel[a][i]=(u8)w[a]; if(P.rdx>0&&(float)k[a]<P.rdx*k[0]) more[a]=1; } }
    SYNC;
    if(N==64&&IO==0){ /* intra residuals have too much fine detail for the shortcut */ if(t<32) scr.h.ss[t]=0; SYNC;
        _Pragma("unroll 1") for(int k=t;k<1024;k+=T){ const int rd=k>>8,sg=(k>>3&31)*16+(k&7); float a[4]={0,0,0,0}; int e=0; if(rd<M) _Pragma("unroll 1") for(int h=0;h<2;h++){ int o[8]; seg(sel[rd][0],sg+h*8,o);
                #pragma unroll
                for(int i=0;i<8;i++){ a[i>>1]+=(float)o[i]; e+=o[i]*o[i]; } }
            BT*p=buf+((rd>>1)*32+(k>>3&31))*BP+(rd&1)*32+(k&7)*4;
            #pragma unroll
            for(int i=0;i<4;i++) p[i]=(BT)a[i]; if(e) atomicAdd(&scr.h.ss[rd*8+(t&7)],e); }
        SYNC; rdSB<32,32,1>(P,buf,scr.h.m,scr.h.ss);
        if(!t) for(int rd=0;rd<M;rd++){ const int c=sel[rd][0]; const bool isI=c>=ninter; int dl=0,mode=isI?imode(c,0,dl):gf(c,0); const float J=scr.h.m.Jr[rd]+P.lam*mbits(c,0); if(IO&&P.iw==1&&isI&&J<ic[0]){ ic[0]=J; ib[0]=REF_INTRA|(mode<<4)|((dl+3)<<8)|(scr.h.m.zr[rd]<<12); } if(J<bc[0]){ bc[0]=J; bd[0]=(isI?REF_INTRA:c)|(mode<<4)|((dl+3)<<8)|(scr.h.m.zr[rd]<<12); } }
        SYNC; }
    else _Pragma("unroll 1") for(int rd=0;rd<M;rd++){ if(rd&&!more[rd]) break; if(ED&&rd&&anyI){ edges(); SYNC; } // the cost tables have overwritten them
        for(int k=t;k<512;k+=T){ int b=((k>>3)/N)*nb+(k&7)*8/N,o[8]; seg(sel[rd][b],k,o);
            #pragma unroll
            for(int i=0;i<8;i++) buf[(k>>3)*BP+(k&7)*8+i]=(BT)(o[i]*SC); }
        SYNC; rdSB<N,N>(P,buf,RM);
        for(int i=t;i<nb*nb;i+=T){ int c=sel[rd][i]; bool isI=c>=ninter; int dl=0,mode=isI?imode(c,i,dl):gf(c,i); float J=RM.Jr[i]+P.lam*mbits(c,i);
            if(IO&&P.iw==1&&isI&&J<ic[IO?i:0]){ ic[IO?i:0]=J; ib[IO?i:0]=REF_INTRA|(mode<<4)|((dl+3)<<8)|(RM.zr[i]<<12); }
            if(J<bc[i]){ bc[i]=J; bd[i]=(isI?REF_INTRA:c)|(mode<<4)|((dl+3)<<8)|(RM.zr[i]<<12); } }
        SYNC;
    }
    for(int i=t;i<nb*nb;i+=T){ int X=(SX>>3)+((i%nb)<<s),Y=(SYy>>3)+((i/nb)<<s),g=(Y>>s)*(P.WA/8>>s)+(X>>s),f=fidx(P,s,X,Y); Blk B; B.ref=bd[i]&3; B.ymode=(bd[i]>>4)&15; B.ang=((bd[i]>>8)&15)-3; B.uvmode=0; B.txt=0; B.cflU=B.cflV=0; B.skip=bd[i]>>12; B.sw=B.sh=s; B.eob[0]=B.eob[1]=B.eob[2]=0; B.mv0=B.mv1=mk(0,0);
        if(!P.intraOnly){ B.mv0=P.mvA[0][f]; if(P.nref==2) B.mv1=P.mvA[1][f]; if(B.ref!=REF_INTRA&&B.ymode){ B.mv0=gmv(P.gm[0],X*8,Y*8,N,N); B.mv1=gmv(P.gm[1],X*8,Y*8,N,N); } }
        P.cost[s][g]=bc[i]; P.dec[s][g]=B; if(P.iw==1){ P.ic[P.fofs[s]+g]=IO?ic[IO?i:0]:1e30f; P.ib[P.fofs[s]+g]=IO?ib[IO?i:0]:REF_INTRA; } }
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
    auto mvb=[&](int r,int i,MV v)->float{ int X=(SX+(i%nbx)*W)>>3,Y=(SYy+(i/nbx)*H)>>3,gw=P.WA/8>>S0,x=X>>S0,y=Y>>S0; MV*F=P.mvA[r]+P.fofs[S0]+y*gw+x; MV l=x?F[-1]:mk(0,0),u=y?F[-gw]:l; if(!x) l=u; if((v.x==l.x&&v.y==l.y)||(v.x==u.x&&v.y==u.y)||(v.x==F[0].x&&v.y==F[0].y&&((W>H?Y:X)&hc))) return P.ma; return P.mb+P.mc*min(mvlen((v.x-l.x)>>1)+mvlen((v.y-l.y)>>1),mvlen((v.x-u.x)>>1)+mvlen((v.y-u.y)>>1)); };
    auto seg=[&](int c,int sg,int*o){ int y=sg>>3,x=(sg&7)*8,b=(y/H)*nbx+x/W; const u8*s0=S+(size_t)y*P.WA+x; u32 a0=((const u32*)s0)[0],a1=((const u32*)s0)[1],p0,p1;
        auto rd=[&](int k,u32&u,u32&v){ trow(P,tpos(P,k/3,cm[k][b],SX+x,SYy+y),0,u,v); }; if(c>=7) c=(c-7)*3+2-((W>H?x/H:y/W)&1); /* 7, 8: each half with the vector of the other one */
        if(c<6) rd(c,p0,p1); else { u32 q0,q1; rd(b0[0][b],p0,p1); rd(b0[1][b],q0,q1); p0=(p0|q0)-(((p0^q0)>>1)&0x7f7f7f7f); p1=(p1|q1)-(((p1^q1)>>1)&0x7f7f7f7f); }
        #pragma unroll
        for(int i=0;i<4;i++){ o[i]=(int)((a0>>(8*i))&255)-(int)((p0>>(8*i))&255); o[i+4]=(int)((a1>>(8*i))&255)-(int)((p1>>(8*i))&255); } };
    auto satd=[&](int from,int to){ _Pragma("unroll 1") for(int c=from;c<to;c++){ for(int k=t;k<512;k+=T){ int o[8]; seg(c,k,o); had8(o); // row by row: measured faster here than whole cells in registers
            #pragma unroll
            for(int i=0;i<8;i++) ((short*)buf)[k*8+i]=(short)o[i]; }
        SYNC; satdCols((short*)buf,1,t,T,[&](int m,int cl,int v){ int x=(cl&7)*8,y=(cl>>3)*8; atomicAdd(&sad[c<7?c:(c-7)*3+2-((W>H?x/H:y/W)&1)][(y/H)*nbx+x/W],v); });
        SYNC; } };
    for(int k=t;k<64*P.nref;k+=T){ // known from the squares: their vector everywhere, the vector of each small square on itself
        const int r=k>>6,cx=k&7,cy=k>>3&7,b=(cy*8/H)*nbx+cx*8/W,h=(W>H?cx*8/H:cy*8/W)&1,n=P.WA/8*(P.HA/8),g=((SYy>>3)+cy)*(P.WA/8)+(SX>>3)+cx; const MV p=cm[r*3][b],v=cm[r*3+1+h][b]; const int z=P.ce[(size_t)(2*S0+r)*n+g];
        atomicAdd(&sad[r*3][b],z); atomicAdd(&sad[r*3+1+h][b],v.x==p.x&&v.y==p.y?z:(int)P.ce[(size_t)(2*(S0-1)+r)*n+g]); }
    _Pragma("unroll 1") for(int ph=0;ph<P.nref;ph++){ satd(ph?6:7,ph?7:7+P.nref); if(ph) break; // one copy of the scoring code for single and averaged prediction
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
// ---------- intra prediction in rectangles, after decideR: replaces its result where it is cheaper. Modes ranked by transformed differences, the best two priced ----------
template<int W,int H> DI void decideRI(const FP&P,int shp){ const int SC=Fxs<(W>H?W:H)>::v,BP=CT<(W>H?W:H)>::BP; typedef typename CT<(W>H?W:H)>::t BT; const int nbx=64/W,nby=64/H,nb=nbx*nby,sm=LG<(W<H?W:H)>::v-3,sq=sm+1; const int t=threadIdx.x,T=blockDim.x,sb=blockIdx.x,SX=(sb%P.sbW)*64,SYy=(sb/P.sbW)*64; const u8*S=P.src8+(size_t)SYy*P.WA+SX; const Rates*R=P.rates;
    const bool BIG=W==64||H==64; __shared__ int any[1]; if(!P.intraOnly){ if(!t) any[0]=0; SYNC; if(t<64){ const int x=(SX>>3)+(t&7),y=(SYy>>3)+(t>>3),gw=P.WA/8; if(P.dec[sm][(y>>sm)*(gw>>sm)+(x>>sm)].ref==REF_INTRA||P.dec[sq][(y>>sq)*(gw>>sq)+(x>>sq)].ref==REF_INTRA){ if(!BIG) any[0]=1; else if(!((x|y)&3)){ int m=0x1201; for(int k=2;k<4;k++){ const Blk&b=P.dec[k][(y>>k)*(gw>>k)+(x>>k)]; if(b.ref==REF_INTRA) m|=1<<b.ymode; } atomicOr(&any[0],m); } } } SYNC; if(!any[0]) return; } const int ms=BIG&&!P.intraOnly?any[0]:0x1fff; const bool dirs=ms&0x1fe; /* the large shapes try the plain modes and what the squares here have chosen */ // no square of the two sizes around it is intra
    __shared__ BT buf[64*BP]; __shared__ union{ RdMem<nb,LG<(W<32?W:32)>::v+LG<(H<32?H:32)>::v+1> rd; int sad[19][nb]; } u; __shared__ u8 er[nby][66+W],ec[nbx][66+H],dcs[nb],am[nb],sel[2][nb]; __shared__ float bc[nb]; __shared__ unsigned short bd[nb];
    for(int k=t;k<nby*(65+W);k+=T){ const int g=k/(65+W),v=k%(65+W)-1,y=g*H-1,x=min(v,P.WA-1-SX); er[g][v+1]=SYy+y<0||SX+x<0?0:S[(ptrdiff_t)y*P.WA+x]; } // the source row above each block row and the column left of each block column, starting one pixel early
    for(int k=t;k<nbx*(65+H);k+=T){ const int g=k/(65+H),v=k%(65+H)-1,x=g*W-1,y=min(v,P.HA-1-SYy); ec[g][v+1]=SX+x<0||SYy+y<0?0:S[(ptrdiff_t)y*P.WA+x]; }
    for(int i=t;i<19*nb;i+=T) u.sad[i/nb][i%nb]=0;
    SYNC;
    for(int i=t;i<nb;i+=T){ bc[i]=1e30f; bd[i]=0; const int bx=i%nbx,by=i/nbx; int q=0,n=0; if(SYy+by){ for(int k=0;k<W;k++) q+=er[by][bx*W+k+1]; n+=W; } if(SX+bx){ for(int k=0;k<H;k++) q+=ec[bx][by*H+k+1]; n+=H; } dcs[i]=n?(q+n/2)/n:128; }
    SYNC;
    auto imode=[&](int c,int b,int&dl)->int{ dl=0; if(c<13) return IM[c]; dl=ADL[c-13]; return am[b]; };
    auto seg=[&](int c,int sg,int*o){ const int y=sg>>3,x=(sg&7)*8,bx=x/W,by=y/H,b=by*nbx+bx,ux=bx*W,uy=by*H; const bool ha=SYy+uy>0,hl=SX+ux>0; auto A=[&](int i)->int{ return er[by][i+1]; }; auto L=[&](int i)->int{ return ec[bx][uy+i+1]; };
        const int l0=hl?L(0):127,abN=ha?A(ux+W-1):l0,lf=hl?L(y-uy):ha?A(ux):129,lfN=hl?L(H-1):lf,tl=ha&&hl?A(ux-1):ha?A(ux):hl?L(0):128; int dl; const int md=imode(c,b,dl),dc=dcs[b]; const bool dir=md&&md<9; const int X8=(SX+ux)>>3,Y8=(SYy+uy)>>3,mx=P.W8*8-1-SX,my=P.H8*8-1-SYy,ang=dir?ANG[md]+3*dl:0; const bool tr=dir&&avTR(P,X8,Y8,W>>3),bl=dir&&avBL(P,X8,Y8,H>>3); const u8*s0=S+(size_t)y*P.WA+x;
        #pragma unroll 1
        for(int i=0;i<8;i++){ const int ab=ha?A(x+i):l0; int v;
            if(dir){ auto fa=[&](int i)->int{ return i<0?tl:!ha?ab:A(min(ux+(i<W?i:tr?min(i,2*W-1):W-1),mx)); }; auto fl=[&](int i)->int{ return i<0?tl:!hl?lf:L(min(uy+(i<H?i:bl?min(i,2*H-1):H-1),my)-uy); }; v=dirPred(ang,(W+H)/2,x+i-ux,y-uy,fa,fl); }
            else v=ipredR(md,W,H,x+i-ux,y-uy,ab,lf,abN,lfN,tl,dc);
            o[i]=(int)s0[i]-v; } };
    auto mbits=[&](int c,int b)->float{ int dl; const int md=imode(c,b,dl); return R->ymode[sm][md]+R->uvdc[sm][md]+(md&&md<9?R->angle[md-1][dl+3]:0.f)+(P.intraOnly?0.f:R->intra+P.mi); };
    _Pragma("unroll 1") for(int c=0;c<19;c++){ if(c<13?!(ms>>IM[c]&1):!dirs){ if(t<nb) u.sad[c][t]=1<<28; if(c!=13) continue; }
        if(c==13){ for(int i=t;i<nb;i+=T){ int bk=1<<30,bm=1; for(int k=0;k<13;k++){ const int m=IM[k]; if(m&&m<9&&u.sad[k][i]<bk){ bk=u.sad[k][i]; bm=m; } } am[i]=(u8)bm; } SYNC; if(!dirs) continue; }
        for(int k=t;k<512;k+=T){ int o[8]; seg(c,k,o); had8(o);
            #pragma unroll
            for(int i=0;i<8;i++) ((short*)buf)[k*8+i]=(short)o[i]; }
        SYNC; satdCols((short*)buf,1,t,T,[&](int m,int cl,int v){ const int x=(cl&7)*8,y=(cl>>3)*8; atomicAdd(&u.sad[c][(y/H)*nbx+x/W],v); }); SYNC; }
    for(int i=t;i<nb;i+=T){ int k0=1<<30,k1=1<<30,w0=0,w1=0; for(int c=0;c<19;c++){ const int v=u.sad[c][i]+(int)(P.lamSad*mbits(c,i)); if(v<k0){ k1=k0; w1=w0; k0=v; w0=c; } else if(v<k1){ k1=v; w1=c; } } sel[0][i]=(u8)w0; sel[1][i]=(u8)w1; }
    SYNC;
    _Pragma("unroll 1") for(int rd=0;rd<2;rd++){
        for(int k=t;k<512;k+=T){ const int b=((k>>3)/H)*nbx+(k&7)*8/W; int o[8]; seg(rd?sel[1][b]:sel[0][b],k,o);
            #pragma unroll
            for(int i=0;i<8;i++) buf[(k>>3)*BP+(k&7)*8+i]=(BT)(o[i]*SC); }
        SYNC; rdSB<W,H>(P,buf,u.rd);
        for(int i=t;i<nb;i+=T){ const int c=rd?sel[1][i]:sel[0][i]; int dl; const int md=imode(c,i,dl); const float J=u.rd.Jr[i]+P.lam*mbits(c,i); if(J<bc[i]){ bc[i]=J; bd[i]=(unsigned short)(md|(dl+3)<<4|u.rd.zr[i]<<8); } }
        SYNC; }
    for(int i=t;i<nb;i+=T){ const int g=sb*84+RO[shp]+i; if(!P.intraOnly&&bc[i]>=P.costR[g]) continue; Blk B; B.ref=REF_INTRA; B.ymode=bd[i]&15; B.ang=(signed char)((bd[i]>>4&15)-3); B.uvmode=0; B.txt=0; B.cflU=B.cflV=0; B.skip=bd[i]>>8; B.sw=LG<W>::v-3; B.sh=LG<H>::v-3; B.eob[0]=B.eob[1]=B.eob[2]=0; B.mv0=B.mv1=mk(0,0); P.costR[g]=bc[i]; P.decR[g]=B; }
}
extern "C" __global__ void k_decri0(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decideRI<16,8>(P,0);}
extern "C" __global__ void k_decri1(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decideRI<8,16>(P,1);}
extern "C" __global__ void k_decri2(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decideRI<32,16>(P,2);}
extern "C" __global__ void k_decri3(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decideRI<16,32>(P,3);}
extern "C" __global__ void k_decri4(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decideRI<64,32>(P,4);}
extern "C" __global__ void k_decri5(FP P){if(P.act&&!P.act[blockIdx.x]) return; sbq(P,blockIdx.x);decideRI<32,64>(P,5);}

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
    bool act=!in||!((z&&e<P.gt*1024*P.qac*P.qac)||J64<=sum*P.gk||(P.szm[0]&&!((P.szm[0][sb]|P.szm[1][sb])&3))); if(P.gb>0) act=!in||min(J64,sum)>P.gb*P.lam; /* only where little is left to gain at all */ if(!t) P.act[sb]=act; if(act) return;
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
        if(X+h<P.W8&&Y+h<P.H8){ best+=P.lam*(R->part[s][3]+(P.intraOnly?0.f:P.ps)); float w=CO(s)[(Y>>s)*(P.WA/8>>s)+(X>>s)]+P.lam*R->part[s][0]; if(w<=best){ best=w; code=s; }
            if((P.rect&&!P.intraOnly||P.irc&&s<3)&&!P.plan) for(int v=0;v<2;v++){ int sh=(s-1)*2+v,i0=v?(y>>s)*(16>>s)+x/h:(y/h)*(8>>s)+(x>>s),i1=v?i0+1:i0+(8>>s); const float*c=P.costR+sb*84+RO[sh]; float w=c[i0]+c[i1]+P.lam*(R->part[s][1+v]+(P.intraOnly?0.f:P.pr)); if(w<best){ best=w; code=4+sh; } } }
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
    typedef TX<W,H> X; const int TT=X::T,TY=X::lw<X::lh?X::lw:X::lh,n2=W*H; int t=threadIdx.x,T=blockDim.x; const Rates*R=P.rates; float*cf=sc+3*n2; const float q1=P.qac,iq1=1/q1,iq0=1/P.qdc; __shared__ float bj[1]; float lam=P.lam; float*mW=sc+4*n2,*GV=mW+2*W*W+(W==H?0:2*H*H),*mH=W==H?mW:mW+2*W*W; loadTxm<W>(mW,t,T); if(W!=H) loadTxm<H>(mH,t,T); SYNC; const bool few=!intra&&P.txk>0&&P.txk<9; __shared__ int est[16]; __shared__ u8 ord[16]; const int NT=!SLOW||!P.tx1?10:W==16&&H==16?12:16;
    for(int i=t;i<3*n2;i+=T){ int k=i%n2; sc[i]=f1s<W>(buf+(k/W)*(W+1),1,i/n2,k%W,mW); } if(!t){ sE[0]=0; sE[1]=0; bj[0]=1e30f; }
    if(few&&t<16){ est[t]=0; ord[t]=0; } int NC=few?1:intra?(SLOW&&P.tx1&&W==8&&H==8?7:5):NT; SYNC;
    for(int c=0;c<NC;c++){ const int ty=intra&&(SLOW?c>=4:c==4)?(SLOW?c+5:9):few?ord[c]:c,v=TYV[ty],h=TYH[ty],cls=txCls(ty); int me=0;
        _Pragma("unroll 1") for(int k=t;k<n2;k+=T){ float x=ty==9?buf[k/W*(W+1)+k%W]:SLOW&&h==3?f1s<H>(buf+k%W,W+1,v,k/W,mH):f1s<H>(sc+h*n2+k%W,W,v,k/W,mH); cf[k]=x; int L=min((int)(fabsf(x)*(k?iq1:iq0)+0.5f),127); lv[k]=(u8)L; if(L) me=max(me,1+iscC<W,H>(cls,k/W,k%W)); }
        if(me) atomicMax(&sE[0],me); SYNC;
        int eob=sE[0]; float J=0; _Pragma("unroll 1") for(int k=t;k<n2;k+=T){ float a=fabsf(cf[k]); int si=iscC<W,H>(cls,k/W,k%W); if(si>=eob){ J+=a*a; continue; } float q=k?q1:P.qdc; int L=lv[k]; CB cb=cbase<W,H,X::SH>(R,lv,W,TT,0,k/W,k%W,si,eob,cls); float b=cbits(cb,L),e=a-L*q,j=e*e+lam*b; if(L&&!cb.last){ float b1=cbits(cb,L-1),e1=a-(L-1)*q; j=min(j,e1*e1+lam*b1); } J+=j; if(SLOW&&P.pkt) GV[si]=a*a-j; }
        if(SLOW&&P.pkt){ // gain over an empty block, at the best place to stop (the energy is the same for every type)
            SYNC; const int ch=(eob+T-1)/T,nt=eob?(eob+ch-1)/ch:0; float su=0; if(t<nt){ _Pragma("unroll 1") for(int i=t*ch;i<min(eob,(t+1)*ch);i++) su+=GV[i]; part[t]=su; }
            SYNC; float pre=0,bv=-1e30f; if(t<nt){ _Pragma("unroll 1") for(int i=0;i<t;i++) pre+=part[i]; _Pragma("unroll 1") for(int i=t*ch;i<min(eob,(t+1)*ch);i++){ pre+=GV[i]; bv=max(bv,pre-lam*eobBits(R,X::ms,0,i+1,cls)); } }
            SYNC; if(t<nt) part[t]=bv; SYNC; if(t<8&&t<nt){ float b=part[t]; _Pragma("unroll 1") for(int i=t+8;i<nt;i+=8) b=max(b,part[i]); part[t]=b; }
            SYNC; if(!t){ float b=-1e30f; _Pragma("unroll 1") for(int i=0;i<min(nt,8);i++) b=max(b,part[i]); const float a=lam*(R->skip[TT][0]+(intra?R->txI[TY][ymode][ty]:R->txP[TY][ty]))-b; if(a<bj[0]){ bj[0]=a; sE[1]=ty; } sE[0]=0; }
        } else {
        part[t]=J; SYNC;
        { float a=total(part,t,T); if(!t){ a+=lam*(eob?eobBits(R,X::ms,0,eob,cls)+R->skip[TT][0]+(intra?R->txI[TY][ymode][ty]:R->txP[TY][ty]):R->skip[TT][1]); if(a<bj[0]){ bj[0]=a; sE[1]=ty; } sE[0]=0; } } }
        SYNC; if(!c&&!eob) break;
        if(!c&&few){ // rank the other types by estimated cost; only those that look better than DCT are priced
            const float lq=lam*iq1*iq1; _Pragma("unroll 1") for(int c=0;c<NT;c++){ float e=0; const int v=TYV[c],h=TYH[c]; _Pragma("unroll 1") for(int k=t;k<n2;k+=T){ const float x=c==9?buf[k/W*(W+1)+k%W]:SLOW&&h==3?f1s<H>(buf+k%W,W+1,v,k/W,mH):f1s<H>(sc+h*n2+k%W,W,v,k/W,mH); e+=psi(fabsf(x)*iq1,lq); } atomicAdd(&est[c],(int)min(e*64.f,1e6f)); }
            SYNC; if(t&&t<NT){ const int e=est[t]; int r=1; for(int i=1;i<NT;i++){ const int f=est[i]; r+=f<e||(f==e&&i<t); } if(r<=P.txk&&e<est[0]*.95f) ord[r]=(u8)t; } SYNC; for(int i=1;i<=P.txk&&ord[i];i++) NC=i+1; SYNC; } }
    int b=sE[1]; SYNC; return b;
}
template<int W,int H,bool ok> struct Pick{ DI static int run(const FP&P,const float*b,u8*lv,float*sc,float*pa,int*sE,bool in,int m){ return 0; } };
template<int W,int H> struct Pick<W,H,true>{ DI static int run(const FP&P,const float*b,u8*lv,float*sc,float*pa,int*sE,bool in,int m){ return pickTx<W,H>(P,b,lv,sc,pa,sE,in,m); } };
// PAIR: two planes side by side, each half of the group has its own arrays (sE: own, oE: the other plane's results); `on`: this plane needs coding.
// Every barrier is then reached by both halves, whatever each plane needs. The final end-of-block position is left in sE[0].
template<int W,int H,bool IN,bool PAIR> __device__ int codeTx( /* inter blocks: the prediction is already in rec */ const FP&P,int ty,float*sc,float*buf,u8*lv,short*ib,int*sE,float*part,const short*pred,short*q,PX*rec,int rst,int pt,int t,int T,const int*oE,bool on,float xr=0){ // xr: bits that only a block with coefficients pays (transform type, skip flag)
    typedef TX<W,H> X; const int KW=X::KW,KH=X::KH,TT=X::T,K2=KW*KH; const Rates*R=P.rates; float lam=(pt?P.lam*P.clam:P.lam)*(IN?P.rli:P.rle);
    if(!t){ sE[0]=0; sE[1]=0; } const int cls=W<=16&&H<=16?txCls(ty):0;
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
    int me=0; _Pragma("unroll 1") for(int k=t;k<K2;k+=T){ int c=k%KW,r=k/KW; float a=__fdividef(fabsf(buf[r*(W+1)+c]),k?P.qac:P.qdc); int L=min((int)(a+0.5f),127); lv[k]=(u8)L; if(L) me=max(me,1+iscC<KW,KH>(cls,r,c)); }
    if(me) atomicMax(&sE[0],me); SYNC;
    int eob=sE[0]; float G=0; me=0; float*gv=W>=64?(float*)ib:sc; /* free at this point */
    _Pragma("unroll 1") for(int k=t;k<K2;k+=T){ int c=k%KW,r=k/KW,si=iscC<KW,KH>(cls,r,c); short o=0; if(si<eob){ float co=buf[r*(W+1)+c],qq=k?P.qac:P.qdc,a=fabsf(co); int L=min((int)(__fdividef(a,qq)+0.5f),32000); CB cb=cbase<KW,KH,X::SH>(R,lv,KW,TT,pt,r,c,si,eob,cls);
            float b0=cbits(cb,L),e=a-L*qq,J=e*e+lam*b0; if(L&&!cb.last){ float b1=cbits(cb,L-1),e1=a-(L-1)*qq,J1=e1*e1+lam*b1; if(J1<J){ J=J1; L--; } } G+=a*a-J; gv[k]=a*a-J;
            o=(short)(co<0?-L:L); if(L) me=max(me,si+1); } else gv[k]=0; q[k]=o; }
    for(int ps=1;SLOW&&ps<P.rdp;ps++){ // again with the neighbours as they were just decided
        SYNC; _Pragma("unroll 1") for(int k=t;k<K2;k+=T) lv[k]=(u8)min(abs((int)q[k]),127); if(!t) sE[0]=0; SYNC; if(me) atomicMax(&sE[0],me); SYNC; eob=sE[0]; G=0; me=0; SYNC;
        _Pragma("unroll 1") for(int k=t;k<K2;k+=T){ const int c=k%KW,r=k/KW,si=iscC<KW,KH>(cls,r,c); short o=0; if(si<eob){ const float co=buf[r*(W+1)+c],qq=k?P.qac:P.qdc,a=fabsf(co); int L=min((int)(__fdividef(a,qq)+0.5f),32000); const CB cb=cbase<KW,KH,X::SH>(R,lv,KW,TT,pt,r,c,si,eob,cls); if(cb.last&&!L) L=1;
            const float b0=cbits(cb,L),e=a-L*qq; float J=e*e+lam*b0; if(L>(cb.last?1:0)){ const float b1=cbits(cb,L-1),e1=a-(L-1)*qq,J1=e1*e1+lam*b1; if(J1<J){ J=J1; L--; } } G+=a*a-J; gv[k]=a*a-J; o=(short)(co<0?-L:L); if(L) me=max(me,si+1); } else gv[k]=0; q[k]=o; } }
    if(P.trunc&&(eob>1||(PAIR&&oE[0]>1))){ const bool mt=eob>1; SYNC; if(mt) _Pragma("unroll 1") for(int k=t;k<K2;k+=T) buf[iscC<KW,KH>(cls,k/KW,k%KW)]=gv[k];
        SYNC; const int ch=(eob+min(T,K2)-1)/min(T,K2),nt=mt?(eob+ch-1)/ch:0; float su=0; /* nt: threads that have a piece of the scan */ if(mt&&t<nt){ _Pragma("unroll 1") for(int i=t*ch;i<min(eob,(t+1)*ch);i++) su+=buf[i]; part[t]=su; }
        SYNC; float pre=0,bv=-1e30f; int be=0; if(mt&&t<nt){ _Pragma("unroll 1") for(int i=0;i<t;i++) pre+=part[i]; _Pragma("unroll 1") for(int i=t*ch;i<min(eob,(t+1)*ch);i++){ pre+=buf[i]; float v=pre-lam*eobBits(R,X::ms,pt,i+1,cls); if(v>bv){ bv=v; be=i+1; } } }
        SYNC; if(mt&&t<nt){ part[t]=bv; ib[t]=(short)be; }
        SYNC; if(mt&&t<8&&t<nt){ int b=t; _Pragma("unroll 1") for(int i=t+8;i<nt;i+=8) if(part[i]>part[b]) b=i; part[t]=part[b]; ib[t]=ib[b]; } // best of every 8th, then of those; equal: the earlier position
        SYNC; if(mt&&!t){ int b=0; _Pragma("unroll 1") for(int i=1;i<min(nt,8);i++) if(part[i]>part[b]||(part[i]==part[b]&&ib[i]<ib[b])) b=i; sE[0]=ib[b]; }
        SYNC; if(mt){ int cut=sE[0]; G=0; me=0; _Pragma("unroll 1") for(int k=t;k<K2;k+=T){ int si=iscC<KW,KH>(cls,k/KW,k%KW); if(si>=cut) q[k]=0; else { G+=buf[si]; if(q[k]) me=max(me,si+1); } } } SYNC; }
    if(on) part[t]=G; if(me) atomicMax(&sE[1],me); SYNC; { float a=total(part,t,T); if(!t) part[0]=a; } SYNC;
    eob=sE[1]; if(P.rlz>0) lam=(pt?P.lam*P.clam:P.lam)*P.rlz; float g=part[0]-(!IN&&P.rlg>0&&eob?P.rlg*P.lam*(pt?P.tv[12]:1.f):0.f)-(eob?lam*(xr+eobBits(R,X::ms,pt,eob,cls)+(pt?R->skipC[TT][0]-R->skipC[TT][1]:R->skip[TT][0]-R->skip[TT][1])):0); if(g<=0||!on) eob=0;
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
DI void markCells(const FP&P,int x,int y,int n,int m,int o){ __threadfence(); SYNC; const int k=threadIdx.x; if(k<n*m&&y+k/n<P.H8&&x+k%n<P.W8) *(volatile int*)(P.done+o+(y+k/n)*P.W8+x+k%n)=P.stamp; }
DI int UVT(int m){ return (int)(0x3213122130210LL>>(4*m)&15); } // transform type that belongs to a colour mode
template<int W,int H,bool IN=true> struct RecMem { int sC[4]; float buf[(W+1)*H],part[128],sc[W<=16&&H<=16?(SLOW?5:4)*W*H+2*W*W+(W==H?0:2*H*H):W>=64?1:W*(H<32?H:32)]; int sE[4],uc[1],tlv[1],dcv[2],aS[2]; short pred[IN?W*H:1]; __align__(4) short ib[W*(H<32?H:32)]; short ab[IN?W+H:1],lf[IN?W+H:1],ac[IN?W*H/4:1]; u8 lv[(W<32?W:32)*(H<32?H:32)*(W*H>1024?2:1)]; }; // scratch of one block
// IN: intra or inter blocks, PK: search the transform type. Separate kernels keep each one small enough for the instruction cache.
template<int W,int H,bool IN,bool PK> DI void recon(const FP&P,int off,void*mem){ if(!IN&&P.blk[(P.list[off+blockIdx.x]>>16)*P.W8+(P.list[off+blockIdx.x]&0xffff)].skip==3) return; // finished by k_empty
    const int CW=W/2,CH=H/2,WM=W>H?W:H,CM=WM/2,MX=(W>H?W:H)/8; int t=threadIdx.x,T=blockDim.x; u32 e=P.list[off+blockIdx.x]; int X8=e&0xffff,Y8=e>>16,X=X8*8,Y=Y8*8; Blk B=P.blk[Y8*P.W8+X8]; const bool intra=IN;
    RecMem<W,H,IN>&Q=*(RecMem<W,H,IN>*)mem; float*buf=Q.buf,*part=Q.part,*sc=Q.sc; short*pred=Q.pred,*ib=Q.ib,*ab=Q.ab,*lf=Q.lf,*ac=Q.ac; u8*lv=Q.lv; int*sE=Q.sE,*tlv=Q.tlv,*dcv=Q.dcv,*aS=Q.aS; int*sC=Q.sC;
    int sb=(Y8>>3)*P.sbW+(X8>>3),xo=X8&~(MX-1),yo=Y8&~(MX-1),z=zidx(xo,yo)+((xo!=X8||yo!=Y8)?MX*MX/2:0); size_t nsb=P.sbW*P.sbH; int eobs[3]={0,0,0},uvm=0,alU=0,alV=0,ty=0; int WA=P.WA; const bool typed=W<=16&&H<=16;
    if(!t){ aS[0]=0; sC[0]=sC[1]=sC[2]=sC[3]=0; }
    do { const int pl=0,MW=W,MH=H,st=WA,px=X,py=Y,maxY=P.H8*8-1; const PX*S=P.src[0]+(size_t)py*st+px; PX*D=P.rec[0]+(size_t)py*st+px; // luma
        if(intra){ bool ha=Y>0,hl=X>0;
            int maxX=P.W8*8-1; bool tr=avTR(P,X8,Y8,W/8),bl=avBL(P,X8,Y8,H/8),dir=B.ymode&&B.ymode<9;
            for(int i=t;i<(dir?W+H:WM);i+=T){ int lx=min(i<W?i:tr?min(i,2*W-1):W-1,maxX-px),ly=min(i<H?i:bl?min(i,2*H-1):H-1,maxY-py); ab[i]=ha?D[lx-st]:hl?D[-1]:(128<<HS)-1; lf[i]=hl?D[(ptrdiff_t)ly*st-1]:ha?D[-st]:(128<<HS)+1; }
            if(!t) dcv[1]=0; if(!t) tlv[0]=ha&&hl?D[-st-1]:ha?D[-st]:hl?D[-1]:128<<HS;
            SYNC;
            if(t<8){ int q=0; _Pragma("unroll 1") for(int i=t;i<WM;i+=8) q+=(ha&&i<W?ab[i]:0)+(hl&&i<H?lf[i]:0); atomicAdd(&dcv[1],q); } SYNC; if(!t){ const int n=ha*W+hl*H; dcv[0]=n?(dcv[1]+n/2)/n:128<<HS; }
            SYNC; int dc=dcv[0],tl=tlv[0];
            if(dir){ int an=ANG[B.ymode]+3*B.ang; auto fa=[&](int i)->int{ return i<0?tl:ab[i]; }; auto fl=[&](int i)->int{ return i<0?tl:lf[i]; }; _Pragma("unroll 1") for(int k=t;k<W*H;k+=T) pred[k]=(short)dirPred(an,(W+H)/2,k%W,k/W,fa,fl); }
            else for(int k=t;k<W*H;k+=T){ int x=k%W,y=k/W; pred[k]=(short)ipredR(B.ymode,W,H,x,y,ab[x],lf[y],ab[W-1],lf[H-1],tl,dc); } }
        SYNC; if(B.skip&&P.zf&&!intra){ eobs[0]=0; break; } // decision already found luma empty
        auto prd=[&](int k)->int{ return IN?(int)pred[k]:(int)D[(size_t)(k/MW)*st+k%MW]; }; // k_mc left the inter prediction in the frame
        _Pragma("unroll 1") for(int k=t;k<MW*MH;k+=T) buf[k/MW*(MW+1)+k%MW]=(float)((int)S[(size_t)(k/MW)*st+k%MW]-prd(k));
        SYNC;
        short*qc=P.coef+(size_t)sb*4096+z*64;
        if(PK&&typed&&P.txs) ty=Pick<W,H,(PK&&W<=16&&H<=16)>::run(P,buf,lv,sc,part,sE,intra,B.ymode); eobs[0]=codeTx<W,H,IN,false>(P,ty,sc,buf,lv,ib,sE,part,pred,qc,D,st,0,t,T,sE,true,(typed?(IN?P.rates->txI[W<H?TX<W,H>::lw:TX<W,H>::lh][B.ymode][ty]:P.rates->txP[W<H?TX<W,H>::lw:TX<W,H>::lh][ty]):0)+(IN?0.f:1.f)); if(!eobs[0]) ty=0; } while(0);
    { // both chroma planes at once: U on the first half of the threads, V on the second; every array is split the same way
        if(intra&&WM<=32){ // neighbours may start on this block's luma now; chroma needs only the chroma around it
            const int w8=W/8,h8=H/8,o=P.W8*P.H8; markCells(P,X8,Y8,w8,h8,0); if(t<2*(w8+h8)+1){ int bad=0,cx=-1,cy=-1; const bool dm=(P.uvs&1)&&B.ymode&&B.ymode<9; const int a=dm?ANG[B.ymode]+3*B.ang:0;
                if(t<h8){ if(Y8+t<P.H8) cx=X8-1,cy=Y8+t; } else if(t<h8+w8){ const int k=t-h8; if(X8+k<P.W8) cx=X8+k,cy=Y8-1; } else if(t==2*(w8+h8)){ if(P.uvs) cx=X8-1,cy=Y8-1; }
                else if(t<h8+2*w8){ const int k=t-h8-w8; if(dm&&a<90&&X8+w8+k<P.W8&&avTR(P,X8,Y8,w8)) cx=X8+w8+k,cy=Y8-1; } else { const int k=t-h8-2*w8; if(dm&&a>180&&Y8+h8+k<P.H8&&avBL(P,X8,Y8,h8)) cx=X8-1,cy=Y8+h8+k; }
                if(cx>=0&&cy>=0) waitCell(P,cx,cy,bad,o); if(bad) atomicAdd(P.done-1,1); } SYNC; __threadfence(); SYNC; }
        const int T2=T/2,v=t>=T2,u=t-v*T2,cs=CW*CH,st=WA/2,pb=v*64; const size_t po=(size_t)(Y/2)*st+X/2; const PX*S=P.src[1+v]+po; PX*D=P.rec[1+v]+po; float*cb=buf+v*(CW+1)*CH; short*cp=pred+(IN?v*cs:0); const int lvn=(CW<32?CW:32)*(CH<32?CH:32);
        const bool dmd=IN&&(P.uvs&1)&&B.ymode&&B.ymode<9; const int dan=dmd?ANG[B.ymode]+3*B.ang:0; int tl=0;
        if(intra){ const bool ha=Y>0,hl=X>0,tr=dmd&&avTR(P,X8,Y8,W/8),bl=dmd&&avBL(P,X8,Y8,H/8); const int maxX=P.W8*4-1,maxY=P.H8*4-1; short*a=ab+v*(CW+CH),*l=lf+v*(CW+CH);
            for(int i=u;i<(dmd?CW+CH:CM);i+=T2){ int lx=min(i<CW?i:tr?min(i,2*CW-1):CW-1,maxX-X/2),ly=min(i<CH?i:bl?min(i,2*CH-1):CH-1,maxY-Y/2); a[i]=ha?D[lx-st]:hl?D[-1]:(128<<HS)-1; l[i]=hl?D[(ptrdiff_t)ly*st-1]:ha?D[-st]:(128<<HS)+1; }
            if(P.uvs) tl=ha&&hl?D[-st-1]:ha?D[-st]:hl?D[-1]:128<<HS;
            SYNC;
            if(!u){ int q=0,n=0; if(ha){ _Pragma("unroll 1") for(int i=0;i<CW;i++) q+=a[i]; n+=CW; } if(hl){ _Pragma("unroll 1") for(int i=0;i<CH;i++) q+=l[i]; n+=CH; } dcv[v]=n?(q+n/2)/n:128<<HS; }
            SYNC; const int dc=dcv[v]; int al=0;
            if(WM<=32){ { const PX*L=P.rec[0]+(size_t)Y*WA+X; int q=0; _Pragma("unroll 1") for(int k=t;k<cs;k+=T){ int x=(k%CW)*2,y=(k/CW)*2; int w=(L[(size_t)y*WA+x]+L[(size_t)y*WA+x+1]+L[(size_t)(y+1)*WA+x]+L[(size_t)(y+1)*WA+x+1])*2; ac[k]=(short)w; q+=w; } atomicAdd(&aS[0],q); SYNC; int av=(aS[0]+cs/2)/cs; _Pragma("unroll 1") for(int k=t;k<cs;k+=T) ac[k]-=av; SYNC; }
                int n=0,d=0; _Pragma("unroll 1") for(int k=u;k<cs;k+=T2){ int w=ac[k]>>HS; n+=w*((int)S[(size_t)(k/CW)*st+k%CW]-dc); d+=w*w; } atomicAdd(&sC[v*2],n); atomicAdd(&sC[v*2+1],d); SYNC;
                auto alpha=[&](int i)->int{ return sC[i*2+1]>0?iclamp((int)rintf((HS?16.f:64.f)*(float)sC[i*2]/(float)sC[i*2+1]),-16,16):0; }; alU=alpha(0); alV=alpha(1); al=v?alV:alU; }
            auto uvp=[&](int m,int k)->int{ const int x=k%CW,y=k/CW; if(m==13){ int w=al*ac[k]; return pxc(dc+(w<0?-((-w+32)>>6):(w+32)>>6)); } if(dmd&&m==B.ymode) return dirPred(dan,(CW+CH)/2,x,y,[&](int i)->int{ return i<0?tl:a[i]; },[&](int i)->int{ return i<0?tl:l[i]; }); return ipredR(m,CW,CH,x,y,a[x],l[y],a[CW-1],l[CH-1],tl,dc); };
            const bool cfl=alU||alV; uvm=cfl?13:0;
            if(P.uvs){ // estimated cost of each mode from 4x4 Hadamard transforms of both planes
                i64 L=0; int n=0; auto add=[&](int m){ _Pragma("unroll 1") for(int i=0;i<n;i++) if((L>>(4*i)&15)==m) return; L|=(i64)m<<(4*n); n++; }; if(cfl) add(13); if(!cfl||(P.uvs&8)) add(0); if(P.uvs&1) add(B.ymode); if(P.uvs&2){ add(9); add(12); } if(P.uvs&4){ add(1); add(2); }
                if(n>1){ const float iq=1.f/P.qac,lq=P.lam*P.clam*iq*iq*P.uvl; float bj=1e30f; const Rates*R=P.rates;
                    _Pragma("unroll 1") for(int i=0;i<n;i++){ const int m=(int)(L>>(4*i)&15); _Pragma("unroll 1") for(int k=u;k<cs;k+=T2) cp[k]=(short)uvp(m,k); if(!t) Q.uc[0]=0; SYNC; float e=0;
                        _Pragma("unroll 1") for(int b=u;b<cs/16;b+=T2){ const int bx=b%(CW/4)*4,by=b/(CW/4)*4; int h[16];
                            #pragma unroll
                            for(int y=0;y<4;y++){ int d[4];
                                #pragma unroll
                                for(int x=0;x<4;x++) d[x]=(int)S[(size_t)(by+y)*st+bx+x]-cp[(by+y)*CW+bx+x];
                                const int p=d[0]+d[1],q=d[0]-d[1],r=d[2]+d[3],w=d[2]-d[3]; h[y*4]=p+r; h[y*4+1]=p-r; h[y*4+2]=q+w; h[y*4+3]=q-w; }
                            #pragma unroll
                            for(int x=0;x<4;x++){ const int p=h[x]+h[4+x],q=h[x]-h[4+x],r=h[8+x]+h[12+x],w=h[8+x]-h[12+x]; e+=psi(fabsf(fi(p+r))*0.25f*iq,lq)+psi(fabsf(fi(p-r))*0.25f*iq,lq)+psi(fabsf(fi(q+w))*0.25f*iq,lq)+psi(fabsf(fi(q-w))*0.25f*iq,lq); } }
                        atomicAdd(&Q.uc[0],(int)min(e*64.f,1e6f)); SYNC; const float j=Q.uc[0]*(1.f/64)+lq*(R->uv[WM<=32][B.ymode][m]+(m==13?2.5f+(alU?3.f:0.f)+(alV?3.f:0.f):m&&m<9?R->angle[m-1][m==B.ymode?B.ang+3:3]:0.f)); if(j<bj){ bj=j; uvm=m; } SYNC; } } 
                if(uvm!=13) alU=alV=al=0; }
            const int fm=uvm==13&&!al?0:uvm; _Pragma("unroll 1") for(int k=u;k<cs;k+=T2) cp[k]=(short)uvp(fm,k); }
        auto prd=[&](int k)->int{ return IN?(int)cp[k]:(int)D[(size_t)(k/CW)*st+k%CW]; }; bool on=true; if(t<4) sE[t]=0; SYNC;
        if(P.zf&&!intra&&!eobs[0]){ int se=0,sm=0; _Pragma("unroll 1") for(int k=u;k<cs;k+=T2){ int d=(int)S[(size_t)(k/CW)*st+k%CW]-prd(k); se+=d*d; sm+=d; } atomicAdd(&sE[v*2],se); atomicAdd(&sE[v*2+1],sm); SYNC;
            auto need=[&](int i)->bool{ float z=sE[i*2],dc=sE[i*2+1]; return !(z<1.5f*P.qac*P.qac&&dc*dc<0.2f*P.qdc*P.qdc*cs); }; const bool nu=need(0),nv=need(1); on=v?nv:nu; SYNC; if(t<4) sE[t]=0; SYNC; if(!nu&&!nv){ eobs[1]=eobs[2]=0; goto done; } }
        if(on){ _Pragma("unroll 1") for(int k=u;k<cs;k+=T2) cb[k/CW*(CW+1)+k%CW]=(float)((int)S[(size_t)(k/CW)*st+k%CW]-prd(k)); }
        SYNC;
        codeTx<CW,CH,IN,true>(P,intra?(WM<=32?UVT(uvm):0):ty,(W>=64?buf+2*(CW+1)*CH:sc)+v*cs,cb,lv+v*lvn,ib+v*cs,sE+v*2,part+pb,cp,P.coef+(v?nsb*5120:nsb*4096)+(size_t)sb*1024+z*16,D,st,1,u,T2,sE+(1-v)*2,on); eobs[1]=sE[0]; eobs[2]=sE[2]; SYNC; }
    done:;
    int skip=!(eobs[0]|eobs[1]|eobs[2]); 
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
        #pragma unroll 1 // list 0, list 1, then their average: one copy of the code, three did not fit the instruction cache
        for(int c=0;c<(two?3:1);c++){
            if(c<2){ const TP q=c?tpos(P,1,P.mvA[1][f],x*8,y*8):tpos(P,0,P.mvA[0][f],x*8,y*8); const TR e0=trb(P,q,0),e1=trb(P,q,1); uint2 u[8],w[8]; trq(P,e0,u,w); trq(P,e1,u+4,w+4);
                #pragma unroll
                for(int i=0;i<8;i++) tal(q.x,u[(i&1)*4+(i>>1)],w[(i&1)*4+(i>>1)],p1[2*i],p1[2*i+1]);
                if(!c)
                    #pragma unroll
                    for(int i=0;i<16;i++) p0[i]=p1[i]; }
            else
                #pragma unroll
                for(int i=0;i<16;i++) p1[i]=(p0[i]|p1[i])-(((p0[i]^p1[i])>>1)&0x7f7f7f7f);
            cellCost(a,p1,iq,lq,J,Z); SJ[c][o]=J; SZ[c][o]=Z; } }
      else if(!mode) for(int c=0;c<3;c++) SJ[c][o]=SZ[c][o]=0; }
    SYNC;
    for(int k=1;k<4;k++){ const int n=64>>(2*k),h=1<<(2*k-2); for(int i=t;i<(4-k)*n;i+=T){ const int b=(k+i/n)*64+(i%n)*4*h; for(int c=0;c<(two?3:1);c++){ SJ[c][b]+=SJ[c][b+h]+SJ[c][b+2*h]+SJ[c][b+3*h]; SZ[c][b]+=SZ[c][b+h]+SZ[c][b+2*h]+SZ[c][b+3*h]; } } SYNC; }
    { int s,z; if(mode){ z=t; const int x=SX+zx(z),y=SYy+zx(z>>1); if(z>63||x>=P.W8||y>=P.H8) return; s=P.blk[y*P.W8+x].sw; if(z&((1<<(2*s))-1)) return; } else { if(t>=85) return; s=t<64?0:t<80?1:t<84?2:3; z=(t-(s==0?0:s==1?64:s==2?80:84))<<(2*s); }
        const int X=SX+zx(z),Y=SYy+zx(z>>1),g=(Y>>s)*(gw>>s)+(X>>s),f=P.fofs[s]+g,o=s*64+z;
        const float q2=P.qac*P.qac; float best=1e30f,m0=0,m1=0; int br=0; bool bs=false; const MV v0=P.mvA[0][f],v1=two?P.mvA[1][f]:mk(0,0); const bool xl=X>0,yt=Y>0;
        #pragma unroll
        for(int r=0;r<2;r++) if(!r||two){ const MV*F=P.mvA[r]; const MV v=r?v1:v0; MV l=xl?F[f-1]:mk(0,0),u=yt?F[f-(gw>>s)]:l; if(!xl) l=u; const float b=(v.x==l.x&&v.y==l.y)||(v.x==u.x&&v.y==u.y)?P.ma:P.mb+P.mc*min(mvlen((v.x-l.x)>>1)+mvlen((v.y-l.y)>>1),mvlen((v.x-u.x)>>1)+mvlen((v.y-u.y)>>1)); if(r) m1=b; else m0=b; }
        #pragma unroll
        for(int c=0;c<3;c++) if(!c||two){ const float jc=SJ[c][o]*q2+P.lam*5.f,jz=SZ[c][o]*q2,j=fminf(jc,jz)+P.lam*((c==2?1.f+m0+m1:1.5f+(c?m1:m0))+P.planb); if(j<best){ best=j; br=c; bs=jz<=jc; } }
        Blk B; memset(&B,0,sizeof B); B.sw=B.sh=s; B.mv0=v0; B.mv1=v1; B.ref=br; B.skip=bs;
        if(!mode){ if(!s&&P.g8<0&&SX+8<=P.W8&&SYy+8<=P.H8) best=1e30f; P.pc[s][g]=best; P.dec[s][g]=B; }
        else for(int j=0;j<(1<<s)&&Y+j<P.H8;j++) for(int i=0;i<(1<<s)&&X+i<P.W8;i++) P.blk[(Y+j)*P.W8+X+i]=B; }
}
// Merge step after the partition is known: every inter block also tries the exact motion of its neighbours, which the bitstream can signal almost for free.
// Reads one block map and writes another, so the result does not depend on execution order.
#define NX 4
// price of a sent vector: per bit of its length, and of one equal to a neighbour's; measured from the bits written (FX 128)
DI float mvS(const FP&P,int ref){ return P.fx&128?(ref==REF_BI?1.26f:1.03f)*P.m3:0.8f; }
DI float mvE(const FP&P,int ref){ return P.fx&128?(ref==REF_BI?2.6f:0.75f):0.5f; }
struct MR { MV mv0,mv1; int ref; }; struct MC { MR m; int sse,sat; }; // only the motion of a block: complete records would leave room for two superblocks per multiprocessor instead of four
DI MR mrOf(const Blk&b){ MR m; m.mv0=b.mv0; m.mv1=b.mv1; m.ref=b.ref; return m; }
// The same in eight bytes: vectors are in quarter pels, so the lowest bits are free for the reference. A vector that is not used is 0, equal motion means equal words.
struct PM { u32 a,b; };
DI PM pmOf(const MR&m){ PM p; const bool u0=m.ref!=1,u1=m.ref!=0; p.a=(u0?((u32)m.mv0.x&0xffff)|(u32)m.mv0.y<<16:0)|(m.ref&1)|(u32)(m.ref>>1)<<16; p.b=u1?((u32)m.mv1.x&0xffff)|(u32)m.mv1.y<<16:0; return p; }
DI MR mrOf(const PM&p){ MR m; m.ref=(p.a&1)|(p.a>>15&2); m.mv0.x=(short)(p.a&0xfffe); m.mv0.y=(short)(p.a>>16&0xfffe); m.mv1.x=(short)(p.b&0xffff); m.mv1.y=(short)(p.b>>16); return m; }
DI bool samePm(const PM&x,const PM&y){ return x.a==y.a&&x.b==y.b; }
DI bool sameMv(const MR&a,const MR&b){ return a.ref==b.ref&&(a.ref==1||(a.mv0.x==b.mv0.x&&a.mv0.y==b.mv0.y))&&(a.ref==0||(a.mv1.x==b.mv1.x&&a.mv1.y==b.mv1.y)); }
// ci/co: superblocks changed by the previous/this pass. Where nothing a superblock reads has changed, both maps already agree and the pass can be skipped.
extern "C" __global__ void __launch_bounds__(128,6) k_merge(FP P,const Blk*in,Blk*out,const int*ci,int*co,const u8*mi,u8*mo,const Blk*o0,const Blk*o1,MC*mc,u8*mcn){ /* mc, mcn: errors found in earlier passes, eight per block; they do not depend on the neighbours */  /* o1: a second motion to choose from */  /* o0: motion before the first pass. Every pass chooses again between it and the neighbours, so a copy that no longer pays is given up; 0 = as before */  // mi/mo: the same per 8x8 cell
    { int sb=blockIdx.x,x=sb%P.sbW,y=sb/P.sbW; if(P.wv>=0&&x+2*y!=P.wv) return; if(ci&&!ci[sb]&&!(x&&ci[sb-1])&&!(y&&(ci[sb-P.sbW]||(x&&ci[sb-P.sbW-1])||(x+1<P.sbW&&ci[sb-P.sbW+1])))){ if(!threadIdx.x) co[sb]=0; return; } } __shared__ int chg[1]; __shared__ u8 cc[64]; if(!threadIdx.x) chg[0]=0; if(threadIdx.x<64) cc[threadIdx.x]=0;
    int sb=blockIdx.x,t=threadIdx.x,T=blockDim.x,SX=(sb%P.sbW)*8,SYy=(sb/P.sbW)*8; sbq(P,sb); __shared__ MR cd[6+NX][64]; __shared__ int sse[6+NX][64]; __shared__ u8 org[64],nk[64],ne[64],skp[64],fr[6+NX][64]; /* fr: not yet tried against the present motion */ __shared__ int any[64]; __shared__ float ij[64]; __shared__ u8 bw[64]; /* cost of an intra block that motion may replace, 0 = not intra */ __shared__ float bits[6+NX][64]; __shared__ int sat[6+NX][64]; // cd: own motion, then the neighbours'; nk: neighbours of a block to try, 0 = none; bits: 1e30 = not tried
    for(int i=t;i<(6+NX)*64;i+=T){ sse[i>>6][i&63]=0; sat[i>>6][i&63]=0; }
    if(t<64){ int x=SX+(t&7),y=SYy+(t>>3); nk[t]=0; ne[t]=0; any[t]=0; ij[t]=0; org[t]=255; bw[t]=0; if(x<P.W8&&y<P.H8){ const Blk B=in[y*P.W8+x]; bw[t]=(u8)(B.sw|B.sh<<4); if(mc&&!ci) mcn[y*P.W8+x]=0; int n=1<<B.sw,m=1<<B.sh,x0=x&~(n-1),y0=y&~(m-1); org[t]=(u8)((y0&7)*8+(x0&7));
        const bool ib=P.fx&1024&&o0&&o0[y*P.W8+x].ref==REF_INTRA&&B.sw==B.sh; if(x==x0&&y==y0&&(ib||(B.ref!=REF_INTRA&&!B.ymode))&&(P.wv<0||(int)((t&1)|(t&8)>>2|(t&2)<<1|(t&16)>>1|(t&4)<<2|(t&32))==P.ph)){ /* global blocks stay as they are */ int k=0; auto moved=[&](int X,int Y){ return ci[(Y>>3)*P.sbW+(X>>3)]&&mi[Y*P.W8+X]; }; /* a superblock that was skipped keeps old marks in mi */ const bool own=!ci||(!o0&&moved(x,y)); bool mv=own; auto nb=[&](int X,int Y){ if(X<0||Y<0||X>=P.W8||Y>=P.H8) return; const bool f=own||moved(X,Y); mv|=f; Blk b=in[Y*P.W8+X]; /* */ if(b.ref!=REF_INTRA&&!b.ymode){ cd[++k][t]=mrOf(b); fr[k][t]=f; } };
            _Pragma("unroll 1") for(int i=0;i<5;i++) if(i<4||avTR(P,x,y,n)) nb(i==1?x:i==3?x+n-1:i==4?x+n:x-1,i==0?y:i==2?y+m-1:y-1); // left, above, left at the bottom, above at the right, above right
            cd[0][t]=mrOf(o0?o0[y*P.W8+x]:B); skp[t]=B.skip; nk[t]=(u8)(mv?k:0); if(ib&&mv&&k) ij[t]=P.cost[B.sw][(y>>B.sw)*(P.WA/8>>B.sw)+(x>>B.sw)]*P.ikb; if(o0&&mv&&k){ any[t]=1; _Pragma("unroll 1") for(int i=1;i<=k;i++) fr[i][t]=1; } if((P.fx&50||o1)&&mv&&k&&P.nref==2&&!ib){ int e=0; const MR o=cd[0][t]; auto add=[&](MR z){ if(e>=NX) return; _Pragma("unroll 1") for(int i=0;i<=k+e;i++) if(sameMv(z,cd[i][t])) return; cd[k+1+e][t]=z; fr[k+1+e][t]=1; e++; }; if(o1){ const Blk z=o1[y*P.W8+x]; add(mrOf(z)); }
                if(P.fx&16) _Pragma("unroll 1") for(int i=1;i<=k;i++) if(cd[i][t].ref==REF_BI) _Pragma("unroll 1") for(int r=0;r<2;r++) if(o.ref==REF_BI||o.ref==r||P.fx&64){ MR z=cd[i][t]; z.ref=r; add(z); } // one of the two vectors of a neighbour
                if(P.fx&2&&o.ref==REF_BI) _Pragma("unroll 1") for(int r=0;r<2;r++){ MR z=o; z.ref=r; add(z); }
                if(P.fx&32&&o.ref!=REF_BI) _Pragma("unroll 1") for(int i=1;i<=k;i++){ const MR a=cd[i][t]; if(a.ref==REF_BI||a.ref!=o.ref){ MR z=o; z.ref=REF_BI; if(o.ref) z.mv0=a.mv0; else z.mv1=a.mv1; add(z); } }
                ne[t]=(u8)e; } } } }
    SYNC;
    for(int j=t;j<(6+NX)*64;j+=T){ const int c=j>>6,q=j&63,k=nk[q]; float s=1e30f; if(k&&c<=k+ne[q]){ const MR b=cd[c][q]; bool ok=(!c||fr[c][q])&&!(!c&&ij[q]>0); int same=0; const Blk&B=in[(SYy+(q>>3))*P.W8+SX+(q&7)]; // signalling cost of every candidate, spread over all threads
            if(c){ const int n=max(1<<B.sw,1<<B.sh); _Pragma("unroll 1") for(int i=0;i<c;i++) if(sameMv(b,cd[i][q])) ok=false; _Pragma("unroll 1") for(int r=0;r<2;r++) if(b.ref==REF_BI||b.ref==r){ const MV v=r?b.mv1:b.mv0; ok&=mvok(P,(SX+(q&7))*8,(SYy+(q>>3))*8,8*n,v.x,v.y); } }
            if(ok){ _Pragma("unroll 1") for(int i=1;i<=k;i++) same+=sameMv(b,cd[i][q]); if(same) s=(P.fx&128?(b.ref==REF_BI?(skp[q]&&P.skm?1.5f:2.8f):3.2f):b.ref==REF_BI&&skp[q]&&P.skm?0.5f:3.5f)+0.3f*(k-same); // signalled as a neighbour's motion, or with one skip-mode flag
                else { s=P.fx&128?(b.ref==REF_BI?3.16f:4.67f):4.f; _Pragma("unroll 1") for(int r=0;r<2;r++) if(b.ref==REF_BI||b.ref==r){ const MV v=r?b.mv1:b.mv0; float q9=99; _Pragma("unroll 1") for(int i=1;i<=k;i++){ const MR a=cd[i][q]; if(a.ref==REF_BI||a.ref==r){ const MV u=r?a.mv1:a.mv0; q9=min(q9,(v.x==u.x&&v.y==u.y)?mvE(P,b.ref):3.f+mvS(P,b.ref)*(mvlen((v.x-u.x)>>1)+mvlen((v.y-u.y)>>1))); } } if(q9==99) q9=3.f+mvS(P,b.ref)*(mvlen(v.x>>1)+mvlen(v.y>>1)); s+=q9; } }
                if(c) any[q]=1; } }
        bits[c][q]=s; }
    SYNC;
    __shared__ u8 hv[6+NX][64],ms[6+NX][64],nm[64]; __shared__ int mx[1]; if(!t) mx[0]=0; for(int j=t;j<(6+NX)*64;j+=T) hv[j>>6][j&63]=0; if(t<64) nm[t]=0; SYNC; const bool HB=P.fx&256&&P.mest;
    if(t<64&&any[t]){ const int g=(SYy+(t>>3))*P.W8+SX+(t&7),n=mc&&ci?min((int)mcn[g],8):0; float b0=ij[t]>0?ij[t]:1e30f; int u=0; _Pragma("unroll 1") for(int c=0;c<6+NX;c++) if(bits[c][t]<1e29f) _Pragma("unroll 1") for(int k=0;k<n;k++){ const MC e=mc[(size_t)g*8+k]; if(e.m.ref==cd[c][t].ref&&sameMv(e.m,cd[c][t])){ sse[c][t]=e.sse; sat[c][t]=e.sat; hv[c][t]=1; const float d=P.mest?moDist(P,(float)e.sat,e.sse,skp[t]):e.sse; b0=fminf(b0,d+P.lam*bits[c][t]); break; } }
        _Pragma("unroll 1") for(int c=0;c<6+NX;c++) if(bits[c][t]<1e29f&&!hv[c][t]){ if(P.lam*bits[c][t]>=b0) bits[c][t]=1e30f; /* cannot win any more */ else ms[u++][t]=(u8)c; } nm[t]=(u8)u; if(u) atomicMax(&mx[0],u); }
    SYNC; const int MX=mx[0]; SYNC;
    for(int j=t;j<(6+NX)*64;j+=T){ int c=j>>6,q=j&63,o=org[q]; if(o==255||!any[o]||bits[c][o]>1e29f||hv[c][o]||(HB&&!skp[o])) continue; const MR b=cd[c][o]; int X=(SX+(q&7))*8,Y=(SYy+(q>>3))*8,e=0; // squared error of one 8x8 cell
        const int k0=b.ref==1; u32 pa[16],sa[16]; cellSrc(P,X,Y,sa); _Pragma("unroll 1") for(int h=0;h<(b.ref==REF_BI?2:1);h++){ const int r=h|k0; u32 pb[16]; cellRef(P,r,r?b.mv1:b.mv0,X,Y,pb); if(h) avg8(pa,pb); else
            #pragma unroll
            for(int i=0;i<16;i++) pa[i]=pb[i]; } e=sseCell(sa,pa);
        atomicAdd(&sse[c][o],e); if(P.mest&&!(P.fx&256)&&(!skp[o]||P.fx&8)) atomicAdd(&sat[c][o],moCell(P,sa,pa)); }
    if(P.fx&256&&P.mest){ __shared__ __align__(4) short hd[64][64]; __shared__ int go[1]; // the same candidates, one after the other, with a transform as large as the block
        const float iq=0.25f/P.qac,lq=P.lam/(P.qac*P.qac); _Pragma("unroll 1") for(int z=0;z<MX;z++){ SYNC; if(!t) go[0]=0; SYNC; auto on=[&](int o){ return o!=255&&any[o]&&!skp[o]&&z<nm[o]; };
            if(t<64){ const int o=org[t]; if(on(o)){ go[0]=1; const int c=ms[z][o]; const MR b=cd[c][o]; const int X=(SX+(t&7))*8,Y=(SYy+(t>>3))*8,k0=b.ref==1; u32 pa[16],sa[16]; cellSrc(P,X,Y,sa); cellRef(P,k0,k0?b.mv1:b.mv0,X,Y,pa); if(b.ref==REF_BI){ u32 pb[16]; cellRef(P,1,b.mv1,X,Y,pb); avg8(pa,pb); } atomicAdd(&sse[c][o],sseCell(sa,pa)); hadCell(sa,pa,hd[t]); } else if(o==255) _Pragma("unroll 4") for(int i=0;i<64;i++) hd[t][i]=0; /* beyond the edge of the picture */ }
            SYNC; const int g=go[0]; SYNC; if(!g) continue;
            _Pragma("unroll 1") for(int l=0;l<6;l++){ const int d=l<3?1<<l:8<<(l-3); // join pairs of cells: across, then down
                _Pragma("unroll 1") for(int k=t;k<128;k+=T){ const int m=k>>2,q=((m&~(d-1))<<1)|(m&(d-1)),o=org[q]; if(o==255||!on(o)) continue; const int w=bw[q]&15,h=bw[q]>>4; if(l<3?l>=w:l-3>=h) continue; int*A=(int*)hd[q]+(k&3)*8,*B=(int*)hd[q|d]+(k&3)*8;
                    _Pragma("unroll 4") for(int f=0;f<8;f++){ const int a=A[f],b=B[f],a0=(short)a,a1=a>>16,b0=(short)b,b1=b>>16; auto sc=[](int s){ return max(-32767,min(32767,(s*181+128)>>8)); }; A[f]=(sc(a0+b0)&0xffff)|sc(a1+b1)<<16; B[f]=(sc(a0-b0)&0xffff)|sc(a1-b1)<<16; } }
                SYNC; }
            for(int k=t;k<128;k+=T){ const int q=k&63,o=org[q]; if(!on(o)) continue; const short*v=hd[q]+(k>>6)*32; float j=0; _Pragma("unroll 4") for(int i=0;i<32;i++){ const float z=fabsf((float)v[i])*iq; j+=P.fx&512?fminf(z*z,2.f*lq*z):P.fx&2048?psm(P,z,lq):psi(z,lq); } atomicAdd(&sat[ms[z][o]][o],(int)(j*P.qac*P.qac+.5f)); } } }
    SYNC; if(mc&&t<64&&any[t]){ const int g=(SYy+(t>>3))*P.W8+SX+(t&7); int n=ci?mcn[g]:0; _Pragma("unroll 1") for(int z=0;z<nm[t];z++){ const int c=ms[z][t]; MC e; e.m=cd[c][t]; e.sse=sse[c][t]; e.sat=sat[c][t]; mc[(size_t)g*8+(n<8?n:1+(n-8)%7)]=e; if(++n>=15) n-=7; } mcn[g]=(u8)n; } /* the first is the block's own motion and stays */
    SYNC;
    if(t<64&&any[t]){ auto dist=[&](int c)->float{ const float e=sse[c][t]; return P.mest?moDist(P,(float)sat[c][t],e,skp[t]):e; }; /* a coded block quantises most of the error away: use the estimate of the block decision */ float bj=ij[t]>0?ij[t]:dist(0)+P.lam*bits[0][t]; int b=0; _Pragma("unroll 1") for(int c=1;c<=nk[t]+ne[t];c++) if(bits[c][t]<1e29f){ float j=dist(c)+P.lam*bits[c][t]; if(j<bj){ bj=j; b=c; } } if(o0){ if(b) cd[0][t]=cd[b][t]; if(!sameMv(cd[0][t],mrOf(in[(SYy+(t>>3))*P.W8+SX+(t&7)]))){ chg[0]=1; cc[t]=1; } } else if(b){ cd[0][t]=cd[b][t]; chg[0]=1; cc[t]=1; } }
    SYNC; if(!t) co[sb]=chg[0];
    if(t<64&&org[t]!=255){ int x=SX+(t&7),y=SYy+(t>>3),g=y*P.W8+x; Blk O=in[g]; if(P.fx&1024&&o0&&o0[g].ref==REF_INTRA&&any[org[t]]){ O=o0[g]; if(cd[0][org[t]].ref!=REF_INTRA) O.ymode=0; } if(any[org[t]]){ const MR m=cd[0][org[t]]; O.mv0=m.mv0; O.mv1=m.mv1; O.ref=(u8)m.ref; } out[g]=O; mo[g]=cc[org[t]]; }
}
// Blocks predicted from one frame: looks for a vector into the other frame that improves the average, with the first vector fixed. Starts from the neighbours' vectors, the opposite motion, no motion and the own search, then moves in steps of s0 down to a quarter pel.
extern "C" __global__ void k_two(FP P,const Blk*in,Blk*out,int s0,int np){
    const int sb=blockIdx.x,t=threadIdx.x,T=blockDim.x,SX=(sb%P.sbW)*8,SYy=(sb/P.sbW)*8; sbq(P,sb); __shared__ MR cd[6][64]; __shared__ MV sd[8][64],bv[64]; __shared__ int sse[9][64],sat[9][64]; __shared__ float bj[64],j0[64]; __shared__ u8 org[64],nk[64],ns[64]; __shared__ int any[1]; if(!t) any[0]=0; SYNC;
    if(t<64){ const int x=SX+(t&7),y=SYy+(t>>3); org[t]=255; nk[t]=0; ns[t]=0; bj[t]=1e30f; j0[t]=1e30f; if(x<P.W8&&y<P.H8){ const Blk B=in[y*P.W8+x]; out[y*P.W8+x]=B; const int n=1<<B.sw,m=1<<B.sh,x0=x&~(n-1),y0=y&~(m-1); if((B.ref==0||B.ref==1)&&!B.ymode){ org[t]=(u8)((y0&7)*8+(x0&7)); any[0]=1; if(x==x0&&y==y0){ int k=0,u=0; cd[0][t]=mrOf(B); const int r2=1-B.ref; const MV v=B.ref?B.mv1:B.mv0;
            auto add=[&](MV z){ if(u>=8||!mvok(P,x*8,y*8,8*max(n,m),z.x,z.y)) return; _Pragma("unroll 1") for(int i=0;i<u;i++) if(sd[i][t].x==z.x&&sd[i][t].y==z.y) return; sd[u++][t]=z; };
            auto nb=[&](int X,int Y){ if(X<0||Y<0||X>=P.W8||Y>=P.H8) return; const Blk b=in[Y*P.W8+X]; if(b.ref!=REF_INTRA&&!b.ymode){ cd[++k][t]=mrOf(b); if(b.ref==REF_BI||b.ref==r2) add(r2?b.mv1:b.mv0); } };
            add(P.mvA[r2][fidx(P,min((int)B.sw,(int)B.sh),x,y)]); _Pragma("unroll 1") for(int i=0;i<5;i++) if(i<4||avTR(P,x,y,n)) nb(i==1?x:i==3?x+n-1:i==4?x+n:x-1,i==0?y:i==2?y+m-1:y-1);
            add(mk(-v.x,-v.y)); add(mk(0,0)); add(P.mvA[r2][fidx(P,max((int)B.sw,(int)B.sh),x,y)]); nk[t]=(u8)k; ns[t]=(u8)u; } } } }
    SYNC; if(!any[0]) return;
    auto cost=[&](const MR&b,int t,float e,float s)->float{ const int k=nk[t]; int same=0; _Pragma("unroll 1") for(int i=1;i<=k;i++) same+=sameMv(b,cd[i][t]); float z; if(same) z=(P.fx&128?(b.ref==REF_BI?2.6f:3.2f):3.5f)+0.3f*(k-same); else { z=P.fx&128?(b.ref==REF_BI?3.16f:4.67f):4.f; _Pragma("unroll 1") for(int r=0;r<2;r++) if(b.ref==REF_BI||b.ref==r){ const MV v=r?b.mv1:b.mv0; float q9=99; _Pragma("unroll 1") for(int i=1;i<=k;i++){ const MR a=cd[i][t]; if(a.ref==REF_BI||a.ref==r){ const MV u=r?a.mv1:a.mv0; q9=min(q9,(v.x==u.x&&v.y==u.y)?mvE(P,b.ref):3.f+mvS(P,b.ref)*(mvlen((v.x-u.x)>>1)+mvlen((v.y-u.y)>>1))); } } if(q9==99) q9=3.f+mvS(P,b.ref)*(mvlen(v.x>>1)+mvlen(v.y>>1)); z+=q9; } }
        return moDist(P,s,e,in[(SYy+(t>>3))*P.W8+SX+(t&7)].skip)+P.lam*z; };
    int st=s0*2; _Pragma("unroll 1") for(int ps=0;ps<=np;ps++){ // 0: the starting points, then the eight places around the best one
        for(int i=t;i<576;i+=T){ sse[i>>6][i&63]=0; sat[i>>6][i&63]=0; } SYNC;
        for(int j=t;j<128;j+=T){ const int q=j&63,o=org[q],h=j>>6; if(o==255) continue; const MR b=cd[0][o]; const int r=b.ref,X=(SX+(q&7))*8,Y=(SYy+(q>>3))*8; u32 a[16],f[16]; cellSrc(P,X,Y,a); cellRef(P,r,r?b.mv1:b.mv0,X,Y,f);
            if(!ps&&!h){ atomicAdd(&sse[8][o],sseCell(a,f)); atomicAdd(&sat[8][o],moCell(P,a,f)); }
            _Pragma("unroll 1") for(int c=h;c<8;c+=2){ MV v; if(!ps){ if(c>=ns[o]) break; v=sd[c][o]; } else { const int k=c+(c>3); v=mk(bv[o].x+(k%3-1)*st,bv[o].y+(k/3-1)*st); } u32 p[16]; cellRef(P,1-r,v,X,Y,p); avg8(p,f); atomicAdd(&sse[c][o],sseCell(a,p)); atomicAdd(&sat[c][o],moCell(P,a,p)); } }
        SYNC;
        if(t<64&&org[t]==t){ MR b=cd[0][t]; const int r=b.ref; if(!ps) j0[t]=cost(b,t,sse[8][t],sat[8][t]); b.ref=REF_BI; MV bs=bv[t]; const Blk B=in[(SYy+(t>>3))*P.W8+SX+(t&7)]; _Pragma("unroll 1") for(int c=0;c<8;c++){ MV v; if(!ps){ if(c>=ns[t]) break; v=sd[c][t]; } else { const int k=c+(c>3); v=mk(bv[t].x+(k%3-1)*st,bv[t].y+(k/3-1)*st); if(!mvok(P,(SX+(t&7))*8,(SYy+(t>>3))*8,8<<max((int)B.sw,(int)B.sh),v.x,v.y)) continue; } if(r) b.mv0=v; else b.mv1=v; const float j=cost(b,t,sse[c][t],sat[c][t]); if(j<bj[t]){ bj[t]=j; bs=v; } } bv[t]=bs; }
        SYNC; st=max(st>>1,2); }
    if(t<64&&org[t]!=255){ const int o=org[t]; if(bj[o]<j0[o]){ Blk&O=out[(SYy+(t>>3))*P.W8+SX+(t&7)]; const MV w=cd[0][o].ref?cd[0][o].mv1:cd[0][o].mv0; if(cd[0][o].ref){ O.mv0=bv[o]; O.mv1=w; } else { O.mv0=w; O.mv1=bv[o]; } O.ref=REF_BI; } }
}
DI void waitSb(const int*p,int v){ int n=0; while(*(const volatile int*)p!=v) if(++n>20000000) return; }
// Merge step of preset slow. Every block chooses between its own motion (o0, before the first pass) and that of its five neighbours, with prices measured from the bits written and one Hadamard as large as the block.
// A superblock is repeated until nothing in it changes; blocks only look at earlier ones, so a few launches over the frame reach the result of strict coding order. mc, mcn: errors found before, eight per block; they do not depend on the neighbours.
extern "C" __global__ void __launch_bounds__(128,5) k_mergs(FP P,const Blk*in,Blk*out,const int*ci,int*co,const u8*mi,u8*mo,const Blk*o0,uint4*mc,u8*mcn,int*dn){
    const bool W=P.wv==-2; /* one pass in coding order: a group per row of superblocks, two behind the row above; each reads what those left and above became */ /* tv 14, 15: the picture in that many areas across and down, each with its own chain; at the seams the pass before counts */ const int QH=W?max(1,(int)P.tv[14]):1,QV=W?max(1,(int)P.tv[15]):1,QW=(P.sbW+QH-1)/QH,QN=(P.sbH+QV-1)/QV,Q0=W?blockIdx.x%QH*QW:0,Q1=min(P.sbW,Q0+QW); for(int sc=Q0;sc<(W?Q1:1);sc++){ const int sb=W?blockIdx.x/QH*P.sbW+sc:blockIdx.x,t=threadIdx.x,T=blockDim.x,BX=sb%P.sbW,BY=sb/P.sbW,SX=BX*8,SYy=BY*8; const int R0=W?BY-BY%QN:0; auto fin=[&](int x,int y)->bool{ return W&&x>=Q0&&x<Q1&&y>=R0&&(y<BY||(y==BY&&x<BX)); }; /* already decided in this launch */ if(W){ if(!t&&BY>R0) waitSb(dn+sb-P.sbW+(BX+1<Q1),P.ph); SYNC; __threadfence(); SYNC; } const bool SM=W&&P.tv[13]>0; /* follow-up: the launch before knew everything inside this area, only changes across a seam are news */ auto cz=[&](int x,int y)->bool{ const int s=y*P.sbW+x; const bool f=fin(x,y); return (ci[s]&&!(SM&&f))||(f&&co[s]); };
    const bool cut=ci&&P.tv[10]>0; /* the pass before stopped early: what it changed here may still matter here */ if(ci&&!(cut&&ci[sb])&&!(BX&&cz(BX-1,BY))&&!(BY&&(cz(BX,BY-1)||(BX&&cz(BX-1,BY-1))||(BX+1<P.sbW&&cz(BX+1,BY-1))))){ if(!t) co[sb]=0; if(t<64&&ci[sb]){ const int x=SX+(t&7),y=SYy+(t>>3); if(x<P.W8&&y<P.H8) out[y*P.W8+x]=in[y*P.W8+x]; } if(W){ __threadfence(); SYNC; if(!t) *(volatile int*)(dn+sb)=P.ph; SYNC; } continue; } // unchanged twice: both maps agree
    sbq(P,sb); __shared__ PM cu[64],cd[6][64]; __shared__ int cs[64],ct[64]; __shared__ float bits[6][64],ij[64]; __shared__ u32 mu[64],ms[64]; __shared__ u8 org[64],bw[64],tr[64],skp[64],nk[64],ne[64],kt[64],pc[64],ch[64],cc[64],nm[64]; __shared__ int hd[64][32]; __shared__ int fl[4],cl[7]; __shared__ unsigned short ts[384],of[64]; __shared__ u8 gs[64]; /* measuring, packed: cl cells to measure by log2 of the block, ts cell and candidate of each place, gs log2 of its block + 1 */ int hv=0,mn=0; // under 16 KB, so that four groups fit in a multiprocessor. bits: price of a candidate, then its cost; cs, ct: errors of the candidate being measured; mu, ms: four bits per candidate. cu: motion now; cd: own, then the neighbours'; pc: cells changed in the last round, cc: in any
    if(t<64){ const int x=SX+(t&7),y=SYy+(t>>3); org[t]=255; bw[t]=0; tr[t]=0; pc[t]=0; cc[t]=0; ij[t]=0; MR m; m.mv0=m.mv1=mk(0,0); m.ref=REF_INTRA; if(x<P.W8&&y<P.H8){ const int g=y*P.W8+x; const Blk B=in[g],O=o0[g]; if(!ci&&!(P.tv[11]>0)) mcn[g]=0; /* second round: the same blocks, errors found before still hold */ const int n=1<<B.sw,h=1<<B.sh,x0=x&~(n-1),y0=y&~(h-1); org[t]=(u8)((y0&7)*8+(x0&7)); bw[t]=(u8)(B.sw|B.sh<<4); skp[t]=B.skip; if(B.ref!=REF_INTRA&&!B.ymode) m=mrOf(B); const bool ib=O.ref==REF_INTRA; tr[t]=x==x0&&y==y0&&(ib?B.sw==B.sh:!O.ymode); if(tr[t]&&ib) ij[t]=P.cost[B.sw][(y>>B.sw)*(P.WA/8>>B.sw)+(x>>B.sw)]*P.ikb; } cu[t]=pmOf(m); cs[t]=ct[t]=0; }
    if(!t) fl[2]=0; SYNC;
    _Pragma("unroll 1") for(int it=0,im=P.wv==-1&&P.ph>0?P.ph:64;it<im;it++){
        if(!t){ fl[0]=0; fl[3]=0; } if(t<7) cl[t]=0; SYNC;
        if(t<64){ nk[t]=0; ne[t]=0; nm[t]=0; ch[t]=0; hv=0; if(tr[t]){ const int x=SX+(t&7),y=SYy+(t>>3),n=1<<(bw[t]&15),m=1<<(bw[t]>>4); int k=0; bool mv=!it&&!ci; auto nb=[&](int X,int Y){ if(X<0||Y<0||X>=P.W8||Y>=P.H8) return; MR b; const int s2=(Y>>3)*P.sbW+(X>>3); if(s2==sb){ const int q=(Y&7)*8+(X&7); b=mrOf(cu[q]); mv|=it?pc[q]:cut&&ci[sb]&&mi[Y*P.W8+X]; } else { const bool w=fin(X>>3,Y>>3); const Blk B=(w?out:in)[Y*P.W8+X]; b=mrOf(B); if(B.ymode) b.ref=REF_INTRA; mv|=!it&&ci&&((ci[s2]&&!(SM&&w)&&mi[Y*P.W8+X])||(w&&co[s2]&&mo[Y*P.W8+X])); } if(b.ref!=REF_INTRA) cd[++k][t]=pmOf(b); };
            _Pragma("unroll 1") for(int i=0;i<5;i++) if(i<4||avTR(P,x,y,n)) nb(i==1?x:i==3?x+n-1:i==4?x+n:x-1,i==0?y:i==2?y+m-1:y-1); // left, above, left at the bottom, above at the right, above right
            if(mv&&k){ const Blk O=o0[y*P.W8+x]; cd[0][t]=pmOf(mrOf(O)); kt[t]=(u8)k; { int w=0; u32 mz=0; _Pragma("unroll 1") for(int i=1;i<=k;i++){ const PM b=cd[i][t]; int j=1; while(j<=w&&!samePm(cd[j][t],b)) j++; if(j>w){ w=j; if(i!=j) cd[j][t]=b; } mz+=1u<<(4*j); } k=w; mu[t]=mz; } nk[t]=(u8)k; fl[0]=1; const int xt=(int)P.tv[2]; if(xt&&k<5){ int e=k; auto add=[&](const MR&b){ if(e>=5||b.ref==REF_INTRA) return; const PM p=pmOf(b); _Pragma("unroll 1") for(int i=0;i<=e;i++) if(samePm(p,cd[i][t])) return; cd[++e][t]=p; };
                auto at=[&](int X,int Y)->MR{ MR b; b.mv0=b.mv1=mk(0,0); b.ref=REF_INTRA; if(X>=P.W8||Y>=P.H8) return b; if((Y>>3)*P.sbW+(X>>3)==sb) return mrOf(cu[(Y&7)*8+(X&7)]); const Blk B=in[Y*P.W8+X]; if(B.ref!=REF_INTRA&&!B.ymode) b=mrOf(B); return b; };
                if(xt&1) add(at(x+n,y)); if(xt&2) add(at(x,y+m)); const int fs=max(bw[t]&15,bw[t]>>4),fi=fidx(P,fs,x,y); const bool two=P.nref==2; MR a; a.mv0=P.mvA[0][fi]; a.mv1=two?P.mvA[1][fi]:mk(0,0); if(O.ref==0||O.ref==REF_BI) a.mv0=O.mv0; if(O.ref==1||O.ref==REF_BI) a.mv1=O.mv1;
                if(xt&4){ a.ref=O.ref==1?0:1; if(two||!a.ref) add(a); } if(xt&8&&two){ a.ref=REF_BI; add(a); } if(xt&16&&O.ref==REF_BI){ a.ref=0; add(a); a.ref=1; add(a); } if(xt&32){ MR z; z.mv0=z.mv1=mk(0,0); z.ref=O.ref==REF_INTRA?0:O.ref; add(z); } if(xt&64&&fs<3){ const int g=fidx(P,fs+1,x,y); a.mv0=P.mvA[0][g]; if(two) a.mv1=P.mvA[1][g]; a.ref=O.ref==REF_INTRA?0:O.ref; add(a); } if(xt&128&&fs){ const int g=fidx(P,fs-1,x,y); a.mv0=P.mvA[0][g]; if(two) a.mv1=P.mvA[1][g]; a.ref=O.ref==REF_INTRA?0:O.ref; add(a); } ne[t]=(u8)(e-k); } } } }
        SYNC; const int go=fl[0]; SYNC; if(!go) break;
        for(int j=t;j<384;j+=T){ const int c=j>>6,q=j&63,k=nk[q]; float s=1e30f; if(k&&c<=k+ne[q]){ const PM bp=cd[c][q]; const MR b=mrOf(bp); bool ok=c||!(ij[q]>0); if(c){ const int n=8<<max(bw[q]&15,bw[q]>>4); _Pragma("unroll 1") for(int i=0;i<c;i++) if(samePm(bp,cd[i][q])) ok=false; _Pragma("unroll 1") for(int r=0;r<2;r++) if(b.ref==REF_BI||b.ref==r){ const MV v=r?b.mv1:b.mv0; ok&=mvok(P,(SX+(q&7))*8,(SYy+(q>>3))*8,n,v.x,v.y); } }
                if(ok){ int same=0; const bool two=b.ref==REF_BI; _Pragma("unroll 1") for(int i=1;i<=k;i++) if(samePm(bp,cd[i][q])) same+=mu[q]>>(4*i)&15; if(same) s=(two?(skp[q]&&P.skm?1.5f:2.8f):3.2f)+P.m1+0.3f*(kt[q]-same); // signalled as a neighbour's motion
                    else { s=(two?3.16f:4.67f)+P.m0; _Pragma("unroll 1") for(int r=0;r<2;r++) if(two||b.ref==r){ const MV v=r?b.mv1:b.mv0; float w=99; _Pragma("unroll 1") for(int i=1;i<=k;i++){ const MR a=mrOf(cd[i][q]); if(a.ref==REF_BI||a.ref==r){ const MV u=r?a.mv1:a.mv0; w=min(w,v.x==u.x&&v.y==u.y?(two?2.6f:0.75f):3.f+(two?1.26f:1.03f)*P.m2*(mvlen((v.x-u.x)>>1)+mvlen((v.y-u.y)>>1))); } } if(w==99) w=3.f+(two?1.26f:1.03f)*P.m2*(mvlen(v.x>>1)+mvlen(v.y>>1)); s+=w; } } } }
            if(s<1e29f){ s*=P.tv[6]; if(P.tv[1]>0){ /* later blocks could copy it */ const MR b=mrOf(cd[c][q]); const int x=SX+(q&7),y=SYy+(q>>3),n=1<<(bw[q]&15),h=1<<(bw[q]>>4); float z=0; _Pragma("unroll 1") for(int i=0;i<2;i++){ const int X=i?x:x+n,Y=i?y+h:y; if(X>=P.W8||Y>=P.H8) continue; MR a; if((Y>>3)*P.sbW+(X>>3)==sb) a=mrOf(cu[(Y&7)*8+(X&7)]); else { const Blk B=in[Y*P.W8+X]; a=mrOf(B); if(B.ymode) a.ref=REF_INTRA; } if(a.ref==REF_INTRA||!sameMv(a,b)) continue; float f=1.f; if(P.tv[9]>0){ /* it can already copy the same motion from its other side: we add little */ const int X2=i?X-1:X,Y2=i?Y:Y-1; if(X2>=0&&Y2>=0){ MR d; if((Y2>>3)*P.sbW+(X2>>3)==sb) d=mrOf(cu[(Y2&7)*8+(X2&7)]); else { const Blk B=(fin(X2>>3,Y2>>3)?out:in)[Y2*P.W8+X2]; d=mrOf(B); if(B.ymode) d.ref=REF_INTRA; } if(d.ref!=REF_INTRA&&sameMv(d,b)) f=1.f-P.tv[9]; } } z+=f; } s-=(P.tv[1]+(b.ref==REF_BI?P.tv[7]:0.f))*z; } s+=c&&c>k?P.tv[5]:0.f; }
            bits[c][q]=s; }
        SYNC;
        if(t<64&&nk[t]){ const int g=(SYy+(t>>3))*P.W8+SX+(t&7),n=ci||it||P.tv[11]>0?min((int)mcn[g],8):0; mn=ci||it||P.tv[11]>0?mcn[g]:0; u32 mz=0; float b0=ij[t]>0?ij[t]:1e30f; int u=0; const int nc=nk[t]+ne[t]; _Pragma("unroll 1") for(int k=0;k<n;k++){ const uint4 e=mc[(size_t)g*8+k]; _Pragma("unroll 1") for(int c=0;c<=nc;c++) if(!(hv>>c&1)&&e.x==cd[c][t].a&&e.y==cd[c][t].b&&bits[c][t]<1e29f){ const float j=moDist(P,(float)(int)e.w,(int)e.z,skp[t])+P.lam*bits[c][t]; hv|=1<<c; b0=fminf(b0,j); bits[c][t]=j; } }
            _Pragma("unroll 1") for(int c=0;c<=nk[t]+ne[t];c++) if(bits[c][t]<1e29f&&!(hv>>c&1)){ if(P.lam*bits[c][t]>=b0) bits[c][t]=1e30f; /* cannot win any more */ else mz|=(u32)c<<(4*u++); } nm[t]=(u8)(u|mn<<4); ms[t]=mz; if(u){ const int g=(bw[t]&15)+(bw[t]>>4); of[t]=(unsigned short)atomicAdd(&cl[g],u<<g); if(!skp[t]) fl[3]=1; } }
        SYNC; const int LV=fl[3]; int tot=0; _Pragma("unroll 1") for(int i=0;i<7;i++) tot+=cl[i]; for(int i=t;i<tot;i+=T) ts[i]=0xffff; SYNC;
        if(tot&&t<64){ const int o=org[t],u=o==255?0:nm[o]&15; if(u){ const int w=bw[o]&15,g=w+(bw[o]>>4); int p=of[o]+((t-o)&7)+((t>>3)-(o>>3)<<w); _Pragma("unroll 1") for(int i=6;i>g;i--) p+=cl[i]; _Pragma("unroll 1") for(int z=0;z<u;z++) ts[p+(z<<g)]=(unsigned short)(t|z<<6); } } // large blocks first: every block then starts at a multiple of its size
        SYNC; const float iq=0.25f/P.qac,lq=P.lam/(P.qac*P.qac); _Pragma("unroll 1") for(int z0=0;z0<tot;z0+=64){ // the candidates not seen before, 64 cells at a time
            { int g=6,e=cl[6]; const int p=z0+t; if(t<64&&p<tot) while(p>=e) e+=cl[--g]; if(t<64){ if(p>=tot) gs[t]=0; else { const int v=ts[p]; if(v==0xffff){ gs[t]=(u8)(g+1); _Pragma("unroll 4") for(int i=0;i<32;i++) hd[t][i]=0; } /* beyond the edge of the picture */ else { const int q=v&63,o=org[q]; const MR b=mrOf(cd[ms[o]>>(4*(v>>6))&15][o]); gs[t]=skp[o]?0:(u8)(g+1); const int X=(SX+(q&7))*8,Y=(SYy+(q>>3))*8,k0=b.ref==1; u32 pa[16],sa[16]; cellSrc(P,X,Y,sa); cellRef(P,k0,k0?b.mv1:b.mv0,X,Y,pa); if(b.ref==REF_BI){ u32 pb[16]; cellRef(P,1,b.mv1,X,Y,pb); avg8(pa,pb); } atomicAdd(&cs[t&~((1<<g)-1)],sseCell(sa,pa)); if(!skp[o]) hadCell2(sa,pa,hd[t]); } } } }
            SYNC; int gm=0; { int g=6,e=cl[6]; while(z0>=e) e+=cl[--g]; gm=g; } // the largest block of these 64
            if(LV){ const int m=(t>>3&15)*4,ga=gs[m],gb=gs[m+2]; float j[4]={0,0,0,0}; int ok=0; _Pragma("unroll 1") for(int i=0;i<4;i++) if(gs[m+i]&&ts[z0+m+i]!=0xffff) ok|=1<<i; // four neighbouring cells at once: up to two levels of joining are plain additions, their scale (sqrt(2) a level) follows in the score
                const float fa=iq*(ga==2?.70710678f:ga==3?.5f:1.f),fb=iq*(gb==2?.70710678f:gb==3?.5f:1.f); if(ga|gb|gs[m+1]|gs[m+3]) _Pragma("unroll 1") for(int f=t&7;f<32;f+=8){ int a=hd[m][f],b=hd[m+1][f],c=hd[m+2][f],d=hd[m+3][f]; if(ga>=2){ const int x=a; a=x+b; b=x-b; } if(gb>=2){ const int x=c; c=x+d; d=x-d; } if(ga>2){ int x=a; a=x+c; c=x-c; x=b; b=x+d; d=x-d; }
                    if(ga>3){ hd[m][f]=a; hd[m+1][f]=b; hd[m+2][f]=c; hd[m+3][f]=d; } else { auto sc=[&](int v,float w){ const int l=(short)v; return psi(fabsf(fi(l))*w,lq)+psi(fabsf(fi((v-l)>>16))*w,lq); }; if(ok&1) j[0]+=sc(a,fa); if(ok&2) j[1]+=sc(b,fa); if(ok&4) j[2]+=sc(c,fb); if(ok&8) j[3]+=sc(d,fb); } }
                if(ga<=3&&ok){ if(ga>=2){ j[0]+=j[1]; ok&=~2; } if(gb>=2){ j[2]+=j[3]; ok=ok&8?(ok|4)&~8:ok; } if(ga==3){ j[0]+=j[2]; ok&=~4; } const float w=P.qac*P.qac; _Pragma("unroll 1") for(int i=0;i<4;i++) if(ok>>i&1) atomicAdd(&ct[m+i],(int)(j[i]*w+.5f)); }
                if(gm>2){ SYNC; _Pragma("unroll 1") for(int l=2;l<gm;l++){ const int d=1<<l; // larger blocks: the rest of the levels, one by one
                    _Pragma("unroll 1") for(int k=t;k<128;k+=T){ const int m=k>>2,q=((m&~(d-1))<<1)|(m&(d-1)); if(gs[q]<l+2) continue; int*A=hd[q]+(k&3)*8,*B=hd[q|d]+(k&3)*8; const int rn=l==2?256:128,sh=l==2?9:8;
                        _Pragma("unroll 4") for(int f=0;f<8;f++){ const int a=A[f],b=B[f],a0=(short)a,a1=(a-a0)>>16,b0=(short)b,b1=(b-b0)>>16; auto sc=[&](int s){ return max(-32767,min(32767,(s*181+rn)>>sh)); }; A[f]=sc(a0+b0)+(sc(a1+b1)<<16); B[f]=sc(a0-b0)+(sc(a1-b1)<<16); } }
                    SYNC; }
                    for(int k=t;k<128;k+=T){ const int q=k&63,g=gs[q]; if(g<4||ts[z0+q]==0xffff) continue; const int*v=hd[q]+(k>>6)*16; float j=0; _Pragma("unroll 4") for(int i=0;i<16;i++){ const int l=(short)v[i]; j+=psi(fabsf(fi(l))*iq,lq)+psi(fabsf(fi((v[i]-l)>>16))*iq,lq); } atomicAdd(&ct[q&~((1<<(g-1))-1)],(int)(j*P.qac*P.qac+.5f)); } } }
            SYNC; if(t<64&&z0+t<tot){ const int v=ts[z0+t],o=v&63,z=v>>6; if(v!=0xffff&&org[o]==o){ const int c=ms[o]>>(4*z)&15,g=(SYy+(o>>3))*P.W8+SX+(o&7); int m=(nm[o]>>4)+z; if(m>=15) m-=7; /* the first is the block's own motion and stays */ mc[(size_t)g*8+(m<8?m:1+(m-8)%7)]=make_uint4(cd[c][o].a,cd[c][o].b,(u32)cs[t],(u32)ct[t]); bits[c][o]=moDist(P,(float)ct[t],cs[t],skp[o])+P.lam*bits[c][o]; cs[t]=ct[t]=0; } }
            SYNC; }
        if(t<64&&nk[t]){ mn+=nm[t]&15; if(mn>=15) mn-=7; mcn[(SYy+(t>>3))*P.W8+SX+(t&7)]=(u8)mn; float bj=ij[t]>0?ij[t]:bits[0][t]; int b=0; _Pragma("unroll 1") for(int c=1;c<=nk[t]+ne[t];c++) if(bits[c][t]<bj){ bj=bits[c][t]; b=c; }
            if(b) cd[0][t]=cd[b][t]; if(!samePm(cd[0][t],cu[t])){ ch[t]=1; fl[2]=1; } }
        SYNC; if(t<64){ const int o=org[t]; const bool c=o!=255&&ch[o]; pc[t]=c; if(c){ cc[t]=1; cu[t]=cd[0][o]; } } SYNC; }
    SYNC; if(!t) co[sb]=fl[2];
    if(t<64&&org[t]!=255){ const int g=(SYy+(t>>3))*P.W8+SX+(t&7); Blk O=in[g]; if(cc[t]){ if(o0[g].ref==REF_INTRA) O=o0[g]; const MR m=mrOf(cu[t]); if(m.ref!=REF_INTRA){ O.ymode=0; O.mv0=m.mv0; O.mv1=m.mv1; O.ref=(u8)m.ref; } } out[g]=O; mo[g]=cc[t]; }
    if(W){ __threadfence(); SYNC; if(!t) *(volatile int*)(dn+sb)=P.ph; SYNC; } }
}
// Blocks predicted from two frames: their vectors were found one by one, but only the average counts. Moves one vector at a time by a quarter pel (or st units) and keeps what fits best together.
extern "C" __global__ void k_bi(FP P,const Blk*in,Blk*out,int st,int np,int*cb){ /* cb: error of each block as it stands, for the next launch */ const bool nos=np&64,rb=np&4096; const int zc=(np>>4)&3,n1=(np>>8)&15; np&=15; /* zc: further steps in this launch, each half as long, the last with np rounds, the others with n1; nos: long steps only for pairs */
    const int sb=blockIdx.x,t=threadIdx.x,T=blockDim.x,SX=(sb%P.sbW)*8,SYy=(sb/P.sbW)*8; sbq(P,sb); __shared__ MR cd[8][64]; __shared__ int sse[9][64],sat[9][64]; __shared__ u8 org[64],nk[64],pk[64],mvd[64]; __shared__ int any[1],cen[2][64]; __shared__ u8 kn[64]; if(!t) any[0]=0; SYNC;
    if(t<64){ const int x=SX+(t&7),y=SYy+(t>>3); org[t]=255; nk[t]=0; if(x<P.W8&&y<P.H8){ const Blk B=in[y*P.W8+x]; out[y*P.W8+x]=B; const int n=1<<B.sw,m=1<<B.sh,x0=x&~(n-1),y0=y&~(m-1); if((B.ref==REF_BI||(P.fx&1&&B.ref!=REF_INTRA))&&!B.ymode){ org[t]=(u8)((y0&7)*8+(x0&7)); any[0]=1; pk[t]=1; mvd[t]=0; kn[t]=0; if(x==x0&&y==y0){ if(rb){ const int*e=cb+2*(y*P.W8+x); cen[0][t]=e[0]; cen[1][t]=e[1]; kn[t]=1; } int k=0; cd[0][t]=mrOf(B); auto nb=[&](int X,int Y){ if(X<0||Y<0||X>=P.W8||Y>=P.H8) return; const Blk b=in[Y*P.W8+X]; if(b.ref!=REF_INTRA&&!b.ymode) cd[++k][t]=mrOf(b); };
            nb(x-1,y); nb(x,y-1); nb(x-1,y+m-1); nb(x+n-1,y-1); if(avTR(P,x,y,n)) nb(x+n,y-1); nk[t]=(u8)k; if(P.tv[8]>0) for(int i=0;i<2;i++){ const int X=i?x:x+n,Y=i?y+m:y; MR b; b.mv0=b.mv1=mk(0,0); b.ref=REF_INTRA; if(X<P.W8&&Y<P.H8){ const Blk z=in[Y*P.W8+X]; if(!z.ymode) b=mrOf(z); } cd[6+i][t]=b; } } } } }
    SYNC; if(!any[0]) return;
    auto cand=[&](int c,int o)->MR{ MR b=cd[0][o]; if(c&&b.ref!=REF_BI){ const int k=(c-1)&3; MV&v=b.ref?b.mv1:b.mv0; v=c<5?mk(v.x+(k==1?-st:k==2?st:0),v.y+(k==0?-st:k==3?st:0)):mk(v.x+(k&1?st:-st),v.y+(k&2?st:-st)); } else if(c){ const int k=(c-1)&3,dx=k==1?-st:k==2?st:0,dy=k==0?-st:k==3?st:0; MV&v=c<5?b.mv0:b.mv1; v=mk(v.x+dx,v.y+dy); } return b; };
    _Pragma("unroll 1") for(int z=zc;z>=0;z--,st>>=1){ const int nr=z?n1:np; if(t<64) pk[t]=org[t]!=255&&!(nos&&z&&cd[0][org[t]].ref!=REF_BI); SYNC;
    _Pragma("unroll 1") for(int ps=0;ps<nr;ps++){ // blocks that moved are tried again
    for(int i=t;i<576;i+=T){ sse[i>>6][i&63]=0; sat[i>>6][i&63]=0; } SYNC;
    // a thread takes one 8x8 cell and one of the two vectors: the other prediction stays, five positions of this one
    for(int j=t;j<128;j+=T){ const int q=j&63,o=org[q],r=j>>6; if(o==255||!pk[o]) continue; const int X=(SX+(q&7))*8,Y=(SYy+(q>>3))*8; u32 a[16],f[16]; cellSrc(P,X,Y,a); const int sr=cd[0][o].ref; const bool one=sr!=REF_BI; if(!one) cellRef(P,1-r,r?cd[0][o].mv0:cd[0][o].mv1,X,Y,f);
        _Pragma("unroll 1") for(int k=r;k<5;k++){ if(!k&&kn[o]) continue; const int c=k?r*4+k:0; const MR b=cand(c,o); u32 p[16]; const int rr=one?sr:r; cellRef(P,rr,rr?b.mv1:b.mv0,X,Y,p); if(!one) avg8(p,f); atomicAdd(&sse[c][o],sseCell(a,p)); atomicAdd(&sat[c][o],moCell(P,a,p)); } }
    SYNC;
    if(!t) any[0]=0; SYNC; if(t<64&&org[t]==t&&pk[t]){ const Blk B=in[(SYy+(t>>3))*P.W8+SX+(t&7)]; const int k=nk[t],n=max(1<<B.sw,1<<B.sh); float bj=1e30f; int bc=0; if(kn[t]){ sse[0][t]=cen[0][t]; sat[0][t]=cen[1][t]; } for(int c=0;c<9;c++){ const MR b=cand(c,t); const MV w=b.ref!=REF_BI?(b.ref?b.mv1:b.mv0):c<5?b.mv0:b.mv1; if(c&&!mvok(P,(SX+(t&7))*8,(SYy+(t>>3))*8,8*n,w.x,w.y)) continue; int same=0; for(int i=1;i<=k;i++) same+=sameMv(b,cd[i][t]); float z;
            if(same) z=(P.fx&128?(b.ref==REF_BI?2.6f:3.2f):3.5f)+0.3f*(k-same); else { z=P.fx&128?(b.ref==REF_BI?3.16f:4.67f):4.f; for(int r=0;r<2;r++) if(b.ref==REF_BI||b.ref==r){ const MV v=r?b.mv1:b.mv0; float q9=99; for(int i=1;i<=k;i++){ const MR a=cd[i][t]; if(a.ref==REF_BI||a.ref==r){ const MV u=r?a.mv1:a.mv0; q9=min(q9,(v.x==u.x&&v.y==u.y)?mvE(P,b.ref):3.f+mvS(P,b.ref)*(mvlen((v.x-u.x)>>1)+mvlen((v.y-u.y)>>1))); } } if(q9==99) q9=3.f+mvS(P,b.ref)*(mvlen(v.x>>1)+mvlen(v.y>>1)); z+=q9; } }
            if(P.tv[8]>0) for(int i=6;i<8;i++) if(cd[i][t].ref!=REF_INTRA&&sameMv(b,cd[i][t])) z-=P.tv[8]; z=z*P.tv[4]+(c?P.tv[3]:0.f); const float e=sse[c][t],j=moDist(P,(float)sat[c][t],e,B.skip)+P.lam*z; if(j<bj){ bj=j; bc=c; } } pk[t]=bc!=0; cen[0][t]=sse[bc][t]; cen[1][t]=sat[bc][t]; kn[t]=1; if(bc){ cd[0][t]=cand(bc,t); mvd[t]=1; any[0]=1; } }
    SYNC; const int more=any[0]; SYNC; if(!more) break; } }
    if(t<64&&org[t]==t&&kn[t]){ int*e=cb+2*((SYy+(t>>3))*P.W8+SX+(t&7)); e[0]=cen[0][t]; e[1]=cen[1][t]; }
    if(t<64&&org[t]!=255&&mvd[org[t]]){ const MR b=cd[0][org[t]]; Blk&O=out[(SYy+(t>>3))*P.W8+SX+(t&7)]; O.mv0=b.mv0; O.mv1=b.mv1; }
}
// The same refinement without a search: the slope of the prediction and what is left of the source give the best shift of both vectors at once (least squares over the block). Only four places are then measured: both moved, one of them, both by half.
DI bool sol4(float*A,float*b,int n,float*x){ // symmetric; n = 2 or 4 unknowns
    for(int i=0;i<n;i++){ const float d=A[i*4+i]; if(!(d>1e-3f)) return false; for(int r=i+1;r<n;r++){ const float f=A[r*4+i]/d; for(int c=i;c<n;c++) A[r*4+c]-=f*A[i*4+c]; b[r]-=f*b[i]; } }
    for(int i=n-1;i>=0;i--){ float v=b[i]; for(int c=i+1;c<n;c++) v-=A[i*4+c]*x[c]; x[i]=v/A[i*4+i]; } return true; }
DI int pxl(const u32*p,int x,int y){ return p[y*2+(x>>2)]>>(8*(x&3))&255; }
extern "C" __global__ void k_lk(FP P,const Blk*in,Blk*out,int mx,int fl,int*cb){
    const int sb=blockIdx.x,t=threadIdx.x,T=blockDim.x,SX=(sb%P.sbW)*8,SYy=(sb/P.sbW)*8; sbq(P,sb); __shared__ PM cd[6][64],nc[4][64]; __shared__ int ac[14][64],sse[5][64],sat[5][64]; __shared__ u8 org[64],nk[64],on[5][64],mvd[64]; __shared__ int any[1]; if(!t) any[0]=0; SYNC;
    if(t<64){ const int x=SX+(t&7),y=SYy+(t>>3); org[t]=255; nk[t]=0; mvd[t]=0; for(int c=0;c<5;c++) on[c][t]=0; if(x<P.W8&&y<P.H8){ const Blk B=in[y*P.W8+x]; out[y*P.W8+x]=B; const int n=1<<B.sw,m=1<<B.sh,x0=x&~(n-1),y0=y&~(m-1); if((B.ref==REF_BI||(!(fl&1)&&B.ref!=REF_INTRA))&&!B.ymode&&(!(fl&1024)||cb[2*((SYy+(y0&7))*P.W8+SX+(x0&7))]>>30)){ /* 1024: only blocks the launch before has moved */ org[t]=(u8)((y0&7)*8+(x0&7)); any[0]=1; if(x==x0&&y==y0){ int k=0; cd[0][t]=pmOf(mrOf(B)); auto nb=[&](int X,int Y){ if(X<0||Y<0||X>=P.W8||Y>=P.H8) return; const Blk b=in[Y*P.W8+X]; if(b.ref!=REF_INTRA&&!b.ymode) cd[++k][t]=pmOf(mrOf(b)); };
        nb(x-1,y); nb(x,y-1); nb(x-1,y+m-1); nb(x+n-1,y-1); if(avTR(P,x,y,n)) nb(x+n,y-1); nk[t]=(u8)k; } } } }
    SYNC; if(!any[0]) return;
    for(int i=t;i<14*64;i+=T) ac[i>>6][i&63]=0; for(int i=t;i<320;i+=T){ sse[i>>6][i&63]=0; sat[i>>6][i&63]=0; } SYNC;
    for(int u=t;u<128;u+=T) if(org[u&63]!=255){ const int q0=u&63,hf=u>>6,o=org[q0],X=(SX+(q0&7))*8,Y=(SYy+(q0>>3))*8; /* one half also measures the block as it is and takes fewer rows of the slopes */ const MR b=mrOf(cd[0][o]); const bool two=b.ref==REF_BI; u32 a[16],p[2][16],q[16]; cellSrc(P,X,Y,a); const int r0=b.ref==1; cellRef(P,r0,r0?b.mv1:b.mv0,X,Y,p[0]); for(int i=0;i<16;i++) q[i]=p[0][i]; if(two){ cellRef(P,1,b.mv1,X,Y,p[1]); avg8(q,p[1]); }
        if(!hf){ atomicAdd(&sse[4][o],sseCell(a,q)); atomicAdd(&sat[4][o],moCell(P,a,q)); } int s[14]; for(int i=0;i<14;i++) s[i]=0;
        _Pragma("unroll 1") for(int i=hf?24:0;i<(hf?64:24);i++){ const int x=i&7,y=i>>3; const int e=pxl(a,x,y)-pxl(q,x,y); int g[4]; _Pragma("unroll") for(int r=0;r<2;r++){ if(r&&!two){ g[2]=g[3]=0; break; } const u32*z=p[r]; const int xa=max(x-1,0),xb=min(x+1,7),ya=max(y-1,0),yb=min(y+1,7); g[2*r]=(pxl(z,xb,y)-pxl(z,xa,y))*(xb-xa==1?2:1); g[2*r+1]=(pxl(z,x,yb)-pxl(z,x,ya))*(yb-ya==1?2:1); }
            s[0]+=g[0]*g[0]; s[1]+=g[0]*g[1]; s[2]+=g[1]*g[1]; s[3]+=g[0]*e; s[4]+=g[1]*e; if(two){ s[5]+=g[0]*g[2]; s[6]+=g[0]*g[3]; s[7]+=g[1]*g[2]; s[8]+=g[1]*g[3]; s[9]+=g[2]*g[2]; s[10]+=g[2]*g[3]; s[11]+=g[3]*g[3]; s[12]+=g[2]*e; s[13]+=g[3]*e; } }
        _Pragma("unroll 1") for(int i=0;i<(two?14:5);i++) atomicAdd(&ac[i][o],s[i]); }
    SYNC;
    if(t<64&&org[t]==t){ const Blk B=in[(SYy+(t>>3))*P.W8+SX+(t&7)]; const MR b=mrOf(cd[0][t]); const bool two=b.ref==REF_BI; float s[14]; for(int i=0;i<14;i++) s[i]=ac[i][t]; const int n=8*max(1<<B.sw,1<<B.sh); const float w=two?0.5f:1.f,k=0.5f*w; /* the differences span two pixels, a pair counts half */ const float rg=0.02f*(s[0]+s[2]+s[9]+s[11])*k*k+1.f;
        auto put=[&](int c,const float*d,int m){ if(fl>>(c+1)&1) return; /* fl: places left out */ MR z=b; auto mv=[&](MV&v,const float*d){ v=mk(v.x+2*(int)rintf(fminf(fmaxf(d[0]*4.f,-(float)mx),(float)mx)),v.y+2*(int)rintf(fminf(fmaxf(d[1]*4.f,-(float)mx),(float)mx))); }; if(m&1) mv(z.ref==1?z.mv1:z.mv0,d); if(m&2) mv(z.mv1,d+2); if(sameMv(z,b)) return; for(int i=0;i<c;i++) if(on[i][t]&&samePm(pmOf(z),nc[i][t])) return; for(int r=0;r<2;r++) if(z.ref==REF_BI||z.ref==r){ const MV v=r?z.mv1:z.mv0; if(!mvok(P,(SX+(t&7))*8,(SYy+(t>>3))*8,n,v.x,v.y)) return; } nc[c][t]=pmOf(z); on[c][t]=1; };
        float A[16],r[4],x[4]={0,0,0,0},h[4]; A[0]=s[0]*k*k+rg; A[1]=A[4]=s[1]*k*k; A[5]=s[2]*k*k+rg; r[0]=s[3]*k; r[1]=s[4]*k; const float f0=1.f/w; (void)f0;
        if(two){ A[2]=A[8]=s[5]*k*k; A[3]=A[12]=s[6]*k*k; A[6]=A[9]=s[7]*k*k; A[7]=A[13]=s[8]*k*k; A[10]=s[9]*k*k+rg; A[11]=A[14]=s[10]*k*k; A[15]=s[11]*k*k+rg; r[2]=s[12]*k; r[3]=s[13]*k; if(sol4(A,r,4,x)){ put(0,x,3); for(int i=0;i<4;i++) h[i]=.5f*x[i]; put(3,h,3); }
            float y[4]={0,0,0,0}; A[0]=s[0]*k*k+rg; A[1]=A[4]=s[1]*k*k; A[5]=s[2]*k*k+rg; r[0]=s[3]*k; r[1]=s[4]*k; if(sol4(A,r,2,y)) put(1,y,1); A[0]=s[9]*k*k+rg; A[1]=A[4]=s[10]*k*k; A[5]=s[11]*k*k+rg; r[0]=s[12]*k; r[1]=s[13]*k; if(sol4(A,r,2,y)){ y[2]=y[0]; y[3]=y[1]; put(2,y,2); } }
        else if(sol4(A,r,2,x)){ put(0,x,1); for(int i=0;i<2;i++) h[i]=.5f*x[i]; put(1,h,1); h[0]=1.5f*x[0]; h[1]=1.5f*x[1]; put(2,h,1); } }
    SYNC;
    _Pragma("unroll 1") for(int j=t;j<256;j+=T){ const int c=j>>6,q=j&63,o=org[q]; if(o==255||!on[c][o]) continue; const MR b=mrOf(nc[c][o]); const int X=(SX+(q&7))*8,Y=(SYy+(q>>3))*8,k0=b.ref==1; u32 a[16],p[16]; cellSrc(P,X,Y,a); cellRef(P,k0,k0?b.mv1:b.mv0,X,Y,p); if(b.ref==REF_BI){ u32 f[16]; cellRef(P,1,b.mv1,X,Y,f); avg8(p,f); } atomicAdd(&sse[c][o],sseCell(a,p)); atomicAdd(&sat[c][o],moCell(P,a,p)); }
    SYNC;
    if(t<64&&org[t]==t){ const int g=(SYy+(t>>3))*P.W8+SX+(t&7); const bool sk=in[g].skip; const int k=nk[t]; float bj=1e30f; int bc=4; _Pragma("unroll 1") for(int c=4;c>=0;c--){ if(c<4&&!on[c][t]) continue; const PM bp=c<4?nc[c][t]:cd[0][t]; const MR b=mrOf(bp); int same=0; _Pragma("unroll 1") for(int i=1;i<=k;i++) same+=samePm(bp,cd[i][t]); float z;
            if(same) z=(P.fx&128?(b.ref==REF_BI?2.6f:3.2f):3.5f)+0.3f*(k-same); else { z=P.fx&128?(b.ref==REF_BI?3.16f:4.67f):4.f; _Pragma("unroll 1") for(int r=0;r<2;r++) if(b.ref==REF_BI||b.ref==r){ const MV v=r?b.mv1:b.mv0; float q9=99; _Pragma("unroll 1") for(int i=1;i<=k;i++){ const MR a=mrOf(cd[i][t]); if(a.ref==REF_BI||a.ref==r){ const MV u=r?a.mv1:a.mv0; q9=min(q9,(v.x==u.x&&v.y==u.y)?mvE(P,b.ref):3.f+mvS(P,b.ref)*(mvlen((v.x-u.x)>>1)+mvlen((v.y-u.y)>>1))); } } if(q9==99) q9=3.f+mvS(P,b.ref)*(mvlen(v.x>>1)+mvlen(v.y>>1)); z+=q9; } }
            const float j=moDist(P,(float)sat[c][t],sse[c][t],sk)+P.lam*z; if(j<bj){ bj=j; bc=c; } }
        if(bc<4){ cd[0][t]=nc[bc][t]; mvd[t]=1; } cb[2*g]=sse[bc][t]|(bc<4?1<<30:0); cb[2*g+1]=sat[bc][t]; }
    SYNC; if(t<64&&org[t]!=255&&mvd[org[t]]){ const MR b=mrOf(cd[0][org[t]]); Blk&O=out[(SYy+(t>>3))*P.W8+SX+(t&7)]; O.mv0=b.mv0; O.mv1=b.mv1; }
}
// Second look: the settled motion goes back into the vector fields of all block sizes. md: 1 sizes below the one chosen, 2 above (the motion of most of the area), 4 the same size.
extern "C" __global__ void k_back(FP P,int md){ const int sb=blockIdx.x,t=threadIdx.x,SX=(sb%P.sbW)*8,SYy=(sb/P.sbW)*8; if(t>63) return; const int lx=t&7,ly=t>>3,x=SX+lx,y=SYy+ly; __shared__ MR m[64]; __shared__ u8 z[64],cnt[4][64]; const bool in=x<P.W8&&y<P.H8;
    MR a; a.mv0=a.mv1=mk(0,0); a.ref=REF_INTRA; z[t]=0; if(in){ const Blk B=P.blk[y*P.W8+x]; z[t]=(u8)min((int)B.sw,(int)B.sh); if(!B.ymode&&B.ref!=REF_INTRA) a=mrOf(B); } m[t]=a; SYNC;
    for(int s=0;s<4;s++){ int k=0; if(a.ref!=REF_INTRA){ const int n=1<<s,x0=lx&~(n-1),y0=ly&~(n-1); for(int j=0;j<n*n;j++){ const MR h=m[(y0+j/n)*8+x0+j%n]; if(h.ref!=REF_INTRA) k+=sameMv(a,h); } } cnt[s][t]=(u8)k; } // how many cells of the block share this motion
    SYNC; if(!in) return;
    for(int s=0;s<4;s++){ const int n=1<<s; if((lx|ly)&(n-1)) continue; const int f=fidx(P,s,x,y),zz=z[t]; if(!(md&(s<zz?1:s>zz?2:4))) continue;
        for(int c=0;c<3;c++){ int bn=0,bi=0; for(int i=0;i<n*n&&(s>zz||!i);i++){ const int q=(ly+i/n)*8+lx+i%n,r=m[q].ref; if(r==REF_INTRA||(c==2?r!=REF_BI:r!=c&&r!=REF_BI)) continue; const int k=s<=zz?1:cnt[s][q]; if(k>bn){ bn=k; bi=q; } }
            if(!bn) continue; const MR b=m[bi]; if(c==2){ P.mvA[0][f]=b.mv0; P.mvA[1][f]=b.mv1; } else P.mvA[c][f]=c?b.mv1:b.mv0; } }
}
DI u32 pk16(int a,int b){ return ((u32)a&0xffff)|(u32)b<<16; }
DI void put8(short*o,int n,const short*b){ if(n==8) *(uint4*)o=make_uint4(pk16(b[0],b[1]),pk16(b[2],b[3]),pk16(b[4],b[5]),pk16(b[6],b[7])); else *(uint2*)o=make_uint2(pk16(b[0],b[1]),pk16(b[2],b[3])); } // one store: shared memory shares its port with the caches
// First and last of the eight taps with a weight: most filters are shorter, a whole-pixel position has one. Rows and words outside are not fetched.
DI int tap0(const u32*w){ return w[0]?(__ffs(w[0])-1)>>3:4+((__ffs(w[1])-1)>>3); }
DI int tap1(const u32*w){ return w[1]?7-(__clz(w[1])>>3):3-(__clz(w[0])>>3); }
// One horizontally filtered row: n = 4 or 8 results from the pixels p[0..n+6]; f: weights, halved and packed. Few wide loads instead of one per pixel.
#if BD==8
DI short fir(const u32*f,u32 a,u32 b){ return (short)(dp4(f[1],b,dp4(f[0],a,2))>>2); }
DI void frow(const PX*p,int n,const u32*wx,short*out){ short b[8]; size_t a=(size_t)p; const uint4*q=(const uint4*)(a&~(size_t)15); const uint4 e=q[0],g=(int)(a&15)+n+tap1(wx)>16?q[1]:make_uint4(0,0,0,0); const bool o2=a&8,o1=a&4; const int s=(a&3)*8; const u32 z0=o2?e.z:e.x,z1=o2?e.w:e.y,z2=o2?g.x:e.z,z3=o2?g.y:e.w,z4=o2?g.z:g.x,z5=o2?g.w:g.y,w0=o1?z1:z0,w1=o1?z2:z1,w2=o1?z3:z2,w3=o1?z4:z3,w4=o1?z5:z4; const u32 a0=__funnelshift_r(w0,w1,s),a1=__funnelshift_r(w1,w2,s),a2=__funnelshift_r(w2,w3,s),a3=__funnelshift_r(w3,w4,s);
    b[0]=fir(wx,a0,a1);
    #pragma unroll
    for(int i=1;i<4;i++) b[i]=fir(wx,__funnelshift_r(a0,a1,8*i),__funnelshift_r(a1,a2,8*i));
    if(n==8){ b[4]=fir(wx,a1,a2);
        #pragma unroll
        for(int i=1;i<4;i++) b[4+i]=fir(wx,__funnelshift_r(a1,a2,8*i),__funnelshift_r(a2,a3,8*i)); } put8(out,n,b); }
#else
DI short fir(const u32*f,u32 a,u32 b,u32 c,u32 d){ return (short)(dp2h(d,f[1],dp2l(c,f[1],dp2h(b,f[0],dp2l(a,f[0],2))))>>2); }
DI void frow(const PX*p,int n,const u32*wx,short*out){ short b[8]; size_t a=(size_t)p; const uint4*z=(const uint4*)(a&~(size_t)15); const bool o2=a&8,o1=a&4; const int s=(a&2)*8; const int last=(int)(a&15)+2*(n+tap1(wx)); const uint4 e=z[0],g=last>16?z[1]:make_uint4(0,0,0,0),l=last>32?z[2]:make_uint4(0,0,0,0); const u32 r[12]={e.x,e.y,e.z,e.w,g.x,g.y,g.z,g.w,l.x,l.y,l.z,l.w}; u32 m[10],w[9],v[8];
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
    const bool nl=P.norec==2&&B.skip&&P.zf; /* nobody reads this frame's pixels and the decision left the luma of this block empty: only the colour is still checked */ const bool gb=on&&B.ymode;
#if BD==8
    if(on&&!nl&&!bi&&!gb&&t<8){ MV v=B.ref?B.mv1:B.mv0; u32 u,w; trow(P,tpos(P,B.ref,v,X,Y),t,u,w); u32*d=(u32*)(P.rec[0]+(size_t)(Y+t)*P.WA+X); d[0]=u; d[1]=w; } // quarter-pel planes already hold the exact prediction
#endif
    for(int pl=0;pl<3;pl++){ int n=pl?4:8,px=pl?X/2:X,py=pl?Y/2:Y,p0[4]={0,0,0,0}; const bool wp=gb&&(!pl||(B.sw&&B.sh)); bool go=on&&(pl||bi||BD>8)&&!wp&&(pl||!nl); if(wp&&t<n&&(pl||!nl)){ const int st=pl?P.WA/2:P.WA; const size_t z=(size_t)(py+t)*st+px,q=z+(pl?(size_t)P.WA*P.HA/4*(3+pl):0); for(int i=0;i<n;i++) P.rec[pl][z+i]=bi?pxc((P.wC[0][q+i]+P.wC[1][q+i]+16)>>5):P.wP[B.ref][q+i]; }
        for(int r=0;r<2;r++){ bool me=go&&(bi||r==B.ref); MV v=r?B.mv1:B.mv0; int rs=pl?P.SC:P.SY,fx=pl?v.x&15:(v.x&7)*2,fy=pl?v.y&15:(v.y&7)*2; const uint2 hx=pl&&!B.sw?F4P[fx]:P.shp?F8SP[fx]:F8P[fx],hy=pl&&!B.sh?F4P[fy]:P.shp?F8SP[fy]:F8P[fy]; const u32 wx[2]={hx.x,hx.y},wy[2]={hy.x,hy.y};
            if(me&&t>=tap0(wy)&&t<n+tap1(wy)) frow((pl?P.refC[r][pl-1]:P.refH[r])+(ptrdiff_t)(py+t+(pl?v.y>>4:v.y>>3)-3)*rs+px+(pl?v.x>>4:v.x>>3)-3,n,wx,b[t]);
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
// 64x32 and 32x64 from their own frame; launched on their own like 64x64, when everything they read is finished
extern "C" __global__ void k_rec64r(FP P,int o){ lsq(P,o); const u32 e=P.list[o+blockIdx.x]; const int x=e&0xffff,y=e>>16,t=threadIdx.x,g=y*P.W8+x; const int w=1<<P.blk[g].sw,h=1<<P.blk[g].sh; __shared__ union{ char a[sizeof(RecMem<64,32>)],b[sizeof(RecMem<32,64>)]; i64 i; } m;
    if(w>h) recon<64,32,true,false>(P,o,&m); else recon<32,64,true,false>(P,o,&m); __threadfence(); SYNC; if(t<w*h&&x+t%w<P.W8&&y+t/w<P.H8) P.done[g+t/w*P.W8+t%w]=P.done[P.W8*P.H8+g+t/w*P.W8+t%w]=P.stamp; }

extern "C" __global__ void k_recr0(FP P,int o){lsq(P,o);__shared__ RecMem<16,8,false> m;recon<16,8,false,true>(P,o,&m);}
extern "C" __global__ void k_recr1(FP P,int o){lsq(P,o);__shared__ RecMem<8,16,false> m;recon<8,16,false,true>(P,o,&m);}
extern "C" __global__ void k_recr2(FP P,int o){lsq(P,o);__shared__ RecMem<32,16,false> m;recon<32,16,false,false>(P,o,&m);}
extern "C" __global__ void k_recr3(FP P,int o){lsq(P,o);__shared__ RecMem<16,32,false> m;recon<16,32,false,false>(P,o,&m);}
extern "C" __global__ void k_recr4(FP P,int o){lsq(P,o);__shared__ RecMem<64,32,false> m;recon<64,32,false,false>(P,o,&m);}
extern "C" __global__ void k_recr5(FP P,int o){lsq(P,o);__shared__ RecMem<32,64,false> m;recon<32,64,false,false>(P,o,&m);}
// Intra blocks up to 32x32, many dependency waves per launch. The list is in dependency order and groups start in list order, so every block only waits for blocks already running.
template<int W,int H,bool ok> struct RecR{ DI static void run(const FP&P,int o,void*m){} }; template<int W,int H> struct RecR<W,H,true>{ DI static void run(const FP&P,int o,void*m){ recon<W,H,true,true>(P,o,m); } };
template<bool PK,bool RC> DI void recmix(FP&P,int o){ lsq(P,o); u32 e=P.list[o+blockIdx.x]; int x=e&0xffff,y=e>>16,t=threadIdx.x,g=y*P.W8+x; Blk B=P.blk[g]; const int n=1<<B.sw,m8=RC?1<<B.sh:n;
    if(t<2*(n+m8)+1){ int bad=0,cx=-1,cy=-1; // one thread per neighbouring cell: left, above, then what steep angles read, corner
        if(t<m8){ if(y+t<P.H8) cx=x-1,cy=y+t; } else if(t<m8+n){ const int k=t-m8; if(x+k<P.W8) cx=x+k,cy=y-1; } else if(t==2*(n+m8)) cx=x-1,cy=y-1;
        else if(B.ymode&&B.ymode<9){ int a=ANG[B.ymode]+3*B.ang; if(t<m8+2*n){ const int k=t-m8-n; if(a<90&&x+n+k<P.W8&&avTR(P,x,y,n)) cx=x+n+k,cy=y-1; } else { const int k=t-m8-2*n; if(a>180&&y+m8+k<P.H8&&avBL(P,x,y,m8)) cx=x-1,cy=y+m8+k; } }
        if(cx>=0&&cy>=0) waitCell(P,cx,cy,bad); if(bad) atomicAdd(P.done-1,1); }
    SYNC; __threadfence(); SYNC;
    __shared__ union{ char a[sizeof(RecMem<8,8>)],b[sizeof(RecMem<16,16>)],c[sizeof(RecMem<32,32>)]; char d[RC?sizeof(RecMem<16,8>):1],f[RC?sizeof(RecMem<8,16>):1],g[RC?sizeof(RecMem<32,16>):1],h[RC?sizeof(RecMem<16,32>):1]; i64 i; } m;
    if(RC&&B.sw!=B.sh){ if(B.sw==1&&!B.sh) RecR<16,8,RC>::run(P,o,&m); else if(!B.sw) RecR<8,16,RC>::run(P,o,&m); else if(B.sw==2) RecR<32,16,RC>::run(P,o,&m); else RecR<16,32,RC>::run(P,o,&m); }
    else switch(B.sw){ case 0:recon<8,8,true,PK>(P,o,&m);break; case 1:recon<16,16,true,PK>(P,o,&m);break; default:recon<32,32,true,PK>(P,o,&m); } // 64x64 is launched on its own
    markCells(P,x,y,n,m8,P.W8*P.H8);
}
extern "C" __global__ void k_recmix(FP P,int o){ recmix<true,false>(P,o); }
extern "C" __global__ void k_recmixn(FP P,int o){ recmix<false,false>(P,o); } // no transform search
extern "C" __global__ void k_recmixr(FP P,int o){ recmix<true,true>(P,o); } // rectangles too
// ---------- temporal filter: a group handles four 8x8 cells, 16 threads each; weights per 4x4 ----------
// AV1 sharp filter: keeps more detail when neighbours are blended (P.tfsh 1: luma, 2: also chroma, and no rounding before the blend)
extern "C" __global__ void k_tf(FP P,float*acc,float*cnt,float n2,float fa,float fb,float fd){
    const int t=threadIdx.x&15,ci=threadIdx.x>>4,g=blockIdx.x*4+ci,gw=P.WA/8,x8=g%gw,y8=g/gw,X=x8*8,Y=y8*8; __shared__ int d2[4][12][2]; __shared__ float ws[4][4]; __shared__ __align__(16) short tb[4][15][8]; __shared__ int ce[4][2]; const bool cc=P.tv[13]>0; /* colour must match as well: same brightness is not enough (sea, spray, skin) */ int(*d)[2]=d2[ci]; float*w=ws[ci]; short(*b)[8]=tb[ci];
    bool on=g<gw*(P.HA/8); const MV v=on?P.mvA[0][g]:mk(0,0); // on: this cell has something to add
    if(on&&t<12){ MV va=v,vb=v; const bool two=P.tfq&&qpair(v,va,vb); const TP qa=tposq(P,0,va,X-2,Y-2),qb=tposq(P,0,vb,X-2,Y-2); auto win=[&](const TP&q,u32*c){ const uint2*k=(const uint2*)(q.b+tof(P.SY,P.planeSz,q.x>>3,q.y+t)); const uint2 k0=k[0],k1=k[4],k2=k[8]; const bool o=q.x&4; const int h=(q.x&3)*8; const u32 m0=o?k0.y:k0.x,m1=o?k1.x:k0.y,m2=o?k1.y:k1.x,m3=o?k2.x:k1.y; c[0]=__funnelshift_r(m0,m1,h); c[1]=__funnelshift_r(m1,m2,h); c[2]=__funnelshift_r(m2,m3,h); }; int e[3]={0,0,0}; const int y=t-2; // squared error of the 12x12 window around the cell, by columns of four pixels
        if(x8>0&&y8>0&&X+10<=P.WA&&Y+10<=P.HA){ const u32*S=(const u32*)(P.src8+(size_t)(Y+y)*P.WA+X-4); u32 s0=S[0],s1=S[1],s2=S[2],s3=X+12<=P.WA?S[3]:0;
            const u32 a[3]={__funnelshift_r(s0,s1,16),__funnelshift_r(s1,s2,16),__funnelshift_r(s2,s3,16)}; u32 c[3]; win(qa,c); if(two){ u32 c2[3]; win(qb,c2); c[0]=avg4(c[0],c2[0]); c[1]=avg4(c[1],c2[1]); c[2]=avg4(c[2],c2[2]); }
            #pragma unroll
            for(int i=0;i<3;i++) e[i]=(int)sq4(a[i],c[i],0); }
        else { const int sy=iclamp(Y+y,0,P.HA-1)-Y; const u8*S=P.src8+(size_t)(Y+sy)*P.WA+X; _Pragma("unroll 1") for(int x=0;x<12;x++){ const int sx=iclamp(X+x-2,0,P.WA-1)-X,k=(int)S[sx]-(two?(tpixq(P,0,va,X+sx,Y+sy)+tpixq(P,0,vb,X+sx,Y+sy)+1)>>1:tpixq(P,0,v,X+sx,Y+sy)); const int kk=k*k; if(x<4) e[0]+=kk; else if(x<8) e[1]+=kk; else e[2]+=kk; } }
        d[t][0]=e[0]+e[1]; d[t][1]=e[1]+e[2]; }
    SYNC; if(on&&t<4){ int e=0,y0=(t>>1)*4; for(int y=0;y<8;y++) e+=d[y0+y][t&1]; float r=e/64.f/n2; if(fd>0) r*=fmaxf(1.f,sqrtf((float)(v.x*v.x+v.y*v.y))/fd); float z=expf(-fa*fmaxf(0.f,r-fb)); w[t]=z<0.02f?0:z; }
    SYNC; on=on&&w[0]+w[1]+w[2]+w[3]!=0.f;
    int hc[2][4]; /* colour as predicted in the first round, for the second */
    _Pragma("unroll 1") for(int ps=cc?0:1;ps<2;ps++){ if(ps&&cc){ if(t<4&&on){ const float r=max(ce[ci][0],ce[ci][1])*(1.f/(16<<(2*(BD-8))))/(n2*P.tv[13]); float z=w[t]*expf(-fa*fmaxf(0.f,r-fb)); w[t]=z<0.02f?0:z; } SYNC; on=on&&w[0]+w[1]+w[2]+w[3]!=0.f; } else if(cc&&t<2) ce[ci][t]=0; SYNC;
    if(ps&&on&&t<4&&w[t]>0) cnt[(size_t)(Y/4+(t>>1))*(P.WA/4)+X/4+(t&1)]+=w[t];
    const size_t nl=(size_t)P.WA*P.HA;
    _Pragma("unroll 1") for(int pl=ps?0:1;pl<3;pl++){ const int n=pl?4:8,st=pl?P.WA/2:P.WA,rs=pl?P.SC:P.SY,px=pl?X/2:X,py=pl?Y/2:Y,fx=pl?v.x&15:(v.x&7)*2,fy=pl?v.y&15:(v.y&7)*2; const uint2 hx=pl?(P.tfsh>1?F8SP:F4P)[fx]:(P.tfsh?F8SP:F8P)[fx],hy=pl?(P.tfsh>1?F8SP:F4P)[fy]:(P.tfsh?F8SP:F8P)[fy]; const u32 wx[2]={hx.x,hx.y},wy[2]={hy.x,hy.y};
        const bool kept=ps&&cc&&pl; if(!kept&&on&&t>=tap0(wy)&&t<n+tap1(wy)) frow((pl?P.refC[0][pl-1]:P.refH[0])+(ptrdiff_t)(py+t+(pl?v.y>>4:v.y>>3)-3)*rs+px+(pl?v.x>>4:v.x>>3)-3,n,wx,b[t]);
        SYNC; const int cx=n==8?(t&1)*4:0,cy=n==8?t>>1:t; if(on&&cy<n){ int h[4]; if(kept) for(int i=0;i<4;i++) h[i]=hc[pl-1][i]; else fcol(b,cy,cx,wy,h); if(!ps){ for(int i=0;i<4;i++) hc[pl-1][i]=h[i]; const PX*S=P.src[pl]+(size_t)(py+cy)*st+px; int e=0; for(int i=0;i<4;i++){ const int d=(int)S[i]-(int)pxc((h[i]+512)>>10); e+=d*d; } atomicAdd(&ce[ci][pl-1],e); } const float q0=pl?w[(cy>>1)*2]:w[(cy>>2)*2+(cx>>2)],q1=pl?w[(cy>>1)*2+1]:q0;
            if(ps&&q0+q1>0){ float4*o=(float4*)(acc+(pl?nl+(pl-1)*(nl/4):0)+(size_t)g*n*n+cy*n+cx); /* the sums are stored cell by cell: two cache lines instead of eight */ float4 a=*o; auto val=[&](int k)->float{ return P.tfsh>1?fminf(fmaxf(h[k]*(1.f/1024),0.f),(float)PMAX):(float)pxc((h[k]+512)>>10); }; a.x+=q0*val(0); a.y+=q0*val(1); a.z+=q1*val(2); a.w+=q1*val(3); *o=a; } }
        SYNC; } }
}
extern "C" __global__ void k_tfio(PX*src,float*acc,float*cnt,int WA,int HA,int fin){ // begin: load centre frame; end: write filtered source. Four pixels per thread
    const size_t k=((size_t)blockIdx.x*blockDim.x+threadIdx.x)*4,nl=(size_t)WA*HA; if(k>=nl*3/2) return; const int pl=k<nl?0:1; const size_t o=pl?(k-nl)%(nl/4):k; // in the order of the sums, which are stored cell by cell (k_tf)
    const int st=pl?WA/2:WA,b=pl?2:3,g=(int)(o>>(2*b)),x=(g%(st>>b)<<b)+((int)o&((1<<b)-1)),y=(g/(st>>b)<<b)+((int)(o>>b)&((1<<b)-1)),c=pl?(y>>1)*(WA/4)+(x>>1):(y>>2)*(WA/4)+(x>>2); u32*q=(u32*)(src+(k-o)+(size_t)y*st+x); float*A=acc+k;
    if(!fin){ const u32 a=q[0]; float4 f;
#if BD==8
        f=make_float4(a&255,a>>8&255,a>>16&255,a>>24);
#else
        const u32 b=q[1]; f=make_float4(a&0xffff,a>>16,b&0xffff,b>>16);
#endif
        *(float4*)A=f; if(k<nl/16) *(float4*)(cnt+k)=make_float4(1.f,1.f,1.f,1.f); }
    else { const float4 f=*(const float4*)A; const float c0=cnt[c],c1=pl?cnt[c+1]:c0; const u32 v0=(PX)(f.x/c0+0.5f),v1=(PX)(f.y/c0+0.5f),v2=(PX)(f.z/c1+0.5f),v3=(PX)(f.w/c1+0.5f);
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
    const int ci=threadIdx.x>>4,g=blockIdx.x*4+ci,t=threadIdx.x&15,WA=P.WA; if(g>=P.W8*P.H8) return; const int x8=g%P.W8,y8=g/P.W8; if(P.cdSb){ const int i=((const u8*)P.flt)[192+(y8>>3)*P.sbW+(x8>>3)]; P.cdefY=P.flt->sy[i]; P.cdefUV=P.flt->su[i]; } const bool on=!P.blk[g].skip&&(P.cdefY|P.cdefUV);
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
extern "C" __global__ void k_cdsb(FP P,u32*tab,int sub){ // k_cdpick for every superblock on its own: errors of all strengths; sub: every second 8x8 only
    const int sb=blockIdx.x>>6,t=threadIdx.x; if(sub&&((blockIdx.x+(blockIdx.x>>3)*(sub>1?2:1))&(sub>1?3:1))) return; const int x8=(sb%P.sbW)*8+(blockIdx.x&7),y8=(sb/P.sbW)*8+(blockIdx.x>>3&7); if((x8+1)*8>P.W||(y8+1)*8>P.H) return; const int g=y8*P.W8+x8,WA=P.WA; if(P.blk[g].skip) return;
    __shared__ int dv[2],cost[8]; __shared__ PX val[NCP*NCS][64]; __shared__ PX org[64]; __shared__ PX nb[144]; /* the cell and two pixels around it: every offset stays inside */ const int x=t&7,y=t>>3; const PX*I=P.rec[0]+(size_t)y8*8*WA+x8*8;
    { __shared__ int pa[8][16]; pa[t>>3][(t&7)*2]=0; pa[t>>3][(t&7)*2+1]=0; SYNC; cdefSums(pa,(I[y*WA+x]>>HS)-128,x,y); SYNC; if(t<8) cost[t]=cdefCost(pa[t],t); }
    SYNC; if(!t){ int b=0,bd=0; for(int i=0;i<8;i++) if(cost[i]>b){ b=cost[i]; bd=i; } dv[0]=bd; dv[1]=(b-cost[(bd+4)&7])>>10; } SYNC;
    _Pragma("unroll 1") for(int ph=0;ph<2;ph++){ const int k=ph?4:8,st=ph?WA/2:WA; const bool on=!ph||t<32; const int pl=ph?1+(t>>4):0,lx=ph?t&3:x,ly=ph?t>>2&3:y,X=x8*k+lx,Y=y8*k+ly,W=P.W8*k,H=P.H8*k; const int nw=k+4; for(int i=t;i<(ph?128:144);i+=blockDim.x){ const int c=ph?i&63:i,a=iclamp(x8*k+c%nw-2,0,W-1),b=iclamp(y8*k+c/nw-2,0,H-1); nb[i]=P.rec[ph?1+(i>>6):0][(size_t)b*st+a]; } SYNC;
        if(on){ const PX*cp=nb+(ph?(pl-1)*64:0)+(ly+2)*nw+lx+2; const int v=*cp,dm=P.cdefDamp+HS-ph; org[t]=P.src[pl][(size_t)Y*st+X]; int mx=v,mn=v,mx0=v,mn0=v,ps[NCP],sc[NCS],s0[NCS],pa_[NCP],ph_[NCP]; const int vr=dv[1],vi=(vr>>6)?min(31-__clz(vr>>6),12):0;
            _Pragma("unroll 1") for(int a=0;a<NCP;a++){ int s=CPV[a]<<HS; if(!ph) s=vr?(s*(4+vi)+8)>>4:0; ps[a]=0; pa_[a]=s; ph_[a]=shOf(s,dm); } for(int a=0;a<NCS;a++) sc[a]=s0[a]=0;
            _Pragma("unroll 1") for(int q=0;q<2;q++) _Pragma("unroll 1") for(int h=0;h<6;h++) _Pragma("unroll 1") for(int z=0;z<2;z++){ const int dir=z?0:dv[0],dd=h<2?dir:h<4?(dir+2)&7:(dir+6)&7,sg=(h&1)?-1:1,oy=sg*CD[dd][q][0],ox=sg*CD[dd][q][1]; if((unsigned)(Y+oy)>=(unsigned)H||(unsigned)(X+ox)>=(unsigned)W) continue; const int w=cp[oy*nw+ox]; if(z){ mx0=max(mx0,w); mn0=min(mn0,w); } else { mx=max(mx,w); mn=min(mn,w); }
                if(h<2){ if(!z) _Pragma("unroll 1") for(int a=1;a<NCP;a++) ps[a]+=(((pa_[a]>>HS)&1)?3:(q?2:4))*cons(w-v,pa_[a],ph_[a]); } else _Pragma("unroll 1") for(int a=1;a<NCS;a++){ const int s=(a+(a==3))<<HS,e=(q?1:2)*cons(w-v,s,shOf(s,dm)); if(z) s0[a]+=e; else sc[a]+=e; } }
            _Pragma("unroll 1") for(int a=0;a<NCP;a++) _Pragma("unroll 1") for(int b=0;b<NCS;b++){ const bool z=!pa_[a]; const int sum=z?s0[b]:ps[a]+sc[b]; val[a*NCS+b][t]=iclamp(v+((8+sum-(sum<0))>>4),z?mn0:mn,z?mx0:mx); } }
        SYNC;
        if(t<NCP*NCS){ int ss=0,sd=0,s2=0,d2=0,e=0; _Pragma("unroll 1") for(int i=0;i<(ph?32:64);i++){ const int s=org[i],v=val[t][i]; ss+=s; sd+=v; s2+=s*s; d2+=v*v; e+=(s-v)*(s-v); } atomicAdd(tab+(sb*2+ph)*NCP*NCS+t,(u32)(ph?e>>(2*HS):(int)structErr(64,ss,sd,s2,d2,e))); }
        SYNC; }
}
#define NCD (NCP*NCS)
DI u32 cdErr(const FP&P,const u32*tab,int sb,int y,int u){ const u32 a=tab[sb*2*NCD+y]; return a+(u32)(a*P.pkb*(CPV[y/NCS]+3*(y%NCS)))+tab[(sb*2+1)*NCD+u]; }
// The next strength pair (luma, colour) for the set: the one that lowers the sum over the superblocks most when each takes its best. best[k]: sum and pair
extern "C" __global__ void k_cdsel(FP P,const u32*tab,u64*best,int k){ // a group per luma strength, four threads per colour strength
    const int y=blockIdx.x,u=threadIdx.x>>2,n=P.sbW*P.sbH; if(u>=NCD) return; __shared__ u64 a[NCD]; if(!(threadIdx.x&3)) a[u]=0; SYNC; int c[8]; for(int i=0;i<k;i++) c[i]=(int)(best[i]&1023); u64 z=0;
    _Pragma("unroll 1") for(int sb=threadIdx.x&3;sb<n;sb+=4){ u32 e=cdErr(P,tab,sb,y,u); _Pragma("unroll 1") for(int i=0;i<k;i++) e=min(e,cdErr(P,tab,sb,c[i]/NCD,c[i]%NCD)); z+=e; }
    atomicAdd(&a[u],z); SYNC; if(!(threadIdx.x&3)) atomicMin(best+k,a[u]<<10|(u64)(y*NCD+u)); }
// How many pairs pay for their bits, and which one each superblock takes
extern "C" __global__ void k_cdfin(FP P,const u32*tab,const u64*best,int nb,int sub){ const int t=threadIdx.x,n=P.sbW*P.sbH; __shared__ int act[1],b_[1]; if(!t) act[0]=0; SYNC; int m=0; for(int sb=t;sb<n;sb+=blockDim.x){ u32 z=0; for(int c=0;c<NCD;c++) z|=tab[sb*2*NCD+c]|tab[(sb*2+1)*NCD+c]; m+=z!=0; } atomicAdd(act,m); SYNC;
    if(!t){ float bj=1e30f; int b=0; for(int i=0;i<=nb;i++){ const float j=(float)(best[(1<<i)-1]>>10)*(float)(1<<sub)+P.lam*(act[0]*i+12*(1<<i)); if(j<bj){ bj=j; b=i; } } b_[0]=b; P.flt->nb=b; for(int i=0;i<8;i++){ const int c=(int)(best[i<(1<<b)?i:0]&1023),y=c/NCD,u=c%NCD; P.flt->sy[i]=CPV[y/NCS]*4+y%NCS; P.flt->su[i]=CPV[u/NCS]*4+u%NCS; } P.flt->cy=P.flt->sy[0]; P.flt->cu=P.flt->su[0]; }
    SYNC; for(int sb=t;sb<n;sb+=blockDim.x){ u32 e=~0u; int k=0; for(int i=0;i<1<<b_[0];i++){ const int c=(int)(best[i]&1023); const u32 v=cdErr(P,tab,sb,c/NCD,c%NCD); if(v<e){ e=v; k=i; } } ((u8*)P.flt)[192+sb]=(u8)k; } }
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
// The same filter for units of sz x sz pixels (128, 256): every 64x64 tile measures, a unit adds its tiles up and solves. pass 0: sums along the rows, 1: along the columns of the filtered rows, 2: filters and measures, 3: tiles of units without a filter take the unfiltered picture. ST: ten sums for each tile.
extern "C" __global__ void k_lrb(FP P,int pl,int pass,int sz,LrUnit*U,float*ST){
    const int c=pl?1:0,W=(P.W+c)>>c,H=(P.H+c)>>c,st=P.WA>>c,off=8>>c,sh=64>>c,NS=1+c,t=threadIdx.x,T=blockDim.x; const int tw=(W+63)/64,cols=max((W+sz/2)/sz,1),rows=max((H+sz/2)/sz,1),n=sz/64,i=blockIdx.x%tw,j=blockIdx.x/tw;
    const LrUnit f=U[(pl*(P.sbH+1)+min(j/n,rows-1))*P.sbW+min(i/n,cols-1)]; const int X=i*64,w=min(64,W-X),Y0=j*64-off; float*so=ST+(size_t)blockIdx.x*10; if(max(Y0,0)>=min(Y0+64,H)||(pass<2&&P.lrk&&((i+j)&1))){ if(t<10) so[t]=0; return; } /* lrk: every second tile is enough to find a filter */
    const PX*S=P.src[pl],*C=P.out[pl],*D=P.rec[pl]; PX*O=P.fin[pl];
    if(pass==3){ if(!f.on) for(int k=t;k<64*64;k+=T){ const int x=k%64,y=Y0+k/64; if(x<w&&y>=0&&y<H){ const size_t o=(size_t)y*st+X+x; O[o]=C[o]; } } return; }
    __shared__ short raw[76*70]; __shared__ union{ short tb[76*64]; float ac[128][10]; } m; __shared__ float part[128][10];
    for(int k=t;k<NS*(sh+6)*70;k+=T){ int r=k/70,x=X+k%70-3,s=r/(sh+6),a=Y0+s*sh,y=a+r%(sh+6)-3; x=iclamp(x,0,W-1); y=iclamp(y,0,H-1); if(y<a) raw[k]=D[(size_t)max(a-2,y)*st+x]; else if(y>=a+sh) raw[k]=D[(size_t)min(a+sh+1,y)*st+x]; else raw[k]=C[(size_t)y*st+x]; }
    SYNC; auto inside=[&](int r)->int{ int s=r/(sh+6),y=Y0+s*sh+r%(sh+6)-3; return r%(sh+6)>=3&&r%(sh+6)<sh+3&&y>=0&&y<H?y:-1; }; float a[10]; for(int q=0;q<10;q++) a[q]=0;
    if(!pass){ for(int k=t;k<NS*(sh+6)*64;k+=T){ int r=k/64,x=k%64,y=inside(r); if(y<0||x>=w) continue; const short*q=raw+r*70+x+3; int x0=q[0]; float f1=q[-1]+q[1]-2*x0,f2=q[-2]+q[2]-2*x0,f3=q[-3]+q[3]-2*x0,e=(int)S[(size_t)y*st+X+x]-x0; a[0]+=f1*f1; a[1]+=f1*f2; a[2]+=f1*f3; a[3]+=f2*f2; a[4]+=f2*f3; a[5]+=f3*f3; a[6]+=f1*e; a[7]+=f2*e; a[8]+=f3*e; } }
    else { { const int h0=f.h[0],h1=f.h[1],h2=f.h[2],hc=128-2*(h0+h1+h2),lo=-(1<<(BD+3)),hi=(1<<(BD+5))-1+lo; for(int k=t;k<NS*(sh+6)*64;k+=T){ const short*q=raw+k/64*70+k%64+3; int v=h0*(q[-3]+q[3])+h1*(q[-2]+q[2])+h2*(q[-1]+q[1])+hc*q[0]; m.tb[k]=(short)iclamp((v+4)>>3,lo,hi); } } SYNC;
        if(pass==1){ for(int k=t;k<NS*(sh+6)*64;k+=T){ int r=k/64,x=k%64,y=inside(r); if(y<0||x>=w) continue; const short*q=m.tb+k; int x0=q[0]; float f1=q[-64]+q[64]-2*x0,f2=q[-128]+q[128]-2*x0,f3=q[-192]+q[192]-2*x0,e=(int)S[(size_t)y*st+X+x]*16-x0; a[0]+=f1*f1; a[1]+=f1*f2; a[2]+=f1*f3; a[3]+=f2*f2; a[4]+=f2*f3; a[5]+=f3*f3; a[6]+=f1*e; a[7]+=f2*e; a[8]+=f3*e; } }
        else { const int v0=f.v[0],v1=f.v[1],v2=f.v[2],vc=128-2*(v0+v1+v2); unsigned e0=0,e1=0; for(int k=t;k<NS*(sh+6)*64;k+=T){ int r=k/64,x=k%64,y=inside(r); if(y<0||x>=w) continue; const short*q=m.tb+k; int v=pxc((v0*(q[-192]+q[192])+v1*(q[-128]+q[128])+v2*(q[-64]+q[64])+vc*q[0]+1024)>>11); size_t o=(size_t)y*st+X+x; O[o]=(PX)v; int g=(int)S[o]-(int)C[o],b=(int)S[o]-v; e0+=g*g; e1+=b*b; } a[0]=(float)e0; a[1]=(float)e1; } }
    for(int q=0;q<10;q++) part[t][q]=a[q]; SYNC; if(t<10){ float b=0; for(int q=0;q<T;q++) b+=part[q][t]; so[t]=b; }
}
extern "C" __global__ void k_lrs(FP P,int pl,int mode,int sz,LrUnit*U,const float*ST){ // mode 0: filter along the rows, 1: along the columns, 2: does it pay
    const int c=pl?1:0,W=(P.W+c)>>c,H=(P.H+c)>>c,off=8>>c,t=threadIdx.x,tw=(W+63)/64,th=(H+off+63)/64,cols=max((W+sz/2)/sz,1),rows=max((H+sz/2)/sz,1),n=sz/64,i=blockIdx.x%cols,j=blockIdx.x/cols; if(blockIdx.x>=(unsigned)(cols*rows)||t>=10) return;
    __shared__ float sum[10]; float a=0; for(int y=j*n;y<(j==rows-1?th:(j+1)*n);y++) for(int x=i*n;x<(i==cols-1?tw:(i+1)*n);x++) a+=ST[((size_t)y*tw+x)*10+t]; sum[t]=a; SYNC; if(t) return;
    LrUnit&u=U[(pl*(P.sbH+1)+j)*P.sbW+i]; if(mode==3) u.on=0; else if(mode==2) u.on=sum[1]+P.lam*(1<<(2*HS))*P.lrb<sum[0]; else { if(!mode){ u.pad=0; u.on=1; for(int q=0;q<3;q++) u.h[q]=u.v[q]=0; } signed char*z=mode?u.v:u.h; lrSolve(sum,pl>0,z); /* part of the way keeps most of the gain and more detail */ z[0]=(signed char)iclamp((int)rintf(z[0]*P.lra),-5,10); z[1]=(signed char)iclamp((int)rintf(z[1]*P.lra),-23,8); z[2]=(signed char)iclamp((int)rintf(z[2]*P.lra),-17,46); } }
