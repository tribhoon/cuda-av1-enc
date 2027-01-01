// AV1 bitstream writer + entropy coder (CPU side).
#pragma once
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <vector>
#include <algorithm>
#include <type_traits>
#define AOM_EXPAND_LIST(...) __VA_ARGS__
enum { TX_32X32 = 3, NUM_BASE_LEVELS = 2 };
#include "av1_tables.h"
#include "shared.h"
#include "stats.h"
using std::min; using std::max;
static inline int msb(uint32_t v){ unsigned long i; _BitScanReverse(&i,v); return (int)i; }

struct RangeEnc {
    uint64_t low; uint32_t rng; int cnt; std::vector<uint16_t> buf; size_t n;
    void init(){ low=0; rng=0x8000; cnt=-9; n=0; if(buf.size()<1<<16) buf.resize(1<<16); }
    inline void norm(uint32_t l, uint32_t r){
        int d=15-msb(r), c=cnt, s=c+d; uint32_t lo=l;
        if(s>=0){
            if(n+2>=buf.size()) buf.resize(buf.size()*2);
            c+=16; uint32_t m=(1u<<c)-1;
            if(s>=8){ buf[n++]=(uint16_t)(lo>>c); lo&=m; c-=8; m>>=8; }
            buf[n++]=(uint16_t)(lo>>c); s=c+d-24; lo&=m;
        }
        low=(uint64_t)lo<<d; rng=r<<d; cnt=s;
    }
    inline void cdf(int s,const Cdf*c,int N){
        uint32_t fl = s? c[s-1]:32768, fh=c[s], l=(uint32_t)low, r=rng; int M=N-1;
        if(fl<32768){ uint32_t u=((r>>8)*(fl>>6)>>1)+4*(M-(s-1)), v=((r>>8)*(fh>>6)>>1)+4*(M-s); l+=r-u; r=u-v; }
        else r-=((r>>8)*(fh>>6)>>1)+4*(M-s);
        norm(l,r);
    }
    inline void bit(int b){ uint32_t l=(uint32_t)low,r=rng,v=((r>>8)*256>>1)+4; if(b)l+=r-v; r=b?v:r-v; norm(l,r); }
    void lit(uint32_t v,int bits){ for(int i=bits-1;i>=0;i--) bit((v>>i)&1); }
    void done(std::vector<uint8_t>&out){
        uint32_t l=(uint32_t)low; int c=cnt,s=10; uint32_t m=0x3FFF,e=((l+m)&~m)|(m+1); s+=c;
        if(n+8>=buf.size()) buf.resize(buf.size()*2);
        if(s>0){ uint32_t k=(1u<<(c+16))-1; do{ buf[n++]=(uint16_t)(e>>(c+16)); e&=k; s-=8; c-=8; k>>=8; }while(s>0); }
        size_t base=out.size(); out.resize(base+n); uint32_t carry=0;
        for(size_t i=n;i-->0;){ carry=buf[i]+carry; out[base+i]=(uint8_t)carry; carry>>=8; }
    }
};

static const Cdf default_wiener_cdf[1][CDF_SIZE(2)]={{AOM_CDF2(11570)}};
static const Cdf default_skip_mode_cdfs[3][CDF_SIZE(2)]={{AOM_CDF2(32621)},{AOM_CDF2(20708)},{AOM_CDF2(8127)}};
struct Ctx { int gm[2][6]={{0,0,65536,0,0,65536},{0,0,65536,0,0,65536}}; /* global motion of the frame this belongs to */
#define F(n,src) std::remove_const_t<decltype(src)> n
    F(kf_y,svt_aom_default_kf_y_mode_cdf); F(y_mode,default_if_y_mode_cdf); F(uv_mode,default_uv_mode_cdf); F(part,default_partition_cdf);
    F(intra_tx,default_intra_ext_tx_cdf); F(inter_tx,default_inter_ext_tx_cdf); F(cfl_sign,default_cfl_sign_cdf); F(cfl_alpha,default_cfl_alpha_cdf);
    F(newmv,default_newmv_cdf); F(zeromv,default_zeromv_cdf); F(refmv,default_refmv_cdf); F(drl,default_drl_cdf); F(cmode,default_inter_compound_mode_cdf);
    F(is_inter,default_intra_inter_cdf); F(comp_inter,default_comp_inter_cdf); F(comp_type,default_comp_ref_type_cdf); F(sref,default_single_ref_cdf);
    F(cref,default_comp_ref_cdf); F(cbwd,default_comp_bwdref_cdf); F(skip,default_skip_cdfs); F(skm,default_skip_mode_cdfs); F(wr,default_wiener_cdf); F(angle,default_angle_delta_cdf);
    Nmv mv; Cdf dq[5];
    Cdf txb_skip[5][13][3],eob_extra[5][2][9][3],dc_sign[2][3][3],e16[2][2][6],e32[2][2][7],e64[2][2][8],e128[2][2][9],e256[2][2][10],e512[2][2][11],e1024[2][2][12];
    Cdf base_eob[5][2][4][4],base[5][2][42][5],br[4][2][21][5];
#undef F
};
template<class D,class S> static void cp(D&d,const S&s){ static_assert(sizeof(D)==sizeof(S),"cdf size"); memcpy((void*)&d,&s,sizeof(D)); }
static void initCtx(Ctx&c,int q){
    cp(c.kf_y,svt_aom_default_kf_y_mode_cdf); cp(c.y_mode,default_if_y_mode_cdf); cp(c.uv_mode,default_uv_mode_cdf); cp(c.part,default_partition_cdf);
    cp(c.intra_tx,default_intra_ext_tx_cdf); cp(c.inter_tx,default_inter_ext_tx_cdf); cp(c.cfl_sign,default_cfl_sign_cdf); cp(c.cfl_alpha,default_cfl_alpha_cdf);
    cp(c.newmv,default_newmv_cdf); cp(c.zeromv,default_zeromv_cdf); cp(c.refmv,default_refmv_cdf); cp(c.drl,default_drl_cdf); cp(c.cmode,default_inter_compound_mode_cdf);
    cp(c.is_inter,default_intra_inter_cdf); cp(c.comp_inter,default_comp_inter_cdf); cp(c.comp_type,default_comp_ref_type_cdf); cp(c.sref,default_single_ref_cdf);
    cp(c.cref,default_comp_ref_cdf); cp(c.cbwd,default_comp_bwdref_cdf); cp(c.skip,default_skip_cdfs); cp(c.skm,default_skip_mode_cdfs); cp(c.wr,default_wiener_cdf); cp(c.angle,default_angle_delta_cdf); cp(c.mv,default_nmv_context);
    static const Cdf dq0[5]={32768-28160,32768-32120,32768-32677,0,0}; cp(c.dq,dq0);
    int i = q<=20?0:q<=60?1:q<=120?2:3;
    cp(c.txb_skip,av1_default_txb_skip_cdfs[i]); cp(c.eob_extra,av1_default_eob_extra_cdfs[i]); cp(c.dc_sign,av1_default_dc_sign_cdfs[i]);
    cp(c.e16,av1_default_eob_multi16_cdfs[i]); cp(c.e32,av1_default_eob_multi32_cdfs[i]); cp(c.e64,av1_default_eob_multi64_cdfs[i]); cp(c.e128,av1_default_eob_multi128_cdfs[i]);
    cp(c.e256,av1_default_eob_multi256_cdfs[i]); cp(c.e512,av1_default_eob_multi512_cdfs[i]); cp(c.e1024,av1_default_eob_multi1024_cdfs[i]);
    cp(c.base_eob,av1_default_coeff_base_eob_multi_cdfs[i]); cp(c.base,av1_default_coeff_base_multi_cdfs[i]); cp(c.br,av1_default_coeff_lps_multi_cdfs[i]);
}
// zero the adaptation counter (element [n]) of every CDF in an array whose innermost size is S
template<class A> static void rz(A&a,int S,int n){ Cdf*p=(Cdf*)&a; for(size_t i=0;i<sizeof(A)/2;i+=S) p[i+n]=0; }
static void resetCounters(Ctx&c){
    rz(c.kf_y,14,13); rz(c.y_mode,14,13); rz(c.uv_mode[0],15,13); rz(c.uv_mode[1],15,14);
    for(int i=0;i<20;i++) c.part[i][i<4?4:i<16?10:8]=0;
    rz(c.intra_tx[1],17,7); rz(c.intra_tx[2],17,5); rz(c.inter_tx[1],17,16); rz(c.inter_tx[2],17,12); rz(c.inter_tx[3],17,2);
    rz(c.dq,5,4); rz(c.cfl_sign,9,8); rz(c.cfl_alpha,17,16); rz(c.newmv,3,2); rz(c.zeromv,3,2); rz(c.refmv,3,2); rz(c.drl,3,2); rz(c.cmode,9,8); rz(c.is_inter,3,2);
    rz(c.comp_inter,3,2); rz(c.comp_type,3,2); rz(c.sref,3,2); rz(c.cref,3,2); rz(c.cbwd,3,2); rz(c.skip,3,2); rz(c.skm,3,2); rz(c.wr,3,2); rz(c.angle,8,7);
    rz(c.mv.joints,5,4); for(int k=0;k<2;k++){ NmvComp&m=c.mv.c[k]; m.classes[11]=0; rz(m.class0_fp,5,4); m.fp[4]=0; m.sign[2]=m.class0_hp[2]=m.hp[2]=m.class0[2]=0; rz(m.bits,3,2); }
    rz(c.txb_skip,3,2); rz(c.eob_extra,3,2); rz(c.dc_sign,3,2); rz(c.e16,6,5); rz(c.e32,7,6); rz(c.e64,8,7); rz(c.e128,9,8); rz(c.e256,10,9); rz(c.e512,11,10); rz(c.e1024,12,11);
    rz(c.base_eob,4,3); rz(c.base,5,4); rz(c.br,5,4);
}

struct BitW { std::vector<uint8_t> b; int n=0; void bit(int v){ if(!(n&7)) b.push_back(0); b[n>>3]|=(v&1)<<(7-(n&7)); n++; } void lit(uint32_t v,int k){ while(k--) bit(v>>k&1);} void align(){ while(n&7) bit(0);} };
static void leb(std::vector<uint8_t>&o,size_t v){ do{ uint8_t x=v&127; v>>=7; if(v) x|=128; o.push_back(x);}while(v); }
static void obu(std::vector<uint8_t>&o,int type,const std::vector<uint8_t>&p){ o.push_back((uint8_t)(type<<3|2)); leb(o,p.size()); o.insert(o.end(),p.begin(),p.end()); }

struct FrameHdr { Gm gm[2]={}; int pgm[2][6]; /* global motion: this frame's, the primary reference's */
    int W,H, key, show, showable, qidx, refresh, ref[7], primary; // primary: 0..6, 7=none
    int lf[4]; int cdefDamp, cdefBits, cdefY[8], cdefUV[8]; int compound; int interp; int dq,skm; int grain,fullRange; /* film grain strength, 0 = none */ int lrOn,lr[3],lrSh=0; /* unit size 64 << lrSh */ /* loop restoration: allowed, used per plane */ int poc,refPoc[7]; /* display order, relative to the key frame */
    bool future(int i)const{ return refPoc[i]>poc; }
    bool skipMode()const{ if(key||!compound) return false; int f=-1,b=-1,f2=-1; for(int i=0;i<7;i++){ int d=refPoc[i]; if(d<poc){ if(f<0||d>refPoc[f]) f=i; } else if(d>poc){ if(b<0||d<refPoc[b]) b=i; } } if(f<0) return false;
        if(b<0){ for(int i=0;i<7;i++) if(refPoc[i]<refPoc[f]&&(f2<0||refPoc[i]>refPoc[f2])) f2=i; b=f2; if(b<0) return false; } return min(f,b)==0&&max(f,b)==4; } // the standard derives the pair; usable here when it is our two references
};
// HDR10 metadata. md: red, green, blue, white x/y, then highest and lowest luminance in nits
static std::vector<uint8_t> hdrObus(const double*md,int cll,int fall){ std::vector<uint8_t> o,p; auto be=[&](uint32_t v,int n){ while(n--) p.push_back((uint8_t)(v>>(8*n))); };
    if(cll>0){ p={1}; be(cll,2); be(fall,2); p.push_back(128); obu(o,5,p); }
    if(md){ p={2}; for(int i=0;i<8;i++) be((uint32_t)min(65535.0,floor(md[i]*65536+0.5)),2); be((uint32_t)(md[8]*256+0.5),4); be((uint32_t)(md[9]*16384+0.5),4); p.push_back(128); obu(o,5,p); } return o; }
static std::vector<uint8_t> seqHdr(int W,int H,int bd,int cp,int tc,int mc,int full,int lr,int grain){ // cp,tc,mc: colour description, 0 = not given
    BitW w; w.lit(0,3); w.bit(0); w.bit(0); w.bit(0); w.bit(0); /*timing,init delay*/ w.lit(0,5); w.lit(0,12); w.lit(13,5); /*level 5.1*/ w.bit(0); // tier
    int wb=msb(W-1)+1,hb=msb(H-1)+1; w.lit(wb-1,4); w.lit(hb-1,4); w.lit(W-1,wb); w.lit(H-1,hb);
    w.bit(0); /*frame id*/ w.bit(0); /*sb128*/ w.bit(0); /*filter intra*/ w.bit(0); /*edge filter*/
    w.bit(0); w.bit(0); w.bit(0); w.bit(0); /*interintra masked warped dual*/ w.bit(1); w.bit(0); w.bit(0); /*order hint; no distance weights, no temporal motion vectors*/
    w.bit(0); w.bit(0); /*screen content: chosen=0 -> force 0*/ w.lit(6,3); /*7-bit order hints*/
    w.bit(0); w.bit(1); w.bit(lr); /*superres cdef lr*/
    w.bit(bd>8); w.bit(0); /*hbd mono*/ w.bit(mc>0); if(mc>0){ w.lit(cp?cp:2,8); w.lit(tc?tc:2,8); w.lit(mc,8); } w.bit(full); /*range*/ w.lit(0,2); /*csp*/ w.bit(0); /*separate uv dq*/ w.bit(grain); /*film grain*/
    w.bit(1); w.align(); return w.b;
}
// Film grain made by the decoder. strength g: standard deviation in tenths of an 8-bit step; weaker in deep shadows and highlights, half as strong in colour.
static void grainHdr(BitW&w,const FrameHdr&h){
    w.bit(1); w.lit((h.poc*7919+12345)&65535,16); /*new pattern each frame*/ if(!h.key) w.bit(1); int s=min(255,h.grain*32/10); auto pts=[&](int s){ w.lit(4,4); const int x[4]={0,48,176,255},m[4]={40,100,100,50}; for(int i=0;i<4;i++){ w.lit(x[i],8); w.lit(s*m[i]/100,8); } };
    pts(s); w.bit(0); pts(s/2); pts(s/2); w.lit(2,2); /*scaling shift 10*/ w.lit(1,2); /*each sample leans on 4 neighbours*/ static const int a[4]={4,22,4,22}; for(int v:a) w.lit(v+128,8); for(int c=0;c<2;c++){ for(int v:a) w.lit(v+128,8); w.lit(128,8); }
    w.lit(1,2); w.lit(0,2); for(int c=0;c<2;c++){ w.lit(128,8); w.lit(192,8); w.lit(256,9); } w.bit(1); w.bit(!h.fullRange); // overlap, clip to the legal range
}
static void frameHdr(BitW&w,const FrameHdr&h){
    w.bit(0); w.lit(h.key?0:1,2); w.bit(h.show); if(!h.show) w.bit(h.showable);
    if(!(h.key&&h.show)) w.bit(0); // error_resilient
    w.bit(0); // disable_cdf_update
    w.bit(0); // frame_size_override
    w.lit(h.poc&127,7); // order hint
    if(!h.key) w.lit(h.primary,3);
    if(!(h.key&&h.show)) w.lit(h.refresh,8);
    if(h.key){ w.bit(0); } // render_and_frame_size_different
    else {
        w.bit(0); /*short signalling*/ for(int i=0;i<7;i++) w.lit(h.ref[i],3);
        w.bit(0); // render size
        w.bit(0); // allow_high_precision_mv
        w.bit(0); w.lit(h.interp,2); // not switchable
        w.bit(0); // motion mode switchable
    }
    w.bit(0); // disable_frame_end_update_cdf = 0
    w.bit(1); if(h.W>64) w.bit(0); if(h.H>64) w.bit(0); // uniform tiles, 1x1; the bits only exist where there is more than one superblock
    w.lit(h.qidx,8); w.bit(0); w.bit(0); w.bit(0); w.bit(0); // deltas, qm
    w.bit(0); // segmentation
    w.bit(h.dq); if(h.dq){ w.lit(2,2); w.bit(0); } // delta_q_present, res=4 index steps, no delta_lf
    w.lit(h.lf[0],6); w.lit(h.lf[1],6); if(h.lf[0]||h.lf[1]){ w.lit(h.lf[2],6); w.lit(h.lf[3],6);} w.lit(0,3); w.bit(0);
    w.lit(h.cdefDamp-3,2); w.lit(h.cdefBits,2); for(int i=0;i<1<<h.cdefBits;i++){ w.lit(h.cdefY[i],6); w.lit(h.cdefUV[i],6); }
    if(h.lrOn){ for(int p=0;p<3;p++) w.lit(h.lr[p]?2:0,2); /*Wiener*/ if(h.lr[0]|h.lr[1]|h.lr[2]){ w.bit(h.lrSh>0); if(h.lrSh) w.bit(h.lrSh>1); } if(h.lr[1]|h.lr[2]) w.bit(0); }
    w.bit(0); // tx_mode_select
    if(!h.key) w.bit(h.compound); // reference_select
    { int n=0,f=-1,b2=-1,f3=-1; if(!h.key&&h.compound){ for(int i=0;i<7;i++){ int d=h.refPoc[i]; if(d<h.poc){ if(f<0||d>h.refPoc[f]) f=i; } else if(d>h.poc) b2=i; } if(f>=0&&b2<0) for(int i=0;i<7;i++) if(h.refPoc[i]<h.refPoc[f]) f3=i; n=f>=0&&(b2>=0||f3>=0); } if(n) w.bit(h.skm&&h.skipMode()); } // skip_mode_present, only coded when a pair exists
    w.bit(0); // reduced_tx_set
    if(!h.key) for(int i=0;i<7;i++){ const int k=i==0?0:i==4?1:-1; if(k<0||!h.gm[k].on){ w.bit(0); continue; } w.bit(1); w.bit(1); // global motion: zoom and rotation, each value relative to the primary reference
        auto put=[&](int n,int ref,int v){ ref+=n-1; v+=n-1; n=2*n-1; auto rc=[](int r,int v){ return v>2*r?v:v>=r?(v-r)*2:(r-v)*2-1; }; v=2*ref<=n?rc(ref,v):rc(n-1-ref,n-1-v); for(int i=0,mk=0;;){ const int b=i?3+i-1:3,a=1<<b; if(n<=mk+3*a){ const int N=n-mk,x=v-mk,l=msb(N-1)+1,m=(1<<l)-N; if(x<m) w.lit(x,l-1); else { w.lit(m+((x-m)>>1),l-1); w.bit((x-m)&1); } break; } const int t=v>=mk+a; w.bit(t); if(!t){ w.lit(v-mk,b); break; } i++; mk+=a; } };
        const int*m=h.gm[k].m,*q=h.pgm[k]; put(4097,(q[2]>>1)-32768,(m[2]>>1)-32768); put(4097,q[3]>>1,m[3]>>1); put(4097,q[0]>>10,m[0]>>10); put(4097,q[1]>>10,m[1]>>10); }
    if(h.grain&&(h.show||h.showable)) grainHdr(w,h);
}

// symbol index of each transform type in the sets used here: inter 16-type, inter 12-type, intra 7-type, intra 5-type
static const uint8_t TXI16[16]={7,8,9,12,10,11,13,14,15,0,1,2,3,4,5,6},TXI12[16]={3,4,5,8,6,7,9,10,11,0,1,2},TXI7[16]={1,5,6,4,0,0,0,0,0,0,2,3},TXI5[10]={1,3,4,2,0,0,0,0,0,0};
struct Scan { int16_t s[4][4][1024]; Scan(){ for(int a=0;a<4;a++)for(int b=0;b<4;b++){ int W=4<<a,H=4<<b,i=0; for(int d=0;d<W+H-1;d++){ int lo=max(0,d-(W-1)),hi=min(d,H-1); if(W==H?(d&1):H>W) for(int r=lo;r<=hi;r++) s[a][b][i++]=(int16_t)(r*W+d-r); else for(int r=hi;r>=lo;r--) s[a][b][i++]=(int16_t)(r*W+d-r);} } } }; // [log2 w-2][log2 h-2]
static const Scan g_scan;
struct NzOff { int8_t o[4][4][3][1024]; NzOff(){ for(int a=0;a<4;a++)for(int b=0;b<4;b++)for(int k=0;k<3;k++){ int W=4<<a,H=4<<b; for(int r=0;r<H;r++)for(int c=0;c<W;c++) o[a][b][k][r*W+c]=(int8_t)(k==1&&r<2?11:k==2&&c<2?16:r+c<2?1:r+c<4?6:21); o[a][b][k][0]=0; } } }; // third index: 0 square, 1 tall, 2 wide transform
static const NzOff g_nz;

struct Mi { Blk b; int16_t pmode; int8_t rf[2]; uint8_t newmv,skm,glob; }; // one per 8x8
static MV gmvAt(const Gm&g,int x,int y,int w,int h){ if(!g.on) return MV{0,0}; x+=w/2-1; y+=h/2-1; const int a=(g.m[2]-65536)*x+g.m[3]*y+g.m[0],b=g.m[4]*x+(g.m[5]-65536)*y+g.m[1]; auto r=[](int v){ return (int16_t)((v<0?-((-v+8192)>>14):(v+8192)>>14)*2); }; return MV{r(a),r(b)}; }
struct Cand { MV a,b; int w; };

struct TileEnc {
    int W8,H8,miR,miC; bool key,compound; bool dq=false,skipMode=false; int8_t bias[8]={}; size_t nSkm=0; /* bias: reference lies in the future */ int curQ=0; bool needDq=false; const uint8_t*sbQ=0; int cdBits=0; const uint8_t*cdIdx=0; bool needCd=false; /* CDEF strength of each superblock */ const Blk* blk; const int16_t* coef; // coef: luma area then chroma U,V
    std::vector<Mi> mi; std::vector<uint8_t> aP,aE[3]; uint8_t lP[8],lE[3][16]; Ctx c; RangeEnc e;
    int sbW; size_t offU,offV; uint8_t levels[(32+4)*(32+5)+16];
    BitLog*bl=0; int cat=0; // bl: optional bit accounting

    inline void sym(int s,Cdf*cdf,int N){
        if(bl) bl->bits[cat]+=g_l2.t[(s?cdf[s-1]:32768)-(s<N-1?cdf[s]:0)];
        e.cdf(s,cdf,N); int cnt=cdf[N]; cdf[N]+=cnt<32; int rate=4+(cnt>>4)+(N>3),i=0;
        for(;i<s;i++) cdf[i]+=(32768-cdf[i])>>rate; for(;i<N-1;i++) cdf[i]-=cdf[i]>>rate;
    }
    void lit(uint32_t v,int n){ if(bl) bl->bits[cat]+=n; e.lit(v,n); }
    void golomb(int v){ uint32_t x=v+1; int L=msb(x)+1; lit(0,L-1); lit(x,L); }

    // returns entropy context byte. tw,th: log2 of transform width,height minus 2
    int coefTy=0; // transform type of the plane being written
    int coefs(const int16_t*q,int eob,int tw,int th,int pt,int skctx,int dcctx,const Blk&b){
        int t=(tw+th+1)/2; cat=pt?C_CEOB:C_YEOB; sym(eob==0,c.txb_skip[t][skctx],2); if(!eob) return 0;
        if(!pt){ cat=C_TXT;
            if(b.ref!=REF_INTRA){ int lo=min(tw,th),hi=max(tw,th); if(hi==3) sym(1,c.inter_tx[3][lo],2); else if(lo==2) sym(TXI12[b.txt],c.inter_tx[2][2],12); else if(hi<3) sym(TXI16[b.txt],c.inter_tx[1][lo],16); }
            else if(max(tw,th)<3){ const int t=min(tw,th); if(t==1) sym(TXI7[b.txt],c.intra_tx[1][1][b.ymode],7); else if(t==2) sym(TXI5[b.txt],c.intra_tx[2][2][b.ymode],5); }
        }
        const int cls=coefTy<10?0:(coefTy&1)+1; cat=pt?C_CEOB:C_YEOB; int kw=min(tw,3),kh=min(th,3),bwl=kw+2,w=1<<bwl,h=4<<kh, ms=kw+kh, ptk,ex=0; if(eob<3) ptk=eob; else { int m=msb(eob-1); ex=eob-1-(1<<m); ptk=m+2; }
        Cdf*ec= ms==0?c.e16[pt][cls>0]:ms==1?c.e32[pt][cls>0]:ms==2?c.e64[pt][cls>0]:ms==3?c.e128[pt][cls>0]:ms==4?c.e256[pt][cls>0]:ms==5?c.e512[pt][0]:c.e1024[pt][0];
        sym(ptk-1,ec,ms+5);
        if(ptk>2){ int n=ptk-3; sym(ex>>n&1,c.eob_extra[t][pt][n],2); if(n) lit(ex&((1<<n)-1),n); }
        const int16_t*sc=g_scan.s[kw][kh]; int16_t sc1[256]; if(cls){ for(int i=0;i<w*h;i++) sc1[i]=(int16_t)(cls==1?i:(i%h)*w+i/h); sc=sc1; } const int8_t*nz=g_nz.o[kw][kh][tw==th?0:tw<th?1:2]; int st=w+4; 
        memset(levels,0,st*(h+4)+8);
        for(int i=0;i<eob;i++){ int p=sc[i],v=abs(q[p]); levels[p+(p>>bwl)*4]=(uint8_t)min(v,127); }
        int cul=0,tb=min(t,3);
        for(int i=eob-1;i>=0;i--){
            cat=pt?C_CCOEF:C_YBASE; int p=sc[i],r=p>>bwl,cl=p&(w-1); const uint8_t*L=levels+p+r*4; int lv=abs(q[p]); cul+=lv;
            if(i==eob-1){ int cx=i==0?0:i<=(w*h)/8?1:i<=(w*h)/4?2:3; sym(min(lv,3)-1,c.base_eob[t][pt][cx],3); }
            else if(cls){ const int m=min<int>(L[1],3)+min<int>(L[st],3)+(cls==1?min<int>(L[2*st],3)+min<int>(L[3*st],3)+min<int>(L[4*st],3):min<int>(L[2],3)+min<int>(L[3],3)+min<int>(L[4],3)); sym(min(lv,3),c.base[t][pt][min((m+1)>>1,4)+26+5*min(cls==1?r:cl,2)],4); }
            else { int cx=0; if(p){ int m=min<int>(L[1],3)+min<int>(L[st],3)+min<int>(L[st+1],3)+min<int>(L[2],3)+min<int>(L[2*st],3); cx=min((m+1)>>1,4)+nz[p]; } sym(min(lv,3),c.base[t][pt][cx],4); }
            if(lv>2){ if(!pt) cat=C_YHIGH; int m=min((L[1]+L[st]+(!cls?L[st+1]:cls==1?L[2*st]:L[2])+1)>>1,6); if(p) m+=(cls?(cls==1?r:cl)==0:r<2&&cl<2)?7:14; int br=lv-3; Cdf*bc=c.br[tb][pt][m]; for(int k=0;k<12;k+=3){ int s=min(br-k,3); sym(s,bc,4); if(s<3) break; } }
        }
        for(int i=0;i<eob;i++){ int v=q[sc[i]]; if(!v) continue; if(!pt) cat=C_YSIGN; if(i==0) sym(v<0,c.dc_sign[pt][dcctx],2); else lit(v<0,1); if(abs(v)>14) golomb(abs(v)-15); }
        cul=min(cul,63); if(q[0]<0) cul|=64; else if(q[0]>0) cul+=128; return cul;
    }
    void plane(const Blk&b,int x4,int y4,int nw4,int nh4,int tw,int th,int pl,const int16_t*q,int eob){ // x4,y4: position in 4-sample units of the plane
        uint8_t*A=&aE[pl][x4],*L=&lE[pl][y4&(pl?7:15)]; int mw=pl?miC/2:miC,mh=pl?(miR+1)/2:miR; int nw=min(nw4,mw-x4),nh=min(nh4,mh-y4);
        static const int sg[4]={0,-1,1,0}; int top=0,left=0,dc=0; for(int i=0;i<nw;i++){ top|=A[i]; dc+=sg[A[i]>>6]; } for(int i=0;i<nh;i++){ left|=L[i]; dc+=sg[L[i]>>6]; }
        int sk=pl?7+(top!=0)+(left!=0):0; coefTy=pl&&b.ref==REF_INTRA?0:b.txt; int v=coefs(q,eob,tw,th,pl?1:0,sk,dc>0?2:dc<0?1:0,b);
        memset(A,v,nw4); memset(L,v,min(nh4,(pl?8:16)));
    }

    // ---- motion vector prediction ----
    Gm gm[2]={}; MV gz[2]; bool gOn(int rf)const{ return gm[rf>=5].on!=0; }
    Cand st[10]; int nst; int modeCtx;
    const Mi& at(int r,int col)const{ return mi[(r>>1)*W8+(col>>1)]; }
    void addCand(const Mi&m,const int8_t rf[2],int weight,int&match,int&newc){
        if(m.rf[0]<=0) return;
        auto put=[&](MV a,MV b){ int i=0; for(;i<nst;i++) if(st[i].a==a&&st[i].b==b){ st[i].w+=weight; break; } if(i==nst&&nst<8){ st[i]={a,b,weight}; nst++; } if(m.newmv) newc++; match++; };
        MV z{0,0};
        if(rf[1]<=0){ for(int k=0;k<2;k++) if(m.rf[k]==rf[0]) put(m.glob&&gOn(rf[0])?gz[0]:k?m.b.mv1:m.b.mv0,z); }
        else if(m.rf[0]==rf[0]&&m.rf[1]==rf[1]) put(m.glob&&gOn(rf[0])?gz[0]:m.b.mv0,m.glob&&gOn(rf[1])?gz[1]:m.b.mv1);
    }
    void scanRow(int r,int col,int bw,const int8_t*rf,int ro,int maxRo,int&match,int&newc,int&proc){
        int end=min(min(bw,miC-col),16),co=abs(ro)>1?1:0;
        for(int i=0;i<end;){ const Mi&m=at(r+ro,min(col+co+i,miC-1)); int n=2<<m.b.sw,len=min(bw,n); if(bw>=16) len=max(4,len); else if(abs(ro)>1) len=max(len,2);
            int w=2; if(bw>=2&&bw<=n){ int inc=min(-maxRo+ro+1,2<<m.b.sh); w=max(w,inc); proc=inc-ro-1; } addCand(m,rf,len*w,match,newc); i+=len; }
    }
    void scanCol(int r,int col,int bh,const int8_t*rf,int co,int maxCo,int&match,int&newc,int&proc){
        int end=min(min(bh,miR-r),16),ro=abs(co)>1?1:0;
        for(int i=0;i<end;){ const Mi&m=at(min(r+ro+i,miR-1),col+co); int n=2<<m.b.sh,len=min(bh,n); if(bh>=16) len=max(4,len); else if(abs(co)>1) len=max(len,2);
            int w=2; if(bh>=2&&bh<=n){ int inc=min(-maxCo+co+1,2<<m.b.sw); w=max(w,inc); proc=inc-co-1; } addCand(m,rf,len*w,match,newc); i+=len; }
    }
    static bool hasTR(int r,int col,int bw,int bh){ if(bw>bh&&(r&bh)) return false; if(bw<bh&&!(col&bw)) return true; int bs=max(bw,bh); int mr=r&15,mc=col&15; bool h=!((mr&bs)&&(mc&bs)); while(bs<16){ if(mc&bs){ if((mc&(2*bs))&&(mr&(2*bs))){ h=false; break; } } else break; bs<<=1; } return h; }
    void mvStack(int r,int col,int bw4,int bh4,const int8_t rf[2]){
        nst=0; modeCtx=0; for(int k=0;k<2;k++) gz[k]=rf[k]>0?gmvAt(gm[rf[k]>=5],col*4,r*4,bw4*4,bh4*4):MV{0,0}; int mr=0,mc=0; if(r>0) mr=max(-6,-r); if(col>0) mc=max(-6,-col);
        int rowM=0,colM=0,newc=0,dum=0,pr=0,pc=0;
        if(mr) scanRow(r,col,bw4,rf,-1,mr,rowM,newc,pr);
        if(mc) scanCol(r,col,bh4,rf,-1,mc,colM,newc,pc);
        if(hasTR(r,col,bw4,bh4)&&r>0&&col+bw4<miC) addCand(at(r-1,col+bw4),rf,4,rowM,newc);
        int near_=(rowM>0)+(colM>0); for(int i=0;i<nst;i++) st[i].w+=640;
        if(r>0&&col>0) addCand(at(r-1,col-1),rf,4,rowM,dum);
        for(int k=2;k<=3;k++){ int o=-(k<<1)+1; if(-o<=-mr&&-o>pr) scanRow(r,col,bw4,rf,o,mr,rowM,dum,pr); if(-o<=-mc&&-o>pc) scanCol(r,col,bh4,rf,o,mc,colM,dum,pc); }
        int tot=(rowM>0)+(colM>0);
        if(near_==0){ if(tot>=1) modeCtx|=1; if(tot==1) modeCtx|=1<<4; else if(tot>=2) modeCtx|=2<<4; }
        else if(near_==1){ modeCtx|=newc>0?2:3; if(tot==1) modeCtx|=3<<4; else modeCtx|=4<<4; }
        else { modeCtx|=newc>=1?4:5; modeCtx|=5<<4; }
        for(int len=nst;len>0;){ int nl=0; for(int i=1;i<len;i++) if(st[i-1].w<st[i].w){ std::swap(st[i-1],st[i]); nl=i; } len=nl; }
        MV z{0,0};
        if(nst<2){
            int ms=min(min(min(16,bw4),miC-col),min(min(16,bh4),miR-r));
            if(rf[1]>0){
                MV id[2][2],df[2][2]; int ni[2]={0,0},nd[2]={0,0};
                auto go=[&](const Mi&m){ for(int k=0;k<2;k++){ int cr=m.rf[k]; MV v=k?m.b.mv1:m.b.mv0; for(int q=0;q<2;q++){ if(cr==rf[q]&&ni[q]<2) id[q][ni[q]++]=v; else if(cr>0&&nd[q]<2) df[q][nd[q]++]=bias[cr]!=bias[rf[q]]?MV{(int16_t)-v.x,(int16_t)-v.y}:v; } } };
                if(mr) for(int i=0;i<ms;){ const Mi&m=at(r-1,col+i); go(m); i+=2<<m.b.sw; }
                if(mc) for(int i=0;i<ms;){ const Mi&m=at(r+i,col-1); go(m); i+=2<<m.b.sh; }
                MV cl[2][2]; for(int q=0;q<2;q++){ int k=0; for(int i=0;i<ni[q]&&k<2;i++) cl[k++][q]=id[q][i]; for(int i=0;i<nd[q]&&k<2;i++) cl[k++][q]=df[q][i]; for(;k<2;) cl[k++][q]=gz[q]; }
                if(nst){ if(cl[0][0]==st[0].a&&cl[0][1]==st[0].b) st[1]={cl[1][0],cl[1][1],2}; else st[1]={cl[0][0],cl[0][1],2}; nst=2; }
                else { st[0]={cl[0][0],cl[0][1],2}; st[1]={cl[1][0],cl[1][1],2}; nst=2; }
            } else {
                auto go=[&](const Mi&m){ for(int k=0;k<2;k++) if(m.rf[k]>0){ MV v=k?m.b.mv1:m.b.mv0; if(bias[m.rf[k]]!=bias[rf[0]]) v=MV{(int16_t)-v.x,(int16_t)-v.y}; int i=0; for(;i<nst;i++) if(st[i].a==v) break; if(i==nst){ st[i]={v,z,2}; nst++; } } };
                if(mr) for(int i=0;i<ms&&nst<2;){ const Mi&m=at(r-1,col+i); go(m); i+=2<<m.b.sw; }
                if(mc) for(int i=0;i<ms&&nst<2;){ const Mi&m=at(r+i,col-1); go(m); i+=2<<m.b.sh; }
            }
        }
        for(int i=nst;i<4;i++) st[i]={gz[0],gz[1],0};
        int bw=bw4*4,bh=bh4*4, l=-(col*4)*8-bw*8-128, R=(miC-bw4-col)*32+bw*8+128, t=-(r*4)*8-bh*8-128, B=(miR-bh4-r)*32+bh*8+128;
        auto cl=[&](MV&v){ v.x=(int16_t)min(max((int)v.x,l),R); v.y=(int16_t)min(max((int)v.y,t),B); };
        for(int i=0;i<nst;i++){ cl(st[i].a); if(rf[1]>0) cl(st[i].b); }
    }
    int drlCtx(int i){ return st[i].w>=640?(st[i+1].w>=640?0:1):(st[i+1].w<640?2:0); }
    static int mvCompBits(int d){ if(!d) return 0; int m=abs(d)-1,cl=m<16?0:msb(m>>3); return 4+2*cl; }
    static int mvBits(MV v,MV p){ return 1+mvCompBits(v.y-p.y)+mvCompBits(v.x-p.x); }
    // Everything that signals motion is written through a functor, so that the same code can also add up what the symbols would cost.
    template<class S> void mvComp(int d,NmvComp&m,S&&sy){
        int s=d<0,mag=abs(d)-1,cl=mag<16?0:msb(mag>>3); int off=mag-(cl?(2<<(cl+2)):0); // class base = CLASS0_SIZE<<(c+2)
        sy(s,m.sign,2); sy(cl,m.classes,11); int in=off>>3,fr=off>>1&3;
        if(!cl) sy(in,m.class0,2); else for(int i=0;i<cl;i++) sy(in>>i&1,m.bits[i],2);
        sy(fr,cl?m.fp:m.class0_fp[in],4);
    }
    template<class S> void writeMv(MV v,MV p,S&&sy){ int oc=cat; cat=C_MV; int dy=v.y-p.y,dx=v.x-p.x; sy((dy?2:0)|(dx?1:0),c.mv.joints,4); if(dy) mvComp(dy,c.mv.c[0],sy); if(dx) mvComp(dx,c.mv.c[1],sy); cat=oc; }
    template<class S> void drlNew(int idx,S&&sy){ for(int i=0;i<2;i++) if(nst>i+1){ sy(idx!=i,c.drl[drlCtx(i)],2); if(idx==i) break; } }
    template<class S> void drlNear(int idx,S&&sy){ for(int i=1;i<3;i++) if(nst>i+1){ sy(idx!=i,c.drl[drlCtx(i)],2); if(idx==i) break; } }
    template<class S> void motion1(int mode,int idx,MV v,S&&sy){ // 0 nearest, 1 near, 2 global, 3 new
        sy(mode!=3,c.newmv[modeCtx&7],2); if(mode!=3){ sy(mode!=2,c.zeromv[0],2); if(mode!=2) sy(mode!=0,c.refmv[modeCtx>>4&15],2); }
        if(mode==3){ drlNew(idx,sy); writeMv(v,st[idx].a,sy); } if(mode==1) drlNear(idx,sy); }
    template<class S> void motion2(int mode,int idx,int cx,MV a,MV d,S&&sy){ // 0 NEAREST_NEAREST 1 NEAR_NEAR 2 NEAREST_NEW 3 NEW_NEAREST 4 NEAR_NEW 5 NEW_NEAR 6 GLOBAL 7 NEW_NEW
        sy(mode,c.cmode[cx],8); if(mode==7) drlNew(idx,sy); if(mode==1||mode==4||mode==5) drlNear(idx,sy);
        if(mode==7||mode==3||mode==5) writeMv(a,st[idx].a,sy); if(mode==7||mode==2||mode==4) writeMv(d,st[idx].b,sy); }
    struct Cost { float t=0; void operator()(int s,const Cdf*d,int N){ t+=g_l2.t[(s?d[s-1]:32768)-(s<N-1?d[s]:0)]; } };

    static int cmp3(int a,int b){ return a==b?1:a<b?0:2; }
    void interInfo(Mi&m,int r,int col,int bw4,int bh4){
        cat=C_REF; const Blk&b=m.b; const Mi*A=r?&at(r-1,col):0,*L=col?&at(r,col-1):0; int rc[8]={0};
        for(const Mi*q:{A,L}) if(q&&q->rf[0]>0){ rc[q->rf[0]]++; if(q->rf[1]>0) rc[q->rf[1]]++; }
        auto bwd=[](const Mi*q){ return q->rf[0]>=5; };
        if(compound){ int cx; if(A&&L){ bool a2=A->rf[1]>0,l2=L->rf[1]>0; if(!a2&&!l2) cx=bwd(A)^bwd(L); else if(!a2) cx=2+(bwd(A)||A->rf[0]<=0); else if(!l2) cx=2+(bwd(L)||L->rf[0]<=0); else cx=4; }
            else if(A||L){ const Mi*q=A?A:L; cx=q->rf[1]>0?3:bwd(q); } else cx=1; sym(m.rf[1]>0,c.comp_inter[cx],2); }
        int fwd=rc[1]+rc[2]+rc[3]+rc[4],bw=rc[5]+rc[6]+rc[7];
        int cLL=cmp3(rc[1]+rc[2],rc[3]+rc[4]),cL=cmp3(rc[1],rc[2]),cB=cmp3(rc[5]+rc[6],rc[7]),cA=cmp3(rc[5],rc[6]);
        if(m.rf[1]>0){ // LAST + BWDREF, bidirectional type
            int cx; { // comp_ref_type context
                auto uni=[](const Mi*q){ return false; }; 
                if(A&&L){ bool ai=A->rf[0]<=0,li=L->rf[0]<=0; if(ai&&li) cx=2; else if(ai||li){ const Mi*q=ai?L:A; cx=q->rf[1]>0?1+2*uni(q):2; }
                    else { bool as=A->rf[1]<=0,ls=L->rf[1]<=0; int f0=A->rf[0],g0=L->rf[0];
                        if(as&&ls) cx=1+2*!((f0>=5)^(g0>=5)); else if(as||ls){ int us=as?uni(L):uni(A); if(!us) cx=1; else cx=3+!((f0>=5)^(g0>=5)); }
                        else cx=0+ (uni(A)||uni(L)?2:0); } }
                else if(A||L){ const Mi*q=A?A:L; cx=q->rf[0]<=0?2:q->rf[1]>0?4*uni(q):2; } else cx=2; }
            sym(1,c.comp_type[cx],2); sym(0,c.cref[cLL][0],2); sym(0,c.cref[cL][1],2); sym(0,c.cbwd[cB][0],2); sym(0,c.cbwd[cA][1],2);
        } else { int b0=m.rf[0]>=5; sym(b0,c.sref[cmp3(fwd,bw)][0],2); if(b0){ sym(0,c.sref[cB][1],2); sym(0,c.sref[cA][5],2); } else { sym(0,c.sref[cLL][2],2); sym(0,c.sref[cL][3],2); } }
        mvStack(r,col,bw4,bh4,m.rf); cat=C_MODE;
        if(m.rf[1]<=0){
            MV v=b.ref==REF_L1?b.mv1:b.mv0; m.b.mv0=v; m.b.mv1=MV{0,0};
            int mode=-1,idx=0; float best=1e30f; auto tryM=[&](int md,int i){ Cost k; motion1(md,i,v,k); if(k.t<best){ best=k.t; mode=md; idx=i; } };
            if(b.ymode==1) mode=2; else { if(v==st[0].a) tryM(0,0); for(int i=1;i<max(2,min(nst,4));i++) if(v==st[i].a) tryM(1,i); if(v==MV{0,0}&&!gOn(m.rf[0])) tryM(2,0); for(int i=0;i<max(1,min(nst,3));i++) tryM(3,i); }
            motion1(mode,idx,v,[&](int s,Cdf*d,int N){ sym(s,d,N); }); m.newmv=mode==3; m.glob=mode==2;
        } else {
            static const uint8_t mp[3][5]={{0,1,1,1,1},{1,2,3,4,4},{4,4,5,6,7}}; int cx=mp[(modeCtx>>4&15)>>1][min(modeCtx&7,4)]; MV a=b.mv0,d=b.mv1;
            int mode=-1,idx=0; float best=1e30f; auto tryM=[&](int md,int i){ Cost k; motion2(md,i,cx,a,d,k); if(k.t<best){ best=k.t; mode=md; idx=i; } };
            if(b.ymode==1) mode=6; else { if(a==st[0].a&&d==st[0].b) tryM(0,0); for(int i=1;i<max(2,min(nst,4));i++){ const bool x=a==st[i].a,y=d==st[i].b; if(x&&y) tryM(1,i); if(x) tryM(4,i); if(y) tryM(5,i); }
                if(a==MV{0,0}&&d==MV{0,0}&&!gm[0].on&&!gm[1].on) tryM(6,0); if(a==st[0].a) tryM(2,0); if(d==st[0].b) tryM(3,0); for(int i=0;i<max(1,min(nst,3));i++) tryM(7,i); }
            m.glob=mode==6; motion2(mode,idx,cx,a,d,[&](int s,Cdf*q,int N){ sym(s,q,N); });
            m.newmv=mode==7||mode==2||mode==3||mode==4||mode==5;
        }
    }
    double tot(){ double t=0; if(bl) for(double x:bl->bits) t+=x; return t; }
    void block(int r,int col,int sw,int sh){ // r,col in mi units; sw,sh: log2 size in 8-pixel units
        double b0=tot(); cat=C_SKIP;
        const int s=sw,bw4=2<<sw,bh4=2<<sh,nw8=1<<sw,nh8=1<<sh,si=sw==sh?sw:4+2*(max(sw,sh)-1)+(sw<sh); int y8=r>>1,x8=col>>1; const Blk&b=blk[y8*W8+x8]; Mi m; m.b=b; m.newmv=0; m.glob=0; m.pmode=b.ref==REF_INTRA?b.ymode:0;
        m.rf[0]=b.ref==REF_INTRA?0:b.ref==REF_L1?5:1; m.rf[1]=b.ref==REF_BI?5:-1;
        const Mi*A=r?&at(r-1,col):0,*L=col?&at(r,col-1):0; int skip=!(b.eob[0]|b.eob[1]|b.eob[2]); m.b.skip=(uint8_t)skip;
        m.skm=0; if(skipMode){ if(skip&&b.ref==REF_BI&&b.ymode!=1){ mvStack(r,col,bw4,bh4,m.rf); m.skm=b.mv0==st[0].a&&b.mv1==st[0].b; nSkm+=m.skm; } sym(m.skm,c.skm[(A?A->skm:0)+(L?L->skm:0)],2); }
        if(!m.skm) sym(skip,c.skip[(A?A->b.skip:0)+(L?L->b.skip:0)],2);
        if(needCd&&!skip){ needCd=false; cat=C_HDR; lit(cdIdx[(r>>4)*sbW+(col>>4)],cdBits); } // CDEF strength, with the first block of the superblock that is not empty
        if(needDq){ needDq=false; if(!(sw==3&&sh==3&&skip)){ cat=C_HDR; int d=((int)sbQ[(r>>4)*sbW+(col>>4)]-curQ)/4,a=abs(d); sym(min(a,3),c.dq,4); if(a>2){ int v=a-1,n=msb(v); lit(n-1,3); lit(v-(1<<n),n); } if(a) lit(d<0,1); curQ+=d*4; } }
        bool intra=b.ref==REF_INTRA; cat=C_REF;
        if(!key&&!m.skm){ int cx; if(A&&L){ int a=A->rf[0]<=0,l=L->rf[0]<=0; cx=a&&l?3:a||l; } else if(A||L) cx=2*((A?A:L)->rf[0]<=0); else cx=0; sym(!intra,c.is_inter[cx],2); }
        if(intra){
            static const uint8_t mc[13]={0,1,2,3,4,4,4,4,3,0,1,2,0};
            cat=C_IMODE; if(key) sym(b.ymode,c.kf_y[A?mc[A->pmode]:0][L?mc[L->pmode]:0],13); else sym(b.ymode,c.y_mode[min(min(sw,sh)+1,3)],13);
            if(b.ymode&&b.ymode<9) sym(3+b.ang,c.angle[b.ymode-1],7);
            cat=C_UVMODE; int cfl=max(sw,sh)<=2; sym(b.uvmode,c.uv_mode[cfl][b.ymode],13+cfl);
            if(b.uvmode==13){ int au=b.cflU,av=b.cflV; auto sg=[](int a){ return a==0?0:a<0?1:2; }; int js=sg(au)*3+sg(av)-1; sym(js,c.cfl_sign,8);
                if(au) sym(abs(au)-1,c.cfl_alpha[sg(au)*3+sg(av)-3],16); if(av) sym(abs(av)-1,c.cfl_alpha[sg(av)*3+sg(au)-3],16); }
            if(b.uvmode&&b.uvmode<9) sym(3+(b.uvmode==b.ymode?b.ang:0),c.angle[b.uvmode-1],7);
            m.b.mv0=m.b.mv1=MV{0,0};
        } else if(!m.skm) interInfo(m,r,col,bw4,bh4);
        for(int y=y8;y<min(y8+nh8,H8);y++) for(int x=x8;x<min(x8+nw8,W8);x++) mi[y*W8+x]=m;
        double b1=tot(); int sb=(r>>4)*sbW+(col>>4),z=0,mx=max(nw8,nh8),xo=x8&~(mx-1),yo=y8&~(mx-1); for(int i=0;i<3;i++) z|=((xo>>i&1)<<(2*i))|((yo>>i&1)<<(2*i+1)); if(xo!=x8||yo!=y8) z+=mx*mx/2;
        if(skip){ memset(&aE[0][col],0,bw4); memset(&lE[0][r&15],0,bh4); for(int p=1;p<3;p++){ memset(&aE[p][col>>1],0,bw4/2); memset(&lE[p][(r>>1)&7],0,bh4/2); } }
        else { plane(b,col,r,bw4,bh4,sw+1,sh+1,0,coef+(size_t)sb*4096+z*64,b.eob[0]); plane(b,col>>1,r>>1,bw4/2,bh4/2,sw,sh,1,coef+offU+(size_t)sb*1024+z*16,b.eob[1]); plane(b,col>>1,r>>1,bw4/2,bh4/2,sw,sh,2,coef+offV+(size_t)sb*1024+z*16,b.eob[2]); }
        if(bl){ double b2=tot(); bl->side[si]+=b1-b0; bl->coef[si]+=b2-b1; bl->n[si][b.ref]++; bl->ns[si]+=skip; }
        static const uint8_t pc[4]={30,28,24,16}; memset(&aP[x8],pc[sw],nw8); memset(&lP[y8&7],pc[sh],nh8);
    }
    static int pe(const Cdf*c,int i){ return (i?c[i-1]:32768)-c[i]; }
    void part(int r,int col,int s){
        if(r>=miR||col>=miC) return; int h=1<<s; bool hr=r+h<miR,hc=col+h<miC; int x8=col>>1,y8=r>>1; const Blk&b=blk[y8*W8+x8]; int split= s>0 && (!hr||!hc||max(b.sw,b.sh)<s);
        int bsl=s,a=aP[x8]>>bsl&1,l=lP[y8&7]>>bsl&1; Cdf*cd=c.part[bsl*4+l*2+a];
        cat=C_PART; if(hr&&hc) sym(split?3:b.sw>b.sh?1:b.sw<b.sh?2:0,cd,s?10:4);
        else if(hc||hr){ Cdf t[3]; int o=32768; if(hc){ for(int i:{2,3,4,6,7,9}) o-=pe(cd,i); } else { for(int i:{1,3,4,5,6,8}) o-=pe(cd,i); } t[0]=(Cdf)(32768-o); t[1]=0; t[2]=0; e.cdf(1,t,2); }
        if(split){ part(r,col,s-1); part(r,col+h,s-1); part(r+h,col,s-1); part(r+h,col+h,s-1); } else if(b.sw>b.sh){ block(r,col,s,s-1); block(r+h,col,s,s-1); } else if(b.sw<b.sh){ block(r,col,s-1,s); block(r,col+h,s-1,s); } else block(r,col,s,s);
    }
    const LrUnit*lru=0; int lrT[3]={},lrSh=0,lrR[3],lrC[3]; int8_t lrRef[3][2][3];
    void subexp(int v,int lo,int hi,int k,int ref){ // value in [lo,hi], coded relative to ref
        int n=hi-lo+1,r=ref-lo; v-=lo; auto rec=[](int r,int v){ return v>2*r?v:v>=r?(v-r)<<1:((r-v)<<1)-1; }; int x=2*r<=n?rec(r,v):rec(n-1-r,n-1-v);
        for(int i=0,mk=0;;i++){ int b=i?k+i-1:k,a=1<<b; if(n<=mk+3*a){ int q=n-mk,w=msb(q)+1,m=(1<<w)-q,y=x-mk; if(y<m) lit(y,w-1); else { int z=y+m; lit(z>>1,w-1); lit(z&1,1); } return; } if(x>=mk+a){ lit(1,1); mk+=a; } else { lit(0,1); lit(x-mk,b); return; } } }
    void lrUnits(int r,int col){ static const int mn[3]={-5,-23,-17},mx[3]={10,8,46},kk[3]={1,2,3}; for(int p=0;p<3;p++) if(lrT[p]){ const int z=(p?5:4)+lrSh; if((r|col)&((1<<z)-1)) continue; int j=r>>z,i=col>>z; if(j>=lrR[p]||i>=lrC[p]) continue;
            const LrUnit&u=lru[(p*(miR/16+(miR%16>0)+1)+j)*sbW+i]; sym(u.on,c.wr[0],2); if(u.on) for(int d=0;d<2;d++){ const signed char*f=d?u.h:u.v; for(int q=p?1:0;q<3;q++){ subexp(f[q],mn[q],mx[q],kk[q],lrRef[p][d][q]); lrRef[p][d][q]=f[q]; } } } }
    void encode(std::vector<uint8_t>&out){
        for(int p=0;p<3;p++) for(int d=0;d<2;d++){ lrRef[p][d][0]=3; lrRef[p][d][1]=-7; lrRef[p][d][2]=15; }
        mi.assign((size_t)W8*H8,Mi{}); aP.assign(W8+8,0); for(int p=0;p<3;p++) aE[p].assign(2*W8+32,0); e.init();
        for(int r=0;r<miR;r+=16){ memset(lP,0,sizeof lP); memset(lE,0,sizeof lE); for(int col=0;col<miC;col+=16){ needDq=dq; needCd=cdBits>0; if(lru) lrUnits(r,col); part(r,col,3); } }
        e.done(out); resetCounters(c);
    }
};
