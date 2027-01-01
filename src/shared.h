#pragma once
// structures shared by host and device
struct alignas(4) MV { short x,y;
#ifndef __CUDACC_RTC__
 bool operator==(const MV&o)const{return x==o.x&&y==o.y;}
#endif
};
enum { REF_L0=0, REF_L1=1, REF_BI=2, REF_INTRA=3 };
struct alignas(8) Blk { /* the alignment lets the compiler load it in three pieces instead of a dozen */ MV mv0,mv1; unsigned short eob[3]; unsigned char sw,sh,ref; unsigned char ymode,uvmode; signed char cflU,cflV; unsigned char skip,txt; signed char ang; }; // sw,sh: log2 of width,height in 8-pixel units

// PX: sample type of the exact (bitstream) picture path, 8 or 10 bit. Motion search and block decisions always work on 8-bit luma.
#if defined(__CUDACC_RTC__)&&BD>8
typedef unsigned short PX;
#else
typedef unsigned char PX;
#endif
#define PAD 160
#define MAXREF 2
struct LrUnit { signed char v[3],h[3]; unsigned char on,pad; }; // Wiener filter of one 64x64 area: outer to inner tap, vertical and horizontal
struct Rates { // bits
    float skip[5][2],skipC[5][2]; /* luma, chroma */
    float eob[7][2][12],eob1[5][2][12]; // by log2(coefficients)-4; eob1: one-directional transforms
    float beob[5][2][4][3], base[5][2][42][4], br[4][2][21][13];
    float txP[3][16],txI[3][13][16]; float part[4][4],ymode[4][13],angle[8][7],uvdc[4][13],uv[2][13][14],intra,inter; /* uv: colour mode by luma mode, without and with prediction from luma allowed */ // luma transform type: [tx size][type], [tx size][intra mode][type]
};
struct Gm { int on,m[6]; short al,be,ga,de; int pad; }; // global motion of one reference, bitstream units
struct Flt { int lf[4],cy,cu,lfl,nb; unsigned char sy[8],su[8]; }; /* nb: with a strength per superblock, log2 of how many there are to choose from (sy, su); the choices follow 192 bytes after the start */ // in-loop filter strengths of one frame, chosen on the GPU
struct SQ { float qdc,qac,lam,lamSad; int idc,iac; }; // quantiser of one superblock
#ifdef __CUDACC_RTC__
// Small array whose element is picked by comparison. A variable index into an array of the parameter structure would make every thread copy the whole structure (about 800 bytes) to stack memory.
template<class T,int N> struct Arr { T v[N]; __device__ __forceinline__ T operator[](int i) const { static_assert(N<=4,""); if(N>3&&i==3) return v[N>3?3:0]; if(N>2&&i==2) return v[N>2?2:0]; if(N>1&&i==1) return v[N>1?1:0]; return v[0]; } };
#else
template<class T,int N> struct Arr { T v[N]; operator T*(){ return v; } operator T const*() const { return v; } };
#endif
struct FP {
    int W,H,WA,HA,W8,H8,sbW,sbH; // true size, 64-aligned size, 8x8 grid, SB grid
    int SY,SC,S4,S8,planeSz,nref,intraOnly,intraOn,rounds;
    float qdc,qac,lam,lamSad; int idc,iac;
    unsigned char *src8;         // 8-bit luma for search and decisions, stride WA
    Arr<PX*,3> src;                  // stride WA, WA/2
    unsigned char *s4,*s8;
    Arr<PX*,3> rec;       // working recon
    Arr<PX*,MAXREF> refH; Arr<Arr<PX*,2>,MAXREF> refC; /* exact full-pel reference */ Arr<unsigned char*,MAXREF> refY; Arr<unsigned char*,MAXREF> refT; /* tiled sub-pixel planes, see tof() */ Arr<unsigned char*,MAXREF> r4; Arr<unsigned char*,MAXREF> r8; // refY: origin of the full-pel plane in rows
    Arr<MV*,MAXREF> hme; Arr<MV*,MAXREF> mvA; Arr<MV*,MAXREF> mvB;
    Arr<int,4> fofs;
    Arr<float*,4> cost; Arr<Blk*,4> dec; float *costR; Blk *decR; float rdx; /* decide(): price another candidate only if its estimate is below this multiple of the best one somewhere in the superblock, 0 = always */ int lrk; float lra; /* large restoration units: statistics from every second tile; strength, 1 = least error */ float *ic; int *ib; int iw; /* best intra block of each place and size, price and mode: 1 decide() stores them, 2 it starts from them and tries only motion (second look) */ unsigned short *ce; /* Hadamard cost of each 8x8 cell with the vector of its square: [size][reference][cell], written by decide() for decideR(), 0 = not wanted */ int rect; /* rect arrays: 84 entries per superblock */ Blk *blk; short *coef; unsigned int *list;
    Rates *rates; SQ *sq; Arr<const unsigned char*,2> szm; /* block sizes used by each reference per superblock (bit n: 8<<n), 0 = ignore */ int fx; float rlz,rlg,rli,rle,mi,ps,pr,m0,m1,m2,m3; float ma,mb,mc,md; float gb,ikb,pa,pb,pc0; float tv[16]; /* spare values for experiments, may differ per level */ int wv; int ph; int pkt; int rdp; /* preset slow: rank transform types with the tail cut, passes over the coefficients */ int trunc; int tx1; /* also the transforms that work along one direction */ int txs; int zf; int itx; int isub; int stamp; int ir; int skm; int hpel; int nohalf; int norec; Arr<int,2> hrx; Arr<int,2> hry; int *done; /* done: frame stamp per 8x8 once an intra block is reconstructed; done[-1]: wait failures */ float gk,gt,gt64,g8,lrb,planb; Arr<float*,4> pc; unsigned char*pm; int plan; /* leaf frames: estimated cost per block size, sizes chosen per superblock (bit mask), 1 = the partition is chosen from pc */ int *act; /* speed controls; act: superblocks worth searching below 32x32 */ float clam; int q64; int tfq; /* only half-pel planes are there */ int shp,mest; int txk; /* transform types priced besides DCT, 0 = all */ int est; /* rank candidates by estimated cost instead of transformed differences */ int tfsh; int uvs; /* colour modes tried besides DC and from luma: 1 the luma mode, 2 smooth and Paeth, 4 vertical and horizontal, 8 compare DC and from luma too */ float uvl; int irc; /* key frames: intra rectangles are offered */ /* noise filter interpolation */
    Gm *gm; float gmi,gmb,pkb; int gmz; /* offer the shared vector (none, without a model) on every frame */ Arr<PX*,2> wP; Arr<short*,2> wC; Arr<unsigned char*,2> w8; /* global motion: models (0 = off), share of blocks that must agree, least bend in pixels; references seen through the model: exact, before final rounding, 8-bit luma */ Flt *flt; int pick; /* strengths come from flt; measured on one of so many superblocks per row */ Arr<int,4> lf; int cdefY; int cdefUV; int cdSb; /* CDEF strength per superblock, from flt */ int cdefDamp;
    Arr<PX*,3> out; Arr<PX*,3> fin; unsigned char *out8; // out: after CDEF, fin: after loop restoration

};
