#pragma once
// structures shared by host and device
struct MV { short x,y;
#ifndef __CUDACC_RTC__
 bool operator==(const MV&o)const{return x==o.x&&y==o.y;}
#endif
};
enum { REF_L0=0, REF_L1=1, REF_BI=2, REF_INTRA=3 };
struct Blk { MV mv0,mv1; unsigned short eob[3]; unsigned char sw,sh,ref; unsigned char ymode,uvmode; signed char cflU,cflV; unsigned char skip,txt; signed char ang; }; // sw,sh: log2 of width,height in 8-pixel units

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
    float skip[5][2];
    float eob[7][2][12]; // by log2(coefficients)-4
    float beob[5][2][4][3], base[5][2][42][4], br[4][2][21][13];
    float txP[3][16],txI[3][13][16]; float part[4][4],ymode[4][13],angle[8][7],uvdc[4][13],intra,inter; // luma transform type: [tx size][type], [tx size][intra mode][type]
};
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
    Arr<PX*,MAXREF> refH; Arr<Arr<PX*,2>,MAXREF> refC; /* exact full-pel reference */ Arr<unsigned char*,MAXREF> refY; Arr<unsigned char*,MAXREF> r4; Arr<unsigned char*,MAXREF> r8; // refY: origin of full-pel plane; quarter-pel planes follow at planeSz
    Arr<MV*,MAXREF> hme; Arr<MV*,MAXREF> mvA; Arr<MV*,MAXREF> mvB;
    Arr<int,4> fofs;
    Arr<float*,4> cost; Arr<Blk*,4> dec; float *costR; Blk *decR; int rect; /* rect arrays: 84 entries per superblock */ Blk *blk; short *coef; unsigned int *list;
    Rates *rates; SQ *sq; Arr<const unsigned char*,2> szm; /* block sizes used by each reference per superblock (bit n: 8<<n), 0 = ignore */ int trunc; int txs; int zf; int itx; int isub; int stamp; int ir; int skm; int hpel; int nohalf; int norec; Arr<int,2> hrx; Arr<int,2> hry; int *done; /* done: frame stamp per 8x8 once an intra block is reconstructed; done[-1]: wait failures */ float gk,gt,gt64,g8,lrb,planb; Arr<float*,4> pc; unsigned char*pm; int plan; /* leaf frames: estimated cost per block size, sizes chosen per superblock (bit mask), 1 = the partition is chosen from pc */ int *act; /* speed controls; act: superblocks worth searching below 32x32 */ float clam;
    Arr<int,4> lf; int cdefY; int cdefUV; int cdefDamp;
    Arr<PX*,3> out; Arr<PX*,3> fin; unsigned char *out8; // out: after CDEF, fin: after loop restoration

};
