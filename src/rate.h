#pragma once
// One-pass average bitrate control. Model: bits = C[level] * step^-A (measured over 8 clips: A is 0.9-1.3).
// Optional peak limit (R, B): a decoder buffer of B bits that refills at R bits per frame must never run empty; works with or without a target bitrate.
// One base quantiser step per group of pictures; sizes are learned with a fixed delay, so results do not depend on timing.
#include <deque>
#include <math.h>
static const double NEWM=2.5; // safety margin for frame types of a new scene, whose size is not known yet (peak limit only)
struct Rate {
    static constexpr double A=1.05; double T=0,px=0,fps=0; // T: target bits per frame
    double D[6],C[6]; bool has[6]={}; double R=0,B=0,ek=0; /* ek: bits above the steady rate after the last frame whose size is known */ double scale=1,spent=0,last=0; long planned=0; int scene=0,fresh=0;
    struct Grp{ int id; int rem[6]; double prd[6]; }; std::deque<Grp> gs; struct Pend{ int idx,lv,scene; double qb,prd,hi; }; /* hi: with a safety margin, for the peak limit */ std::deque<Pend> pend;
    void init(double bps,double fps_,double pixels){ fps=fps_; T=bps/fps; px=pixels; static const double typ[6]={.8,.5,.2,.12,.07,.03}; for(int i=0;i<6;i++) D[i]=typ[i]*px*pow(305.,A); } // typical bits per pixel at step 305
    void peak(double bps,double buf){ R=bps/fps; B=buf; }
    double excess()const{ double e=ek; for(auto&p:pend) e=fmax(0.,e+p.hi-R); return e; }
    // last check before a frame is coded: raises the step when this frame alone would overrun the buffer
    double guard(int l,double q)const{ if(R<=0) return q; const double room=fmax(.85*B-excess()+R,.1*R),p=pred(l,q)*(has[l]?1.1:NEWM); return p>room?fmin(1800.,q*fmin(4.,pow(p/room,1/A))):q; }
    double c(int l)const{ return has[l]?C[l]:D[l]*scale; }
    double pred(int l,double q)const{ return c(l)*pow(q,-A); }
    static void counts(int k,int*n){ for(int i=0;i<6;i++) n[i]=0; n[1]=1; int r=k-1; for(int l=2,w=1;l<5;l++,w*=2){ int a=r<w?r:w; if(k<16&&a>(r+1)/2) a=(r+1)/2; n[l]=a; r-=a; } n[5]=r; }
    // opens a group of k frames (key: a single key frame, sized together with a typical group after it); returns its base step
    double open(int id,int k,bool key,bool cut,double base){ if(cut){ scene++; for(bool&h:has) h=false; fresh=0; }
        while(gs.size()>2) gs.pop_front(); double e=spent; for(auto&p:pend) e+=p.prd; for(auto&g:gs) for(int i=0;i<6;i++) e+=g.rem[i]*g.prd[i];
        int n[6],m[6]; counts(key?16:k,m); for(int i=0;i<6;i++) n[i]=key?0:m[i]; if(key){ m[0]=1; n[0]=1; } const int km=key?17:k; double b=km*T,err=(T*planned-e)*km/64; b+=fmax(-0.6*b,fmin(1.5*b,err)); // recover over about 4 groups
        double s=0; for(int i=0;i<6;i++) s+=m[i]*c(i); double q=base; if(T>0){ q=pow(s/b,1/A); if(last>0&&fresh>=3) q=fmax(last/1.5,fmin(last*1.5,q)); q=fmax(8.,fmin(1800.,q)); }
        if(R>0){ double x=excess(); for(auto&g:gs){ double r=0; for(int i=0;i<6;i++) r+=g.rem[i]*(g.prd[i]-R); x=fmax(0.,x+r); } const double most=fmax(km*R+.5*B-x,.2*km*R); q=fmax(q,fmin(1800.,pow(s*(has[1]?1.05:NEWM)/most,1/A))); } /* leave half the buffer for surprises */ last=q; fresh++; planned+=key?1:k;
        Grp g; g.id=id; for(int i=0;i<6;i++){ g.rem[i]=n[i]; g.prd[i]=pred(i,q); } gs.push_back(g); return q; }
    void decided(int idx,int id,int lv,double qb){ double p=pred(lv,qb); for(auto&g:gs) if(g.id==id&&g.rem[lv]>0) g.rem[lv]--; pend.push_back({idx,lv,scene,qb,p,p*(has[lv]?1.1:NEWM)}); }
    // call with the size of pend.front()
    void known(double bits){ Pend p=pend.front(); pend.pop_front(); spent+=bits; if(R>0) ek=fmax(0.,ek+bits-R); if(p.scene!=scene) return; double x=bits*pow(p.qb,A),w=p.lv<3?.5:p.lv==3?.4:.25; C[p.lv]=has[p.lv]?C[p.lv]*(1-w)+x*w:x; has[p.lv]=true;
        double s=0; int n=0; for(int i=0;i<6;i++) if(has[i]){ s+=log(C[i]/D[i]); n++; } scale=exp(s/n); }
};
