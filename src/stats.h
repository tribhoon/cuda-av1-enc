// Per-step statistics: GPU stage times (event timers, no pipeline stalls), host waits, exact bits per syntax element, machine state.
#pragma once
#include <math.h>
#include <stdio.h>
#include <string>
#include <vector>
#include <map>
#include <thread>
#include <atomic>
#include <algorithm>

enum Cat { C_HDR,C_PART,C_SKIP,C_REF,C_MODE,C_MV,C_IMODE,C_UVMODE,C_TXT,C_YEOB,C_YBASE,C_YHIGH,C_YSIGN,C_CEOB,C_CCOEF,NCAT };
static const char*const CATN[NCAT]={"headers","partition","skip flag","ref choice","inter mode","mv diff","intra mode","chroma mode","tx type","luma eob","luma base","luma high","luma sign","chroma eob","chroma coef"};
struct BitLog { double bits[NCAT]={}; double side[10]={},coef[10]={}; int n[10][4]={}, ns[10]={}; double ms=0,wait=0; }; // side/coef by block shape (4 square, 6 rectangular); n[size][ref kind]; ns = skipped blocks
struct L2Tab { float t[32769]; L2Tab(){ t[0]=15; for(int i=1;i<=32768;i++) t[i]=15.f-log2f((float)i); } };
static const L2Tab g_l2;

struct FrameRec { int poc,level,q; size_t bytes=0; BitLog b; std::map<std::string,double> host; };

// Samples what else the machine is doing, because a game stream or power-plan change silently ruins fps figures.
struct Machine {
    std::thread th; std::atomic<bool> stop{false}; std::vector<double> clk,mem,util,enc,temp,pow_,cpuOther,cpuSelf,cpuPerf; unsigned maxClk=0; unsigned long long thr=0; std::string plan,overlay; bool ac=true; int othEnc=0;
    typedef int (*F)(...);
    static double ft(const FILETIME&f){ return ((unsigned long long)f.dwHighDateTime<<32|f.dwLowDateTime)*1e-7; }
    static std::string guidName(const GUID&g){ char s[64]; sprintf(s,"%08lx-%04x-%04x",g.Data1,g.Data2,g.Data3); return s; }
    void power(){
        HMODULE p=LoadLibraryA("powrprof.dll"); if(!p) return; GUID*g=0; auto ga=(DWORD(WINAPI*)(HKEY,GUID**))GetProcAddress(p,"PowerGetActiveScheme"); auto fn=(DWORD(WINAPI*)(HKEY,const GUID*,const GUID*,const GUID*,UCHAR*,DWORD*))GetProcAddress(p,"PowerReadFriendlyName"); auto ov=(DWORD(WINAPI*)(GUID*))GetProcAddress(p,"PowerGetEffectiveOverlayScheme");
        if(ga&&!ga(0,&g)&&g){ plan=guidName(*g); wchar_t w[128]={}; DWORD n=sizeof w; if(fn&&!fn(0,g,0,0,(UCHAR*)w,&n)){ char c[128]; WideCharToMultiByte(CP_UTF8,0,w,-1,c,128,0,0); plan=c; } LocalFree(g); }
        GUID o{}; if(ov&&!ov(&o)) overlay=o.Data1==0xded574b5?"best performance":o.Data1==0x961cc777?"better battery":o.Data1==0?"balanced":guidName(o); SYSTEM_POWER_STATUS s; if(GetSystemPowerStatus(&s)) ac=s.ACLineStatus!=0; }
    void start(){ power(); th=std::thread([this]{
        HMODULE n=LoadLibraryA("nvml.dll"); void*d=0; auto g=[&](const char*s){ return n?(F)GetProcAddress(n,s):(F)0; }; F init=g("nvmlInit_v2"),hd=g("nvmlDeviceGetHandleByIndex_v2"),ck=g("nvmlDeviceGetClockInfo"),mk_=g("nvmlDeviceGetMaxClockInfo"),ut=g("nvmlDeviceGetUtilizationRates"),eu=g("nvmlDeviceGetEncoderUtilization"),tp=g("nvmlDeviceGetTemperature"),pw=g("nvmlDeviceGetPowerUsage"),tr=g("nvmlDeviceGetCurrentClocksThrottleReasons");
        bool ok=init&&hd&&!init()&&!hd(0u,&d); if(ok&&mk_) mk_(d,1,&maxClk);
        HMODULE ph=LoadLibraryA("pdh.dll"); void*q=0,*c=0; if(ph){ auto oq=(long(WINAPI*)(const char*,DWORD_PTR,void**))GetProcAddress(ph,"PdhOpenQueryA"); auto ad=(long(WINAPI*)(void*,const char*,DWORD_PTR,void**))GetProcAddress(ph,"PdhAddEnglishCounterA"); if(!oq||!ad||oq(0,0,&q)||ad(q,"\\Processor Information(_Total)\\% Processor Performance",0,&c)) c=0; }
        auto cq=ph?(long(WINAPI*)(void*))GetProcAddress(ph,"PdhCollectQueryData"):0; struct PV{ DWORD st; double v; }; auto gv=ph?(long(WINAPI*)(void*,DWORD,DWORD*,PV*))GetProcAddress(ph,"PdhGetFormattedCounterValue"):0; if(c&&cq) cq(q);
        FILETIME i0,k0,u0,a,b,pk0,pu0; GetSystemTimes(&i0,&k0,&u0); GetProcessTimes(GetCurrentProcess(),&a,&b,&pk0,&pu0);
        while(!stop){ for(int i=0;i<4&&!stop;i++) Sleep(50);
            if(ok){ unsigned v=0; if(ck&&!ck(d,1,&v)) clk.push_back(v); if(ck&&!ck(d,2,&v)) mem.push_back(v); unsigned u[2]={}; if(ut&&!ut(d,u)) util.push_back(u[0]); unsigned per; if(eu&&!eu(d,&v,&per)) enc.push_back(v); if(tp&&!tp(d,0,&v)) temp.push_back(v); if(pw&&!pw(d,&v)) pow_.push_back(v/1000.0); unsigned long long r=0; if(tr&&!tr(d,&r)) thr|=r; }
            if(c&&cq&&gv){ PV v{}; if(!cq(q)&&!gv(c,0x200,0,&v)) cpuPerf.push_back(v.v); }
            FILETIME i1,k1,u1,pk1,pu1; GetSystemTimes(&i1,&k1,&u1); GetProcessTimes(GetCurrentProcess(),&a,&b,&pk1,&pu1); double tot=ft(k1)+ft(u1)-ft(k0)-ft(u0),busy=tot-(ft(i1)-ft(i0)),self=ft(pk1)+ft(pu1)-ft(pk0)-ft(pu0); if(tot>0){ cpuSelf.push_back(100*self/tot); cpuOther.push_back(std::max(0.0,100*(busy-self)/tot)); } i0=i1;k0=k1;u0=u1;pk0=pk1;pu0=pu1; } }); }
    void end(){ stop=true; if(th.joinable()) th.join(); }
    static void put(FILE*f,const char*n,std::vector<double> v){ if(v.empty()){ fprintf(f,"\"%s\":null,",n); return; } double s=0; for(double x:v) s+=x; std::sort(v.begin(),v.end()); fprintf(f,"\"%s\":{\"min\":%.1f,\"med\":%.1f,\"avg\":%.1f,\"max\":%.1f},",n,v[0],v[v.size()/2],s/v.size(),v.back()); }
    void json(FILE*f){ fprintf(f,"\"machine\":{\"plan\":\"%s\",\"mode\":\"%s\",\"ac\":%d,\"gpu_max_mhz\":%u,\"throttle\":%llu,",plan.c_str(),overlay.c_str(),(int)ac,maxClk,thr); put(f,"gpu_mhz",clk); put(f,"mem_mhz",mem); put(f,"gpu_util",util); put(f,"nvenc_util",enc); put(f,"gpu_temp",temp); put(f,"gpu_watt",pow_); put(f,"cpu_other",cpuOther); put(f,"cpu_self",cpuSelf); put(f,"cpu_perf",cpuPerf); fprintf(f,"\"samples\":%zu}",cpuSelf.size()); }
};
