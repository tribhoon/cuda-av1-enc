// Motion search on the video chip (NVENC, H.264 motion-only mode): one quarter-pel vector per 16x16 block. Nothing is encoded by it.
// Input frames and vectors stay in GPU memory; the driver orders each search within the stream it is given.
// The chip starts from the vectors of its previous search, so one session gets all searches, in coding order: the result then does not depend on timing.
#pragma once
#include "third_party/nvEncodeAPI.h"
#include <map>
struct ChipMe {
    struct Session { void*enc=0; std::map<unsigned long long,void*> reg; std::vector<void*> open; }; // reg: registered buffers, open: mapped ones
    int mode=getenv("CHIPMODE")?atoi(getenv("CHIPMODE")):0;
    NV_ENCODE_API_FUNCTION_LIST F={NV_ENCODE_API_FUNCTION_LIST_VER}; void*ctx=0; int W=0,H=0; std::string err; bool on=false;
    bool bad(const char*w,int s,Session*S=0){ err=std::string(w)+" ("+std::to_string(s)+") "+(S&&S->enc?F.nvEncGetLastErrorString(S->enc):""); return false; }
    bool init(void*cx,int w,int h){ ctx=cx; W=w; H=h; HMODULE m=LoadLibraryA("nvEncodeAPI64.dll"); if(!m) return bad("no video chip driver",0); auto f=(NVENCSTATUS(NVENCAPI*)(NV_ENCODE_API_FUNCTION_LIST*))GetProcAddress(m,"NvEncodeAPICreateInstance"); if(!f) return bad("no entry point",0); int s=f(&F); return s?bad("driver too old",s):true; }
    bool open(Session&S){ NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS op={NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER}; op.deviceType=NV_ENC_DEVICE_TYPE_CUDA; op.device=ctx; op.apiVersion=NVENCAPI_VERSION; int s; if(s=F.nvEncOpenEncodeSessionEx(&op,&S.enc)) return bad("open",s);
        NV_ENC_CAPS_PARAM cp={NV_ENC_CAPS_PARAM_VER}; cp.capsToQuery=NV_ENC_CAPS_SUPPORT_MEONLY_MODE; int cap=0; F.nvEncGetEncodeCaps(S.enc,NV_ENC_CODEC_H264_GUID,&cp,&cap); if(!cap) return bad("no motion-only mode",0);
        NV_ENC_PRESET_CONFIG pc={NV_ENC_PRESET_CONFIG_VER,0,{NV_ENC_CONFIG_VER}}; if(s=F.nvEncGetEncodePresetConfigEx(S.enc,NV_ENC_CODEC_H264_GUID,NV_ENC_PRESET_P1_GUID,NV_ENC_TUNING_INFO_HIGH_QUALITY,&pc)) return bad("preset",s,&S);
        auto&mc=pc.presetCfg.encodeCodecConfig.h264MeOnlyConfig; memset(&mc,0,sizeof mc); mc.disableIntraSearch=mc.disablePartition8x8=mc.disablePartition8x16=mc.disablePartition16x8=1;
        NV_ENC_INITIALIZE_PARAMS ip={NV_ENC_INITIALIZE_PARAMS_VER}; ip.encodeGUID=NV_ENC_CODEC_H264_GUID; ip.presetGUID=NV_ENC_PRESET_P1_GUID; ip.encodeWidth=ip.darWidth=ip.maxEncodeWidth=W; ip.encodeHeight=ip.darHeight=ip.maxEncodeHeight=H; ip.frameRateNum=30; ip.frameRateDen=1; ip.enablePTD=1; ip.enableMEOnlyMode=1; ip.enableOutputInVidmem=1; ip.encodeConfig=&pc.presetCfg; if(s=F.nvEncInitializeEncoder(S.enc,&ip)) return bad("start",s,&S);
        return true; }
    // Mapping is what makes the driver order its work after ours (and ours after its), so buffers are mapped anew for every search.
    void*map(Session&S,unsigned long long p,bool mv){ int s; void*&g=S.reg[p]; if(!g){ NV_ENC_REGISTER_RESOURCE r={NV_ENC_REGISTER_RESOURCE_VER}; r.resourceType=NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR; r.resourceToRegister=(void*)p; int n=W/16*(H/16)*(int)sizeof(NV_ENC_H264_MV_DATA);
            r.width=r.pitch=mv?n:W; r.height=mv?1:H; r.bufferFormat=mv?NV_ENC_BUFFER_FORMAT_U8:NV_ENC_BUFFER_FORMAT_NV12; r.bufferUsage=mv?NV_ENC_OUTPUT_MOTION_VECTOR:NV_ENC_INPUT_IMAGE; if(s=F.nvEncRegisterResource(S.enc,&r)){ bad("register",s,&S); return 0; } g=r.registeredResource; }
        NV_ENC_MAP_INPUT_RESOURCE m={NV_ENC_MAP_INPUT_RESOURCE_VER}; m.registeredResource=g; if(s=F.nvEncMapInputResource(S.enc,&m)){ bad("map",s,&S); return 0; } S.open.push_back(m.mappedResource); return m.mappedResource; }
    double tRun=0; int nRun=0;
    bool run(Session&S,void*stream,unsigned long long src,unsigned long long ref,unsigned long long mv){ LARGE_INTEGER q0,q1,qf; QueryPerformanceCounter(&q0); if(int e=F.nvEncSetIOCudaStreams(S.enc,stream,stream)) return bad("streams",e,&S); NV_ENC_MEONLY_PARAMS m={NV_ENC_MEONLY_PARAMS_VER}; m.inputWidth=W; m.inputHeight=H; m.inputBuffer=map(S,src,false); m.referenceFrame=map(S,ref,false); m.mvBuffer=map(S,mv,true); m.bufferFmt=NV_ENC_BUFFER_FORMAT_NV12; if(!m.inputBuffer||!m.referenceFrame||!m.mvBuffer) return false; int s=F.nvEncRunMotionEstimationOnly(S.enc,&m); if(s) return bad("search",s,&S); for(size_t i=S.open.size();i--;) F.nvEncUnmapInputResource(S.enc,S.open[i]); S.open.clear(); QueryPerformanceCounter(&q1); QueryPerformanceFrequency(&qf); tRun+=(double)(q1.QuadPart-q0.QuadPart)/qf.QuadPart; nRun++; return true; }
};
