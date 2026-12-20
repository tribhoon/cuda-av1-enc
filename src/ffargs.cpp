// Turns "ffprobe -show_streams -show_frames -of flat" (first frame) on standard input into settings for ffcuav1.cmd.
// Prints one line: pixel format, subtitle codec, frame rate (or -), then cuav1enc options for colours and HDR10 data.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <map>
#include <vector>
#include <algorithm>
#include <string>
using std::string; typedef std::map<string,int> M;
int main(){
    std::map<string,string> k; char b[4096]; string vs,vf; bool movText=false; std::vector<double> pts;
    while(fgets(b,sizeof b,stdin)){ string l=b; while(!l.empty()&&strchr("\r\n",l.back())) l.pop_back(); size_t e=l.find('='); if(e==string::npos) continue; string n=l.substr(0,e),v=l.substr(e+1); if(v.size()>1&&v[0]=='"') v=v.substr(1,v.size()-2); if(!n.compare(0,15,"packets.packet.")&&n.find(".pts_time")!=string::npos){ pts.push_back(atof(v.c_str())); continue; } k[n]=v;
        if(v=="video"&&vs.empty()&&!n.compare(0,15,"streams.stream.")&&n.find(".codec_type")!=string::npos) vs=n.substr(0,n.rfind('.')+1); if(v=="video"&&vf.empty()&&n.find(".media_type")!=string::npos) vf=n.substr(0,n.rfind('.')+1); if(v=="mov_text") movText=true; }
    auto g=[&](const char*n){ string v=vf.empty()?"":k[vf+n]; if((v.empty()||v=="unknown")&&!vs.empty()) v=k[vs+n]; return v; };
    const string pix=g("pix_fmt"); const bool hi=pix.find("10")!=string::npos||pix.find("12")!=string::npos||pix.find("14")!=string::npos||pix.find("16")!=string::npos; printf("%s %s",hi?"yuv420p10le":"yuv420p",movText?"srt":"copy");
    // Screen and browser recordings often claim the tick of their clock (1000 per second) as frame rate, and FFmpeg would repeat frames to reach it.
    // If the file does not know its average rate and the frames really come much more slowly, use 60 or more per second, as fast as the closest frames.
    { auto q=[&](const char*n){ double a=0,d=1; return sscanf(k[vs+n].c_str(),"%lf/%lf",&a,&d)==2&&d>0?a/d:0.; }; const double r=q("r_frame_rate"),a=q("avg_frame_rate"); int use=0; std::sort(pts.begin(),pts.end()); std::vector<double> gap; for(size_t i=1;i<pts.size();i++) if(pts[i]>pts[i-1]) gap.push_back(pts[i]-pts[i-1]);
      if(r>61&&(a<=0||a>0.9*r)&&gap.size()>=8){ std::sort(gap.begin(),gap.end()); const double real=1/gap[gap.size()/10]; if(r>1.3*real) for(int c:{60,120,144,240}) if(!use&&c>=0.9*real&&c<r) use=c; } if(use) printf(" %d",use); else printf(" -"); }
    static const M P={{"bt709",1},{"bt470m",4},{"bt470bg",5},{"smpte170m",6},{"smpte240m",7},{"film",8},{"bt2020",9},{"smpte428",10},{"smpte431",11},{"smpte432",12}},
        T={{"bt709",1},{"bt470m",4},{"gamma22",4},{"bt470bg",5},{"gamma28",5},{"smpte170m",6},{"smpte240m",7},{"linear",8},{"iec61966-2-1",13},{"bt2020-10",14},{"bt2020-12",15},{"smpte2084",16},{"arib-std-b67",18}},
        C={{"bt709",1},{"fcc",4},{"bt470bg",5},{"smpte170m",6},{"smpte240m",7},{"bt2020nc",9},{"bt2020c",10}};
    auto f=[](const M&m,const string&s){ auto i=m.find(s); return i==m.end()?2:i->second; }; const int p=f(P,g("color_primaries")),t=f(T,g("color_transfer")),c=f(C,g("color_space")); if(p!=2||t!=2||c!=2) printf(" --color %d:%d:%d",p,t,c);
    auto num=[&](const string&n){ auto i=k.find(n); if(i==k.end()) return -1.; double a=0,d=1; return sscanf(i->second.c_str(),"%lf/%lf",&a,&d)<1||d==0?-1.:a/d; };
    for(int i=0;i<16;i++) for(const string&base:{vf+"side_data_list.side_data.",vs+"side_data_list.side_data."}){ const string s=base+std::to_string(i)+"."; static bool m=false,l=false;
        const char*n[10]={"green_x","green_y","blue_x","blue_y","red_x","red_y","white_point_x","white_point_y","max_luminance","min_luminance"}; double v[10]; bool ok=!m; for(int j=0;j<10;j++) ok=(v[j]=num(s+n[j]))>=0&&ok; if(ok){ m=true; printf(" --mastering \"G(%.5f,%.5f)B(%.5f,%.5f)R(%.5f,%.5f)WP(%.5f,%.5f)L(%.4f,%.4f)\"",v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],v[8],v[9]); }
        const double a=num(s+"max_content"),q=num(s+"max_average"); if(!l&&a>0){ l=true; printf(" --cll %.0f,%.0f",a,q<0?0:q); } }
    printf("\n"); }
