# Does a file respect a peak bitrate? python peak.py FILE.ivf MAXKBPS [BUFKBIT]: plays it through a decoder buffer that refills at MAXKBPS
import sys,struct
b=open(sys.argv[1],'rb').read(); r=float(sys.argv[2])*1000; B=(float(sys.argv[3]) if len(sys.argv)>3 else r/500)*1000; fn,fd=struct.unpack_from('<II',b,16); R=r*fd/fn; o=32; s=[]
while o+12<=len(b): n=struct.unpack_from('<I',b,o)[0]; s.append((n+12)*8); o+=12+n
e=w=0; under=0
for x in s: e=max(0,e+x-R); w=max(w,e); under+=e>B
n=max(1,round(fn/fd)); print('avg %.0f kbps, busiest second %.0f kbps, fullest use of the buffer %.0f %%, frames late %d'%(sum(s)/len(s)*fn/fd/1000,max(sum(s[i:i+n]) for i in range(max(1,len(s)-n+1)))/1000,100*w/B,under))
