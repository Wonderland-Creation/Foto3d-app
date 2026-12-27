"""graph file piccolo i cui pesi grandi puntano (external_data) DENTRO il file originale: niente copia"""
import sys, os, mmap
def vi(b,p):
    r=s=0
    while True:
        x=b[p]; p+=1; r|=(x&127)<<s; s+=7
        if x<128: return r,p
def ev(n):
    o=bytearray()
    while n>127: o.append(n&127|128); n>>=7
    o.append(n); return bytes(o)
def ln(num,b): return ev(num<<3|2)+ev(len(b))+b
def campi(b,p,e):
    while p<e:
        s=p; k,p=vi(b,p); w=k&7
        if w==0: _,p=vi(b,p); yield k>>3,s,p,p
        elif w==2: n,p=vi(b,p); yield k>>3,s,p,p+n; p+=n
        elif w==5: p+=4; yield k>>3,s,p-4,p
        elif w==1: p+=8; yield k>>3,s,p-8,p
        else: raise ValueError(w)
def leggero(src,dst,soglia=65536):
    f=open(src,'rb'); b=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ); out=bytearray(); tot=0; dis=0
    loc=os.path.basename(src).encode()
    for num,s,bo,e in campi(b,0,len(b)):
        if num!=7: out+=b[s:e]; continue
        g=bytearray()
        for n2,s2,b2,e2 in campi(b,bo,e):
            if n2!=5: g+=b[s2:e2]; continue
            t=bytearray(); raw=None
            for n3,s3,b3,e3 in campi(b,b2,e2):
                if n3==9 and e3-b3>=soglia: raw=(b3,e3-b3)
                else: t+=b[s3:e3]
            if raw is None: g+=b[s2:e2]; continue
            tot+=raw[1]; dis+= raw[0]%4!=0
            for k,v in ((b'location',loc),(b'offset',str(raw[0]).encode()),(b'length',str(raw[1]).encode())): t+=ln(13,ln(1,k)+ln(2,v))
            t+=ev(14<<3)+ev(1); g+=ln(5,bytes(t))
        out+=ln(7,bytes(g))
    open(dst,'wb').write(out); print(os.path.basename(src),'→',len(out)//1000,'KB, pesi fuori',tot//10**6,'MB, tensori non allineati a 4 byte:',dis)
if __name__=='__main__':
    for f in sys.argv[1:]: leggero(f,f.replace('.onnx','.legg.onnx'))
