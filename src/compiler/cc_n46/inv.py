"""inv.py: layer types of the 8 bit bench nets (type, kernel, stride, fused, other) and for each net the types beyond the base set"""
import glob,os,json,tarfile,collections,sys
B="../bench/har/"; T=collections.Counter(); N={}
def ls(f):
    t=tarfile.open(f); n=next(x for x in t.getnames() if x.endswith('.hn')); return json.loads(t.extractfile(n).read())['layers']
def tp(v):
    p=v.get('params',{}) or {}; k=p.get('kernel_shape',[0,0]); s=p.get('strides',[1,1,1,1]); q=v['type']
    a=[q]
    if q in('conv','dw','maxpool','avgpool','deconv'): a+= [f"{k[0]}x{k[1]}",f"s{s[1]}{'' if s[1]==s[2] else '!'}"]
    if q in('conv','dw') and len(v['input'])>1: a.append('F')
    if p.get('groups',1) not in (1,None) and q=='conv': a.append('g')
    if p.get('dilations',[1,1,1,1])[1]>1: a.append('dil')
    if p.get('activation') not in ('linear','relu',None,'relu6'): a.append(p['activation'])
    if q in ('concat',): a.append(str(len(v['input'])))
    if len(v.get('output',[]))>1: pass
    return ' '.join(a)
for f in sorted(glob.glob(B+'*_8.har')):
    L=ls(f); c=collections.Counter(tp(v) for v in L.values()); N[os.path.basename(f)[:-4]]=c
    for k in c: T[k]+=1
if __name__=='__main__':
    print(T.most_common(60))
    base={'input_layer','output_layer','conv 1x1 s1','conv 3x3 s1','conv 3x3 s2','dw 3x3 s1','dw 3x3 s2','conv 1x1 s1 F','conv 3x3 s1 F','ew_add','concat 2','concat 3','maxpool 2x2 s2','resize','concat 4'}
    for n,c in N.items(): print(n,sum(v for k,v in c.items() if k not in('input_layer','output_layer')),{k:v for k,v in c.items() if k not in base})
