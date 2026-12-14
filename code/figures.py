"""Rebuild the vector artwork from the supplied CSV files. Requires ReportLab."""
from pathlib import Path
import csv,reportlab
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
root=Path(__file__).resolve().parents[1]
fonts=Path(reportlab.__file__).parent/'fonts'
for name,file in [('R','Vera.ttf'),('B','VeraBd.ttf')]:
    fm.registerFont(TTFont(name,str(fonts/file)))
ink='#142E44'; teal='#00756D'; gold='#A04B26'; muted='#475F70'; light='#D3DFE1'; white='#FFFFFF'; pale='#E5F4F0'; sand='#FBEEE5'; grey='#F0F4F6'
W=480
def data(file):
    with (root/'data'/file).open() as f:return list(csv.DictReader(f))
def begin(name,height):
    global c,H
    H=height
    c=canvas.Canvas(str(root/'figures'/(name+'.pdf')),pagesize=(W,H),invariant=1)
    c.setTitle('Temporal RoPE / '+name); c.setAuthor('Temporal RoPE')
def end():c.showPage();c.save()
def t(x,y,s,size=9,fg=ink,b=False,anchor='l'):
    f='B' if b else 'R'
    w=fm.stringWidth(s,f,size)
    x-=w*dict(c=.5,r=1,l=0)[anchor]
    assert -1<=x and x+w<=W+1,(s,x,w)
    c.setFillColor(HexColor(fg)); c.setFont(f,size);c.drawString(x,H-y,s)
def line(x,y,u,v,col=light,width=.7,dash=False):
    c.setLineWidth(width);c.setStrokeColor(HexColor(col));c.setDash([3,2] if dash else []);c.line(x,H-y,u,H-v);c.setDash([])
def box(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,H-y-h,w,h,stroke=0,fill=1)
def dot(x,y,r,col,fill=white):
    c.setLineWidth(1.45);c.setFillColor(HexColor(fill));c.setStrokeColor(HexColor(col));c.circle(x,H-y,r,stroke=1,fill=1)
def clocks():
    begin('clocks',120)
    t(0,11,'VISIBLE TOKENS',8,muted,True)
    xs=[141+44*i for i in range(5)]
    for x,s in zip(xs,['6','+','2','=','?']):
        box(x-19,0,38,23, ink if s=='?' else grey)
        t(x,16,s,13,white if s=='?' else ink,True,'c')
    t(367,11,'NEXT QUERY',8,muted,True)
    t(367,24,'step 5',10,ink)
    for row,(name,times) in enumerate([('History A',[1,2,4,3]),('History B',[4,2,1,3])]):
        y=48+row*34
        t(0,y+3,name,10,ink,True)
        t(68,y+3,'step',8.5,muted)
        line(117,y,317,y)
        for ix,(x,n) in enumerate(zip(xs,times)):
            color={1:gold,4:teal}.get(n,muted)
            dot(x,y,10,color,color if n in [1,4] else white)
            t(x,y+3.1,str(n),9.2,white if n in [1,4] else color,True,'c')
        t(317,y+3,'5',10,ink,True,'c')
        line(331,y,355,y,muted);line(351,y-3,355,y,muted);line(351,y+3,355,y,muted)
        t(367,y+3,'2' if row==0 else '6',11,teal,True)
        t(380,y+3,'was just set',9,ink)
    t(0,115,'Earlier',8.4,gold,True);t(46,115,'step 1',8.4,muted)
    t(120,115,'Most recent',8.4,teal,True);t(192,115,'step 4',8.4,muted)
    t(480,115,'The same four positions are filled.',8.4,muted,False,'r')
    end()
def recovery():
    begin('recovery',163)
    tab={d['arm']:d for d in data('architecture.csv')}
    x=lambda i:25+i/2900*386
    y=lambda n:137-4.2*n
    t(0,9,'CORRECT ANSWERS OUT OF 64',8.25,muted,True)
    t(W,9,'DEVELOPMENT PANEL',8.25,muted,True,'r')
    for a in [0,5,10,15,20,25]:
        line(x(0),y(a),x(2900),y(a));t(16,y(a)+3,str(a),8.4,muted,False,'r')
    line(x(0),y(23),x(2900),y(23),ink,1,True)
    t(64,y(23)-5,'Original model   23',8,ink,True)
    for arm,col,label in [('R1',gold,152),('R2',muted,136),('C1',teal,118)]:
        items=[(x(i),y(int(tab[arm]['u'+str(i)]))) for i in [0,228,912,1824,2776,2900]]
        for a,b in zip(items,items[1:]):line(*a,*b,col,1.8 if arm=='C1' else 1.25)
        for a,b in items:dot(a,b,2.45,col,col if arm=='C1' else white)
        dy={'C1':-5,'R2':-3,'R1':4}[arm]
        line(416,b,428,b+dy,col,1)
        t(433,b+dy+3,arm+'   '+tab[arm]['u2900'],9.4,col,True)
    for j in [0,228,912,1824,2776,2900]:
        xx=x(j)
        t(xx+(-6 if j==2776 else 6 if j==2900 else 0),151,f'{j:,}',8.1,muted,False,'c')
    t(W,162,'Updates',8,muted,False,'r')
    end()
def probabilities():
    begin('digits',126)
    rows=[d for d in data('case_probabilities.csv') if d['model']=='C1_U2900']
    for j,row in enumerate(rows):
        x=248*j
        t(x,10,['Triangle angles','Shampoo supply'][j],10.8,ink,True)
        t(x,26,'Step '+row['step']+'   /   correct digit '+ row['gold'],8.6,muted)
        for i,(key,lbl,col) in enumerate([('OFF','Off',muted),('SHUFFLE','Shuffled',gold),('TRUE','True time',teal)]):
            y=40+24*i
            t(x,y+9,lbl,8.7,col,key=='TRUE'); p=float(row[key])
            box(x+55,y,128,10,grey);box(x+55,y,128*p,10,col)
            t(x+231,y+9,('%.2f%%' if p>.999 else '%.1f%%')%(100*p),8.8,col,True,'r')
        for xx,tt in [(0,'0'),(64,'50'),(128,'100%')]: t(x+55+xx,118,tt,7.8,muted,False,'c')
    line(239,0,239,121)
    end()
def probe():
    begin('readout',119)
    t(0,9,'ORDER READOUT',8.5,ink,True); t(248,9,'OUTPUT SENSITIVITY',8.5,ink,True)
    t(0,24,'Matched AUROC',9,muted); t(248,24,'Total variation at a masked query',9,muted)
    for j,row in enumerate(data('probe.csv')):
        y=45+23*j
        for x,key,beg,en in [(0,'auroc',.84,.90),(248,'what_tv',.02,.08)]:
            u=float(row[key+'_initial']); v=float(row[key+'_adapted'])
            p=lambda val:x+71+110*(val-beg)/(en-beg)
            t(x,y+3,row['arm'],9.4,ink,True);line(x+67,y,x+184,y)
            line(p(u),y,p(v),y,teal,1.6);dot(p(u),y,3.35,muted);dot(p(v),y,3.35,teal,teal)
            for n,xx in [(u,11),(v,211)]:
                left=(n==min(u,v));t(x+(58 if left else 193),y+3,f'{n:.3f}',9,teal if n==v else muted,n==v,'r' if left else 'l')
    line(237,0,237,99)
    dot(5,113,2.8,muted);t(15,116,'Before distillation',8.5,muted)
    dot(130,113,2.8,teal,teal);t(140,116,'After 2,900 updates',8.5,teal,True)
    t(480,116,'Scales differ across panels.',8.1,muted,False,'r')
    end()
if __name__=='__main__':
    clocks();recovery();probabilities();probe()
