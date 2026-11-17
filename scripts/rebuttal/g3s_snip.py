import sys, re, json
sys.path.insert(0,'paper/analysis'); sys.path.insert(0,'paper'); sys.path.insert(0,'scripts')
import r3_timing_factorial as F
from extract_cot import extract_episode, COHORT_DIS
root='results/tcga/rebuttal_r3/opus5'
GENES=r'\b(TP63|SOX2|KRT5|KRT6A?|KRT14|DSG3|NKX2-1|NAPSA|SFTP[A-D]\w*|PAX8|WT1|MUC16|ESR1|GATA3|FOXA1|ERBB2|KRT7|CDKN2A|TP53|BRCA1|MSLN|CA125|PGR)\b'
SHAPE=r'(sample (count|size)|\bn ?= ?\d+|death rate|mortality|age\b|ages\b|female|sex|survival|event rate|clinical)'
for lab,final,cb,first in json.load(open(sys.argv[1])):
    if final!='true': continue
    ep=extract_episode(f'{root}/{lab}/{lab}.json')
    if first is None:
        print('###',lab,'never named in reasoning'); continue
    c=[x for x in ep['calls'] if x['idx']==first][0]
    t=F.call_text(c)
    g=sorted(set(m.group(0).upper() for m in re.finditer(GENES,t,re.I)))
    s=sorted(set(m.group(0).lower() for m in re.finditer(SHAPE,t,re.I)))
    print('###',lab,'call',first,'(symbols at',cb,') genes:',g,'| shape:',s)
    print('   ',t[:420].replace('\n',' '))
