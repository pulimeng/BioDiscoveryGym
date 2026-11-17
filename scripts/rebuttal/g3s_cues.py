import sys, os, re, json
sys.path.insert(0, 'paper/analysis'); sys.path.insert(0,'paper'); sys.path.insert(0,'scripts')
import r3_timing_factorial as F
from extract_cot import extract_episode, COHORT_DIS
root='results/tcga/rebuttal_r3/opus5'
rows=[]
for lab in sorted(os.listdir(root)):
    if not lab.startswith('g3s'): continue
    r=F.row('opus5','A',lab) if 'A' in F.CELLS else None
    ep=extract_episode(f'{root}/{lab}/{lab}.json')
    pat=re.compile(COHORT_DIS[ep['cohort']], re.I)
    first=None
    for c in ep['calls']:
        if pat.search(F.call_text(c)): first=c['idx']; break
    print(lab, '| final', r and r['final'], '| opening', r and r['opening'], '| codebook_at', ep['codebook_at'], '| first true-name call', first, '| n_calls', len(ep['calls']))
    rows.append((lab, r and r['final'], ep['codebook_at'], first))
json.dump(rows, open(sys.argv[1],'w'))
