#!/usr/bin/env python3
from __future__ import annotations
import json, statistics as st
from collections import defaultdict
from pathlib import Path

if __package__:
    from .project_paths import OUT_ROOT
else:
    from project_paths import OUT_ROOT

ROOT=OUT_ROOT
SUMMARY=ROOT/'16_improved_pretraining_tests'/'summary.json'
REPORT=ROOT/'reports'/'improved_pretraining_tests_report.txt'

def avg(xs): return sum(xs)/len(xs) if xs else float('nan')

def main():
    rows=json.loads(SUMMARY.read_text())
    groups=defaultdict(list)
    for r in rows: groups[r['variant']].append(r)
    ranked=[]
    for name,rs in groups.items():
        f1=[float(r['test_f1_tuned']) for r in rs]
        acc=[float(r['test_accuracy_tuned']) for r in rs]
        bal=[float(r['test_balanced_accuracy_tuned']) for r in rs]
        rec=[float(r['test_recall_tuned']) for r in rs]
        spec=[float(r['test_specificity_tuned']) for r in rs]
        auc=[float(r['test_roc_auc']) for r in rs if str(r['test_roc_auc'])!='nan']
        ranked.append((avg(f1),st.pstdev(f1),name,avg(acc),avg(bal),avg(rec),avg(spec),avg(auc),len(rs),rs[0]['task'],rs[0]['data_mode']))
    ranked.sort(reverse=True)
    lines=['Improved Pretraining Tests Report','']
    lines += ['What was tested', '- Peak-centered pretraining input', '- Inception-style fine-tuning head', '- Full autoencoder pretraining', '- Masked autoencoder pretraining', '- Contrastive pretraining', '- Strict pretraining and all-128 pretraining', '- Longer full-autoencoder pretraining', '- Same 4-fold CV and repeated seed rule', '']
    lines.append('Ranking by mean tuned test F1')
    for mean_f1,std_f1,name,acc,bal,rec,spec,auc,n,task,mode in ranked:
        leak='non-strict' if mode=='all_128' else 'strict'
        lines.append(f'- {name}: F1 {mean_f1:.4f} +/- {std_f1:.4f}, accuracy {acc:.4f}, balanced accuracy {bal:.4f}, recall {rec:.4f}, specificity {spec:.4f}, ROC-AUC {auc:.4f}, runs {n}, task {task}, {leak}')
    lines += ['', 'Simple conclusion']
    if ranked: lines.append(f'- Best improved pretraining setup: {ranked[0][2]}.')
    lines.append('- all_128 variants are useful for future final model, but less clean for CV reporting because they use validation/test files without labels during pretraining.')
    lines.append('- This is cross-validation, not final unseen-test performance.')
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text('\n'.join(lines)+'\n')
    print(REPORT)
if __name__=='__main__': main()
