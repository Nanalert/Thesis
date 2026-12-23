#!/usr/bin/env python3
"""Summarize train-with-pretrained top-10 tests."""
from __future__ import annotations
import json, statistics as st
from collections import defaultdict
from pathlib import Path

if __package__:
    from .project_paths import OUT_ROOT
else:
    from project_paths import OUT_ROOT

ROOT=OUT_ROOT
SUMMARY=ROOT/'15_train_with_pretrained'/'summary.json'
REPORT=ROOT/'reports'/'train_with_pretrained_top10_report.txt'

def avg(xs): return sum(xs)/len(xs) if xs else float('nan')

def rank(rows, group):
    d=defaultdict(list)
    for r in rows:
        if r['group']==group: d[r['name']].append(r)
    out=[]
    for name,rs in d.items():
        f1=[float(r['test_f1_tuned']) for r in rs]
        acc=[float(r['test_accuracy_tuned']) for r in rs]
        bal=[float(r['test_balanced_accuracy_tuned']) for r in rs]
        rec=[float(r['test_recall_tuned']) for r in rs]
        spec=[float(r['test_specificity_tuned']) for r in rs]
        auc=[float(r['test_roc_auc']) for r in rs if str(r['test_roc_auc'])!='nan']
        out.append((avg(f1), st.pstdev(f1), name, avg(acc), avg(bal), avg(rec), avg(spec), avg(auc), len(rs)))
    return sorted(out, reverse=True)

def main():
    rows=json.loads(SUMMARY.read_text())
    lines=[]
    lines.append('Train-With-Pretrained Top-10 Report')
    lines.append('')
    lines.append('What was tested')
    lines.append('- Pretrained a 1D-CNN autoencoder encoder.')
    lines.append('- Pretraining used fold train labeled files plus fold train_unlabeled files only.')
    lines.append('- Then fine-tuned binary classifiers using labeled train files.')
    lines.append('- Tested 10 architecture settings and 10 augmentation settings.')
    lines.append('- Same 4-fold CV and repeated seed rule.')
    for group,title in [('architecture','Architecture group ranking'),('augmentation','Augmentation group ranking')]:
        lines.append('')
        lines.append(title)
        for mean_f1,std_f1,name,acc,bal,rec,spec,auc,n in rank(rows,group):
            lines.append(f'- {name}: F1 {mean_f1:.4f} +/- {std_f1:.4f}, accuracy {acc:.4f}, balanced accuracy {bal:.4f}, recall {rec:.4f}, specificity {spec:.4f}, ROC-AUC {auc:.4f}, runs {n}')
    lines.append('')
    all_rank=rank(rows,'architecture')+rank(rows,'augmentation')
    all_rank=sorted(all_rank, reverse=True)
    if all_rank:
        lines.append(f'Simple conclusion: best train-with-pretrained setup is {all_rank[0][2]} with F1 {all_rank[0][0]:.4f}.')
    lines.append('This is cross-validation, not final unseen-test performance.')
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text('\n'.join(lines)+'\n')
    print(REPORT)
if __name__=='__main__': main()
