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
SUMMARY=ROOT/'17_channel_reconstruction_to_classification'/'summary.json'
REPORT=ROOT/'reports'/'channel_reconstruction_to_classification_report.txt'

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
        ranked.append((avg(f1),st.pstdev(f1),name,avg(acc),avg(bal),avg(rec),avg(spec),avg(auc),len(rs)))
    ranked.sort(reverse=True)
    lines=['Channel Reconstruction To Classification Report','']
    lines += ['What was tested','- pretrain_then_classify: reconstruction trains encoder, then classifier uses encoder.','- reconstruct_then_classify: reconstruct top-4 channels, then classifier uses input channels plus reconstructed channels.','- Reconstruction input: other 8 channels.','- Reconstruction target: top-4 channels.','- Reconstruction training uses fold train labeled plus fold train_unlabeled only.','- Same 4-fold CV and repeated seed rule.','']
    lines.append('Ranking by mean tuned test F1')
    for mean_f1,std_f1,name,acc,bal,rec,spec,auc,n in ranked:
        lines.append(f'- {name}: F1 {mean_f1:.4f} +/- {std_f1:.4f}, accuracy {acc:.4f}, balanced accuracy {bal:.4f}, recall {rec:.4f}, specificity {spec:.4f}, ROC-AUC {auc:.4f}, runs {n}')
    lines += ['','Simple conclusion']
    if ranked: lines.append(f'- Best channel reconstruction classification setup: {ranked[0][2]}.')
    lines.append('- This is cross-validation, not final unseen-test performance.')
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text('\n'.join(lines)+'\n')
    print(REPORT)
if __name__=='__main__': main()
