#!/usr/bin/env python3
from __future__ import annotations
import json, statistics as st
from pathlib import Path

if __package__:
    from .project_paths import OUT_ROOT
else:
    from project_paths import OUT_ROOT

ROOT=OUT_ROOT
SUMMARY=ROOT/'19_all_in_pipeline'/'summary.json'
REPORT=ROOT/'reports'/'all_in_pipeline_report.txt'

def avg(xs): return sum(xs)/len(xs) if xs else float('nan')

def main():
    rows=json.loads(SUMMARY.read_text())
    f1=[float(r['test_f1_tuned']) for r in rows]; acc=[float(r['test_accuracy_tuned']) for r in rows]; bal=[float(r['test_balanced_accuracy_tuned']) for r in rows]; rec=[float(r['test_recall_tuned']) for r in rows]; spec=[float(r['test_specificity_tuned']) for r in rows]; auc=[float(r['test_roc_auc']) for r in rows if str(r['test_roc_auc'])!='nan']
    lines=['All-In Pipeline Report','', 'What was tested','- Peak-centered input','- ADDC-style denoising','- Channel reconstruction: other 8 channels predict top-4 channels','- Classifier input: denoised other 8 plus reconstructed top-4','- Contrastive encoder pretraining','- Polarity-flip augmentation during classifier training','- Inception-style classifier head','- Strict setup: no validation/test files used before evaluation','', 'Result']
    lines.append(f'- all_in: F1 {avg(f1):.4f} +/- {st.pstdev(f1):.4f}, accuracy {avg(acc):.4f}, balanced accuracy {avg(bal):.4f}, recall {avg(rec):.4f}, specificity {avg(spec):.4f}, ROC-AUC {avg(auc):.4f}, runs {len(rows)}')
    lines += ['', 'Simple conclusion','- This is cross-validation, not final unseen-test performance.']
    REPORT.parent.mkdir(parents=True, exist_ok=True); REPORT.write_text('\n'.join(lines)+'\n'); print(REPORT)
if __name__=='__main__': main()
