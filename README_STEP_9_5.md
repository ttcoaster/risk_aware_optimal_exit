# STEP 9-5 Financial report
Run from project root in optimal-risk-exit:

    python -m unittest discover -s tests -p test_financial_report.py -v
    python -m scripts.analyze_financial_report --report-id report91 --learning-id learning92 --ablation-id ablation94 --run-id financial95

Reads frozen oos82/statistics84/costs85/subgroups86 and report91/learning92/ablation94. Exposure results at 1x come from the audited costs85 table, not new matching. Checks source hashes against run manifests, selected cross-table CEQ parity and the report91 audit hash. Does not independently rerun the full STEP 8 audit. Outputs seven CSVs, five PNGs, limitations.md and run.json under artifacts/financial_report/financial95. Fixed checkpoint is primary; selected results remain secondary. All CSV returns are decimal fractions; figures convert to percent or bp. No retraining, new inference, or new statistical tests. Existing output is never overwritten. If a failure leaves a .partial directory, inspect it and use a fresh run ID. Ignore /artifacts/financial_report/ and /financial95_report.zip in git.
