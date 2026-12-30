# SPRINT S06: CBF-QP, SEMCAL v0 & GATE G3 REAL-TIME

- **Báo cáo chuẩn (Single Source of Truth)**: [`../docs/reports/S06.md`](../docs/reports/S06.md)
- **Định nghĩa chỉ số SSV**: [`../docs/metrics_ssv.md`](../docs/metrics_ssv.md)
- **Outline paper**: [`../paper/conf/outline.md`](../paper/conf/outline.md)

## Cấu trúc thư mục `Sprint06/`
```text
Sprint06/
├── README.md
├── demo_s06.bat                       # Demo buổi review 45 phút
├── verify_s06.py                      # Kiểm chứng toàn diện S06 + Gate G3
├── checkpoints/
│   └── semcal_v0.pt                   # Checkpoint SemCal v0 (MLP + CE, val ECE = 0.0040)
├── logs/
│   ├── b5_failure_analysis.json       # Phân tích 100% lỗi deadlock của B5
│   ├── pilot_p5_semcal_v0.json        # So sánh ECE SemCal v0 vs Voting
│   └── e1_pilot_summary.json          # Tóm tắt E1-pilot (SR/SPL/Viol/SSV)
├── src/
│   ├── cbf_qp.py                      # Task 1: Bộ lọc an toàn CBF-QP (OSQP warm-start)
│   ├── semcal_v0.py                   # Task 2 & Pilot P5: SemCal v0 (MLP + CE)
│   ├── metrics.py                     # Task 3: SR, SPL, CR, SSV, ECE, Brier
│   ├── analyze_b5_failures.py         # Phân tích deadlock của B5
│   ├── pilot_e6_realtime.py           # Task 4a: E6-pilot (T_total, 10k..300k GS)
│   └── pilot_e1_nav.py                # Task 4b: E1-pilot (B1/B3/B5 vs PSSF-E v0)
└── tests/
    └── test_s06_modules.py            # 6 Unit Tests (gồm test CBF dừng trước tường)
```

## Chạy kiểm chứng nhanh
```bash
.\.venv\Scripts\python.exe Sprint06/verify_s06.py
```
