# CHECKLIST: ทุกเงื่อนไขในโจทย์ (PDF หน้า 1–12) → ไฟล์ที่ตอบ

สถานะ: ✅ ทำแล้วในโค้ด · 📝 เขียนไว้ในรายงาน `report/report.pdf` · ⚠️ ทำได้ไม่ครบ/ใช้ทางเลือกอื่น

## ข้อกำหนดทั่วไป (หน้า 1)

| เงื่อนไข | สถานะ | ไฟล์ / หมายเหตุ |
|---|---|---|
| สมาชิก 5 คนต่อกลุ่ม | ⚠️ | กลุ่ม 67 มีสมาชิก 1 คน |
| ภาษาโปรแกรมใดก็ได้ | ✅ | Python |
| แหล่งข้อมูล (Yahoo Finance อยู่ในรายการที่ใช้ได้) | ✅ | `src/data.py`, `data/download_log.json` |
| ส่ง PDF + GitHub repo ที่รันซ้ำได้ตั้งแต่ดาวน์โหลดจนได้ตัวเลข ภายใน 31 ม.ค. 2570 | ✅ repo / 📝 PDF | `run_all.py --refresh`, `README.md` (Python ≥ 3.12), GitHub Actions รัน test และรัน pipeline ซ้ำทุก push |
| นำเสนอ 10 นาที ผู้ตรวจถามโค้ดบรรทัดใดก็ได้ | — | โค้ดทั้งหมดอยู่ใน `src/` |

## งาน 7 ข้อ (หน้า 2)

| # | เงื่อนไข | สถานะ | ไฟล์ |
|---|---|---|---|
| 1 | คำถามที่ตอบได้ด้วยตัวเลขหนึ่งตัว | ✅ / 📝 | คำถามใน `README.md` (Sharpe ช่วง test หลังต้นทุน เทียบ baseline) |
| 1 | thesis 3 ข้อ: ใครอยู่อีกฝั่ง, ทำไมยอมเสีย, เมื่อไหร่ใช้ไม่ได้ | 📝 | รายงาน หัวข้อคำถามและ thesis |
| 2 | บอกแหล่ง, วันดาวน์โหลด, ปรับเงินปันผล/แตกหุ้นหรือยัง | ✅ | `data/download_log.json` (Yahoo, 2026-12-20, auto_adjust=True) |
| 2 | train ≥ 3 ปี, test ≥ 2 ปี, กำหนดวันแบ่งก่อนทดลอง | ✅ | `src/config.py`: train 2010–2019 (10 ปี), test ม.ค. 2020–พ.ย. 2026 (6 ปี 11 เดือน) |
| 2 | ห้ามย้ายวันแบ่งหลังรัน test | ✅ | วันแบ่งไม่เคยเปลี่ยน; `results/test_run_log.json` เก็บ hash ของ selection และโปรแกรมหยุดถ้า selection/วันแบ่ง/limit เปลี่ยน |
| 2 | ช่วงวิกฤตอย่างน้อย 1 ช่วง รายงานแยก | ✅ | `results/stress_windows.csv` (ม.ค.–ต.ค. 2022 และ ก.พ.–มี.ค. 2020) |
| 3 | test รันครั้งเดียวหลังเลือก configuration จาก train | ✅ ⚠️ | `results/selection.json` สร้างก่อน test. **เปิดเผยในรายงาน:** ระหว่างพัฒนาโค้ด ช่วง test ถูกคำนวณ 4 ครั้ง ครั้งแรกใช้ min variance ที่ยังแม่นไม่พอ (ต่างจาก scipy 1.5×10⁻³) จึงแก้ solver แล้วรันใหม่ แบบที่เลือก limit และวันแบ่งเหมือนเดิมทุกครั้ง ไม่มีการเปลี่ยนการออกแบบหลังเห็นผล test. หลังจากนั้นรันซ้ำเพื่อแก้การรายงานเท่านั้น (ตรวจด้วย hash) และตัวอย่างในโจทย์หน้า 9–12 แสดงผลช่วง test ไว้ก่อน ซึ่งมีผลต่อการเลือก ETF, เพดาน 35% และช่วงวิกฤต |
| 3 | ใช้เฉพาะข้อมูลก่อนวันตัดสินใจ, ประมาณ covariance ใหม่ทุกรอบ | ✅ | `src/backtest.py` (`strategy`), `tests/test_methods.py::test_no_lookahead_in_weights` |
| 4 | ≥ 4 configuration, 2 มิติ มิติละ ≥ 2 ค่า | ✅ | 3 วิธี × 2 window = 6 (`src/config.py`) |
| 4 | วัดหลังหักต้นทุน เทียบ baseline | ✅ | `results/results_all_configs.csv` |
| 4 | เลือกแบบเดียวจาก train ไปรัน test | ✅ | `results/selection.json` → `min_variance_36m` |
| 4 | ทุกแบบที่ลองอยู่ในภาคผนวก | ✅ | `results/config_log.csv` (ไม่มีแบบอื่นที่ลองนอกจาก 6 แบบนี้; รุ่นแรกของ min variance solver ให้แบบที่เลือกเดียวกัน) |
| 5 | method เขียนเอง 2 ตัว + ผลต่างสูงสุดเทียบ library | ✅ (3 ตัว) | `src/methods.py`, `results/self_vs_library.csv`: covariance 1.7×10⁻¹⁸, min variance 1.8×10⁻⁷, risk parity 8.5×10⁻⁹ |
| 6 | Look-ahead: เลื่อนข้อมูล 1 งวด รายงาน Sharpe ที่เปลี่ยน + อธิบาย | ✅ / 📝 | `results/lookahead_test.csv` (min var เปลี่ยนน้อย, max Sharpe เปลี่ยนมาก เพราะใช้ค่าเฉลี่ยผลตอบแทน) |
| 6 | Deflated Sharpe นับทุก configuration | ✅ | `results/deflated_sharpe.json` (N = 6, DSR 0.9999), `results/deflated_sharpe_sensitivity.csv` (N = 6–100 ยังได้ ≥ 0.998) |
| 6 | รันซ้ำที่ต้นทุน 2 เท่า | ✅ | `results/cost_sensitivity.csv` |
| 6 | ต้นทุนจุดคุ้มทุน (หรือบอกว่าแพ้ตั้งแต่ต้นทุนศูนย์) | ✅ | `results/breakeven_cost.json`: ช่วง test แพ้ 60/40 ตั้งแต่ต้นทุน 0 |
| 7 | MDD, VaR95, ES95 จาก train → ตั้ง limit + kill rule ก่อนรัน test | ✅ | `results/selection.json` → `risk_limits_from_train` |
| 7 | ช่วง test: จำนวนครั้งที่ทะลุ limit, วันที่ kill rule ทำงาน, ผลช่วงวิกฤต, ผลเดินต่อ vs หยุดตามกฎ | ✅ | `results/risk_train_vs_test.csv` (ตารางแบบหน้า 11), `results/risk_test.json`, `results/kill_rule_paths.csv`, `results/stress_windows.csv` (ผลรวม + drawdown ในช่วง), `figures/test_drawdown_kill_rule.png` |
| 7 | เมื่อทะลุ limit รายเดือนจะทำอะไร | 📝 | โค้ดนับและรายงาน กติกาการใช้งานจริงเขียนในรายงานหัวข้อ 7 (ระบุว่ายังไม่ได้ทดสอบ) |

## ธีม A (หน้า 3)

| เงื่อนไข | สถานะ | ไฟล์ |
|---|---|---|
| ขาดทุนวัดจากผลหลังต้นทุนรายปีปฏิทิน, เกิน 25% = เกินเพดาน | ✅ | `results/calendar_year_returns.csv` (มีคอลัมน์ `partial_year`: 2026 มี 11 เดือน), `results/annual_limit_breaches.csv` |
| long-only, ห้าม short/กู้, น้ำหนักรวม 100% | ✅ | ทุก solver บังคับ 0 ≤ w ≤ cap, Σw = 1; `tests/` |
| 1. สินทรัพย์ 5–20 ตัว + เหตุผล | ✅ / 📝 | 8 ETF ใน `src/config.py`; เหตุผลอยู่ในรายงาน |
| 2. วิธีหาน้ำหนัก ≥ 2 วิธี | ✅ | min variance, risk parity, max Sharpe |
| 3. รอบปรับพอร์ต + ความยาวข้อมูลประมาณค่า | ✅ | รายเดือน, 36/60 เดือน |
| 4. คำนวณน้ำหนักใหม่ทุกรอบจากข้อมูลก่อนวันปรับ | ✅ | `src/backtest.py` |
| 5. หักต้นทุนตาม turnover (ผลรวม \|w ใหม่ − w ก่อนปรับ\|) | ✅ | `src/backtest.py::_simulate` (ใช้น้ำหนักที่ drift แล้ว) |
| 6. เทียบ baseline ด้วย Sharpe, MDD, turnover, ผลรายปี | ✅ | `results/results_all_configs.csv` (turnover ไม่นับการซื้อครั้งแรกจากเงินสด), `results/calendar_year_returns.csv` |
| Baseline: equal weight, 60/40 | ✅ | `src/pipeline.py::baselines` |
| Baseline: benchmark ไทยที่ลงทุนได้จริง เช่น SET TRI | ⚠️ | Yahoo ไม่มี SET TRI จึงใช้ **TDEX.BK** (ETF SET50 ที่ซื้อได้จริง, ราคาปรับเงินปันผลโดย Yahoo) **แปลงเป็น USD ด้วย THB=X** ให้เทียบกับพอร์ตได้ตรง ถ้าต้องการ SET TRI จริงต้องดาวน์โหลดจาก Efin/SETSMART เอง |
| งานเพิ่ม: เพดาน 25% เป็น limit ข้อหนึ่ง, นับปีที่เกินทั้ง train/test ทั้งพอร์ตและ baseline | ✅ | `results/annual_limit_breaches.csv` |
| งานเพิ่ม: risk contribution ณ วันเริ่ม test และวัน drawdown ลึกสุด เทียบน้ำหนัก | ✅ | `results/risk_contribution.csv`, `figures/risk_contribution.png` |
| งานเพิ่ม: tracking error เทียบ baseline ที่ดีที่สุด | ✅ | `results/tracking_error.csv` |
| เกณฑ์คะแนน "การวิเคราะห์ว่าผลมาจากอะไร" | ✅ | `results/attribution.csv`: น้ำหนักเฉลี่ยและผลตอบแทนที่แต่ละ ETF ให้พอร์ต ช่วง train, test และช่วงวิกฤต + rf เฉลี่ย |
| ข้อควรระวัง: ตั้งเพดานน้ำหนัก | ✅ | cap 35% (min variance, max Sharpe); risk parity ไม่ได้ใส่ cap |
| ข้อควรระวัง: ทุกสินทรัพย์มีข้อมูลครบ train และ test | ✅ | `results/data_coverage.csv` (pipeline หยุดถ้าขาด) |
| ในรายงาน: กราฟน้ำหนักตามเวลา | ✅ | `figures/weights_over_time.png` (ทุกกราฟใช้ป้ายภาษาไทย ฟอนต์ Sarabun) |
| ในรายงาน: ตารางเทียบ baseline ช่วง train และ test | ✅ | `results/results_all_configs.csv`, `figures/wealth_train_test.png` |
| ในรายงาน: ผลรายปีเทียบเพดาน | ✅ | `figures/annual_returns_vs_limit.png` |
| ในรายงาน: ผลที่ต้นทุนสูงขึ้น | ✅ | `results/cost_sensitivity.csv` |
| ในรายงาน: ตาราง risk contribution | ✅ | `results/risk_contribution.csv` |

## รูปแบบรายงาน (หน้า 7–8): รายงานอยู่ที่ `report/report.docx` (แก้ไขได้) และ `report/report.pdf`

ใช้ TH Sarabun New 14 pt ระยะบรรทัด 1.15 (ตาราง 1.0) เนื้อหาหลัก 10 หน้า (ไม่นับปก สารบัญ อ้างอิง ภาคผนวก)


เงื่อนไขในโจทย์: ภาษาไทย (อังกฤษเฉพาะศัพท์เทคนิค), TH SarabunPSK/TH Sarabun New 14 pt, ระยะบรรทัด 1.0 หรือ 1.15, ไม่เกิน 20 หน้า (ไม่นับปก สารบัญ อ้างอิง ภาคผนวก),
หัวข้อ: บทสรุป (≤ 2 ย่อหน้า), คำถามและ thesis, ข้อมูลและการแบ่ง, วิธี, ผล train/test เทียบ baseline, การตรวจผล, ความเสี่ยง, งานเพิ่มธีม, ข้อจำกัดและเงื่อนไขหยุดใช้, อ้างอิง,
ภาคผนวก (ตาราง `self_vs_library.csv` + ทุก configuration จาก `config_log.csv`). เกณฑ์ให้คะแนนเน้นรายงานผลตามจริงแม้ผลไม่ดี

## ข้อจำกัด (เปิดเผยในรายงาน)

* ทุกพอร์ตคิดเป็น USD แต่กองทุนในโจทย์เป็นกองทุนไทย ไม่ได้รวมความเสี่ยงค่าเงินบาท
* ตัวอย่างในโจทย์หน้า 9–12 แสดงผลช่วง test ไว้ก่อน ซึ่งมีผลต่อการออกแบบ
* ช่วง test ถูกคำนวณ 4 ครั้ง (ครั้งที่ 2–4 อยู่ใน `results/test_run_log.json`; ครั้งแรกรันก่อนมีไฟล์ log) แบบที่เลือกไม่เคยเปลี่ยน
* thesis เขียนหลังรันช่วง test ครั้งแรก (ตอนนั้นมีเพียงคำถาม เกณฑ์เลือก และเกณฑ์ผ่าน)
* benchmark ไทยเปลี่ยนจากเงินบาทเป็น USD หลังรันช่วง test แล้ว ไม่กระทบแบบที่เลือกหรือผลผ่าน/ไม่ผ่าน
* ^IRX เป็น yield แบบ discount ใช้ /12 เป็นค่าประมาณ
* ตัวเลขอ้างอิงไฟล์ข้อมูลวันที่ 2026-12-20; `--refresh` อาจทำให้ตัวเลขขยับ
* ต้นทุน 10 bps เป็นสมมติฐาน ไม่รวมภาษีและค่าธรรมเนียมกองทุน ETF (expense ratio รวมในราคาแล้ว)
* kill rule หลังทำงานถือ T-bill จนจบช่วง test ไม่มีกฎกลับเข้า
* ปี 2026 มีข้อมูลถึง พ.ย. เท่านั้น
