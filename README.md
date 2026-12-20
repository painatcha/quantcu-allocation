# QuantCU Bootcamp 2026 – Final Project, Theme A Allocation

**คำถามวิจัย:** พอร์ตที่หาน้ำหนักด้วย optimization (minimum variance, risk parity, max Sharpe) บน ETF 8 ตัว
ได้ Sharpe ratio หลังหักต้นทุนสูงกว่า baseline (equal weight, 60/40, benchmark ไทย) หรือไม่
ภายใต้เงื่อนไขกองทุนเกษียณ: long-only, น้ำหนักรวม 100%, ขาดทุนไม่เกิน 25% ต่อปีปฏิทิน

> ผลลัพธ์ล่าสุดอยู่ใน [`results/summary.md`](results/summary.md) (สร้างอัตโนมัติ) และการจับคู่ทุกข้อในโจทย์กับไฟล์อยู่ใน [`CHECKLIST.md`](CHECKLIST.md)

## รันซ้ำตั้งแต่ต้น (reproduce)

```bash
git clone https://github.com/painatcha/quantcu-allocation.git
cd quantcu-allocation
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q          # unit tests (7 tests, ~2 s)
python run_all.py            # uses cached data/prices_daily.csv, ~3 minutes
python run_all.py --refresh  # re-download from Yahoo Finance first (numbers may move slightly if Yahoo revises history)
```

ทุกตัวเลขในรายงานมาจากไฟล์ใน `results/` และรูปใน `figures/` ที่ `run_all.py` สร้าง ไม่มีขั้นตอนสุ่ม (ตั้ง seed ไว้ใน `src/config.py`)
รันสองครั้งได้ผลเหมือนกันทุกไฟล์ ยกเว้นเวลาที่บันทึกใน `config_log.csv`

## โครงสร้าง

| ไฟล์ | หน้าที่ |
|---|---|
| `src/config.py` | ทุกการตัดสินใจที่กำหนดก่อนทดลอง: สินทรัพย์, วันแบ่ง train/test, ช่วงวิกฤต, configuration, ต้นทุน, เกณฑ์เลือกและเกณฑ์ผ่าน, kill rule |
| `src/data.py` | ดาวน์โหลดราคาปรับเงินปันผล/แตกหุ้นจาก Yahoo Finance, บันทึกแหล่งและวันที่ใน `data/download_log.json` |
| `src/methods.py` | method ที่เขียนเอง (covariance, minimum variance แบบ projected gradient, risk parity แบบ coordinate descent) และเวอร์ชัน library ที่ใช้เทียบ |
| `src/backtest.py` | walk-forward รายเดือน, turnover และต้นทุน, baseline, kill rule |
| `src/metrics.py` | Sharpe, drawdown, VaR/ES 95%, ผลรายปี, tracking error, Deflated Sharpe Ratio |
| `src/pipeline.py` | ขั้นตอน train → เลือก → test → checks |
| `src/report.py` | รูปใน `figures/` และ `results/summary.md` |
| `tests/` | unit tests รวมถึงการทดสอบว่าน้ำหนักไม่เห็นข้อมูลอนาคต |

## การออกแบบ (สรุป)

* **ข้อมูล:** ราคาปิดรายวันปรับเงินปันผลและการแตกหุ้นแล้ว (`auto_adjust=True`) จาก Yahoo Finance แปลงเป็นรายเดือน (สิ้นเดือน)
  ETF: SPY, EFA, EEM, IEF, TLT, LQD, GLD, VNQ; อัตราไร้ความเสี่ยง ^IRX (lag 1 เดือน); 60/40 ใช้ SPY/AGG
* **Split (กำหนดก่อนทดลอง):** train ม.ค. 2010 – ธ.ค. 2019 (120 เดือน), test ม.ค. 2020 – พ.ย. 2026 (83 เดือน),
  ข้อมูล 2005–2009 ใช้ประมาณค่ารอบแรกเท่านั้น
* **ช่วงวิกฤต:** ม.ค.–ต.ค. 2022 (ดอกเบี้ยสหรัฐขึ้นเร็ว) และ ก.พ.–มี.ค. 2020 (โควิด)
* **Configuration:** 3 วิธี (min variance cap 35%, risk parity, max Sharpe cap 35%) × window 36/60 เดือน = 6 แบบ
* **ต้นทุน:** 10 bps × turnover ทุกครั้งที่ปรับพอร์ตรายเดือน, ทดสอบซ้ำที่ 20 bps
* **เลือก:** Sharpe ratio ช่วง train สูงสุดหลังหักต้นทุน → `results/selection.json` (บันทึก limit และ kill rule ไว้ก่อนรัน test)
* **เกณฑ์ผ่าน:** Sharpe ratio ช่วง test สูงกว่า baseline ทุกตัว

## หมายเหตุเรื่องการใช้ AI

โค้ดใน repository นี้สร้างโดยใช้ Claude (AI) ช่วยเขียน ตามที่ผู้จัดอนุญาต
