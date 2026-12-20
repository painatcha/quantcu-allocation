# QuantCU Bootcamp 2026 – Final Project, Theme A Allocation

## Summary

**Question.** For a pension fund (long-only, fully invested, loses at most 25% in a calendar year), do optimised portfolios on 8 ETFs beat simple baselines on Sharpe ratio after trading costs? The optimised portfolios are minimum variance, risk parity and max Sharpe. The ETFs are SPY, EFA, EEM, IEF, TLT, LQD, GLD and VNQ. The baselines are equal weight, 60/40 (SPY/AGG) and a Thai benchmark (TDEX.BK in USD).

**Method.** We run a walk-forward backtest with monthly rebalancing and a 10 bps cost on turnover. We try 6 configurations: 3 methods × 2 estimation windows (36 and 60 months). We pick one on the train period (2010–2019), then test it on 2020 to Nov 2026.

**Result.** The model picked on the train period is minimum variance with a 36-month window (train Sharpe 1.55). It **did not beat the baselines** in the test period:

- Its test Sharpe was 0.16, against 0.55 for 60/40 and 0.29 for equal weight. It returned 4.0% a year.
- Its maximum drawdown was −22.9%, in October 2022.
- It lost to 60/40 even with zero trading costs.

The cause: about 72% of the portfolio was in bonds. The stock–bond correlation turned from −0.45 in the train period to +0.29 in the test period, so bonds stopped hedging stocks in 2022.

The repository also checks the backtest's honesty:
- self-written optimisers compared with numpy and scipy,
- a look-ahead test,
- the Deflated Sharpe Ratio, costs at 2× and the breakeven cost,
- risk limits and a kill rule set on train data before the test,
- a lock that stops the selection from changing after the test.

**สรุปภาษาไทย:** พอร์ต minimum variance ที่เลือกจากช่วง train แพ้พอร์ต 60/40 ในช่วง test (Sharpe 0.16 เทียบกับ 0.55) เพราะถือพันธบัตรมากในช่วงดอกเบี้ยขึ้นปี 2022 รายละเอียดอยู่ในรายงาน [`report/report_draft.pdf`](report/report_draft.pdf)

**Run it** (Python 3.12 or later):

```bash
git clone https://github.com/painatcha/quantcu-allocation.git && cd quantcu-allocation
pip install -r requirements.txt
python run_all.py        # about 1 minute; writes results/ and figures/
```

---

**คำถามวิจัย:** พอร์ตที่หาน้ำหนักด้วย optimization (minimum variance, risk parity, max Sharpe) บน ETF 8 ตัว
ได้ Sharpe ratio หลังหักต้นทุนสูงกว่า baseline (equal weight, 60/40, benchmark ไทย) หรือไม่
ภายใต้เงื่อนไขกองทุนเกษียณ: long-only, น้ำหนักรวม 100%, ขาดทุนไม่เกิน 25% ต่อปีปฏิทิน

> ผลลัพธ์ล่าสุดอยู่ใน [`results/summary.md`](results/summary.md) (สร้างอัตโนมัติ) และการจับคู่ทุกข้อในโจทย์กับไฟล์อยู่ใน [`CHECKLIST.md`](CHECKLIST.md)

## รันซ้ำตั้งแต่ต้น (reproduce)

```bash
git clone https://github.com/painatcha/quantcu-allocation.git
cd quantcu-allocation
# ต้องใช้ Python 3.12 ขึ้นไป (numpy 2.5 ไม่รองรับ 3.11); ทดสอบแล้วบน 3.12 และ 3.13
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q          # unit tests (12 tests, ~10 s)
python run_all.py            # uses cached data/prices_daily.csv, ~1 minute (runs configurations in parallel)
python run_all.py --refresh  # re-download everything from Yahoo Finance (numbers may move: Yahoo revises adjusted history)
# ถ้าเพิ่ม ticker ใหม่ใน config.py โปรแกรมจะดาวน์โหลดเฉพาะตัวใหม่ ราคาเดิมไม่เปลี่ยน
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
| `src/posthoc.py` | วิเคราะห์หลังเห็นผล test (correlation หุ้น–พันธบัตร, bootstrap CI ของผลต่าง Sharpe) เพื่ออธิบายผลเท่านั้น ไม่ใช้เลือกกลยุทธ์ → `results/posthoc*.{json,csv}` |
| `src/report.py` | รูปใน `figures/` และ `results/summary.md` |
| `scripts/check_reproduce.py` | ตรวจว่าการรัน `run_all.py` ใหม่ได้ตัวเลขตรงกับไฟล์ใน `results/` ที่ commit ไว้ (CI รันทุก push) |
| `tests/` | unit tests รวมถึงการทดสอบว่าน้ำหนักไม่เห็นข้อมูลอนาคต |

## การออกแบบ (สรุป)

* **ข้อมูล:** ราคาปิดรายวันปรับเงินปันผลและการแตกหุ้นแล้ว (`auto_adjust=True`) จาก Yahoo Finance แปลงเป็นรายเดือน (สิ้นเดือน)
  ETF: SPY, EFA, EEM, IEF, TLT, LQD, GLD, VNQ; อัตราไร้ความเสี่ยง ^IRX (lag 1 เดือน); 60/40 ใช้ SPY/AGG;
  benchmark ไทย TDEX.BK (ETF SET50) แปลงเป็น USD ด้วย THB=X เพื่อให้ทุกพอร์ตอยู่สกุลเงินเดียวกัน
* **Split (กำหนดก่อนทดลอง):** train ม.ค. 2010 – ธ.ค. 2019 (120 เดือน), test ม.ค. 2020 – พ.ย. 2026 (83 เดือน),
  ข้อมูล 2005–2009 ใช้ประมาณค่ารอบแรกเท่านั้น
* **ช่วงวิกฤต:** ม.ค.–ต.ค. 2022 (ดอกเบี้ยสหรัฐขึ้นเร็ว) และ ก.พ.–มี.ค. 2020 (โควิด)
* **Configuration:** 3 วิธี (min variance cap 35%, risk parity, max Sharpe cap 35%) × window 36/60 เดือน = 6 แบบ
* **ต้นทุน:** 10 bps × turnover ทุกครั้งที่ปรับพอร์ตรายเดือน, ทดสอบซ้ำที่ 20 bps
* **เลือก:** Sharpe ratio ช่วง train สูงสุดหลังหักต้นทุน → `results/selection.json` (บันทึก limit และ kill rule ไว้ก่อนรัน test)
* **เกณฑ์ผ่าน:** Sharpe ratio ช่วง test สูงกว่า baseline ทุกตัว

## นิยามที่ต้องรู้ (ผู้ตรวจอาจถาม)

| เรื่อง | นิยามในโค้ดนี้ |
|---|---|
| Turnover | ผลรวม \|น้ำหนักใหม่ − น้ำหนักหลัง drift\| ทุกสินทรัพย์ ต่อการปรับหนึ่งครั้ง; ตัวเลข "turnover ต่อปี" ไม่นับการซื้อครั้งแรกจากเงินสด (ม.ค. 2010) แต่ต้นทุนของครั้งนั้นยังหักอยู่ |
| ต้นทุน | 10 bps × turnover หักจากผลตอบแทนเดือนที่ถือ; benchmark ไทยไม่คิดต้นทุน (เป็นตัวแทนดัชนี) |
| Sharpe ratio | ค่าเฉลี่ยผลตอบแทนส่วนเกินรายเดือน / SD × √12; rf = ^IRX/100/12 ของสิ้นเดือนก่อนหน้า (^IRX เป็น yield แบบ discount จึงเป็นค่าประมาณ ต่างจาก yield จริงน้อยมาก) |
| VaR / ES 95% | VaR = ขาดทุนของเดือนที่แย่อันดับ k, ES = ค่าเฉลี่ย k เดือนที่แย่ที่สุด, k = floor(5% × จำนวนเดือน) (train: k = 6 จาก 120) |
| Limit รายเดือน | ขาดทุนรายเดือนไม่ควรเกิน ES95 ของ train; ใช้ **นับและรายงาน** จำนวนครั้งที่ทะลุ ไม่ได้สั่งขาย (การหยุดใช้ kill rule) |
| Kill rule | drawdown **นับจากวันเริ่มช่วง test** ลึกเกิน 1.5 × max drawdown ของ train → ขายทั้งหมด (เสียต้นทุน 1 × turnover) แล้วถือ T-bill จนจบ ไม่มีกฎกลับเข้า |
| ต้นทุนจุดคุ้มทุน | ระดับต้นทุน (bps × turnover) ที่ **ใช้กับทั้งกลยุทธ์และ baseline** แล้ว Sharpe ของกลยุทธ์เท่ากับ baseline ที่ดีที่สุด |
| Deflated Sharpe | Bailey & López de Prado (2014) ใช้ Sharpe รายเดือนช่วง train, N = 6 configuration; มีตาราง sensitivity ถ้า N = 10–100 |
| Max Sharpe | ใช้ scipy (ไม่ใช่ method ที่เขียนเอง); ถ้าไม่มีสินทรัพย์ไหนชนะเงินสดในหน้าต่างนั้น จะใช้ minimum variance แทน |
| เพดานน้ำหนัก 35% | ใช้กับ min variance และ max Sharpe; **risk parity ไม่มีเพดาน** (เป็นการออกแบบตั้งแต่แรก ไม่ได้เปลี่ยนหลังเห็นผล test) |
| Risk contribution | w_i(Σw)_i / w'Σw โดย Σ คือ covariance ที่ใช้ตัดสินน้ำหนักเดือนนั้น |
| Tracking error | SD ของ (ผลพอร์ต − ผล baseline) รายเดือน × √12; baseline ที่ดีที่สุด = Sharpe สูงสุดในช่วงเดียวกัน |
| ล็อก selection | `results/test_run_log.json` เก็บ hash ของ selection; ถ้า selection เปลี่ยน โปรแกรมจะหยุดไม่ยอมรันช่วง test |

## หมายเหตุสำหรับเขียนรายงาน (สิ่งที่โค้ดแก้ให้ไม่ได้)

1. **ตัวอย่างในโจทย์มีผลต่อการออกแบบ:** ตัวอย่างหน้า 9–12 ใช้ ETF แทบชุดเดียวกันและแสดงผลช่วง 2020–2026 แล้ว (น้ำหนักกระจุกที่พันธบัตร, ปี 2022 แย่) การเลือก ETF, เพดาน 35% และช่วงวิกฤตปี 2022 จึงทำหลังเคยเห็นข้อมูลช่วง test ทางอ้อม ต้องเปิดเผยในรายงาน
2. **ช่วง test ถูกคำนวณหลายครั้ง:** 3 ครั้งระหว่างพัฒนา (ครั้งแรกใช้ min variance solver ที่ยังแม่นไม่พอ) และหลังจากนั้นรันซ้ำเพื่อแก้การรายงานเท่านั้น (benchmark ไทยเป็น USD, ตารางเพิ่ม, กราฟภาษาไทย) ครั้งที่ 4 หลังเปลี่ยน eigenvalue และ linear solve เป็นแบบเขียนเอง (ผลต่าง < 10⁻¹⁵) แบบที่เลือก, limit, kill rule และวันแบ่งไม่เคยเปลี่ยน (ตรวจด้วย hash ใน `test_run_log.json`)
3. **ต้องรันบนเครื่องตัวเองก่อนส่ง:** clone repo แล้วรันตามขั้นตอนข้างบน ตรวจว่า `results/summary.md` ตรงกัน
4. **Limit รายเดือนไม่มีการสั่งการ:** ต้องเขียนในรายงานว่าเมื่อทะลุ limit จะทำอะไร (ปัจจุบัน: นับและรายงาน, การหยุดใช้ kill rule)
5. **ข้อมูลอ้างอิงไฟล์วันที่ 20 ธ.ค. 2026:** `data/prices_daily.csv` ดาวน์โหลด 2026-12-20 (ดู `data/download_log.json`) ถ้ารัน `--refresh` ตัวเลขอาจขยับเพราะ Yahoo แก้ข้อมูลย้อนหลัง ให้รายงานตามไฟล์ที่ commit ไว้
6. ^SET.BK ยังอยู่ในไฟล์ข้อมูลแต่ไม่ได้ใช้ (Yahoo มีแค่วันเดียว)

## แหล่งข้อมูลและเครื่องมือ

* ราคา ETF, ^IRX, TDEX.BK, THB=X: Yahoo Finance (https://finance.yahoo.com) ผ่านแพ็กเกจ yfinance 1.9.0 ดาวน์โหลด 20 ธ.ค. 2026 (ดู `data/download_log.json`)
* Library: numpy, pandas, scipy, matplotlib (เวอร์ชันใน `requirements.txt`)
* ฟอนต์กราฟ: Sarabun (SIL Open Font License, `assets/fonts/OFL.txt`)
