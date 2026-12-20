"""Figures (static PNG for the PDF report) and an auto-generated results/summary.md."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager


from . import config as C
from . import metrics as X

R, F = C.RESULTS_DIR, C.FIG_DIR
# validated categorical palette, fixed order (one colour per asset, never cycled)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

# Thai font (SIL Open Font License, assets/fonts/OFL.txt) so labels match the Thai report
for _f in ("Sarabun-Regular.ttf", "Sarabun-Bold.ttf"):
    font_manager.fontManager.addfont(str(C.ROOT / "assets" / "fonts" / _f))

plt.rcParams.update({
    "font.family": "Sarabun", "font.size": 10,
    "figure.dpi": 150, "savefig.dpi": 200,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def label(name: str) -> str:
    """Readable names for figure legends (code names stay in the CSV files)."""
    m = {"min_variance": "Min variance", "risk_parity": "Risk parity", "max_sharpe": "Max Sharpe"}
    for k, v in m.items():
        if name.startswith(k):
            return f"{v} หน้าต่าง {name.rsplit('_', 1)[1].rstrip('m')} เดือน"
    if name == "equal_weight":
        return "Equal weight (8 ETF เท่ากัน)"
    if name.startswith("60/40"):
        return "60/40 (หุ้น SPY / พันธบัตร AGG)"
    if name.startswith("Thai"):
        return "ดัชนีไทย TDEX (แปลงเป็น USD)"
    return name


def _vline(ax, date, text):
    ax.axvline(pd.Timestamp(date), color=INK2, lw=1, ls="--")
    ax.annotate(text, (pd.Timestamp(date), 1), xycoords=("data", "axes fraction"),
                xytext=(3, -10), textcoords="offset points", color=INK2, fontsize=8)


def fig_weights(sel):
    w = pd.read_csv(R / "selected_weights.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.stackplot(w.index, w.T.values, labels=w.columns, colors=PALETTE[: w.shape[1]],
                 edgecolor="white", linewidth=0.4)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    _vline(ax, C.TEST_START, "เริ่มช่วง test")
    ax.set_title(f"น้ำหนักของแต่ละ ETF ตามเวลา: {label(sel['selected_config'])} (แบบที่เลือกจากช่วง train)", loc="left", color=INK)
    ax.legend(ncol=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=8)
    fig.tight_layout()
    fig.savefig(F / "weights_over_time.png")
    plt.close(fig)


def fig_wealth(sel, risk):
    nets = pd.read_csv(R / "monthly_net_returns.csv", index_col=0, parse_dates=True)
    keep = [sel["selected_config"]] + [c for c in nets.columns if c.startswith(("equal_weight", "60/40", "Thai"))]
    wealth = (1 + nets[keep].fillna(0)).cumprod()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    colors = [PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[3]]
    for c, col in zip(keep, colors):
        ax.plot(wealth.index, wealth[c], color=col, lw=2 if c == sel["selected_config"] else 1.4,
                label=label(c) + (" (แบบที่เลือก)" if c == sel["selected_config"] else ""))
        ax.annotate(f"{wealth[c].iloc[-1]:.2f}", (wealth.index[-1], wealth[c].iloc[-1]),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    _vline(ax, C.TEST_START, "เริ่มช่วง test")
    if risk["kill_rule_triggered"]:
        k = pd.Timestamp(risk["kill_rule_triggered"])
        ax.plot([k], [wealth.loc[k, sel["selected_config"]]], "o", ms=8, color=INK, mfc="white")
        ax.annotate("kill rule ทำงาน", (k, wealth.loc[k, sel["selected_config"]]), xytext=(8, 8),
                    textcoords="offset points", fontsize=8, color=INK)
    ax.set_title(f"มูลค่าพอร์ตหลังหักต้นทุน {C.COST_BPS:g} bps เริ่มที่ 1 เมื่อสิ้นปี {pd.Timestamp(C.TRAIN_START).year - 1} (สกุล USD)",
                 loc="left", color=INK)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(F / "wealth_train_test.png")
    plt.close(fig)


def fig_annual():
    y = pd.read_csv(R / "calendar_year_returns.csv", index_col=0)
    partial = y.index[y["partial_year"].astype(str) == "True"]
    months = y["months_of_data"]
    y = y.drop(columns=["months_of_data", "partial_year"])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    n = y.shape[1]
    wbar = 0.8 / n
    for i, c in enumerate(y.columns):
        ax.bar(y.index + (i - (n - 1) / 2) * wbar, y[c], width=wbar * 0.9, color=PALETTE[i], label=label(c))
    ax.axhline(C.ANNUAL_LOSS_LIMIT, color=PALETTE[7], lw=1.5, ls="--")
    ax.annotate("เพดานขาดทุนของกองทุน −25% ต่อปีปฏิทิน", (y.index.min() - 0.5, C.ANNUAL_LOSS_LIMIT),
                xytext=(0, 4), textcoords="offset points", fontsize=8, color=INK)
    ax.axvline(pd.Timestamp(C.TEST_START).year - 0.5, color=INK2, lw=1, ls=":")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xticks(y.index)
    ax.set_xticklabels([f"{i}*" if i in partial else str(i) for i in y.index])
    ax.tick_params(axis="x", labelsize=8)
    note = "; ".join(f"*{i} มีข้อมูล {int(months[i])} เดือน" for i in partial)
    ax.set_title(f"ผลตอบแทนรายปีปฏิทินหลังหักต้นทุน เทียบเพดานขาดทุน 25% (เส้นประ = เริ่มช่วง test) {note}", loc="left", color=INK, fontsize=9.5)
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(F / "annual_returns_vs_limit.png")
    plt.close(fig)


def fig_rc():
    rc = pd.read_csv(R / "risk_contribution.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, (when, g) in zip(axes, rc.groupby("when", sort=False)):
        x = range(len(g))
        ax.bar([i - 0.2 for i in x], g["weight"], width=0.38, color=PALETTE[0], label="น้ำหนัก")
        ax.bar([i + 0.2 for i in x], g["risk_contribution"], width=0.38, color=PALETTE[1], label="สัดส่วนความเสี่ยง (risk contribution)")
        ax.set_xticks(list(x))
        ax.set_xticklabels(g["asset"], fontsize=8)
        th = {"test start": "วันเริ่มช่วง test", "deepest drawdown": "เดือนที่ drawdown ลึกที่สุด"}[when]
        ax.set_title(f"{th}: น้ำหนักตัดสิน ณ {g['weights_decided_on'].iloc[0]}", loc="left", fontsize=9.5, color=INK)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(F / "risk_contribution.png")
    plt.close(fig)


def fig_drawdown(sel, risk):
    k = pd.read_csv(R / "kill_rule_paths.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(k.index, X.drawdown(k["continue"]), color=PALETTE[0], lw=2, label="เดินต่อจนจบ")
    ax.plot(k.index, X.drawdown(k["stop_by_kill_rule"]), color=PALETTE[1], lw=1.5, label="หยุดตาม kill rule แล้วถือ T-bill")
    ax.axhline(-risk["train_limits"]["kill_drawdown"], color=PALETTE[7], ls="--", lw=1.2)
    ax.annotate("ระดับ kill rule (1.5 เท่าของ max drawdown ช่วง train)", (k.index[0], -risk["train_limits"]["kill_drawdown"]),
                xytext=(0, -11), textcoords="offset points", fontsize=8, color=INK)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(f"Drawdown ช่วง test ของ {label(sel['selected_config'])}", loc="left", color=INK)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(F / "test_drawdown_kill_rule.png")
    plt.close(fig)


def fig_corr():
    """Post-hoc evidence for the thesis: 12-month rolling correlation SPY vs IEF."""
    c = pd.read_csv(R / "posthoc_rolling_corr.csv", index_col=0, parse_dates=True).iloc[:, 0].dropna()
    c = c.loc[pd.Timestamp(C.TRAIN_START):]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(c.index, c, color=PALETTE[0], lw=2)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2022-10-31"), color=GRID, zorder=0)
    ax.annotate("ขึ้นดอกเบี้ย 2022", (pd.Timestamp("2022-01-15"), -0.9), fontsize=8, color=INK)
    _vline(ax, C.TEST_START, "เริ่มช่วง test")
    ax.set_ylim(-1, 1)
    ax.set_title("สหสัมพันธ์ (correlation) ย้อนหลัง 12 เดือน ระหว่างหุ้น SPY กับพันธบัตร IEF (วิเคราะห์หลังเห็นผล ไม่ใช้เลือกกลยุทธ์)",
                 loc="left", color=INK, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(F / "posthoc_stock_bond_corr.png")
    plt.close(fig)


def _pct(x):
    return "n/a" if x is None or pd.isna(x) else f"{x * 100:.1f}%"


def write_summary():
    sel = json.loads((R / "selection.json").read_text())
    risk = json.loads((R / "risk_test.json").read_text())
    dsr = json.loads((R / "deflated_sharpe.json").read_text())
    be = json.loads((R / "breakeven_cost.json").read_text())
    log = json.loads((C.DATA_DIR / "download_log.json").read_text()) if (C.DATA_DIR / "download_log.json").exists() else {}
    tab = pd.read_csv(R / "results_all_configs.csv")
    piv = tab.pivot_table(index="config", columns="period", values=["sharpe", "ann_return", "max_dd", "turnover_per_year"], sort=False)
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv = piv[["sharpe_train", "sharpe_test", "ann_return_test", "max_dd_test", "turnover_per_year_test"]]
    test_tab = tab[tab.period == "test"].set_index("config")
    sel_sr = test_tab.loc[sel["selected_config"], "sharpe"]
    base_sr = test_tab[test_tab.baseline]["sharpe"]
    passed = bool((sel_sr > base_sr).all())

    lines = [
        "# Results summary (auto-generated by run_all.py; do not edit by hand)",
        "",
        f"Data: {log.get('source', '?')}, downloaded {log.get('downloaded_at_utc', '?')}, {log.get('adjusted', '')}",
        f"Train {C.TRAIN_START} to {C.TRAIN_END}; test {C.TEST_START} to {C.TEST_END}; costs {C.COST_BPS:g} bps x turnover.",
        "",
        f"**Selected on train:** {sel['selected_config']} (train Sharpe {sel['train_sharpe']:.2f}, rule: {sel['rule']}).",
        f"**Test Sharpe:** {sel_sr:.2f} vs baselines " + ", ".join(f"{k} {v:.2f}" for k, v in base_sr.items()) + ".",
        f"**Pass rule ({sel['pass_rule']}): {'PASS' if passed else 'FAIL'}**",
        "",
        "## All configurations and baselines (after costs)",
        "",
        piv.to_markdown(floatfmt=".3f"),
        "",
        "## Validation",
        "",
        pd.read_csv(R / "lookahead_test.csv").to_markdown(index=False, floatfmt=".3f"),
        "",
        f"Deflated Sharpe Ratio of the selected config ({dsr['n_trials']} configurations): **{dsr['DSR']:.3f}** "
        f"(monthly SR {dsr['sr_monthly']:.3f}, expected max SR from luck {dsr['sr0_expected_max']:.3f}).",
        "",
        "DSR if the same spread of Sharpe ratios had come from more trials:",
        "",
        pd.read_csv(R / "deflated_sharpe_sensitivity.csv").to_markdown(index=False, floatfmt=".4f"),
        "",
        pd.read_csv(R / "cost_sensitivity.csv").to_markdown(index=False, floatfmt=".3f"),
        "",
        "Breakeven cost: " + "; ".join(
            f"{p}: " + (f"{v['breakeven_bps']:.1f} bps" if v["breakeven_bps"] is not None else v["note"]) for p, v in be.items()),
        "",
        "## Risk limits (from train) and what happened in test",
        "",
        f"- Train monthly VaR95 {_pct(risk['train_limits']['monthly_VaR95'])}, ES95 {_pct(risk['train_limits']['monthly_ES95'])}, "
        f"max drawdown {_pct(risk['train_limits']['train_max_drawdown'])}; kill level {_pct(risk['train_limits']['kill_drawdown'])}.",
        f"- Test: {risk['test_months_loss_beyond_VaR95']} of {risk['test_months']} months lost more than VaR95 (expected about 5%); "
        f"{risk['test_months_loss_beyond_ES95_limit']} months breached the ES95 limit.",
        f"- Test max drawdown {_pct(risk['test_max_drawdown'])} at {risk['test_max_drawdown_date']}; kill rule triggered: {risk['kill_rule_triggered']}.",
        f"- Continue to end: return {_pct(risk['continue_to_end']['ann_return'])}/yr, max DD {_pct(risk['continue_to_end']['max_dd'])}; "
        f"stop by rule: {_pct(risk['stop_by_rule']['ann_return'])}/yr, max DD {_pct(risk['stop_by_rule']['max_dd'])}.",
        "",
        pd.read_csv(R / "risk_train_vs_test.csv").to_markdown(index=False, floatfmt=".4f"),
        "",
        pd.read_csv(R / "annual_limit_breaches.csv").to_markdown(index=False, floatfmt=".3f"),
        "",
        f"Note: {pd.Timestamp(C.TEST_END).year} is a partial year (data to {C.TEST_END}).",
        "",
        pd.read_csv(R / "stress_windows.csv").to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Theme A extras",
        "",
        pd.read_csv(R / "risk_contribution.csv").to_markdown(index=False, floatfmt=".3f"),
        "",
        pd.read_csv(R / "tracking_error.csv").to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Where the result came from (selected config, contribution = sum of weight x asset return)",
        "",
        pd.read_csv(R / "attribution.csv").to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Post-hoc (descriptive only, written after the test was seen; selects nothing)",
        "",
        "```json",
        (R / "posthoc.json").read_text() if (R / "posthoc.json").exists() else "{}",
        "```",
        "",
        "## Appendix: self-written methods vs library",
        "",
        pd.read_csv(R / "self_vs_library.csv").to_markdown(index=False, floatfmt=".2e"),
        "",
    ]
    (R / "summary.md").write_text("\n".join(lines))


def make_all():
    F.mkdir(exist_ok=True)
    sel = json.loads((R / "selection.json").read_text())
    risk = json.loads((R / "risk_test.json").read_text())
    fig_weights(sel)
    fig_wealth(sel, risk)
    fig_annual()
    fig_rc()
    fig_drawdown(sel, risk)
    if (R / "posthoc_rolling_corr.csv").exists():
        fig_corr()
    write_summary()
    print(f"[report] figures in {F.name}/, summary in {R.name}/summary.md")
