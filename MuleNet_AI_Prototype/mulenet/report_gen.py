"""
MuleNet AI - Auto PDF Report Generator (STR style)
"""
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                 Table, TableStyle, HRFlowable)
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from datetime import datetime
import os

NAVY  = colors.HexColor("#0A1628")
BLUE  = colors.HexColor("#1565C0")
CYAN  = colors.HexColor("#00BCD4")
RED   = colors.HexColor("#C62828")
GREEN = colors.HexColor("#2E7D32")
GOLD  = colors.HexColor("#F57F17")
LGREY = colors.HexColor("#F5F5F5")
GREY  = colors.HexColor("#455A64")
WHITE = colors.white

def risk_color(level):
    return {'CRITICAL': RED, 'HIGH': GOLD, 'MEDIUM': colors.HexColor("#E65100"), 'LOW': GREEN}.get(level, GREY)

def generate_str_report(account_data: dict, shap_top: list, output_path: str):
    """
    account_data: dict with account details + risk score
    shap_top: list of (feature_name, shap_value, actual_value) tuples
    """
    doc = SimpleDocTemplate(output_path, pagesize=A4,
          leftMargin=1.8*cm, rightMargin=1.8*cm,
          topMargin=1.5*cm, bottomMargin=1.5*cm)
    W = A4[0] - 3.6*cm
    styles = getSampleStyleSheet()

    def s(name, **kw):
        return ParagraphStyle(name+'x', parent=styles.get(name,'Normal'), **kw)

    title_s  = s('Normal', fontSize=18, fontName='Helvetica-Bold', textColor=WHITE, alignment=TA_CENTER)
    sub_s    = s('Normal', fontSize=10, textColor=colors.HexColor("#B0BEC5"), alignment=TA_CENTER)
    body_s   = s('Normal', fontSize=9.5, textColor=GREY, leading=14)
    bold_s   = s('Normal', fontSize=9.5, fontName='Helvetica-Bold', textColor=NAVY)
    small_s  = s('Normal', fontSize=8.5, textColor=GREY)

    def sp(h=0.1): return Spacer(1, h*72)

    story = []

    # ── Header ─────────────────────────────────────────────
    hdr = Table([[
        Paragraph("MuleNet AI", title_s),
        Paragraph("SUSPICIOUS TRANSACTION REPORT (STR)", title_s),
    ]], colWidths=[W*0.35, W*0.65])
    hdr.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,-1), NAVY),
        ('TOPPADDING',(0,0),(-1,-1),14),('BOTTOMPADDING',(0,0),(-1,-1),14),
        ('LEFTPADDING',(0,0),(-1,-1),12),
    ]))
    story += [hdr, sp(0.05)]

    # Ref + date bar
    ref_tbl = Table([[
        Paragraph(f"STR-REF: {account_data.get('account_id','N/A')}-{datetime.now().strftime('%Y%m%d%H%M')}", small_s),
        Paragraph(f"Generated: {datetime.now().strftime('%d %b %Y, %H:%M:%S')}", small_s),
        Paragraph("Bank of India — Fraud Intelligence Unit", small_s),
    ]], colWidths=[W*0.33]*3)
    ref_tbl.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,-1), colors.HexColor("#E3F2FD")),
        ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),
        ('LEFTPADDING',(0,0),(-1,-1),8),
        ('BOX',(0,0),(-1,-1),1,CYAN),
    ]))
    story += [ref_tbl, sp(0.12)]

    # ── Risk Score Banner ──────────────────────────────────
    risk_lvl = account_data.get('risk_level', 'HIGH')
    risk_scr = account_data.get('risk_score', 0)
    banner = Table([[
        Paragraph(f"RISK SCORE: {risk_scr}/100", s('Normal', fontSize=22, fontName='Helvetica-Bold', textColor=WHITE, alignment=TA_CENTER)),
        Paragraph(f"⬤  {risk_lvl} RISK", s('Normal', fontSize=18, fontName='Helvetica-Bold', textColor=WHITE, alignment=TA_CENTER)),
        Paragraph("RECOMMENDED ACTION\nFREEZE & INVESTIGATE", s('Normal', fontSize=11, fontName='Helvetica-Bold', textColor=WHITE, alignment=TA_CENTER)),
    ]], colWidths=[W*0.33]*3)
    banner.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,-1), risk_color(risk_lvl)),
        ('TOPPADDING',(0,0),(-1,-1),14),('BOTTOMPADDING',(0,0),(-1,-1),14),
        ('ROUNDEDCORNERS',[6]),
    ]))
    story += [banner, sp(0.15)]

    # ── Account Info ───────────────────────────────────────
    story.append(Paragraph("SECTION 1 — ACCOUNT IDENTIFICATION", s('Normal', fontSize=11, fontName='Helvetica-Bold', textColor=WHITE)))
    acct_data = [
        ["Field", "Value", "Field", "Value"],
        ["Account ID",    account_data.get('account_id','—'),   "Account Holder", account_data.get('account_holder','—')],
        ["Account Age",   f"{account_data.get('account_age_days',0)} days","KYC Score", f"{account_data.get('kyc_score',0):.2f}"],
        ["Avg Txn Amt",   f"₹{account_data.get('avg_txn_amount',0):,.0f}","Daily Freq", f"{account_data.get('daily_txn_freq',0)} txns/day"],
        ["Network Flag",  str(account_data.get('network_flag',0))+" flagged links","Intl Flag", "YES" if account_data.get('intl_flag',0) else "NO"],
    ]
    at = Table(acct_data, colWidths=[W*0.18, W*0.32, W*0.18, W*0.32])
    at.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0), BLUE), ('TEXTCOLOR',(0,0),(-1,0), WHITE),
        ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'), ('FONTSIZE',(0,0),(-1,-1),9),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[WHITE, LGREY]),
        ('FONTNAME',(0,1),(0,-1),'Helvetica-Bold'),('FONTNAME',(2,1),(2,-1),'Helvetica-Bold'),
        ('GRID',(0,0),(-1,-1),0.5, colors.HexColor("#CFD8DC")),
        ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),
        ('LEFTPADDING',(0,0),(-1,-1),8),
    ]))
    story += [sp(0.05), at, sp(0.15)]

    # ── Key Risk Signals ───────────────────────────────────
    story.append(Paragraph("SECTION 2 — KEY RISK SIGNALS (AI Detected)", s('Normal', fontSize=11, fontName='Helvetica-Bold', textColor=WHITE)))
    story.append(sp(0.05))

    signals = []
    if account_data.get('credit_debit_gap_hr', 999) < 4:
        signals.append(("⚠ Rapid Fund Transit",
            f"Credit-to-debit gap only {account_data['credit_debit_gap_hr']:.1f} hrs — funds moved almost immediately after receipt.", RED))
    if account_data.get('inbound_ratio', 0) > 0.7:
        signals.append(("⚠ High Inbound Ratio",
            f"{account_data['inbound_ratio']*100:.0f}% of transactions are inbound — classic mule receiving pattern.", RED))
    if account_data.get('night_txn_ratio', 0) > 0.4:
        signals.append(("⚠ Unusual Night Activity",
            f"{account_data['night_txn_ratio']*100:.0f}% transactions after hours — suspicious off-peak usage.", GOLD))
    if account_data.get('round_amt_ratio', 0) > 0.5:
        signals.append(("⚠ High Round-Amount Ratio",
            f"{account_data['round_amt_ratio']*100:.0f}% transactions at round numbers — structuring to avoid detection.", GOLD))
    if account_data.get('network_flag', 0) > 0:
        signals.append(("⚠ Network Connection to Flagged Accounts",
            f"Connected to {account_data['network_flag']} previously flagged accounts in transaction graph.", RED))
    if account_data.get('kyc_score', 1) < 0.5:
        signals.append(("⚠ Low KYC Compliance Score",
            f"KYC score {account_data['kyc_score']:.2f} — incomplete documentation, possible fake identity.", GOLD))
    if account_data.get('balance_velocity', 0) > 0.7:
        signals.append(("⚠ High Balance Drain Rate",
            f"{account_data['balance_velocity']*100:.0f}% of credited amount drained quickly — typical mule behavior.", RED))

    if not signals:
        signals.append(("ℹ Flagged by ML Model",
            "Multiple subtle behavioral patterns collectively exceed risk threshold.", GOLD))

    sig_data = [["Signal", "Details"]]
    for sig_name, sig_desc, _ in signals:
        sig_data.append([sig_name, sig_desc])

    sig_t = Table(sig_data, colWidths=[W*0.28, W*0.72])
    style_cmds = [
        ('BACKGROUND',(0,0),(-1,0), NAVY), ('TEXTCOLOR',(0,0),(-1,0), WHITE),
        ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'), ('FONTSIZE',(0,0),(-1,-1),9),
        ('GRID',(0,0),(-1,-1),0.5, colors.HexColor("#CFD8DC")),
        ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),
        ('LEFTPADDING',(0,0),(-1,-1),8),('VALIGN',(0,0),(-1,-1),'MIDDLE'),
    ]
    for i, (_, _, col) in enumerate(signals, 1):
        style_cmds.append(('TEXTCOLOR',(0,i),(0,i), col))
        style_cmds.append(('FONTNAME',(0,i),(0,i),'Helvetica-Bold'))
        style_cmds.append(('BACKGROUND',(0,i),(-1,i),
            colors.HexColor("#FFF3F3") if col == RED else colors.HexColor("#FFF8E1")))
    sig_t.setStyle(TableStyle(style_cmds))
    story += [sig_t, sp(0.15)]

    # ── SHAP Explanation ───────────────────────────────────
    story.append(Paragraph("SECTION 3 — AI EXPLAINABILITY (Top Contributing Factors)", s('Normal', fontSize=11, fontName='Helvetica-Bold', textColor=WHITE)))
    story.append(sp(0.05))

    shap_rows = [["Rank", "Feature", "SHAP Impact", "Actual Value", "Contribution"]]
    for rank, (feat, shap_val, actual) in enumerate(shap_top[:8], 1):
        bar_len = min(int(abs(shap_val) * 30), 20)
        bar = '█' * bar_len
        direction = "▲ INCREASE RISK" if shap_val > 0 else "▼ DECREASE RISK"
        shap_rows.append([str(rank), feat.replace('_',' ').title(),
                          f"{shap_val:+.4f}", str(actual), f"{bar} {direction}"])

    shap_t = Table(shap_rows, colWidths=[W*0.06, W*0.25, W*0.13, W*0.15, W*0.41])
    shap_style = [
        ('BACKGROUND',(0,0),(-1,0), colors.HexColor("#1A237E")),
        ('TEXTCOLOR',(0,0),(-1,0), WHITE),
        ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),
        ('FONTSIZE',(0,0),(-1,-1),8.5),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[WHITE, LGREY]),
        ('GRID',(0,0),(-1,-1),0.5, colors.HexColor("#C5CAE9")),
        ('ALIGN',(0,0),(0,-1),'CENTER'),
        ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),
        ('LEFTPADDING',(0,0),(-1,-1),6),
    ]
    shap_t.setStyle(TableStyle(shap_style))
    story += [shap_t, sp(0.15)]

    # ── Recommendation ─────────────────────────────────────
    story.append(Paragraph("SECTION 4 — RECOMMENDED ACTIONS", s('Normal', fontSize=11, fontName='Helvetica-Bold', textColor=WHITE)))
    reco = [
        ["Priority", "Action", "Department", "Timeline"],
        ["P1 - IMMEDIATE", "Freeze all outgoing transactions from this account", "Operations", "Within 1 hour"],
        ["P1 - IMMEDIATE", "File STR with FIU-IND via goAML portal", "Compliance", "Within 24 hours"],
        ["P2 - URGENT",    "Conduct enhanced KYC re-verification", "KYC Team", "Within 48 hours"],
        ["P2 - URGENT",    "Trace all linked accounts in transaction graph", "Fraud Team", "Within 48 hours"],
        ["P3 - STANDARD",  "Report to I4C / NCRP if cyber fraud confirmed", "Legal", "Within 7 days"],
        ["P3 - STANDARD",  "Block associated devices & IP addresses", "IT Security", "Within 7 days"],
    ]
    rt = Table(reco, colWidths=[W*0.18, W*0.42, W*0.18, W*0.22])
    rt.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0), GREEN), ('TEXTCOLOR',(0,0),(-1,0), WHITE),
        ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'), ('FONTSIZE',(0,0),(-1,-1),8.5),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[WHITE, colors.HexColor("#E8F5E9")]),
        ('TEXTCOLOR',(0,1),(0,2), RED),('TEXTCOLOR',(0,3),(0,4), GOLD),
        ('FONTNAME',(0,1),(0,-1),'Helvetica-Bold'),
        ('GRID',(0,0),(-1,-1),0.5, colors.HexColor("#C8E6C9")),
        ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),
        ('LEFTPADDING',(0,0),(-1,-1),7),
    ]))
    story += [sp(0.05), rt, sp(0.15)]

    # Footer
    story.append(HRFlowable(width=W, thickness=1, color=CYAN))
    story.append(sp(0.05))
    story.append(Paragraph(
        f"Generated by MuleNet AI v1.0  |  Bank of India — Fraud Intelligence Unit  |  "
        f"CONFIDENTIAL — For Internal Use Only  |  {datetime.now().strftime('%d %b %Y')}",
        s('Normal', fontSize=7.5, textColor=GREY, alignment=TA_CENTER)
    ))

    doc.build(story)
    print(f"STR Report saved: {output_path}")

if __name__ == "__main__":
    # Demo usage
    sample = {
        'account_id': 'ACC100042', 'account_holder': 'Rahul Kumar Sharma',
        'account_age_days': 12, 'avg_txn_amount': 285000,
        'daily_txn_freq': 28, 'inbound_ratio': 0.89,
        'unique_senders': 22, 'geo_diversity': 8,
        'withdrawal_freq': 12, 'upi_ratio': 0.91,
        'credit_debit_gap_hr': 1.4, 'night_txn_ratio': 0.67,
        'dormancy_flag': 1, 'reversal_count': 3,
        'device_count': 6, 'kyc_score': 0.28,
        'network_flag': 3, 'lifestyle_ratio': 0.02,
        'intl_flag': 1, 'balance_velocity': 0.94,
        'round_amt_ratio': 0.82, 'new_counterparty_ratio': 0.78,
        'monthly_zscore': 5.4, 'risk_score': 91, 'risk_level': 'CRITICAL'
    }
    shap_sample = [
        ('credit_debit_gap_hr', 0.42, '1.4 hrs'),
        ('inbound_ratio', 0.38, '0.89'),
        ('balance_velocity', 0.31, '0.94'),
        ('network_flag', 0.28, '3 links'),
        ('night_txn_ratio', 0.22, '0.67'),
        ('kyc_score', 0.19, '0.28'),
        ('round_amt_ratio', 0.15, '0.82'),
        ('account_age_days', 0.14, '12 days'),
    ]
    os.makedirs('reports', exist_ok=True)
    generate_str_report(sample, shap_sample, 'reports/STR_ACC100042.pdf')
