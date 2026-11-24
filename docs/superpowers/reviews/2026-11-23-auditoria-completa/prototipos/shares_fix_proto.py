"""Prototipo (solo scratch) del arreglo de B3: concepto por vigencia + respaldo ponderado + tope de antiguedad."""
import json, sys
from pathlib import Path
import pandas as pd, numpy as np
sys.path.insert(0, ".")
from src.data.universe import CANDIDATE_ENTITIES, extract_shares_history, ENTITY_BY_NAME, shares_at_month_end
root = Path("data/raw/sec/companyfacts")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 800)
POINT = (("dei","EntityCommonStockSharesOutstanding"),("us-gaap","CommonStockSharesOutstanding"),("ifrs-full","NumberOfSharesOutstanding"))
WAVG = (("us-gaap","WeightedAverageNumberOfSharesOutstandingBasic"),("ifrs-full","WeightedAverageShares"))
MIN_SHARES = 1e6
def all_series(j):
    facts=(j or {}).get("facts") or {}
    out=[]
    for prio,(tax,con) in enumerate(POINT+WAVG):
        node=(facts.get(tax) or {}).get(con)
        if not node: continue
        for uk,uv in (node.get("units") or {}).items():
            if uk.lower()!="shares": continue
            df=pd.DataFrame(uv)
            if df.empty: continue
            df=df[df["val"]>=MIN_SHARES].copy()
            df["end"]=pd.to_datetime(df["end"]); df["filed"]=pd.to_datetime(df["filed"])
            if "start" in df.columns:
                df["dur"]=(df["end"]-pd.to_datetime(df["start"])).dt.days
                # periodo mas corto por (end, accn): trimestre antes que acumulado
                df=df.sort_values("dur").drop_duplicates(["end","accn"],keep="first")
                g=df.groupby(["end","filed"],as_index=False)["val"].max()
            else:
                df=df.drop_duplicates(["accn","end","val"])
                per=df.groupby(["end","filed","accn"],as_index=False)["val"].sum()
                g=per.groupby(["end","filed"],as_index=False)["val"].max()
            g["concept"]=f"{tax}/{con}"; g["prio"]=prio
            out.append(g.rename(columns={"val":"shares"}))
    return pd.concat(out,ignore_index=True) if out else pd.DataFrame(columns=["end","filed","shares","concept","prio"])
def pick(df, me, max_age_days):
    k=df[df["filed"]<=me]
    if k.empty: return None
    # vigencia primero (end mas reciente), luego prioridad de concepto, luego ultima presentacion
    ch=k.sort_values(["end","prio","filed"],ascending=[True,False,True]).iloc[-1]
    if (me-ch["end"]).days>max_age_days: return None
    return ch
months=pd.period_range("2014-12","2025-12",freq="M")
rows=[]
detail={}
for c in CANDIDATE_ENTITIES:
    j=json.loads((root/f"CIK{c.cik}.json").read_text(encoding="utf-8"))
    old=extract_shares_history(j); new=all_series(j)
    r=dict(entity=c.entity)
    for cap,name in ((456,"cap15m"),(550,"cap18m")):
        none=0; used={}
        ratios=[]
        for per in months:
            me=per.end_time.normalize()
            ch=pick(new,me,cap) if len(new) else None
            if ch is None: none+=1; continue
            used[ch["concept"].split("/")[1][:12]]=used.get(ch["concept"].split("/")[1][:12],0)+1
            o=shares_at_month_end(old,me) if len(old) else None
            if o: ratios.append(o/ch["shares"])
            if name=="cap18m": detail[(c.entity,str(per))]=(o,ch["shares"],ch["concept"],ch["end"].date())
        r[f"none_{name}"]=none
        if name=="cap18m":
            r["used"]=used
            if ratios: r["old/new min"]=round(min(ratios),3); r["old/new max"]=round(max(ratios),3); r["old/new med"]=round(float(np.median(ratios)),3)
    rows.append(r)
print(pd.DataFrame(rows).to_string())
for e in ["CHTR","CMCSA","REGN","META","PDD","WBA"]:
    print(e,[ (m, None if detail.get((e,m)) is None else (None if detail[(e,m)][0] is None else round(detail[(e,m)][0]/1e6,1), round(detail[(e,m)][1]/1e6,1), detail[(e,m)][2].split('/')[1][:10], str(detail[(e,m)][3]))) for m in ["2014-12","2015-12","2017-12","2019-12","2021-12","2023-12","2025-12"]])
