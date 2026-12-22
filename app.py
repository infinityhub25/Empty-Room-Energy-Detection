"""Empty Room Energy Detection - Streamlit dashboard.
Run:  streamlit run app.py
Put this file in the same folder as test.csv, test_waste_flags.csv and waste_by_room_week.csv
(model_metrics.csv and evaluation_plots.png are optional and are written by final_v2.ipynb)."""
from pathlib import Path
import numpy as np, pandas as pd
import plotly.graph_objects as go, plotly.express as px
import streamlit as st

st.set_page_config(page_title="Empty Room Energy Detection", page_icon="💡", layout="wide")
ROOM_NAME={1:"Room 1 (lecture)",2:"Room 2 (lecture)",3:"Room 3 (office)",4:"Room 4 (office)",5:"Room 5 (library)"}
CIRCUITS={"lighting_energy":"Lighting","plug_load_energy":"Plug load","ceiling_fan_energy":"Ceiling fan"}

def pick(folder,stem,ext):
    """Find stem.ext, also accepting names like stem_1.ext or stem (1).ext (browser duplicates)."""
    exact=Path(folder)/f"{stem}{ext}"
    if exact.exists(): return exact
    hits=sorted(Path(folder).glob(f"{stem}*{ext}"),key=lambda p:p.stat().st_mtime,reverse=True)
    return hits[0] if hits else None

def find_folder():
    here=Path(__file__).resolve().parent
    for p in [here,Path.cwd(),here/"Dataset",Path.cwd()/"Dataset"]:
        if pick(p,"test_waste_flags",".csv") and (p/"test.csv").exists() and pick(p,"waste_by_room_week",".csv"): return p
    return None

@st.cache_data(show_spinner="Loading data...")
def load(folder):
    folder=Path(folder)
    flags=pd.read_csv(pick(folder,"test_waste_flags",".csv"))
    test=pd.read_csv(folder/"test.csv")
    keep=["id","indoor_co2","sound_pressure_level","wifi_connected_devices","air_temperature","indoor_relative_humidity",*CIRCUITS]
    d=flags.merge(test[[c for c in keep if c in test.columns]],on="id",how="left")
    d["ts"]=pd.to_datetime(d.timestamp.str[:16]); d["date"]=d.ts.dt.date; d["hour"]=d.ts.dt.hour+d.ts.dt.minute/60
    d["waste_flag"]=d.waste_flag.astype(bool)
    weeks=pd.read_csv(pick(folder,"waste_by_room_week",".csv"))
    mp=pick(folder,"model_metrics",".csv")
    metrics=pd.read_csv(mp) if mp else None
    return d.sort_values(["room_id","ts"]).reset_index(drop=True),weeks,metrics

folder=find_folder()
st.title("💡 Empty Room Energy Detection")
st.caption("Occupancy predicted every 5 minutes from existing building data (ROBOD, 13-23 Dec 2021). No cameras or new sensors.")
if folder is None:
    st.error("Could not find test.csv and test_waste_flags.csv. Put app.py in the same folder as those files and restart.")
    st.stop()
D,WEEKS,METRICS=load(str(folder))

# default threshold = the cut-off the notebook used (lowest probability it called "occupied")
default_thr=float(np.round(D.loc[D.occupant_presence==1,"prob"].min(),2))
default_thr=min(max(default_thr,0.2),0.8)

with st.sidebar:
    st.header("Filters")
    rooms=st.multiselect("Rooms",sorted(D.room_id.unique()),default=sorted(D.room_id.unique()),format_func=ROOM_NAME.get)
    dmin,dmax=D.date.min(),D.date.max()
    dates=st.date_input("Dates",(dmin,dmax),min_value=dmin,max_value=dmax)
    if len(dates)!=2: st.stop()
    thr=st.slider("Occupied if probability is at least",0.2,0.8,default_thr,0.01,
                  help="Changes the occupancy views only. Waste flags are fixed by the notebook.")
    st.divider(); st.caption(f"Data folder: {folder}")
if not rooms: st.warning("Choose at least one room."); st.stop()

F=D[D.room_id.isin(rooms)&(D.date>=dates[0])&(D.date<=dates[1])].copy()
F["pred"]=(F.prob>=thr).astype(int)
W=WEEKS[WEEKS.room.isin(rooms)]

c=st.columns(5)
c[0].metric("Slots shown",f"{len(F):,}")
c[1].metric("Predicted occupied",f"{F.pred.mean():.1%}")
c[2].metric("Waste slots flagged",f"{int(F.waste_flag.sum()):,}")
c[3].metric("Flagged waste (est.)",f"{W.est_flagged_kWh.sum():,.0f} kWh")
c[4].metric("Waste share (est.)",f"{100*W.est_flagged_kWh.sum()/W.total_kWh.sum():.1f}%")
st.caption("kWh and share are whole-period estimates from the notebook for the selected rooms. They do not change with the date filter.")

t1,t2,t3,t4,t5,t6=st.tabs(["Overview","Room timeline","Heatmap","Energy waste","Models","About"])

with t1:
    a,b=st.columns(2)
    prof=F.assign(h=F.ts.dt.hour).groupby(["room_id","h"]).pred.mean().reset_index()
    prof["room"]=prof.room_id.map(ROOM_NAME)
    a.plotly_chart(px.line(prof,x="h",y="pred",color="room",title="Share of time occupied, by hour of day",
        labels={"h":"hour","pred":"share occupied"}),width="stretch")
    byroom=F.groupby("room_id").agg(occupied=("pred","mean"),waste=("waste_flag","sum")).reset_index(); byroom["room"]=byroom.room_id.map(ROOM_NAME)
    b.plotly_chart(px.bar(byroom,x="room",y="waste",title="Waste slots flagged (5 min each)",labels={"waste":"slots"}),width="stretch")
    daily=F.groupby("date").pred.mean().reset_index()
    st.plotly_chart(px.bar(daily,x="date",y="pred",title="Share of slots predicted occupied, by day",labels={"pred":"share occupied"}),width="stretch")

with t2:
    a,b=st.columns(2)
    room=a.selectbox("Room",rooms,format_func=ROOM_NAME.get,key="tl_room")
    days=sorted(F[F.room_id==room].date.unique())
    day=b.selectbox("Day",days,key="tl_day")
    g=F[(F.room_id==room)&(F.date==day)]
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=g.ts,y=g.prob,mode="lines",name="probability occupied",line=dict(color="#2a6fdb")))
    fig.add_hline(y=thr,line_dash="dash",line_color="gray",annotation_text=f"threshold {thr:.2f}")
    fig.update_layout(title=f"{ROOM_NAME[room]} - {day}: probability the room is occupied",yaxis=dict(range=[0,1]),height=300,margin=dict(t=50,b=20))
    st.plotly_chart(fig,width="stretch")
    en=go.Figure()
    for col,name in CIRCUITS.items():
        if col in g and g[col].notna().any(): en.add_trace(go.Scatter(x=g.ts,y=g[col],mode="lines",name=name))
    w=g[g.waste_flag]
    if len(w):
        top=max(g[c_].max() for c_ in CIRCUITS if c_ in g)
        en.add_trace(go.Scatter(x=w.ts,y=[top]*len(w),mode="markers",name="waste flagged",marker=dict(color="red",size=7,symbol="triangle-down")))
    en.update_layout(title="Electricity per 5 min (kWh) - red marks = on while the room is predicted empty",height=300,margin=dict(t=50,b=20))
    st.plotly_chart(en,width="stretch")
    sig=go.Figure()
    for col,name in [("indoor_co2","CO2 (ppm)"),("sound_pressure_level","Sound (dB)"),("wifi_connected_devices","Wi-Fi devices")]:
        if col in g: sig.add_trace(go.Scatter(x=g.ts,y=g[col],mode="lines",name=name,yaxis="y2" if col=="indoor_co2" else "y"))
    sig.update_layout(title="Signals the model reads",height=300,margin=dict(t=50,b=20),yaxis2=dict(overlaying="y",side="right",title="CO2 ppm"))
    st.plotly_chart(sig,width="stretch")
    st.caption(f"{int(w.shape[0])} waste slots flagged in this room on this day, {len(g)} slots shown.")

with t3:
    room=st.selectbox("Room",rooms,format_func=ROOM_NAME.get,key="hm_room")
    g=F[F.room_id==room]
    z=g.pivot_table(index="date",columns="hour",values="prob")
    fig=go.Figure(go.Heatmap(z=z.values,x=z.columns,y=[str(i) for i in z.index],colorscale="Blues",zmin=0,zmax=1,colorbar=dict(title="P(occupied)")))
    fig.update_layout(title=f"{ROOM_NAME[room]}: probability occupied (rows = days, columns = hour)",xaxis_title="hour of day",height=420)
    st.plotly_chart(fig,width="stretch")

with t4:
    a,b=st.columns(2)
    W2=W.assign(label="R"+W.room.astype(str)+" wk"+W.week.astype(str))
    long=W2.melt(id_vars="label",value_vars=["total_kWh","est_flagged_kWh","est_avoidable_with_ML_kWh"],var_name="what",value_name="kWh")
    long["what"]=long.what.map({"total_kWh":"Total energy","est_flagged_kWh":"Flagged waste","est_avoidable_with_ML_kWh":"Avoidable with ML control"})
    a.plotly_chart(px.bar(long,x="label",y="kWh",color="what",barmode="group",title="Energy per room and week"),width="stretch")
    b.plotly_chart(px.bar(W2,x="label",y="est_waste_share_%",title="Waste share of total energy (%)"),width="stretch")
    st.subheader("Illustrative cost and emissions")
    x,y_=st.columns(2)
    tariff=x.number_input("Electricity price (S$ per kWh)",0.0,2.0,0.30,0.01); ef=y_.number_input("Emission factor (kg CO2 per kWh)",0.0,2.0,0.41,0.01)
    k=W.est_avoidable_with_ML_kWh.sum()
    m=st.columns(3); m[0].metric("Avoidable energy",f"{k:,.0f} kWh"); m[1].metric("Cost (illustrative)",f"S$ {k*tariff:,.0f}"); m[2].metric("CO2 (illustrative)",f"{k*ef:,.0f} kg")
    st.subheader("Days with most flagged waste")
    top=F[F.waste_flag].groupby(["room_id","date"]).size().rename("flagged_slots").reset_index()
    top["room"]=top.room_id.map(ROOM_NAME); top["hours_flagged"]=(top.flagged_slots*5/60).round(1)
    st.dataframe(top.sort_values("flagged_slots",ascending=False).head(10)[["room","date","flagged_slots","hours_flagged"]],hide_index=True,width="stretch")
    st.dataframe(W.rename(columns={"est_waste_share_%":"waste_share_%"}).round(2),hide_index=True,width="stretch")
    st.caption("All waste figures are estimates on predicted occupancy. Cost and CO2 use the prices above and are illustrative only.")

with t5:
    if METRICS is None:
        st.info("No model_metrics.csv found. It is written by final_v2.ipynb. Copy it next to app.py to see the model comparison.")
    else:
        M=METRICS.set_index("model")
        chosen=st.multiselect("Metrics",[c_ for c_ in M.columns],default=["macro_F1","macro_F1_tuned"])
        if chosen:
            st.plotly_chart(px.bar(M[chosen].reset_index().melt(id_vars="model"),x="model",y="value",color="variable",barmode="group",title="Forward-validated scores (earlier dates train, later dates test)"),width="stretch")
        st.dataframe(M.round(4),width="stretch")
        st.caption("Scores come from labelled November to early December weeks. The test period has no public labels.")
        img=pick(folder,"evaluation_plots",".png")
        if img: st.image(str(img),caption="Confusion matrix, ROC, precision-recall and calibration curves from the notebook",width="stretch")

with t6:
    st.markdown("""
**How it works.** Every row is one room at one 5-minute time. A model reads CO2, sound, Wi-Fi, humidity, temperature and recent history, and gives the chance the room is occupied.
A slot is flagged as **waste** when the room is predicted empty and lighting, fan or plug-load energy is well above its normal night-time standby level.

**Limits to keep in mind**
- The true answers for the test dates are hidden, so this dashboard shows predictions. It cannot show accuracy for those days.
- Waste and savings are estimates, not metered savings.
- Only September to December in Singapore is covered. Other seasons are untested.
- Before switching anything off automatically, keep a delay and a manual override. Some occupied slots are wrongly predicted empty.
""")
