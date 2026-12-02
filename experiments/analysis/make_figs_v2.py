"""v2 figures: angle axis zoomed to sitting range; stand-up block greyed (camera unreliable, ignored by fusion). Real data only.

    python experiments/analysis/make_figs_v2.py [input_dir] [output_dir]

input_dir holds influx_{seat,camera,events}_20261119.csv (default data/exports, gitignored);
output_dir defaults to input_dir. experiments/sample/fig_session is a small downsampled copy.
"""
import sys
from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
REPO=Path(__file__).resolve().parents[2]
IN_DIR=Path(sys.argv[1]) if len(sys.argv)>1 else REPO/'data'/'exports'
OUT_DIR=Path(sys.argv[2]) if len(sys.argv)>2 else IN_DIR
OUT_DIR.mkdir(parents=True,exist_ok=True)
D=str(IN_DIR)+'/'; O=str(OUT_DIR)+'/'
def load(f):
    d=pd.read_csv(D+f).drop(columns=['Unnamed: 0','result','table','_start','_stop'],errors='ignore')
    d['_time']=pd.to_datetime(d['_time'],format='ISO8601')
    d['tms']=(d['_time']-pd.Timestamp('1970-01-01',tz='UTC'))//pd.Timedelta('1ms'); return d
s,c,e=load('influx_seat_20261119.csv'),load('influx_camera_20261119.csv'),load('influx_events_20261119.csv')
SIT=['upright leaning back','upright not leaning','sitting far back','slouch','slouch + leg jiggle']
ORDER=SIT+['stand up']
COL=dict(zip(ORDER,['#2a9d8f','#8ab17d','#e9c46a','#f4a261','#e76f51','#adb5bd']))
SID='spreader_20261119_220811'
ev=e[e.session_id==SID].sort_values('tms')
starts={r.label:r.tms for r in ev.itertuples() if r.state=='start'}; stops={r.label:r.tms for r in ev.itertuples() if r.state=='stop'}
cc=c[c.session_id==SID].sort_values('tms').copy(); t0=cc.tms.min(); t_end=stops['stand up']+3000
ss=s[(s.session_id==SID)&(s.rx_ms>=t0)&(s.rx_ms<=t_end)].sort_values('rx_ms')
sec=lambda t:(t-t0)/1000
sitang=cc[cc.label.isin(SIT)].es_angle_deg.dropna()
lo,hi=np.floor(sitang.quantile(.005))-2,np.ceil(sitang.quantile(.995))+3   # zoom from sitting percentiles
stand0,stand1=sec(starts['stand up']),sec(t_end)
# ---- fig A v2
fig,ax=plt.subplots(3,1,figsize=(13,8.2),sharex=True,gridspec_kw={'height_ratios':[1.6,1,1]})
sitc=cc[cc.tms<starts['stand up']]
ax[0].plot(sec(sitc.tms),sitc.es_angle_deg,'.',ms=1.6,color='#9a9a9a',alpha=.6,label='raw per frame (25 Hz)')
roll=sitc.set_index('tms').es_angle_deg.rolling(25,min_periods=5,center=True).median()
ax[0].plot(sec(roll.index.values),roll.values,color='k',lw=1.6,label='1 s rolling median')
ax[0].axhline(35,ls='--',color='#c1121f',lw=1); ax[0].text(1,35.5,'early candidate 35°, superseded by the frozen 13.0° rule',color='#c1121f',fontsize=8)
ax[0].axhline(32,ls=':',color='#555',lw=1); ax[0].text(1,32.3,'earlier working threshold ~32°',color='#555',fontsize=8)
ax[0].set_ylim(lo,hi); ax[0].set_ylabel(f'Ear–shoulder angle (°)\naxis {lo:.0f}–{hi:.0f}° (sitting 0.5–99.5 pct)')
ax[0].legend(loc='upper left',fontsize=8,bbox_to_anchor=(0,0.93))
ax[1].plot(sec(ss.rx_ms),ss.seat_raw,color='#d62828',lw=1); ax[1].set_ylabel('Seat FSR (raw)')
ax[1].axhline(4095,ls=':',color='#d62828',lw=.8); ax[1].text(1,3950,'4095 = ADC saturation',fontsize=7.5,color='#d62828',va='top')
ax[2].plot(sec(ss.rx_ms),ss.back_raw,color='#1d3557',lw=1); ax[2].set_ylabel('Backrest FSR (raw)')
for a in (ax[1],ax[2]): a.set_ylim(-150,4400)
for a in ax:
    for l in SIT: a.axvspan(sec(starts[l]),sec(stops[l]),color=COL[l],alpha=.28,lw=0)
    a.axvspan(stand0,stand1,facecolor='#dee2e6',hatch='//',edgecolor='#adb5bd',lw=0,alpha=.8)
    for l in ORDER: a.axvline(sec(starts[l]),color='white',lw=1.5)
for l in SIT:
    ax[0].text((sec(starts[l])+sec(stops[l]))/2,hi+0.4,l,ha='center',va='bottom',fontsize=9,fontweight='bold',color='#333')
ax[0].text((stand0+stand1)/2,hi+0.4,'stand up',ha='center',va='bottom',fontsize=9,fontweight='bold',color='#666')
ax[0].text((stand0+stand1)/2,(lo+hi)/2,'camera unreliable\nwhen standing;\nignored by fusion\n(both FSR = 0)',ha='center',va='center',fontsize=8.5,color='#333',bbox=dict(fc='white',ec='#adb5bd'))
ax[0].text(sec(t0)+0.5,lo+0.6,'prep (unlabelled)',fontsize=7.5,color='#666')
ax[2].set_xlabel('Time since camera start (s) — session 2026-11-19 22:08 (London), 40 s per posture, one person')
fig.suptitle('Camera angle vs seat/backrest pressure on one time axis (after spreader plate) — v2, angle axis zoomed',y=1.01)
fig.tight_layout(); fig.savefig(O+'fig_a_timeline_v2.png',dpi=160,bbox_inches='tight'); plt.close(fig)
# aligned
a_=cc; b_=s[s.session_id==SID].sort_values('rx_ms')
m=pd.merge_asof(a_,b_[['rx_ms','seat_raw','back_raw']].rename(columns={'rx_ms':'srx'}),left_on='tms',right_on='srx',direction='nearest',tolerance=150)
lab=m[m.label.isin(SIT)]
# ---- fig B v2
fig,ax=plt.subplots(1,3,figsize=(15,5))
data=[lab[lab.label==l].es_angle_deg.dropna() for l in SIT]
bp=ax[0].boxplot(data,patch_artist=True,showfliers=False,whis=(5,95))
for p,l in zip(bp['boxes'],SIT): p.set_facecolor(COL[l])
for i,d in enumerate(data,1): ax[0].text(i,d.quantile(.95)+0.6,f'mean {d.mean():.1f}°',ha='center',fontsize=7.5)
ax[0].axhline(35,ls='--',color='#c1121f',lw=1); ax[0].set_ylim(lo,hi)
ax[0].set_title('Ear–shoulder angle (°), sitting postures only\nbox = IQR, whiskers = 5–95 pct; label = mean',fontsize=9.5)
ax[0].set_xticks(range(1,6)); ax[0].set_xticklabels([l.replace(' + ','\n+ ').replace('upright ','upright\n').replace('sitting ','sitting\n') for l in SIT],fontsize=7.5)
sl=ss[ss.label.isin(ORDER)]
for i,(fld,tt) in enumerate([('seat_raw','Seat FSR, mean ± SD (raw)'),('back_raw','Backrest FSR, mean ± SD (raw)')],1):
    g=sl.groupby('label')[fld].agg(['mean','std']).reindex(ORDER)
    ax[i].bar(range(1,7),g['mean'],yerr=g['std'],color=[COL[l] for l in ORDER],capsize=3)
    for j,v in enumerate(g['mean'],1): ax[i].text(j,v+60,f'{v:.0f}',ha='center',fontsize=7.5)
    ax[i].set_title(tt,fontsize=9.5); ax[i].set_ylim(0,4500); ax[i].set_xticks(range(1,7))
    ax[i].set_xticklabels([l.replace(' + ','\n+ ').replace('upright ','upright\n').replace('sitting ','sitting\n') for l in ORDER],fontsize=7.5)
fig.suptitle('Per-posture summary (after spreader plate, 40 s each, one person) — v2',y=1.02)
fig.text(0.5,-0.04,'Stand-up excluded from the angle panel: only 201 of 788 frames had a pose and they ranged −25° to 173°; fusion ignores the camera when both FSR = 0.',ha='center',fontsize=8)
fig.tight_layout(); fig.savefig(O+'fig_b_per_label_v2.png',dpi=160,bbox_inches='tight'); plt.close(fig)
# ---- fig C v2
v=lab.dropna(subset=['es_angle_deg','back_raw']); r=v[['es_angle_deg','back_raw']].corr().iloc[0,1]; rs=v[['es_angle_deg','seat_raw']].corr().iloc[0,1]
rng=np.random.default_rng(0)
fig,ax=plt.subplots(figsize=(8,5.8))
for l in SIT:
    q=v[v.label==l]; ax.scatter(q.back_raw+rng.uniform(-40,40,len(q)),q.es_angle_deg,s=6,alpha=.45,color=COL[l],label=f'{l} (n={len(q)})')
ax.axhline(35,ls='--',color='#c1121f',lw=1); ax.text(1800,35.4,'early candidate 35°, superseded by the frozen 13.0° rule',color='#c1121f',fontsize=8)
ax.set_ylim(lo,hi); ax.set_xlabel('Backrest FSR (raw, nearest seat sample ≤150 ms; ±40 jitter)'); ax.set_ylabel('Ear–shoulder angle (°)')
ax.set_title(f'Angle vs backrest pressure, sitting postures — r = {r:.2f} (n = {len(v)} frames)\nangle vs seat r = {rs:.2f}; stand-up excluded (camera unreliable); frames are not independent — v2',fontsize=9.5)
ax.legend(fontsize=7.5,markerscale=2,loc='upper right'); fig.tight_layout(); fig.savefig(O+'fig_c_scatter_angle_vs_back_v2.png',dpi=160); plt.close(fig)
print('axis',lo,hi,'r_sit',round(r,3),'rs_sit',round(rs,3),len(v))
