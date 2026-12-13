from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from analysis import CATEGORY_LABELS, SENTIMENT_LABELS, analyze_reviews, dataset_hash, load_reviews
from agent import ask_agent
from tools import get_statistics, get_top_complaints

load_dotenv()
st.set_page_config(page_title="FeedbackIQ", page_icon="☕", layout="wide")

COLORS = {"surface": "#FFFFFF", "text": "#18181B", "bar": "#52647B", "amber": "#946200"}
SENTIMENT_COLORS = {"Olumlu": "#16803C", "Olumsuz": "#C2413A", "Nötr": "#667085", "Karma": "#946200"}
CHART_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor=COLORS["surface"], plot_bgcolor=COLORS["surface"],
    font=dict(family="Inter, Arial, sans-serif", color=COLORS["text"], size=14),
    margin=dict(t=58, b=24, l=18, r=18),
    title=dict(font=dict(size=16, color=COLORS["text"])),
    hoverlabel=dict(bgcolor=COLORS["text"], font_color="white"),
)


def style_chart(fig, height=330):
    fig.update_layout(**CHART_LAYOUT, height=height)
    if fig.data[0].type == "pie":
        fig.update_traces(textinfo="none", hovertemplate="%{label} · %{value} yorum<extra></extra>")
        fig.update_layout(legend=dict(orientation="h", y=-0.06, x=0.5, xanchor="center"))
        fig.add_annotation(text=f"{sum(fig.data[0].values)} yorum", showarrow=False, font_size=15)
    else:
        fig.update_traces(hovertemplate=("%{y} · %{x} yorum" if fig.data[0].orientation == "h" else "%{x} · %{y} yorum") + "<extra></extra>")
    fig.update_xaxes(showline=False, gridcolor="#EEF2F6", zeroline=False)
    fig.update_yaxes(showline=False, gridcolor="#EEF2F6", zeroline=False)
    return fig


def init_state():
    defaults = {"raw_frame": None, "analysis_frame": None, "data_hash": None, "usage": {"input_tokens": 0, "output_tokens": 0, "api_calls": 0}, "chat": [], "tool_history": [], "suggestions": {}}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def add_usage(values):
    for key in st.session_state.usage:
        st.session_state.usage[key] += values.get(key, 0)


def kpi(label, value, note=""):
    st.markdown(
        f"<div class='kpi'><div class='kpi-label'>{label}</div>"
        f"<div class='kpi-value'>{value}</div><div class='kpi-note'>{note}</div></div>",
        unsafe_allow_html=True,
    )


def render_dashboard(frame):
    branches = ["Tüm şubeler"] + sorted(frame["branch"].unique().tolist())
    selected = st.selectbox("Şube filtresi", branches, key="branch_filter")
    branch = None if selected == "Tüm şubeler" else selected
    scoped = frame if branch is None else frame[frame["branch"] == branch]
    stats = get_statistics(frame, branch)
    complaint_rate = stats["complaint_rate"]
    positive_rate = round(float((scoped["sentiment"] == "POS").mean() * 100), 1) if len(scoped) else 0
    negative_rate = round(float((scoped["sentiment"] == "NEG").mean() * 100), 1) if len(scoped) else 0
    rating = stats.get("average_rating", "—")
    st.text(f"{selected} · {len(scoped)} yorum")
    c1, c2, c3, c4, c5 = st.columns(5, gap="small")
    with c1: kpi("Toplam yorum", len(scoped), "Seçili kapsam")
    with c2: kpi("Ortalama puan", rating, "Puan yok" if rating == "—" else "5 üzerinden")
    with c3: kpi("Olumlu", f"%{positive_rate}", "Yorumların payı")
    with c4: kpi("Olumsuz", f"%{negative_rate}", "Yorumların payı")
    with c5: kpi("Şikâyet oranı", f"%{complaint_rate}", f"{stats['complaint_count']} yorum")

    st.markdown("### Deneyim görünümü")
    left, right = st.columns(2)
    with left:
        sentiment = scoped["sentiment_label"].value_counts().rename_axis("Duygu").reset_index(name="Yorum")
        fig = px.pie(sentiment, names="Duygu", values="Yorum", hole=0.58, color="Duygu", color_discrete_map=SENTIMENT_COLORS, title="Duygu dağılımı")
        fig.update_layout(showlegend=True, legend_title_text="")
        style_chart(fig)
        st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False, "responsive": True})
    with right:
        categories = scoped["category_label"].value_counts().rename_axis("Kategori").reset_index(name="Yorum")
        fig = px.bar(categories, x="Yorum", y="Kategori", orientation="h", title="Kategori dağılımı", color_discrete_sequence=[COLORS["bar"]])
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        style_chart(fig)
        st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False, "responsive": True})

    left, right = st.columns(2)
    with left:
        if "rating" in scoped.columns and scoped["rating"].notna().any():
            ratings = scoped["rating"].dropna().astype(int).value_counts().reindex(range(1, 6), fill_value=0).rename_axis("Yıldız").reset_index(name="Yorum")
            fig = px.bar(ratings, x="Yıldız", y="Yorum", title="Yıldız dağılımı", color_discrete_sequence=[COLORS["amber"]])
            fig.update_layout(xaxis={"dtick": 1})
            style_chart(fig)
            st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False, "responsive": True})
        else:
            st.info("Bu veri setinde puan bilgisi olmadığı için yıldız grafiği gösterilemiyor.")
    with right:
        complaint = scoped["complaint"].map({True: "Şikâyet var", False: "Şikâyet yok"}).value_counts().rename_axis("Durum").reset_index(name="Yorum")
        fig = px.bar(complaint, x="Durum", y="Yorum", title="Şikâyet dağılımı", color="Durum", color_discrete_map={"Şikâyet var": "#C2413A", "Şikâyet yok": "#16803C"})
        fig.update_layout(showlegend=False)
        style_chart(fig)
        st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False, "responsive": True})

    if branch is None:
        st.markdown("### Şube karşılaştırması")
        comparison = pd.DataFrame(stats["branches"]).rename(columns={
            "branch": "Şube", "review_count": "Yorum", "average_rating": "Ort. puan",
            "positive_rate": "Olumlu %", "negative_rate": "Olumsuz %", "complaint_rate": "Şikâyet %",
        })
        st.dataframe(comparison, width="stretch", hide_index=True, height=235)

    st.markdown("### En sık karşılaşılan problemler")
    complaints = get_top_complaints(frame, branch, 3)
    if not complaints:
        st.info("Bu kapsamda şikâyet bulunamadı.")
    else:
        for problem in complaints:
            with st.container(border=True):
                st.write(f"**{problem['category']}** — {problem['count']} şikâyet · %{problem['rate']}")
                for example in problem["examples"]:
                    st.caption(f"“{example}”")


def main():
    init_state()
    default_path = Path(__file__).parent / "data" / "starbucks_reviews_71.csv"
    if st.session_state.raw_frame is None and default_path.exists():
        st.session_state.raw_frame = load_reviews(str(default_path), default_path.name)
    st.html("""
    <style>
    .stMainBlockContainer {max-width:1440px;padding:4rem 4% 3rem}
    [data-testid="stSidebar"] {border-right:1px solid #e4e4e7}
    .brand {display:flex;align-items:center;gap:12px;font-size:32px;font-weight:750;letter-spacing:-1px}
    .mark {display:flex;align-items:end;justify-content:center;gap:3px;background:#ffd43b;
           width:40px;height:40px;padding:9px;border-radius:12px;box-sizing:border-box}
    .mark i {background:#18181b;width:5px;height:45%;border-radius:3px}
    .mark i:nth-child(2) {height:100%}
    .mark i:last-child {height:72%}
    .intro,.kpi-label,.kpi-note,.usage {color:#52525b;line-height:1.5}
    .intro {margin:6px 0 18px;font-size:16px}
    .usage {display:flex;justify-content:space-between;padding:10px 0;border-bottom:1px solid #e4e4e7}
    .usage strong {color:#18181b;font-variant-numeric:tabular-nums}
    .kpi {border:1px solid #e4e4e7;border-radius:10px;padding:16px;min-height:138px}
    .kpi-label,.kpi-note {font-size:14px}
    .kpi-value {font-size:clamp(22px,2vw,30px);font-weight:700;margin:6px 0}
    .stApp h3 {font-size:22px}
    .stTabs [role=tab] {color:#52525b}
    .stTabs [aria-selected=true] p {color:#18181b;font-weight:700}
    .stTabs [role=tab]:focus-visible {outline:2px solid #18181b;outline-offset:-2px}
    :is(.st-key-run_analysis,.st-key-upload,.st-key-question) button:not([aria-label*="Remove"]) {
        background:#ffd43b;color:#18181b;border:1px solid #ad8200;border-radius:8px;
        min-height:44px;min-width:44px;font-weight:600}
    :is(.st-key-run_analysis,.st-key-upload,.st-key-question) button:hover:not(:disabled) {background:#ffc107;color:#18181b}
    :is(.st-key-run_analysis,.st-key-upload,.st-key-question) button:active:not(:disabled) {background:#eab308}
    :is(.st-key-run_analysis,.st-key-upload,.st-key-question) button:focus-visible {outline:3px solid #18181b;outline-offset:2px}
    :is(.st-key-run_analysis,.st-key-upload,.st-key-question) button:disabled {background:#fef3c7;color:#52525b}
    @media(max-width:800px){
      .stMainBlockContainer {padding:4rem 16px 2rem}
      .stTabs [role=tablist] {gap:14px}
      .stTabs [role=tab] p {font-size:14px}
      .kpi {min-height:0}
    }
    </style>
    """)
    st.html("""<div class="brand" role="heading" aria-level="1">
        <span class="mark" aria-hidden="true"><i></i><i></i><i></i></span>FeedbackIQ</div>
        <div class="intro">Müşteri yorumlarını analiz edin, şubeleri karşılaştırın ve sık tekrarlanan sorunları keşfedin.</div>""")
    with st.sidebar:
        st.subheader("Veri kaynağı")
        st.write("Örnek veriyi kullanın veya kendi dosyanızı yükleyin.")
        uploaded = st.file_uploader("CSV veya Excel dosyası", key="upload", type=["csv", "xlsx", "xls"])
        st.caption("En fazla 100 yorum. Zorunlu sütunlar: branch ve review.")
        if uploaded:
            try:
                frame = load_reviews(uploaded.getvalue(), uploaded.name)
                st.session_state.raw_frame = frame
                st.success(f"{len(frame)} yorum yüklendi")
            except Exception as error:
                st.error(str(error))
        st.divider()
        st.subheader("API kullanımı")
        for label, key in [("İstek sayısı", "api_calls"), ("Girdi tokenı", "input_tokens"), ("Çıktı tokenı", "output_tokens")]:
            st.html(f'<div class="usage">{label}<strong>{st.session_state.usage[key]}</strong></div>')
    tabs = st.tabs(["Veri yükleme", "Dashboard", "Asistan"])
    with tabs[0]:
        st.subheader("Veri ön izlemesi")
        if st.session_state.raw_frame is None:
            st.info("Başlamak için CSV/XLSX dosyanızı yükleyin veya hazır Starbucks veri setini kullanın.")
        else:
            raw = st.session_state.raw_frame
            st.write(f"{len(raw)} yorum · {raw['branch'].nunique()} şube · İlk {min(10, len(raw))} yorum gösteriliyor")
            st.dataframe(
                raw.head(10),
                column_config={
                    "branch": "Şube", "rating": "Puan", "review_id": "No",
                    "review": st.column_config.TextColumn("Yorum", width="large"),
                },
                width="stretch", hide_index=True,
            )
            current_hash = dataset_hash(st.session_state.raw_frame)
            st.caption(f"Veri kimliği: `{current_hash}`")
            if st.button("Analizi başlat", type="primary", key="run_analysis"):
                if st.session_state.data_hash == current_hash and st.session_state.analysis_frame is not None:
                    st.success("Bu veri seti bu oturumda zaten analiz edildi.")
                else:
                    try:
                        from google import genai
                        with st.spinner("Yorumlar 25'lik gruplar halinde analiz ediliyor..."):
                            result, usage = analyze_reviews(genai.Client(api_key=os.getenv("GEMINI_API_KEY")), st.session_state.raw_frame, os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
                        st.session_state.analysis_frame = result
                        st.session_state.data_hash = current_hash
                        st.session_state.usage = usage
                        st.success("Analiz tamamlandı.")
                    except Exception as error:
                        st.error(f"Analiz başarısız: {error}")
    with tabs[1]:
        if st.session_state.analysis_frame is None:
            st.subheader("Şube performansı")
            st.write("Grafikleri ve şube karşılaştırmasını görmek için Veri yükleme sekmesinde analizi başlatın.")
        else:
            render_dashboard(st.session_state.analysis_frame)
    with tabs[2]:
        if st.session_state.analysis_frame is None:
            st.subheader("Yorumlar hakkında soru sorun")
            st.write("Önce Veri yükleme sekmesinde analizi başlatın. Ardından en sık görülen şikâyetleri sorabilirsiniz.")
        else:
            st.subheader("Yorumlar hakkında soru sorun")
            for message in st.session_state.chat:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
            question = st.chat_input("Müşteriler en çok neden şikâyet ediyor?", key="question")
            if question:
                st.session_state.chat.append({"role": "user", "content": question})
                try:
                    from google import genai
                    answer, calls, usage = ask_agent(genai.Client(api_key=os.getenv("GEMINI_API_KEY")), st.session_state.analysis_frame, question, os.getenv("GEMINI_AGENT_MODEL", "gemini-2.5-flash"), st.session_state.chat[:-1])
                    st.session_state.chat.append({"role": "assistant", "content": answer})
                    st.session_state.tool_history.extend(calls)
                    add_usage(usage)
                    st.rerun()
                except Exception as error:
                    st.error(f"Asistan yanıtı alınamadı: {error}")
            if st.session_state.tool_history:
                with st.expander("İşlem geçmişi"):
                    st.json(st.session_state.tool_history)


if __name__ == "__main__":
    main()
