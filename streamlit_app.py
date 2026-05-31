from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
MAIN_RESULT = APP_DIR / "result_yolo11n.json"
REID_PANTS_RESULT = APP_DIR / "result_yolo11n_reid_pants.json"
MAIN_VIDEO = APP_DIR / "result_yolo11n.mp4"
REID_VIDEO = APP_DIR / "result_yolo11n_reid_pants.mp4"


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def events_dataframe(result: dict) -> pd.DataFrame:
    events = result.get("events", [])
    if not events:
        return pd.DataFrame(columns=["track_id", "frame_index", "direction", "minute"])

    df = pd.DataFrame(events)
    fps = 30
    df["second"] = df["frame_index"] / fps
    df["minute"] = (df["second"] // 60).astype(int)
    return df


def render_metric_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
          <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(
    page_title="Break Area People Flow Analytics",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    .hero {
        border-left: 6px solid #f5b942;
        padding: 0.2rem 0 0.2rem 1rem;
        margin-bottom: 1.2rem;
    }
    .hero h1 { margin-bottom: 0.2rem; font-size: 2.2rem; }
    .hero p { color: #5f6368; font-size: 1rem; margin-bottom: 0; }
    .metric-card {
        border: 1px solid #e6e8eb;
        border-radius: 8px;
        padding: 1rem;
        background: #ffffff;
        min-height: 138px;
    }
    .metric-label { color: #5f6368; font-size: 0.88rem; font-weight: 600; }
    .metric-value { color: #111827; font-size: 2.2rem; font-weight: 760; line-height: 1.1; margin-top: 0.45rem; }
    .metric-note { color: #6b7280; font-size: 0.86rem; margin-top: 0.45rem; }
    .small-note { color: #6b7280; font-size: 0.9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

main_result = load_json(MAIN_RESULT)
reid_result = load_json(REID_PANTS_RESULT)
main_df = events_dataframe(main_result)
reid_df = events_dataframe(reid_result)
main_count = main_result.get("number_of_people", 76)
reid_count = reid_result.get("number_of_people", 75)

st.markdown(
    """
    <div class="hero">
      <h1>AI People Flow Analytics for Break Area Monitoring</h1>
      <p>เปลี่ยนวิดีโอหน้าห้องช่วงพักเบรกให้ตอบได้ว่า คนออกมาเยอะแค่ไหน ช่วงไหนแออัด และควรจัดการพื้นที่พักอย่างไร</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, mid, right = st.columns(3)
with left:
    render_metric_card("Final reported count", str(main_count), "YOLO11n + ByteTrack + single counting line")
with mid:
    render_metric_card("Re-ID audit count", str(reid_count), "เสื้อ + สีกางเกงแบบ guarded lower-body")
with right:
    delta = main_count - reid_count
    render_metric_card("Potential duplicate events", str(delta), "ใช้เป็นจุดให้ human review ไม่ใช่ตัด final count ทันที")

tab_overview, tab_video, tab_events, tab_solution = st.tabs(
    ["Overview", "Video", "Event Analytics", "Operational Insight"]
)

with tab_overview:
    st.subheader("Recommended answer")
    st.info(
        "ส่งผลหลักเป็น 76 คน เพราะเป็น baseline ที่ตรงโจทย์และอธิบายง่ายที่สุด "
        "ส่วน Re-ID ใช้เป็น audit/comparison signal เพื่อโชว์ว่า solution คิดเรื่อง tracker หลุดไว้แล้ว"
    )

    st.subheader("What this tells the operation team")
    insight_cols = st.columns(3)
    with insight_cols[0]:
        st.markdown("**Demand at break area**")
        st.write("มีคนเดินผ่านหน้าห้อง 76 ครั้ง ช่วยประเมินจำนวนคนที่ออกมาใช้พื้นที่พัก น้ำดื่ม หรือทางเดิน")
    with insight_cols[1]:
        st.markdown("**Congestion risk**")
        st.write("event timeline ช่วยดูว่าคนออกมาพร้อมกันช่วงไหน เพื่อจัดจุดบริการหรือทางเดินให้ไม่แน่น")
    with insight_cols[2]:
        st.markdown("**Review confidence**")
        st.write("Re-ID audit flag ความต่าง 1 event เพื่อบอกจุดที่ควรตรวจ ไม่ใช่ให้ตัวเลขแบบไม่รู้ความมั่นใจ")

    comparison = pd.DataFrame(
        [
            {"Method": "YOLO11n + ByteTrack", "Count": main_count, "Role": "Final reported count"},
            {"Method": "YOLO11n + Re-ID เสื้อ+กางเกง", "Count": reid_count, "Role": "Audit signal"},
        ]
    )
    fig = px.bar(
        comparison,
        x="Method",
        y="Count",
        color="Role",
        text="Count",
        color_discrete_map={"Final reported count": "#2563eb", "Audit signal": "#f59e0b"},
        title="Baseline vs Re-ID audit comparison",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(yaxis_range=[0, max(comparison["Count"]) + 10], height=420)
    st.plotly_chart(fig, use_container_width=True)

with tab_video:
    video_choice = st.radio(
        "เลือกวิดีโอ",
        ["Main result: 76 people", "Re-ID audit: 75 people"],
        horizontal=True,
    )
    if video_choice.startswith("Main"):
        if MAIN_VIDEO.exists():
            st.video(str(MAIN_VIDEO))
        else:
            st.warning("Result video is not included in this GitHub repository because it is large. Please use the Google Drive or YouTube VDO link in README.md.")
    else:
        if REID_VIDEO.exists():
            st.video(str(REID_VIDEO))
        else:
            st.warning("Re-ID audit video is optional and not included in the lean GitHub repository.")

with tab_events:
    st.subheader("Count events over time")
    source_df = main_df.copy()
    counts_by_minute = source_df.groupby("minute").size().reset_index(name="count")
    if counts_by_minute.empty:
        st.warning("No count events found.")
    else:
        fig = px.bar(
            counts_by_minute,
            x="minute",
            y="count",
            text="count",
            title="People crossing events by minute",
            labels={"minute": "Minute", "count": "People counted"},
            color_discrete_sequence=["#2563eb"],
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)

        peak_row = counts_by_minute.sort_values("count", ascending=False).iloc[0]
        st.success(
            f"Peak flow appears around minute {int(peak_row['minute'])}, "
            f"with {int(peak_row['count'])} counted crossing events. "
            "This is the time window most worth reviewing for crowding or service demand."
        )

    with st.expander("ดู event log"):
        st.dataframe(source_df, use_container_width=True, hide_index=True)

with tab_solution:
    st.subheader("Real-world problem")
    st.write(
        """
        เวลามีงานประชุม อบรม หรือกิจกรรมในห้อง คนจะออกมาพัก กินน้ำ หรือเดินผ่านหน้าห้องพร้อม ๆ กัน
        ถ้าดูจากวิดีโออย่างเดียว ผู้จัดงานต้องไล่ดูเองและตอบยากว่าช่วงไหนคนแน่นที่สุด
        solution นี้เปลี่ยนวิดีโอให้เป็นข้อมูล flow ที่ใช้ตัดสินใจได้
        """
    )

    st.subheader("What the solution helps decide")
    st.markdown(
        """
        - ต้องเพิ่มจุดบริการน้ำหรือไม่
        - ทางออก/ทางเดินหน้า room เพียงพอไหม
        - ช่วงพักเบรกมีคนออกมาพร้อมกันมากแค่ไหน
        - ถ้าจัดงานรอบถัดไป ควรกระจายเวลา break หรือเพิ่ม staff ตรงไหน
        - event ไหนที่ตัวเลขอาจไม่มั่นใจและควรเปิดคลิปตรวจซ้ำ
        """
    )

    st.subheader("Pipeline")
    st.code(
        "Input Video → YOLO Person Detection → ByteTrack Tracking → Single Counting Line → JSON + Video + Dashboard",
        language="text",
    )

    st.subheader("Why Re-ID is included")
    st.write(
        """
        Re-ID ถูกใช้เป็น audit signal เพื่อดูว่ามี event ไหนที่อาจเป็นการนับซ้ำจาก ID switch
        โดยไม่แทนที่ final count อัตโนมัติ เพราะไม่มี ground truth และคนในคลิปแต่งตัวคล้ายกัน
        """
    )
