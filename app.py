import pickle

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(page_title="Machine Failure Prediction System", page_icon=":factory:", layout="wide")

MACHINES = {0: "Type L", 1: "Type M", 2: "Type H"}
DEMO_USERS = {
    "admin": "1234",
    "EMP1001": "maintain123",
    "EMP2048": "factory456",
    "ADMIN01": "admin789",
}


def inject_css(login_mode: bool = False) -> None:
    app_background = (
        "linear-gradient(180deg,rgba(24,34,143,.70),rgba(45,62,200,.55)),url('https://images.unsplash.com/photo-1565008447742-97f6f38c985c?auto=format&fit=crop&w=1800&q=80') center/cover fixed"
        if login_mode
        else "radial-gradient(circle at top left,rgba(45,62,200,.08),transparent 22%),linear-gradient(180deg,#fcfdff 0%,var(--bg) 100%)"
    )
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&display=swap');
        :root{--bg:#f5f7fc;--card:#ffffff;--line:#dde5f3;--navy:#18228f;--navy2:#2d3ec8;--text:#111827;--muted:#66748f;--green:#16a34a;--amber:#f59e0b;--red:#ef4444;}
        .stApp,[data-testid="stAppViewContainer"]{background:__APP_BACKGROUND__;font-family:'Manrope',sans-serif;color:var(--text);}
        .block-container{max-width:1260px;padding-top:1rem;padding-bottom:2rem;}
        header[data-testid="stHeader"]{background:transparent;}
        [data-testid="stToolbar"]{right:1rem;}
        section[data-testid="stSidebar"]{background:#fbfcff;border-right:1px solid var(--line);}
        .stTextInput input,.stSelectbox div[data-baseweb="select"]>div{min-height:54px;border-radius:16px!important;border:1px solid var(--line)!important;background:#f8faff!important;color:var(--text)!important;box-shadow:none!important;}
        .stSlider label p,.stTextInput label p,.stSelectbox label p{font-weight:700!important;color:var(--text)!important;}
        .stButton>button{min-height:52px;border-radius:18px;border:0;background:linear-gradient(135deg,var(--navy),var(--navy2));color:#fff;font-weight:800;box-shadow:0 12px 24px rgba(24,34,143,.16);}
        .login-stack{max-width:720px;margin:0 auto;display:flex;flex-direction:column;gap:1.25rem;}
        .hero-panel{background:linear-gradient(180deg,rgba(18,28,110,.84),rgba(30,47,160,.76));border-radius:34px;padding:3.2rem 3rem;box-shadow:0 22px 44px rgba(15,23,42,.24);color:#fff;min-height:420px;display:flex;flex-direction:column;justify-content:flex-end;backdrop-filter:blur(4px);}
        .hero-icon{width:92px;height:92px;border-radius:28px;background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.18);display:flex;align-items:center;justify-content:center;font-size:2rem;font-weight:800;margin-bottom:1.25rem;}
        .hero-title{margin:0;font-size:3.2rem;line-height:1.05;font-weight:800;max-width:560px;color:#ffffff;text-shadow:0 2px 14px rgba(0,0,0,.18);}
        .hero-sub{margin:.7rem 0 0;font-size:1.1rem;line-height:1.7;font-weight:700;color:rgba(255,255,255,.96);max-width:620px;text-shadow:0 1px 10px rgba(0,0,0,.16);}
        .card,.mini-card,.alert-card{background:var(--card);border:1px solid var(--line);box-shadow:0 10px 28px rgba(15,23,42,.06);}
        .login-stack [data-testid="stForm"]{background:rgba(255,255,255,.94)!important;border:2px solid #18228f!important;border-radius:28px!important;padding:1.6rem 1.7rem 1.25rem!important;box-shadow:0 12px 28px rgba(15,23,42,.10)!important;}
        .login-stack [data-testid="stForm"]>div{border:none!important;padding:0!important;background:transparent!important;}
        .login-stack .stTextInput{margin-bottom:.85rem;}
        .login-meta{padding:.2rem .2rem 0;}
        .card{border-radius:28px;padding:1.25rem 1.35rem;height:100%;}
        .mini-card{border-radius:22px;padding:1rem;text-align:center;}
        .section-label{margin:0 0 .45rem;color:white;font-size:.92rem;font-weight:800;text-transform:uppercase;letter-spacing:.08em;}
        .big-value{margin:.2rem 0 0;font-size:2.5rem;font-weight:800;color:var(--text);}
        .muted{color:#52627d;font-weight:600;}
        .pill{display:inline-flex;padding:.45rem .8rem;border-radius:10px;font-size:.78rem;font-weight:800;text-transform:uppercase;}
        .stable{background:#dcfce7;color:#166534;}
        .warning{background:#fef3c7;color:#92400e;}
        .critical{background:#fee2e2;color:#991b1b;}
        .topbar{background:var(--card);border:1px solid var(--line);border-radius:26px;padding:1rem 1.15rem;margin-bottom:1rem;box-shadow:0 10px 24px rgba(15,23,42,.05);}
        .topbar-title{margin:0;font-size:1.9rem;font-weight:800;color:var(--text);}
        .stats-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;margin-bottom:1rem;}
        .stat-num{margin:.25rem 0 0;font-size:2rem;font-weight:800;}
        .stat-label{margin:0;color:#607393;font-weight:700;text-transform:uppercase;}
        .note{margin-top:.8rem;padding:.85rem .95rem;border-radius:16px;background:#f4f7fd;color:var(--muted);font-weight:600;}
        .search-head{display:flex;justify-content:space-between;align-items:center;gap:1rem;margin-bottom:1rem;}
        .filter-row{display:flex;gap:.75rem;flex-wrap:wrap;margin:.8rem 0 1rem;}
        .chip{display:inline-flex;align-items:center;justify-content:center;padding:.65rem 1rem;border-radius:999px;border:1px solid var(--line);background:#fff;color:#5d6f8c;font-weight:700;}
        .chip.active{background:linear-gradient(135deg,var(--navy),var(--navy2));color:#fff;border-color:transparent;}
        .alert-card{border-radius:24px;padding:1.1rem 1.2rem;margin-bottom:1rem;}
        .alert-card.critical-border{border-color:#fecaca;background:linear-gradient(180deg,#fff8f8,#fff);}
        .alert-card.warning-border{border-color:#fde68a;background:linear-gradient(180deg,#fffdf7,#fff);}
        .row-between{display:flex;justify-content:space-between;align-items:center;gap:1rem;}
        .machine-name{margin:0;font-size:1.3rem;font-weight:800;color:var(--navy);}
        .prob{padding:.48rem .8rem;border-radius:10px;color:#fff;font-size:.84rem;font-weight:800;}
        .red{background:#ef2f2f;}.amber{background:#f59e0b;}.green{background:#0f9f6e;}
        .metric-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:.75rem;margin-top:1rem;padding-top:1rem;border-top:1px solid #edf1f8;}
        .metric-box{text-align:center;}.metric-box p{margin:0;}
        .metric-k{color:#6f819e;font-size:.86rem;font-weight:800;text-transform:uppercase;}
        .metric-v{margin-top:.2rem;color:var(--text);font-size:1.05rem;font-weight:800;}
        .foot{display:flex;justify-content:space-between;gap:1rem;margin-top:1rem;padding-top:1rem;border-top:1px solid #edf1f8;font-weight:700;}
        .status-online{display:inline-flex;align-items:center;gap:.5rem;color:white;font-weight:700;}
        .status-online::before{content:"";width:10px;height:10px;border-radius:50%;background:#22c55e;display:inline-block;}
        .login-stack .stCaption{color:#52627d !important;font-weight:600;}
        .login-stack .stCaption code{color:#18228f !important;background:#eef2ff !important;border-radius:8px;padding:.1rem .35rem;}
        @media (max-width:900px){.hero-panel,.login-panel{min-height:auto;}.hero-title{font-size:2.3rem;}.stats-grid,.metric-grid{grid-template-columns:1fr;}}
        </style>
        """.replace("__APP_BACKGROUND__", app_background),
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_resources():
    try:
        model = pickle.load(open("best_model.pkl", "rb"))
        scaler = pickle.load(open("scaler (2).pkl", "rb"))
        return model, scaler
    except Exception:
        return None, None


def init_state() -> None:
    defaults = {
        "authenticated": False,
        "user_id": "",
        "page": "Dashboard",
        "machine_type": 1,
        "air_temp": 300.0,
        "process_temp": 310.0,
        "rpm": 1500,
        "torque": 40.0,
        "wear": 5,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def infer_risk(model, scaler, row: np.ndarray) -> float:
    if model is not None and scaler is not None:
        scaled = scaler.transform(row)
        return float(model.predict_proba(scaled)[0][1] * 100)
    _, air_t, proc_t, rpm, torque, wear = row[0]
    score = 0.0
    score += max(0.0, (proc_t - air_t - 8) / 25) * 0.32
    score += max(0.0, (rpm - 1600) / 2300) * 0.24
    score += max(0.0, (torque - 45) / 60) * 0.24
    score += max(0.0, wear / 280) * 0.20
    return float(np.clip(score * 100, 0, 100))


def snapshot(model, scaler) -> dict:
    row = np.array(
        [[
            st.session_state.machine_type,
            st.session_state.air_temp,
            st.session_state.process_temp,
            st.session_state.rpm,
            st.session_state.torque,
            st.session_state.wear,
        ]],
        dtype=float,
    )
    risk = infer_risk(model, scaler, row)
    temp = st.session_state.process_temp - 273.15
    vibration = np.clip(0.55 + st.session_state.torque / 45 + st.session_state.wear / 180, 0.4, 8.8)
    pressure = np.clip(68 + st.session_state.torque * 0.55 + risk * 0.18, 50, 155)
    return {
        "risk": risk,
        "temp": temp,
        "vibration": vibration,
        "pressure": pressure,
        "power": st.session_state.torque * st.session_state.rpm * 0.0001047,
        "delta": st.session_state.process_temp - st.session_state.air_temp,
    }


def severity(risk: float) -> str:
    if risk >= 65:
        return "Critical"
    if risk >= 35:
        return "Warning"
    return "Stable"


def remember(data: dict) -> None:
    row = pd.DataFrame(
        [{
            "Timestamp": pd.Timestamp.now(),
            "Machine": MACHINES[st.session_state.machine_type],
            "Failure Probability (%)": data["risk"],
            "Temperature (C)": data["temp"],
            "Vibration (mm/s)": data["vibration"],
            "Pressure (psi)": data["pressure"],
            "Severity": severity(data["risk"]),
        }]
    )
    if "history" not in st.session_state:
        st.session_state.history = row
    else:
        st.session_state.history = pd.concat([st.session_state.history, row], ignore_index=True).tail(40)


def line_chart(x, y, color: str, fill: bool = False, second=None) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines+markers" if fill else "lines",
            line=dict(color=color, width=4 if fill else 3, shape="spline"),
            marker=dict(size=7 if fill else 0),
            fill="tozeroy" if fill else None,
            fillcolor="rgba(24,34,143,.08)" if fill else None,
        )
    )
    if second:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=second["y"],
                mode="lines",
                line=dict(color=second["color"], width=3, dash=second.get("dash", "solid")),
                yaxis=second.get("axis", "y"),
            )
        )
    fig.update_layout(
        height=235,
        margin=dict(l=0, r=0, t=8, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=not fill, gridcolor="#edf1f8", tickfont=dict(color="#8ba0bf")),
        yaxis=dict(showgrid=not fill, gridcolor="#edf1f8", visible=not fill),
        showlegend=False,
    )
    return fig


def risk_ring(risk: float) -> go.Figure:
    fig = go.Figure(
        go.Pie(
            values=[risk, max(0.01, 100 - risk)],
            hole=0.82,
            sort=False,
            marker=dict(colors=["#18228f", "#edf2fb"]),
            textinfo="none",
        )
    )
    fig.add_annotation(
        text=f"<b style='font-size:40px'>{risk:.0f}%</b><br><span style='font-size:16px;color:#66748f'>{severity(risk)}</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
    )
    fig.update_layout(height=280, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", showlegend=False)
    return fig


def render_login() -> None:
    _, center, _ = st.columns([0.18, 1, 0.18])
    with center:
        st.markdown("<div class='login-stack'>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="hero-panel">
                <div class="hero-icon">AI</div>
                <h1 class="hero-title">Machine Failure Prediction System</h1>
                <p class="hero-sub">Enterprise maintenance portal for machine health monitoring and failure prediction.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.form("login_form", clear_on_submit=False):
            st.markdown("<p class='section-label'>Username</p>", unsafe_allow_html=True)
            user = st.text_input("Username", value="", placeholder="Enter employee ID", label_visibility="collapsed")
            st.markdown("<p class='section-label' style='margin-top:1rem;'>Password</p>", unsafe_allow_html=True)
            password = st.text_input("Password", value="", placeholder="Enter secure password", type="password", label_visibility="collapsed")
            submitted = st.form_submit_button("Login To System", use_container_width=True)
            if submitted:
                if DEMO_USERS.get(user.strip()) == password:
                    st.session_state.authenticated = True
                    st.session_state.user_id = user.strip()
                    st.rerun()
                else:
                    st.error("Invalid username or password.")
        st.markdown("<div class='login-meta'><div style='margin-top:1rem' class='status-online'>System Status: Online</div>", unsafe_allow_html=True)
        st.caption("Use `admin` / `1234` for quick access.")
        st.markdown("</div></div>", unsafe_allow_html=True)


def render_topbar() -> None:
    left, right = st.columns([1.2, 1], gap="medium")
    with left:
        st.markdown(
            f"""
            <div class="topbar">
                <p class="topbar-title">Machine Health Portal</p>
                <p class="muted" style="margin:.35rem 0 0;">Operator: {st.session_state.user_id} | Active profile: {MACHINES[st.session_state.machine_type]}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        nav1, nav2, nav3 = st.columns(3)
        with nav1:
            if st.button("Dashboard", use_container_width=True):
                st.session_state.page = "Dashboard"
        with nav2:
            if st.button("Alerts", use_container_width=True):
                st.session_state.page = "Alerts"
        with nav3:
            if st.button("History", use_container_width=True):
                st.session_state.page = "History"


def render_dashboard(data: dict) -> None:
    sev = severity(data["risk"])
    pill = sev.lower()
    st.markdown(
        "<div class='stats-grid'><div class='mini-card'><div class='section-label'>Healthy</div><div class='stat-num'>42</div><p class='stat-label'>Systems</p></div><div class='mini-card'><div class='section-label'>Warning</div><div class='stat-num'>5</div><p class='stat-label'>Need Review</p></div><div class='mini-card'><div class='section-label'>Critical</div><div class='stat-num'>2</div><p class='stat-label'>Escalated</p></div></div>",
        unsafe_allow_html=True,
    )
    top_left, top_right = st.columns([1.05, 0.95], gap="medium")
    with top_left:
        st.markdown(
            f"<div class='card'><div class='row-between'><div><p class='section-label'>Overall Failure Probability</p><p class='big-value'>{data['risk']:.1f}%</p></div><span class='pill {pill}'>{sev}</span></div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(risk_ring(data["risk"]), use_container_width=True, config={"displayModeBar": False})
        st.markdown(f"<div class='note'>Estimated machine load is {data['power']:.1f} kW with thermal delta {data['delta']:.1f} K.</div></div>", unsafe_allow_html=True)
    with top_right:
        st.markdown(f"<div class='card'><p class='section-label'>Temperature (C)</p><p class='big-value'>{data['temp']:.1f}</p>", unsafe_allow_html=True)
        st.plotly_chart(line_chart(["12:00", "13:00", "14:00", "15:00", "16:00"], [data["temp"] - 1.8, data["temp"] - 1.1, data["temp"] + 0.2, data["temp"] - 0.8, data["temp"] + 1.4], "#18228f", fill=True), use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)
    bottom_left, bottom_right = st.columns(2, gap="medium")
    with bottom_left:
        st.markdown(f"<div class='card'><p class='section-label'>Vibration (mm/s)</p><p class='big-value'>{data['vibration']:.2f}</p>", unsafe_allow_html=True)
        st.plotly_chart(
            line_chart(
                list(range(12)),
                np.array([0.35, 0.38, 0.32, 0.46, 0.41, 0.50, 0.45, 0.54, 0.51, 0.60, 0.57, 0.65]) * data["vibration"] * 1.9,
                "#4f5dff",
                second={"y": np.array([0.28, 0.31, 0.26, 0.36, 0.34, 0.40, 0.37, 0.46, 0.43, 0.51, 0.49, 0.55]) * data["vibration"] * 1.7, "color": "#ff9ab0", "dash": "dot"},
            ),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with bottom_right:
        tone = "#ef4444" if data["pressure"] >= 110 else "#f59e0b" if data["pressure"] >= 90 else "#16a34a"
        pressure = line_chart(list(range(8)), [62, 66, 74, 77, 88, 97, 95, data["pressure"]], "#d97706")
        pressure.add_hline(y=110, line_dash="dot", line_color="#ef4444", annotation_text="CRITICAL (110)", annotation_position="top right")
        pressure.add_hline(y=90, line_dash="dot", line_color="#f59e0b", annotation_text="WARNING (90)", annotation_position="top right")
        st.markdown(f"<div class='card'><p class='section-label'>Pressure (psi)</p><p class='big-value' style='color:{tone}'>{data['pressure']:.1f}</p>", unsafe_allow_html=True)
        st.plotly_chart(pressure, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)


def render_alerts(data: dict) -> None:
    st.markdown("<div class='search-head'><p class='topbar-title' style='font-size:1.55rem;'>Alerts</p><span class='muted'>Last 24 hours</span></div>", unsafe_allow_html=True)
    st.text_input("Search", placeholder="Search machine type or alert...", label_visibility="collapsed")
    st.markdown("<div class='filter-row'><div class='chip active'>Severity</div><div class='chip'>Date</div><div class='chip'>Machine Type</div></div>", unsafe_allow_html=True)
    alerts = [
        (MACHINES[st.session_state.machine_type], data["temp"], data["vibration"], data["pressure"], max(12, int(round(data["risk"]))), "Failure Imminent" if data["risk"] >= 65 else "Anomalous Wear" if data["risk"] >= 35 else "Optimal Status", "Maintenance Scheduled", severity(data["risk"])),
        ("Type M", 76, 3.2, 118, 62, "Anomalous Wear", "Sensor Calibrated", "Warning"),
        ("Type H", 89, 6.1, 152, 88, "System Overload", "Emergency Shutoff", "Critical"),
        ("Type L", 45, 0.8, 95, 12, "Optimal Status", "Routine Logged", "Stable"),
    ]
    for machine, temp, vib, press, prob, label, action, sev in alerts:
        border = "critical-border" if sev == "Critical" else "warning-border" if sev == "Warning" else ""
        badge = "red" if sev == "Critical" else "amber" if sev == "Warning" else "green"
        status_color = "#b42318" if sev == "Critical" else "#b54708" if sev == "Warning" else "#027a48"
        st.markdown(
            f"<div class='alert-card {border}'><div class='row-between'><div><p class='machine-name'>{machine}</p><p class='muted'>Live telemetry snapshot</p></div><div class='prob {badge}'>PROB: {prob}%</div></div><div class='metric-grid'><div class='metric-box'><p class='metric-k'>Temp</p><p class='metric-v'>{temp:.0f} C</p></div><div class='metric-box'><p class='metric-k'>Vibration</p><p class='metric-v'>{vib:.1f} mm/s</p></div><div class='metric-box'><p class='metric-k'>Pressure</p><p class='metric-v'>{press:.0f} psi</p></div></div><div class='foot'><span style='color:{status_color}'>{label}</span><span class='muted'>{action}</span></div></div>",
            unsafe_allow_html=True,
        )


def render_history() -> None:
    history = st.session_state.get("history", pd.DataFrame())
    if history.empty:
        st.info("No history recorded yet.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Checks", len(history))
    c2.metric("Avg Failure", f"{history['Failure Probability (%)'].mean():.1f}%")
    c3.metric("Critical Events", int((history["Severity"] == "Critical").sum()))
    left, right = st.columns([0.9, 1.1], gap="medium")
    with left:
        st.markdown("<div class='card'><p class='section-label'>Historical Risk</p>", unsafe_allow_html=True)
        values = history["Failure Probability (%)"].tail(14).tolist()
        bars = go.Figure(go.Bar(x=list(range(len(values))), y=values, marker_color=["#c7cbeb"] * max(0, len(values) - 3) + ["#3d45ad", "#1a2093", "#d6daf2"][-min(3, len(values)):]))
        bars.update_layout(height=250, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", xaxis=dict(visible=False), yaxis=dict(visible=False))
        st.plotly_chart(bars, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown("<div class='card'><p class='section-label'>Prediction Log</p>", unsafe_allow_html=True)
        st.dataframe(history.sort_values("Timestamp", ascending=False), use_container_width=True, height=300)
        st.markdown("</div>", unsafe_allow_html=True)


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("## Telemetry Controls")
        st.selectbox("Machine Type", list(MACHINES.keys()), format_func=lambda x: MACHINES[x], key="machine_type")
        st.slider("Air Temperature [K]", 250.0, 360.0, key="air_temp", step=0.1)
        st.slider("Process Temperature [K]", 260.0, 380.0, key="process_temp", step=0.1)
        st.slider("Rotational Speed [rpm]", 500, 4000, key="rpm", step=10)
        st.slider("Torque [Nm]", 0.0, 120.0, key="torque", step=0.1)
        st.slider("Tool Wear [min]", 0, 300, key="wear", step=1)
        if st.button("Logout", use_container_width=True):
            st.session_state.authenticated = False
            st.session_state.user_id = ""
            st.rerun()


def main() -> None:
    init_state()
    if not st.session_state.authenticated:
        inject_css(login_mode=True)
        render_login()
        return
    inject_css()
    render_sidebar()
    model, scaler = load_resources()
    data = snapshot(model, scaler)
    remember(data)
    render_topbar()
    if st.session_state.page == "Dashboard":
        render_dashboard(data)
    elif st.session_state.page == "Alerts":
        render_alerts(data)
    else:
        render_history()


if __name__ == "__main__":
    main()
