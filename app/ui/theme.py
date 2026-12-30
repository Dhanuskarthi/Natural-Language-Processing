"""Centralized dark-mode + teal (#2DD4BF) CSS theme and lightweight animations for CompressRoute."""

import streamlit as st


THEME_CSS = """
<style>
    [data-testid="stSidebar"] { display: none; }
    [data-testid="collapsedControl"] { display: none; }

    /* Animated subtle aurora backdrop */
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(circle at 12% 10%, rgba(45, 212, 191, 0.11), transparent 38%),
            radial-gradient(circle at 88% 18%, rgba(56, 189, 248, 0.08), transparent 40%),
            radial-gradient(circle at 50% 90%, rgba(20, 184, 166, 0.06), transparent 45%),
            #0B1120;
        background-attachment: fixed;
        overflow-x: hidden;
    }
    [data-testid="stHeader"] {
        background: rgba(11, 17, 32, 0.65);
        backdrop-filter: blur(10px);
    }

    @keyframes fadeSlideDown {
        from { opacity: 0; transform: translateY(-10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes tabFadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes chatSlideIn {
        from { opacity: 0; transform: translateY(10px) scale(0.99); }
        to { opacity: 1; transform: translateY(0) scale(1); }
    }
    @keyframes pulseDot {
        0%, 100% { transform: scale(1); opacity: 1; box-shadow: 0 0 0 0 rgba(45, 212, 191, 0.55); }
        50% { transform: scale(1.15); opacity: 0.9; box-shadow: 0 0 0 6px rgba(45, 212, 191, 0); }
    }
    @keyframes shimmerTitle {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes typingBounce {
        0%, 80%, 100% { transform: translateY(0); opacity: 0.45; }
        40% { transform: translateY(-5px); opacity: 1; }
    }
    @keyframes fillBar {
        from { width: 0%; }
        to { width: var(--target-width, 100%); }
    }
    @keyframes metricReveal {
        from { opacity: 0; transform: translateY(8px) scale(0.96); }
        to { opacity: 1; transform: translateY(0) scale(1); }
    }

    .block-container {
        padding-top: 2.25rem;
        padding-bottom: 2.5rem;
        max-width: 1100px;
        margin: 0 auto;
        overflow-x: hidden;
        overflow-wrap: anywhere;
    }

    /* Hero Header */
    .hero-wrap {
        position: relative;
        overflow: hidden;
        padding: 0.75rem 0 1rem 0;
    }
    .hero-orb {
        position: absolute;
        border-radius: 50%;
        filter: blur(42px);
        pointer-events: none;
        z-index: 0;
        opacity: 0.45;
    }
    .hero-orb-1 {
        width: 220px;
        height: 220px;
        background: rgba(45, 212, 191, 0.25);
        top: -60px;
        left: -40px;
    }
    .hero-orb-2 {
        width: 190px;
        height: 190px;
        background: rgba(56, 189, 248, 0.2);
        top: -30px;
        right: 10%;
    }
    .hero-content {
        position: relative;
        z-index: 1;
    }
    @keyframes orbFloatA {
        0%, 100% { transform: translate(0px, 0px) scale(1); }
        50% { transform: translate(22px, 14px) scale(1.06); }
    }
    @keyframes orbFloatB {
        0%, 100% { transform: translate(0px, 0px) scale(1); }
        50% { transform: translate(-18px, 12px) scale(1.05); }
    }
    @media (prefers-reduced-motion: no-preference) {
        .hero-wrap {
            animation: fadeSlideDown 0.38s cubic-bezier(0.16, 1, 0.3, 1);
        }
        .hero-orb-1 { animation: orbFloatA 9s ease-in-out infinite; }
        .hero-orb-2 { animation: orbFloatB 11s ease-in-out infinite; }
    }
    .hero-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(19, 78, 74, 0.45);
        border: 1px solid rgba(45, 212, 191, 0.35);
        color: #99F6E4;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        margin-bottom: 0.65rem;
        backdrop-filter: blur(8px);
    }
    .hero-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #2DD4BF;
        display: inline-block;
        animation: pulseDot 2.2s infinite ease-in-out;
    }
    .main-title {
        font-size: 2.35rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(120deg, #F8FAFC 0%, #99F6E4 45%, #38BDF8 100%);
        background-size: 200% 200%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: shimmerTitle 8s ease infinite;
        margin-bottom: 0.3rem;
        line-height: 1.15;
    }
    .subtitle {
        font-size: 1.02rem;
        color: #CBD5E1;
        margin-bottom: 0.5rem;
        line-height: 1.5;
    }

    /* Modern Pill Tabs */
    [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(30, 41, 59, 0.55);
        padding: 6px;
        border-radius: 14px;
        border: 1px solid rgba(51, 65, 85, 0.7);
        backdrop-filter: blur(10px);
        margin-bottom: 0.75rem;
        flex-wrap: wrap;
    }
    [data-baseweb="tab"] {
        border-radius: 10px !important;
        padding: 8px 16px !important;
        font-weight: 600 !important;
        color: #CBD5E1 !important;
        transition: all 0.2s ease !important;
    }
    [data-baseweb="tab"]:hover {
        background: rgba(45, 212, 191, 0.1) !important;
        color: #F8FAFC !important;
    }
    [aria-selected="true"][data-baseweb="tab"] {
        background: linear-gradient(135deg, rgba(45, 212, 191, 0.22), rgba(56, 189, 248, 0.14)) !important;
        color: #2DD4BF !important;
        border: 1px solid rgba(45, 212, 191, 0.4) !important;
    }
    [data-baseweb="tab-highlight"] {
        display: none !important;
    }
    [data-baseweb="tab-panel"] {
        animation: tabFadeIn 0.28s cubic-bezier(0.16, 1, 0.3, 1);
    }

    /* Animated Chat Bubbles */
    [data-testid="stChatMessage"] {
        animation: chatSlideIn 0.3s cubic-bezier(0.16, 1, 0.3, 1);
        background: rgba(30, 41, 59, 0.65);
        border: 1px solid rgba(51, 65, 85, 0.75);
        border-radius: 14px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
        backdrop-filter: blur(10px);
        transition: border-color 0.2s ease, transform 0.2s ease;
        overflow-wrap: anywhere;
    }
    [data-testid="stChatMessage"]:hover {
        border-color: rgba(45, 212, 191, 0.35);
    }

    /* Typing Indicator (three animated dots) */
    .typing-indicator {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 10px 14px;
        background: rgba(30, 41, 59, 0.8);
        border: 1px solid rgba(45, 212, 191, 0.35);
        border-radius: 12px;
        color: #CBD5E1;
        font-size: 0.88rem;
        margin: 0.4rem 0;
    }
    .typing-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #2DD4BF;
        display: inline-block;
        animation: typingBounce 1.2s infinite ease-in-out;
    }
    .typing-dot:nth-child(2) { animation-delay: 0.15s; }
    .typing-dot:nth-child(3) { animation-delay: 0.3s; }

    /* Animated Confidence Bar */
    .conf-bar-wrap {
        margin: 0.35rem 0 0.25rem 0;
    }
    .conf-bar-track {
        width: 100%;
        max-width: 320px;
        height: 6px;
        background: rgba(51, 65, 85, 0.75);
        border-radius: 999px;
        overflow: hidden;
    }
    .conf-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #14B8A6, #2DD4BF, #38BDF8);
        border-radius: 999px;
        width: var(--target-width, 0%);
        animation: fillBar 0.45s cubic-bezier(0.16, 1, 0.3, 1);
    }

    /* Chat Welcome Card */
    .chat-welcome {
        animation: chatSlideIn 0.35s cubic-bezier(0.16, 1, 0.3, 1);
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.8), rgba(15, 23, 42, 0.85));
        border: 1px solid rgba(45, 212, 191, 0.3);
        border-radius: 16px;
        padding: 1.2rem 1.35rem;
        margin: 0.5rem 0 1rem 0;
        backdrop-filter: blur(12px);
        box-shadow: 0 10px 30px -12px rgba(0, 0, 0, 0.5);
    }
    .chat-welcome-title {
        color: #F8FAFC;
        font-size: 1.08rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .chat-welcome-sub {
        color: #CBD5E1;
        font-size: 0.92rem;
        margin: 0;
        line-height: 1.5;
    }

    /* Glass Buttons */
    .stButton > button {
        border-radius: 10px !important;
        border: 1px solid rgba(71, 85, 105, 0.8) !important;
        background: rgba(30, 41, 59, 0.72) !important;
        color: #E2E8F0 !important;
        font-weight: 500 !important;
        white-space: normal !important;
        height: auto !important;
        min-height: 2.4rem !important;
        line-height: 1.3 !important;
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
    }
    .stButton > button:hover {
        border-color: #2DD4BF !important;
        background: rgba(19, 78, 74, 0.45) !important;
        color: #FFFFFF !important;
        transform: translateY(-1px);
        box-shadow: 0 6px 18px -6px rgba(45, 212, 191, 0.35);
    }
    .stButton > button:active {
        transform: translateY(0);
    }

    @keyframes sendPulse {
        0%, 100% { box-shadow: 0 0 0 0 rgba(45, 212, 191, 0.45); }
        50% { box-shadow: 0 0 0 6px rgba(45, 212, 191, 0); }
    }
    @media (prefers-reduced-motion: no-preference) {
        [data-testid="stChatMessage"] .stButton > button {
            animation: chatSlideIn 0.28s cubic-bezier(0.16, 1, 0.3, 1) both;
        }
        [data-testid="stChatInput"]:focus-within [data-testid="stChatInputSubmitButton"] {
            animation: sendPulse 1.6s ease-in-out infinite;
        }
    }

    /* Chat Input Glow */
    [data-testid="stChatInput"] > div {
        border-radius: 14px !important;
        border: 1px solid rgba(71, 85, 105, 0.85) !important;
        background: rgba(15, 23, 42, 0.85) !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    [data-testid="stChatInput"] > div:focus-within {
        border-color: #2DD4BF !important;
        box-shadow: 0 0 0 3px rgba(45, 212, 191, 0.18) !important;
    }
    [data-testid="stChatInputSubmitButton"] {
        border-radius: 10px !important;
        transition: transform 0.18s ease, background-color 0.18s ease !important;
    }
    [data-testid="stChatInputSubmitButton"]:hover {
        transform: scale(1.05);
    }

    /* Glass Recommendation Cards & Count-Up KPI Grid */
    .card-featured {
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.9));
        border: 1.5px solid #2DD4BF;
        border-radius: 14px;
        padding: 20px 22px;
        margin-bottom: 14px;
        backdrop-filter: blur(12px);
        box-shadow: 0 12px 32px -12px rgba(45, 212, 191, 0.22);
        transition: transform 0.22s ease, box-shadow 0.22s ease;
    }
    .card-featured:hover {
        transform: translateY(-3px);
        box-shadow: 0 16px 38px -10px rgba(45, 212, 191, 0.38);
    }
    .card-secondary {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(51, 65, 85, 0.85);
        border-radius: 12px;
        padding: 15px 18px;
        margin-bottom: 12px;
        backdrop-filter: blur(10px);
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .card-secondary:hover {
        transform: translateY(-2px);
        border-color: rgba(45, 212, 191, 0.55);
        box-shadow: 0 10px 24px -10px rgba(45, 212, 191, 0.28);
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 12px;
        margin-bottom: 14px;
    }
    .kpi-box {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(51, 65, 85, 0.85);
        border-radius: 12px;
        padding: 12px 14px;
        transition: border-color 0.2s ease, transform 0.2s ease, box-shadow 0.2s ease;
    }
    .kpi-box:hover {
        border-color: rgba(45, 212, 191, 0.55);
        transform: translateY(-2px);
        box-shadow: 0 8px 22px -8px rgba(45, 212, 191, 0.28);
    }
    @media (prefers-reduced-motion: no-preference) {
        .card-featured {
            animation: chatSlideIn 0.34s cubic-bezier(0.16, 1, 0.3, 1) both;
        }
        .card-secondary {
            animation: chatSlideIn 0.38s cubic-bezier(0.16, 1, 0.3, 1) both;
            animation-delay: calc(var(--stagger-idx, 0) * 70ms);
        }
        .kpi-box {
            animation: metricReveal 0.36s cubic-bezier(0.16, 1, 0.3, 1) both;
        }
        .kpi-box:nth-child(1) { animation-delay: 0ms; }
        .kpi-box:nth-child(2) { animation-delay: 70ms; }
        .kpi-box:nth-child(3) { animation-delay: 140ms; }
    }
    .kpi-label {
        font-size: 0.8rem;
        color: #94A3B8;
        margin-bottom: 4px;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #F8FAFC;
        font-variant-numeric: tabular-nums;
    }

    /* Animated Comparison Progress Bars */
    .cmp-bar-label {
        display: flex;
        justify-content: space-between;
        font-size: 0.85rem;
        color: #E2E8F0;
        margin-bottom: 4px;
    }
    .cmp-bar-track {
        width: 100%;
        height: 10px;
        background: rgba(51, 65, 85, 0.7);
        border-radius: 999px;
        overflow: hidden;
        margin-bottom: 10px;
    }
    .cmp-bar-fp32 {
        height: 100%;
        background: #64748B;
        border-radius: 999px;
        width: var(--target-width, 100%);
        animation: fillBar 0.4s ease-out;
    }
    .cmp-bar-int8 {
        height: 100%;
        background: linear-gradient(90deg, #14B8A6, #2DD4BF);
        border-radius: 999px;
        width: var(--target-width, 50%);
        animation: fillBar 0.4s ease-out;
    }

    .badge-row { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
    .badge-teal {
        background-color: rgba(19, 78, 74, 0.75);
        border: 1px solid rgba(45, 212, 191, 0.35);
        color: #2DD4BF;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }
    .badge-muted {
        background-color: rgba(51, 65, 85, 0.75);
        color: #E2E8F0;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }
    .badge-teal:hover, .badge-muted:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(45, 212, 191, 0.25);
    }
    .card-title-lg { color: #F8FAFC; margin: 4px 0 8px 0; font-size: 1.35rem; }
    .card-title { color: #F8FAFC; font-weight: 700; font-size: 1.05rem; margin-bottom: 6px; }
    .card-text { color: #CBD5E1; font-size: 0.92rem; margin-bottom: 6px; }
    .card-reason { color: #E2E8F0; font-size: 0.95rem; margin: 0; line-height: 1.5; }
    .app-footer {
        color: #94A3B8;
        font-size: 0.85rem;
        text-align: center;
        margin-top: 1.5rem;
        padding-top: 0.85rem;
        border-top: 1px solid rgba(51, 65, 85, 0.6);
    }

    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: 0.01ms !important;
        }
    }
    @media (max-width: 640px) {
        .block-container { padding-left: 0.75rem; padding-right: 0.75rem; padding-top: 1.5rem; }
        .main-title { font-size: 1.65rem; }
        [data-baseweb="tab"] { padding: 6px 10px !important; font-size: 0.86rem !important; }
        .kpi-grid { grid-template-columns: 1fr; }
    }
</style>
"""


def inject_theme() -> None:
    """Injects the centralized CompressRoute CSS theme and animations once."""
    st.markdown(THEME_CSS, unsafe_allow_html=True)
