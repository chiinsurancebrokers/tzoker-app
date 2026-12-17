"""Experimental Tzoker lab. No number forecasts or changes to V2 probabilities."""
import os
import tempfile

import numpy as np
import pandas as pd
import streamlit as st

OPAP_FAQ = "https://corporate.opap.gr/web/opap.gr/suxnes-erwthseis-tzoker"
SOURCE_VIDEO = "https://www.youtube.com/watch?v=ciQlYfcQLjc"
DRAW_PLAYLIST = "https://www.youtube.com/playlist?list=PLMiMYkQZ3itDX_ggUE5mws48e4J6H-5e2"
# Seed index from published Dnews articles linking to this playlist; not an exhaustive listing.
DRAW_ARCHIVE = [
    {"date":"2026-03-03","video_id":"_GtKfkEZTlY","source":"https://www.dnews.gr/eidhseis/ellada/575728/tzoker-3-3-2026-afti-einai-oi-arithmoi-pou-kerdizoun-ta-3-2-ekat-evro"},
    {"date":"2026-03-05","video_id":"OaDcB0F9-dc","source":"https://www.dnews.gr/eidhseis/ellada/576121/tzoker-5-3-2026-aftoi-einai-oi-arithmoi-tis-apopsinis-klirosis"},
    {"date":"2026-08-02","video_id":"-DNCGjmlsPs","source":"https://www.dnews.gr/eidhseis/ellada/603085/tzoker-2-8-2026-aftoi-einai-oi-tyxeroi-arithmoi-pou-kerdizoun-2-ekat-evro"},
    {"date":"2026-08-30","video_id":"yxxtosLdh4U","source":"https://admin.dnews.gr/eidhseis/ellada/607283/tzoker-30-8-2026-klirose-gia-ta-5-4-ekat-aftoi-einai-oi-tyxeroi-arithmoi"},
]


def synthetic_airflow(trials=1000, air_speed=10.0, diameter=0.04, seed=42):
    """Paired single-sphere trajectories in a hypothetical 2-D chamber.

    SI units. No actual machine geometry, ball identity, inter-ball collisions,
    or calibrated airflow. The virtual exit is a diagnostic only.
    """
    if not (1 <= trials <= 5000 and 4 <= air_speed <= 18 and .02 <= diameter <= .06):
        raise ValueError("Simulation parameters outside the experimental bounds")
    rng = np.random.default_rng(seed)
    masses = np.array([3.6, 4.0, 4.4]) / 1000
    radius = diameter / 2
    width, height, gate = .5, .5, .10
    dt, steps = .005, 400
    shape = (3, trials)
    x = np.broadcast_to(rng.uniform(radius, width-radius, trials), shape).copy()
    y = np.broadcast_to(rng.uniform(radius, .2, trials), shape).copy()
    vx = np.broadcast_to(rng.normal(0, .15, trials), shape).copy()
    vy = np.broadcast_to(rng.normal(0, .15, trials), shape).copy()
    phase = rng.uniform(0, 2*np.pi, trials)
    drag = .5 * 1.2 * .47 * np.pi * radius**2 / masses[:, None]
    crossed = np.zeros(shape, dtype=bool)
    for step in range(steps):
        # Shared perturbations across mass cases reduce comparison noise.
        t = step * dt
        ux = 1.5*np.sin(phase + 2*t) + rng.normal(0, .7, trials)
        uy = air_speed*(.8 + .2*np.cos(phase + 3*t)) + rng.normal(0, .8, trials)
        rx, ry = ux-vx, uy-vy
        speed = np.hypot(rx, ry)
        vx += dt*drag*speed*rx
        vy += dt*(drag*speed*ry - 9.81)
        x += dt*vx
        y += dt*vy
        crossed |= (y >= height-radius) & (np.abs(x-width/2) <= gate/2)
        hit_x = (x < radius) | (x > width-radius)
        hit_y = (y < radius) | (y > height-radius)
        vx[hit_x] *= -.75
        vy[hit_y] *= -.75
        np.clip(x, radius, width-radius, out=x)
        np.clip(y, radius, height-radius, out=y)
    rates = crossed.mean(axis=1)
    # Wilson intervals describe Monte Carlo sampling error only.
    z = 1.96
    center = (rates + z*z/(2*trials))/(1+z*z/trials)
    half = z*np.sqrt(rates*(1-rates)/trials + z*z/(4*trials**2))/(1+z*z/trials)
    return pd.DataFrame({"mass_g": masses*1000, "virtual_gate_rate": rates,
                         "mc_lower_95": np.maximum(0, center-half),
                         "mc_upper_95": np.minimum(1, center+half)})


def analyze_video(data, suffix, seconds=20, start_seconds=0):
    """Sample motion energy in uploaded footage, not individual ball identities."""
    import cv2
    if not data or len(data) > 25*1024*1024:
        raise ValueError("Upload a clip no larger than 25 MB.")
    if suffix not in (".mp4", ".mov", ".avi", ".mkv"):
        raise ValueError("Unsupported video extension.")
    if not 1 <= seconds <= 60:
        raise ValueError("Analysis duration must be 1–60 seconds.")
    if not np.isfinite(start_seconds) or not 0 <= start_seconds <= 3600:
        raise ValueError("Clip start must be 0–3600 seconds.")
    path, cap = None, None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            path = tmp.name
            tmp.write(data)
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise ValueError("Video cannot be decoded; try an H.264 MP4 clip.")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or not 1 <= fps <= 120:
            raise ValueError("Unsupported or missing frame rate.")
        start_frame = int(round(start_seconds*fps))
        if start_frame:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
                raise ValueError("This video does not support seeking; trim it first.")
            position = cap.get(cv2.CAP_PROP_POS_FRAMES)
            if not np.isfinite(position) or abs(position-start_frame) > 2:
                raise ValueError("Could not seek accurately; trim the clip first.")
            start_frame = int(round(position))
        stride = max(1, int(round(fps/8)))
        limit = min(int(seconds*fps), 7200)
        rows, prev, preview = [], None, None
        for idx in range(limit):
            if not cap.grab():
                break
            if idx % stride:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            scale = min(1., 480/max(h,w))
            frame = cv2.resize(frame, (max(1,int(w*scale)), max(1,int(h*scale))))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev is not None and gray.shape == prev.shape:
                delta = cv2.absdiff(gray, prev)
                rows.append({"seconds": (start_frame+idx)/fps,
                             "mean_pixel_change": float(delta.mean()),
                             "moving_pixel_fraction": float((delta > 20).mean())})
            prev = gray
            if preview is None:
                preview = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if not rows:
            raise ValueError("Too few decodable frames to analyze motion.")
        return pd.DataFrame(rows), preview, fps
    finally:
        if cap is not None:
            cap.release()
        if path is not None:
            try:
                os.unlink(path)
            except OSError:
                pass


def score_records(df, pool=45, picks=5):
    """Score complete per-draw probability vectors against uniform baseline.

    CSV timestamps are self-reported, not cryptographic proof of preregistration.
    Requires all numbers exactly once and exactly picks actual positive outcomes.
    """
    if (pool, picks) not in ((45, 5), (20, 1)):
        raise ValueError("Unsupported pool.")
    required = {"draw_id", "number", "probability", "observed", "recorded_at", "cutoff_at"}
    if not required.issubset(df.columns) or df.empty:
        raise ValueError("Missing columns or empty CSV.")
    if len(df) > 100000:
        raise ValueError("Too many rows.")
    d = df.copy()
    if d["draw_id"].isna().any():
        raise ValueError("Missing draw IDs.")
    for col in ["number", "probability", "observed"]:
        d[col] = pd.to_numeric(d[col], errors="raise")
        if not np.isfinite(d[col]).all():
            raise ValueError("Non-finite number.")
    if not d["probability"].between(0,1).all() or not d["observed"].isin([0,1]).all():
        raise ValueError("Probabilities must be in [0,1] and observations binary.")
    for col in ["recorded_at", "cutoff_at"]:
        # Explicit time zones avoid accidentally treating local time as UTC.
        raw = d[col].astype(str)
        if not raw.str.contains(r"(?:Z|[+-]\d{2}:\d{2})$", regex=True).all():
            raise ValueError("Use ISO timestamps with Z or explicit UTC offsets.")
        d[col] = pd.to_datetime(raw, utc=True, errors="raise")
        if d[col].isna().any():
            raise ValueError("Invalid timestamp.")
    if not (d["recorded_at"] < d["cutoff_at"]).all():
        raise ValueError("Every record must precede its declared cutoff.")
    rows = []
    baseline = picks/pool
    for draw, g in d.groupby("draw_id", sort=False):
        if len(g) != pool or set(g["number"]) != set(range(1,pool+1)):
            raise ValueError("Each draw needs exactly one row for every ball number.")
        if g["cutoff_at"].nunique() != 1 or g["recorded_at"].nunique() != 1:
            raise ValueError("Use a single recording time and cutoff per draw.")
        if g["observed"].sum() != picks or not np.isclose(g["probability"].sum(), picks, atol=.001, rtol=0):
            raise ValueError("Outcome count and sum of probabilities must equal picks.")
        model = float(np.mean((g["probability"]-g["observed"])**2))
        fair = float(np.mean((baseline-g["observed"])**2))
        rows.append({"draw_id": str(draw), "cutoff": g["cutoff_at"].iloc[0],
                     "model_brier": model, "fair_brier": fair, "improvement": fair-model})
    return pd.DataFrame(rows).sort_values("cutoff").reset_index(drop=True)


def page_physics_lab():
    st.header("Physics & Video Lab · Experimental")
    st.warning("Research only. No validated machine model or advantage over fair lottery odds. This lab never changes the V2 probability engine or recommends number selections.")
    st.markdown("[OPAP ball specifications]("+OPAP_FAQ+") · [Reference video]("+SOURCE_VIDEO+")")
    st.caption("OPAP reports synthetic polymer balls, nominal 4 g, permitted deviation ±0.4 g. Actual mass by ball number, airflow, geometry and initial conditions are not available. The reference video has not been ingested.")
    video, sim, validation, archive = st.tabs(["Video motion audit", "Synthetic airflow", "Blind-score audit", "Draw archive"])
    with archive:
        st.subheader("Historical recordings")
        st.markdown("[Open full YouTube playlist]("+DRAW_PLAYLIST+")")
        st.caption("Four seed links independently identified in published articles. Footage has not been downloaded, viewed or analyzed by the app. No claim of complete playlist coverage.")
        for entry in DRAW_ARCHIVE:
            st.markdown(f"**{entry['date']}** · [Recording](https://www.youtube.com/watch?v={entry['video_id']}) · [Published reference]({entry['source']})")
        st.info("Use Video motion audit to analyze a local clip you are permitted to use. Select a corresponding archive record to include its self-reported provenance in the exported measurements.")
    with video:
        st.write("Upload a historical clip; the chart measures scene-wide pixel changes, including camera movement. It does not track ball identities, sound or 3-D trajectories.")
        selected = st.selectbox("Recording reference (optional; user-assigned)", ["Unspecified"]+[entry["date"] for entry in DRAW_ARCHIVE], key="physics_archive_ref")
        start_seconds = st.number_input("Start offset in uploaded clip (seconds)", min_value=0, max_value=3600, value=0, step=1, key="physics_clip_offset")
        clip = st.file_uploader("Historical video (25 MB max)", type=["mp4","mov","avi","mkv"], key="physics_clip")
        duration = st.slider("Maximum seconds analyzed", 5, 60, 20, key="physics_duration")
        if clip is not None:
            if st.button("Analyze clip", key="physics_analyze"):
                try:
                    with st.spinner("Sampling video frames..."):
                        result, frame, fps = analyze_video(clip.getvalue(), os.path.splitext(clip.name)[1].lower(), duration, start_seconds=start_seconds)
                    st.image(frame, caption="First sampled frame")
                    st.caption(f"Source frame rate: {fps:.2f} fps; sampled at approximately 8 fps. No audio analysis.")
                    st.line_chart(result.set_index("seconds")["moving_pixel_fraction"])
                    st.dataframe(result, hide_index=True)
                    import hashlib
                    export = result.copy()
                    export["clip_sha256"] = hashlib.sha256(clip.getvalue()).hexdigest()
                    export["user_assigned_draw_date"] = "" if selected == "Unspecified" else selected
                    export["user_assigned_video_id"] = next((e["video_id"] for e in DRAW_ARCHIVE if e["date"] == selected), "")
                    st.download_button("Download motion measurements", export.to_csv(index=False), "video_motion.csv", "text/csv")
                except (ValueError, ImportError) as exc:
                    st.error(str(exc))
                except Exception:
                    st.error("Video analysis failed; try a short H.264 MP4 clip.")
    with sim:
        st.info("Illustrative 2-D single-particle drag and wall-bounce model, not an OPAP digital twin. No ball-to-ball collisions, true outlet, numbered identities or measured airflow. All geometry and flow values below are hypothetical.")
        speed = st.slider("Hypothetical upward airflow (m/s)", 4., 18., 10., .5)
        diameter = st.slider("Hypothetical ball diameter (mm)", 20, 60, 40)
        trials = st.select_slider("Paired trials per mass", options=[250,500,1000,2000,5000], value=1000)
        seed = int(st.number_input("Reproducible random seed", 0, 1000000, 42))
        if st.button("Run synthetic sensitivity experiment"):
            result = synthetic_airflow(trials, speed, diameter/1000, seed)
            st.bar_chart(result.set_index("mass_g")["virtual_gate_rate"])
            st.dataframe(result, hide_index=True)
            st.caption("Virtual top-gate crossing fraction in a 0.5 m × 0.5 m box over 2 seconds. Wilson intervals describe simulation noise, not physical uncertainty or lottery probabilities.")
            st.download_button("Download sensitivity results", result.to_csv(index=False), "synthetic_airflow.csv", "text/csv")
    with validation:
        st.write("Audit previously recorded probability vectors with outcomes added later. Positive Brier improvement means smaller squared error than the exact fair baseline on this sample; it does not establish a repeatable advantage.")
        st.caption("CSV fields: draw_id, number, probability, observed, recorded_at, cutoff_at. Cutoff should be the ticket sales deadline for pre-draw claims. Self-reported timestamps do not prove that records were made in advance. Use independent held-out draws.")
        mode = st.radio("Ball pool", ["Main (45, choose 5)", "Joker (20, choose 1)"], key="physics_pool")
        pool, picks = (45,5) if mode.startswith("Main") else (20,1)
        file = st.file_uploader("Probability/outcome CSV", type=["csv"], key="physics_audit_csv")
        if file is not None and st.button("Score submitted records"):
            try:
                if file.size > 5*1024*1024:
                    raise ValueError("CSV must be no larger than 5 MB.")
                result = score_records(pd.read_csv(file), pool, picks)
                st.metric("Draws evaluated", len(result))
                st.metric("Mean Brier improvement", f"{result['improvement'].mean():+.6f}")
                st.line_chart(result.set_index("cutoff")[["model_brier","fair_brier"]])
                st.dataframe(result, hide_index=True)
                st.caption("Descriptive score only. No significance claim or automatic probability update.")
            except (ValueError, TypeError, pd.errors.ParserError) as exc:
                st.error(str(exc))
