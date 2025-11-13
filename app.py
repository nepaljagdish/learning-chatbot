import streamlit as st
import pandas as pd
import numpy as np

# -----------------------------
# 0. Page config
# -----------------------------
st.set_page_config(page_title="AI Learning Assistant", layout="wide")


# -----------------------------
# 1. Sample Data (Users + Modules)
# -----------------------------

# Simulated learner profiles (these play the role of employee_id + cluster + behavior)
learners = [
    {
        "user_id": "E0001",
        "name": "Passive Explorer – A",
        "persona": "Passive Explorer",
        "cluster": 0,
        "dominant_format": "Video",
        "avg_score": 68,              # avg quiz score
        "completion_rate": 0.35,      # 35%
        "description": "Starts many modules but completes few. Responds best to short, simple content."
    },
    {
        "user_id": "E0002",
        "name": "Structured Performer – B",
        "persona": "Structured Performer",
        "cluster": 1,
        "dominant_format": "Quiz",
        "avg_score": 78,
        "completion_rate": 0.72,
        "description": "Engages consistently and performs well on medium-difficulty content."
    },
    {
        "user_id": "E0003",
        "name": "Deep Diver – C",
        "persona": "Deep Diver",
        "cluster": 2,
        "dominant_format": "Video",
        "avg_score": 88,
        "completion_rate": 0.90,
        "description": "Highly engaged, completes almost everything, prefers in-depth, challenging content."
    },
]

learners_df = pd.DataFrame(learners)

# Simulated module catalog with attributes
modules = [
    # module_id, title, type, rating(1–5), completion_rate(%), avg_score, duration_min, topic, cluster_pop_0, cluster_pop_1, cluster_pop_2
    ["M1",  "Workplace Communication Basics",       "Video", 4.4, 82, 75, 10, "Communication", 0.20, 0.45, 0.35],
    ["M5",  "Security Awareness Deep Dive",         "Video", 4.7, 78, 82, 20, "Security",      0.25, 0.40, 0.60],
    ["M6",  "Cybersecurity Essentials Quiz",        "Quiz",  4.6, 80, 80, 8,  "Security",      0.50, 0.55, 0.65],
    ["M7",  "Conflict Resolution Scenarios",        "Video", 4.2, 75, 70, 12, "Communication", 0.22, 0.50, 0.30],
    ["M10", "Effective Email Writing",              "Video", 4.5, 79, 76, 15, "Communication", 0.18, 0.52, 0.33],
    ["M11", "Policy Overview Article",              "Article",4.3, 77, 0,  10, "Policy",       0.30, 0.48, 0.35],
    ["M12", "Intermediate Security Quiz",           "Quiz",  4.4, 74, 78, 15, "Security",      0.18, 0.58, 0.42],
    ["M13", "Phishing Detection Basics",            "Quiz",  4.1, 72, 74, 10, "Security",      0.40, 0.38, 0.50],
    ["M14", "Secure Authentication Webinar",        "Webinar",4.5, 70, 81, 30, "Security",     0.15, 0.30, 0.55],
    ["M22", "Understanding Data Privacy Policies",  "Article",4.3, 83, 0,  12, "Policy",       0.35, 0.42, 0.58],
]

modules_df = pd.DataFrame(
    modules,
    columns=[
        "module_id", "title", "type", "rating", "completion_rate",
        "avg_score", "duration_min", "topic",
        "cluster_pop_0", "cluster_pop_1", "cluster_pop_2"
    ]
)


# -----------------------------
# 2. Helper Functions – AI Logic
# -----------------------------

def rating_norm(r):
    # 1–5 -> 0–1
    return (r - 1) / 4


def comp_norm(c):
    # 0–100 -> 0–1
    return c / 100.0


def compute_FMS(module_type, dominant_format):
    # Format Match Score: 1.0 if exact match, 0.5 if reasonable alt, else 0
    if module_type == dominant_format:
        return 1.0
    # Simple secondary mapping: quizzes/videos considered "nearby"
    if (module_type, dominant_format) in [("Quiz", "Video"), ("Video", "Quiz")]:
        return 0.5
    return 0.0


def compute_DFS(learner_avg, module_avg):
    # If no quiz score for module, treat as neutral difficulty
    if module_avg == 0 or np.isnan(module_avg):
        return 0.7
    gap = abs(learner_avg - module_avg) / 100.0
    return 1.0 - gap


def compute_MQS(row):
    rn = rating_norm(row["rating"])
    cn = comp_norm(row["completion_rate"])
    # Weighted blend of rating and completion rate
    return 0.6 * rn + 0.4 * cn


def compute_CPS(row, cluster):
    return row[f"cluster_pop_{cluster}"]  # already 0–1 in our simulated data


def score_modules_for_learner(learner_row, modules_df):
    cluster = learner_row["cluster"]
    dominant_format = learner_row["dominant_format"]
    learner_avg_score = learner_row["avg_score"]
    ess = learner_row["completion_rate"]  # Engagement Similarity proxy (0–1)

    df = modules_df.copy()

    # Compute component scores
    df["FMS"] = df["type"].apply(lambda t: compute_FMS(t, dominant_format))
    df["MQS"] = df.apply(compute_MQS, axis=1)
    df["DFS"] = df["avg_score"].apply(lambda mavg: compute_DFS(learner_avg_score, mavg))
    df["ESS"] = ess
    df["CPS"] = df.apply(lambda r: compute_CPS(r, cluster), axis=1)

    # Final weighted score
    df["FinalScore"] = (
        0.30 * df["FMS"] +
        0.25 * df["MQS"] +
        0.20 * df["DFS"] +
        0.15 * df["ESS"] +
        0.10 * df["CPS"]
    )

    return df.sort_values("FinalScore", ascending=False)


# -----------------------------
# 3. Session State Init
# -----------------------------
if "saved_modules" not in st.session_state:
    st.session_state.saved_modules = []  # list of module_ids


# -----------------------------
# 4. Sidebar – "Login" / Profile Selection
# -----------------------------
st.sidebar.header("User Login / Profile")

user_options = learners_df["name"].tolist()
selected_user_name = st.sidebar.selectbox("Select a learner profile:", user_options)

selected_user = learners_df[learners_df["name"] == selected_user_name].iloc[0]


st.sidebar.markdown("---")
st.sidebar.write("**Persona:**", selected_user["persona"])
st.sidebar.write("**Cluster ID:**", int(selected_user["cluster"]))
st.sidebar.write("**Dominant Format:**", selected_user["dominant_format"])
st.sidebar.write("**Avg Quiz Score:**", f"{selected_user['avg_score']}")
st.sidebar.write("**Completion Rate:**", f"{selected_user['completion_rate']*100:.0f}%")

st.sidebar.markdown("---")
st.sidebar.caption("In a real system, this would be resolved from employee_id "
                   "and their historical learning data.")


# -----------------------------
# 5. Main Layout – Two Columns
# -----------------------------
st.title("🧠 AI Learning Assistant – Working Prototype")

col_left, col_right = st.columns([2, 1])

# Left: learner summary + recommendations
with col_left:
    st.subheader("👤 Learner Overview")
    st.markdown(f"**Name:** {selected_user['name']}")
    st.markdown(f"**Persona:** {selected_user['persona']}")
    st.markdown(f"**Behaviour Summary:** {selected_user['description']}")
    st.markdown(f"**Learning Style Hint:** Prefers **{selected_user['dominant_format']}** content.")
    st.markdown("---")

    st.subheader("🎯 Recommended Modules (AI Scored)")

    scored = score_modules_for_learner(selected_user, modules_df)
    display_cols = ["module_id", "title", "type", "rating", "completion_rate", "duration_min", "FinalScore"]
    display_df = scored[display_cols].copy()
    display_df.rename(columns={
        "module_id": "Module ID",
        "title": "Title",
        "type": "Type",
        "rating": "Rating",
        "completion_rate": "Completion %",
        "duration_min": "Duration (min)",
        "FinalScore": "Final Score"
    }, inplace=True)

    st.dataframe(display_df.style.format({"Rating": "{:.1f}",
                                          "Completion %": "{:.0f}",
                                          "Duration (min)": "{:.0f}",
                                          "Final Score": "{:.3f}"}),
                 use_container_width=True)

    st.caption("Final Score is computed using format match, module quality, difficulty fit, engagement similarity, "
               "and cluster popularity, as defined in your hybrid scoring formula.")

    if st.session_state.saved_modules:
        st.markdown("---")
        st.subheader("📌 Saved for Later")
        saved_df = scored[scored["module_id"].isin(st.session_state.saved_modules)][display_cols]
        saved_df.rename(columns={
            "module_id": "Module ID",
            "title": "Title",
            "type": "Type",
            "rating": "Rating",
            "completion_rate": "Completion %",
            "duration_min": "Duration (min)",
            "FinalScore": "Final Score"
        }, inplace=True)
        st.table(saved_df.style.format({"Rating": "{:.1f}",
                                        "Completion %": "{:.0f}",
                                        "Duration (min)": "{:.0f}",
                                        "Final Score": "{:.3f}"}))


# Right: Assistant-like Interaction
with col_right:
    st.subheader("💬 Learning Assistant")

    # Pick the top recommendation
    top = scored.iloc[0]
    st.markdown("**Today’s primary recommendation:**")
    st.markdown(f"- **{top['module_id']} – {top['title']}**")
    st.markdown(f"- Type: **{top['type']}**, Rating: **{top['rating']:.1f}**, "
                f"Completion: **{top['completion_rate']:.0f}%**, "
                f"Score: **{top['FinalScore']:.3f}**")

    # Basic explanation from AI logic perspective
    expl_parts = []
    if top["FMS"] > 0.8:
        expl_parts.append("matches your preferred content format")
    if top["MQS"] > 0.7:
        expl_parts.append("has high quality based on ratings and completion")
    if top["DFS"] > 0.8:
        expl_parts.append("is well aligned with your current difficulty level")
    if top["CPS"] > 0.5:
        expl_parts.append("is widely completed by learners similar to you")

    if expl_parts:
        reason_text = "; ".join(expl_parts)
    else:
        reason_text = "fits your overall learning pattern"

    st.markdown(f"**Why this module?** It {reason_text}.")

    # Action buttons: simulate Start / Save
    start_col, save_col = st.columns(2)
    with start_col:
        if st.button("▶️ Start Module"):
            st.success(f"Great choice! Launching **{top['module_id']} – {top['title']}** (simulated).")
    with save_col:
        if st.button("📌 Save for Later"):
            if top["module_id"] not in st.session_state.saved_modules:
                st.session_state.saved_modules.append(top["module_id"])
            st.info(f"Saved **{top['module_id']} – {top['title']}** to your list.")

    st.markdown("---")
    st.markdown("**Ask or refine your recommendation:**")
    user_msg = st.text_input("e.g., 'shorter', 'easier', 'more advanced', 'less security, more communication'")

    if st.button("Ask Assistant"):
        msg = (user_msg or "").lower().strip()
        reply = ""

        # Filtered suggestions based on simple rules
        filtered = scored.copy()

        if "short" in msg or "shorter" in msg:
            filtered = filtered.sort_values(["duration_min", "FinalScore"], ascending=[True, False])
            reply = "You asked for something shorter. Here are a few high-scoring short options:\n\n"
        elif "easy" in msg or "easier" in msg:
            filtered = filtered.sort_values(["DFS", "FinalScore"], ascending=[False, False])
            reply = "You asked for something easier or well within your comfort zone. Try these modules:\n\n"
        elif "hard" in msg or "advanced" in msg or "challenge" in msg:
            filtered = filtered.sort_values(["DFS", "FinalScore"], ascending=[True, False])
            reply = "You’re looking for a challenge. These modules push your difficulty level more:\n\n"
        elif "communication" in msg:
            filtered = filtered[filtered["topic"] == "Communication"]
            reply = "Focusing on communication-related content. Here are some options:\n\n"
        elif "security" in msg:
            filtered = filtered[filtered["topic"] == "Security"]
            reply = "Focusing on security-related modules. These match that topic:\n\n"
        else:
            reply = ("Based on your message, I suggest starting with the primary recommendation above, "
                     "but here are the top few modules ranked for you:\n\n")

        # Show top 3 from filtered
        top_n = filtered.head(3)
        for _, row in top_n.iterrows():
            reply += f"- **{row['module_id']} – {row['title']}** ({row['type']}, " \
                     f"{row['duration_min']:.0f} min, Score {row['FinalScore']:.3f})\n"

        st.markdown("**Assistant Response:**")
        st.info(reply)
