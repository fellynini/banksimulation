import random
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from bank import sample_service_time

st.set_page_config(
    page_title="Bank Queueing Service-Time Simulation", layout="wide"
)

st.title("Bank Queueing Simulation: Service Time Distribution Comparison")
st.caption(
    "Connected directly to bank.py (SimPy discrete-event model) for report"
    " verification and live classroom demonstration."
)

# --- Sidebar Controls ---
st.sidebar.header("Simulation Parameters")

sim_time = st.sidebar.number_input(
    "Simulation Horizon (minutes)",
    min_value=120,
    max_value=1440,
    value=480,
    step=60,
)
num_tellers = st.sidebar.slider(
    "Number of Tellers (c)", min_value=1, max_value=8, value=2, step=1
)
mean_interarrival = st.sidebar.number_input(
    "Mean Inter-Arrival Time (min)",
    min_value=0.5,
    max_value=15.0,
    value=2.5,
    step=0.1,
)
mean_service = st.sidebar.number_input(
    "Target Mean Service Time (min)",
    min_value=0.5,
    max_value=15.0,
    value=4.0,
    step=0.1,
)
replications = st.sidebar.slider(
    "Replications per Distribution", min_value=10, max_value=100, value=40, step=5
)
base_seed = st.sidebar.number_input(
    "Base Random Seed", min_value=1, max_value=10000, value=500, step=1
)

all_distributions = ["Exponential", "Lognormal", "Normal (Low Spread)"]
selected_distributions = st.sidebar.multiselect(
    "Service Time Distributions to Compare",
    options=all_distributions,
    default=all_distributions,
)

# Create tabs for interactive analysis and visual demonstration
tab_analysis, tab_visual_demo = st.tabs(
    ["📊 Statistical Analysis & Comparison", "🎥 Live System Animation"]
)

with tab_analysis:
  if not selected_distributions:
    st.warning("Select at least one service time distribution in the sidebar.")
  else:
    from bank import simulate_distribution

    @st.cache_data(show_spinner="Running discrete-event bank replications...")
    def run_comparison(
        distributions_tuple,
        sim_horizon,
        tellers_count,
        interarrival_mean,
        service_mean,
        reps,
        seed_start,
    ):
      rows = []
      for dist in distributions_tuple:
        for r in range(reps):
          row = simulate_distribution(
              dist_name=dist,
              sim_time=int(sim_horizon),
              num_tellers=int(tellers_count),
              mean_interarrival=float(interarrival_mean),
              mean_service=float(service_mean),
              seed=int(seed_start) + r,
          )
          row["rep"] = r + 1
          rows.append(row)
      return pd.DataFrame(rows)

    df = run_comparison(
        tuple(selected_distributions),
        sim_time,
        num_tellers,
        mean_interarrival,
        mean_service,
        replications,
        base_seed,
    )

    # --- Summary Table ---
    summary = (
        df.groupby("distribution")[
            [
                "realized_mean_service",
                "realized_sd_service",
                "avg_wait_min",
                "p95_wait_min",
                "avg_system_min",
                "utilization",
            ]
        ]
        .agg(["mean", "std"])
        .reindex(selected_distributions)
        .round(2)
    )

    # --- KPI Cards ---
    st.subheader("Key Takeaways Across Selected Distributions")
    cols = st.columns(len(selected_distributions))
    for idx, dist in enumerate(selected_distributions):
      sub = df[df["distribution"] == dist]
      avg_w = sub["avg_wait_min"].mean()
      p95_w = sub["p95_wait_min"].mean()
      util = sub["utilization"].mean()
      with cols[idx]:
        st.markdown(f"**{dist}**")
        st.metric("Avg Queue Wait", f"{avg_w:.2f} min")
        st.metric("95th-Pct Wait", f"{p95_w:.2f} min")
        st.caption(f"Avg Teller Utilization: {util:.2f}")

    st.divider()

    # --- Charts Side by Side ---
    col_left, col_right = st.columns(2)

    with col_left:
      st.subheader("Average vs. 95th-Percentile Queue Wait")
      grouped_wait = (
          df.groupby("distribution")[["avg_wait_min", "p95_wait_min"]]
          .mean()
          .reindex(selected_distributions)
      )
      x = np.arange(len(selected_distributions))
      width = 0.35

      fig1, ax1 = plt.subplots(figsize=(6.5, 4.2))
      ax1.bar(
          x - width / 2, grouped_wait["avg_wait_min"], width, label="Average Wait"
      )
      ax1.bar(
          x + width / 2,
          grouped_wait["p95_wait_min"],
          width,
          label="95th Percentile Wait",
      )
      ax1.set_xticks(x)
      ax1.set_xticklabels(selected_distributions, rotation=12, ha="right")
      ax1.set_ylabel("Wait Time in Queue (minutes)")
      ax1.set_title("Wait Times by Service Distribution")
      ax1.legend()
      plt.tight_layout()
      st.pyplot(fig1)
      plt.close(fig1)

    with col_right:
      st.subheader("Service Variability (SD) vs. Teller Utilization")
      grouped_metrics = (
          df.groupby("distribution")[["realized_sd_service", "utilization"]]
          .mean()
          .reindex(selected_distributions)
      )

      fig2, ax2 = plt.subplots(figsize=(6.5, 4.2))
      ax2.bar(
          selected_distributions,
          grouped_metrics["realized_sd_service"],
          width=0.45,
      )
      ax2.set_ylabel("Realized Service SD (minutes)")
      ax2.set_title("Service Time Spread (Variability)")
      plt.xticks(rotation=12, ha="right")

      ax2_twin = ax2.twinx()
      ax2_twin.plot(
          selected_distributions,
          grouped_metrics["utilization"],
          marker="o",
          linewidth=2,
          color="orange",
      )
      ax2_twin.set_ylabel("Teller Utilization (fraction)")
      ax2_twin.set_ylim(0, 1.1)

      plt.tight_layout()
      st.pyplot(fig2)
      plt.close(fig2)

    st.subheader("Replication Summary Table (Mean and SD)")
    st.dataframe(summary, use_container_width=True)

    csv_bytes = summary.to_csv().encode("utf-8")
    st.download_button(
        label="Download Summary CSV",
        data=csv_bytes,
        file_name="dashboard_distribution_summary.csv",
        mime="text/csv",
    )

with tab_visual_demo:
  st.subheader("Live Bank System Visual Simulation")
  st.markdown(
      "Watch customers arrive, wait in the FIFO queue, and get served by"
      " tellers in real-time."
  )

  demo_dist = st.selectbox(
      "Select Service Distribution for Live Animation",
      ["Exponential", "Lognormal", "Normal (Low Spread)"],
  )
  play_speed = st.slider("Animation Speed (Multiplier)", 0.2, 3.0, 1.0)

  col_play, col_stop = st.columns([1, 6])
  run_live = col_play.button("▶ Start Simulation")

  if run_live:
    # Live mini-simulation with graphical display
    rng_live = random.Random(base_seed)
    current_time = 0.0
    queue = []
    tellers_state = [{"id": i + 1, "busy_until": 0.0, "cust": None} for i in range(num_tellers)]
    customer_counter = 0
    next_arrival = rng_live.expovariate(1.0 / mean_interarrival)

    metrics_area = st.empty()
    animation_area = st.empty()
    log_area = st.empty()

    served_count = 0
    total_wait = 0.0

    # Step-by-step loop
    for step in range(50):  # Simulate 50 events
      time.sleep(0.6 / play_speed)

      # Advance time to next event
      if not queue and all(t["busy_until"] <= current_time for t in tellers_state):
        current_time = next_arrival
      else:
        current_time += rng_live.uniform(0.5, 1.5)

      # Handle departures
      for t in tellers_state:
        if t["busy_until"] > 0 and t["busy_until"] <= current_time:
          served_count += 1
          t["busy_until"] = 0.0
          t["cust"] = None

      # Handle arrivals
      while next_arrival <= current_time:
        customer_counter += 1
        queue.append({"id": customer_counter, "arrival": next_arrival})
        next_arrival += rng_live.expovariate(1.0 / mean_interarrival)

      # Allocate free tellers
      for t in tellers_state:
        if t["busy_until"] == 0.0 and queue:
          cust = queue.pop(0)
          wait = current_time - cust["arrival"]
          total_wait += wait
          s_time = sample_service_time(rng_live, demo_dist, mean_service)
          t["busy_until"] = current_time + s_time
          t["cust"] = cust["id"]

      # Update Visual UI
      with metrics_area.container():
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Simulated Time", f"{current_time:.1f} min")
        m2.metric("Queue Length", f"{len(queue)} customers")
        m3.metric("Served Customers", f"{served_count}")
        avg_w_so_far = total_wait / max(served_count, 1)
        m4.metric("Avg Wait (Current)", f"{avg_w_so_far:.2f} min")

      with animation_area.container():
        # Build graphical layout
        st.markdown("---")
        st.markdown("### 🏦 BANK FLOOR LIVE VIEW")

        # Waiting area
        queue_icons = "".join(["👤 " for _ in range(len(queue))]) or "*(Empty Line)*"
        st.markdown(f"**🚪 Entrance & Waiting Queue (FIFO):** [{len(queue)} in line]")
        st.info(f"🚶 Queue Line: {queue_icons}")

        # Tellers visual
        st.markdown("**カウンター Server Stations (Tellers):**")
        t_cols = st.columns(num_tellers)
        for idx, t in enumerate(tellers_state):
          with t_cols[idx]:
            is_busy = t["cust"] is not None
            status_color = "🔴 BUSY" if is_busy else "🟢 IDLE"
            cust_text = f"Serving Cust #{t['cust']}" if is_busy else "Waiting..."
            st.markdown(
                f"""
                <div style="border:2px solid {'#FF4B4B' if is_busy else '#28A745'}; padding:12px; border-radius:8px; background-color:{'#FFF0F0' if is_busy else '#F0FFF0'}; text-align:center;">
                  <h4>Teller {t['id']}</h4>
                  <strong>{status_color}</strong><br/>
                  <small>{cust_text}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("---")

    st.success("Live simulation sequence completed!")