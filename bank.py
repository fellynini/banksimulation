import random
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import simpy


def sample_service_time(rng, dist_name, mean_service=4.0):
  """Sample positive service duration with matched mean across distributions."""
  if dist_name == "Exponential":
    return rng.expovariate(1.0 / mean_service)

  elif dist_name == "Lognormal":
    # Right-skewed service duration with matched theoretical mean:
    # E[X] = exp(m + sigma_ln^2 / 2) = mean_service
    sigma_ln = 0.75
    m = np.log(mean_service) - 0.5 * (sigma_ln**2)
    return float(np.clip(rng.lognormvariate(m, sigma_ln), 0.2, 60.0))

  elif dist_name == "Normal (Low Spread)":
    # Lower variability around the same mean, clipped to stay positive
    sd = 1.5
    return float(np.clip(rng.gauss(mean_service, sd), 0.2, 60.0))

  else:
    raise ValueError(f"Unknown distribution: {dist_name}")


def simulate_distribution(
    dist_name,
    sim_time=480,
    num_tellers=2,
    mean_interarrival=2.5,
    mean_service=4.0,
    seed=42,
):
  """Run a single discrete-event bank day for a given service distribution."""
  rng = random.Random(seed)
  env = simpy.Environment()
  tellers = simpy.Resource(env, capacity=num_tellers)

  waits = []
  system_times = []
  service_durations = []
  busy_time = 0.0

  def customer(env):
    nonlocal busy_time
    arrival = env.now
    with tellers.request() as req:
      yield req
      wait = env.now - arrival
      s_time = sample_service_time(rng, dist_name, mean_service=mean_service)

      yield env.timeout(s_time)
      departure = env.now

      waits.append(wait)
      system_times.append(departure - arrival)
      service_durations.append(s_time)
      busy_time += s_time

  def arrivals(env):
    while True:
      yield env.timeout(rng.expovariate(1.0 / mean_interarrival))
      env.process(customer(env))

  env.process(arrivals(env))
  env.run(until=sim_time)

  return {
      "distribution": dist_name,
      "avg_wait_min": float(np.mean(waits)) if waits else 0.0,
      "p95_wait_min": float(np.percentile(waits, 95)) if waits else 0.0,
      "avg_system_min": float(np.mean(system_times)) if system_times else 0.0,
      "realized_mean_service": (
          float(np.mean(service_durations)) if service_durations else 0.0
      ),
      "realized_sd_service": (
          float(np.std(service_durations, ddof=1))
          if len(service_durations) > 1
          else 0.0
      ),
      "utilization": busy_time / (sim_time * num_tellers),
  }


def main():
  distributions = ["Exponential", "Lognormal", "Normal (Low Spread)"]
  replications = 40
  all_rows = []

  for dist in distributions:
    for r in range(replications):
      row = simulate_distribution(dist, seed=500 + r)
      row["rep"] = r + 1
      all_rows.append(row)

  df = pd.DataFrame(all_rows)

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
      .round(2)
  )

  print("\n=== Simulation Summary Across 40 Replications ===")
  print(summary.to_string())
  summary.to_csv("distribution_summary.csv")

  # Side-by-side plot: Average Wait vs 95th-Percentile Wait
  grouped = df.groupby("distribution")[["avg_wait_min", "p95_wait_min"]].mean()
  grouped = grouped.loc[distributions]

  x = np.arange(len(distributions))
  width = 0.35

  plt.figure(figsize=(8, 4.8))
  plt.bar(x - width / 2, grouped["avg_wait_min"], width, label="Average Wait")
  plt.bar(
      x + width / 2, grouped["p95_wait_min"], width, label="95th Percentile Wait"
  )
  plt.xticks(x, distributions)
  plt.ylabel("Wait Time in Queue (minutes)")
  plt.title("Impact of Service Time Distribution on Customer Wait Times")
  plt.legend()
  plt.tight_layout()
  plt.savefig("service_distributions_wait.png", dpi=300)
  plt.close()
  print("\nSaved 'service_distributions_wait.png' and 'distribution_summary.csv'.")


if __name__ == "__main__":
  main()