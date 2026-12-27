# CLAUDE.md

## What this is
Python simulations of "Bringing Network Coding into Multi-Robot Systems" (IROS 2026, arXiv 2603.17472):
how UDP, SR-ARQ and AC-RLNC (network coding) change (1) cooperative localization of 10 robots with an
extended Kalman filter and (2) the abort decision in an overtaking manoeuvre. No ROS, no GPU, no training.

## Layout
- `ProtocolBase.py`: `udp_run_n`, `sr_arq_run_n`, `acrlnc_run_n` (localization), `sr_arq_overtake`, `acrlnc_overtake`.
  They return delays per packet in robot time slots, -1 = not delivered.
- `SR_ARQ/main.py`: selective repeat, one packet per slot, in-order delivery.
- `MH_NC/`: AC-RLNC as a simpy simulation; `run/run_all.py` is the entry, `utils/config.py` is rewritten at run time.
- `RobotSimulationKalman.py`, `KalmanFilter.py`, `KalmanWithDelay.py` (I-ReE): robots and estimators.
- `PlotStatisticsLocalization.py` (Fig. 3), `PlotStatisticsOvertake.py` (Fig. 4), `ArcOvertakeSim.py` (abort deadline).
- `MH_NC/PastResults/Demo1..4_BEC`: stored AC-RLNC results for erasure rates 0.2, 0.4, 0.6, 0.8.

## Docker
- `Dockerfile`, `.dockerignore`, `docker/replicate.py`. Build and commands: header of the Dockerfile.
- `replicate.py` works on a private copy and lists at its top what it applies from outside.

<!-- osrr-prebuilt-image -->
- Prebuilt image (instead of building): the fork's GitHub Actions workflow (`.github/workflows/osrr-docker.yml`)
  builds this Dockerfile on every push to `osrr-replication` and publishes it as a public package (linux/amd64):
  `docker pull ghcr.io/opensourceroboticsrepos/anilzaher__network-coding-mrs:demo`
  `docker tag ghcr.io/opensourceroboticsrepos/anilzaher__network-coding-mrs:demo osrr/anilzaher__network-coding-mrs:demo`
  then use the same `docker run` command as above. The demo itself still runs locally (data/GPU as noted above).

## Things to know
- A new BEC simulation from the published scripts stops with `NameError: name 's' is not defined`.
- The overtaking results folder `OT` is not published; `load_sim = True` cannot work, simulate instead.
- The stored results come from the erasure generator with `r = 1000`, not the published `r = 100`.
