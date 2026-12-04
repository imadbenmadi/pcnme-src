# PCNME, explained with animations

These pages explain how PCNME works, one model at a time, with real numbers from the design and the runs. Each one
is a single HTML file with everything inside it: download it and open it in any browser, no server or internet
needed (fonts fall back to the system's when offline).

They are written to be read in this order.

| Page | What it shows |
| --- | --- |
| [`pcnme-city.html`](pcnme-city.html) | The whole system at a glance: cars driving through four fog zones, tasks being uploaded, placed (here, a neighbour or the cloud) and their results finding the car, with the decision behind every placement. Start here. |
| [`pcnme-latency-trace.html`](pcnme-latency-trace.html) | Where the time goes: 100 tasks followed one by one through upload, forwarding, queue, run and return, with the full calculation of each latency. |
| [`pcnme-energy-trace.html`](pcnme-energy-trace.html) | Where the energy goes: forwarding, execution and return for each task, the reference energy, and how the energy cost is capped. |
| [`fog-node-queue-lab.html`](fog-node-queue-lab.html) | Inside one fog node: GPU and CPU slots, the hard-first, earliest-deadline-first queue, skips and aborts, and the water-level estimate of the queue wait. Play with the load and watch it break. |
| [`nsga/pcnme-nsga2-explained.html`](nsga/pcnme-nsga2-explained.html) | NSGA-II from the ground up: seeds, windows, genes, plans, one generation (tournament, crossover, mutation), ranks and crowding, the knee, the weight w and the demonstrations. |
| [`nsga/pcnme-nsga2-link.html`](nsga/pcnme-nsga2-link.html) | One picture that links gene → plan → Pareto front → knee → slope → w. |
| [`nsga/pcnme-nsga2-runs.html`](nsga/pcnme-nsga2-runs.html) | The NSGA-II stage of each scenario as it ran: six windows of 800 plans each, side by side, their fronts and knees, and how all windows give one w*. |
| [`PCNME-NSGA2-windows-table.pdf`](PCNME-NSGA2-windows-table.pdf) | Every NSGA-II window of the grid map in two printable tables: seed, tasks, front size, knee weight, demonstrations and time. |
| [`rl/pcnme-rl-explained.html`](rl/pcnme-rl-explained.html) | The learner, after NSGA-II: how the knee's w\* becomes the reward, how every front plan becomes demonstrations, the 48 inputs, the D3QN, the double-DQN target with a time-based discount, DQfD pretraining, online learning with a replay buffer, and the real cold-start curves of S3 on the grid. |

**Real or illustrative?** Every page says so where it matters. The numbers (run times, energies, deadlines, link
speeds, the knee weights) are the real ones from `config/default.yaml` and the result files. Some motions are drawn to
show the idea; for example, the clouds of tried plans in the NSGA-II pages are illustrative, while the fronts' sizes,
knees and weights are real.

`city v0/` is an earlier version of the city page, kept for the record.
