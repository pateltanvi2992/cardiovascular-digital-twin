# Personal cardiovascular digital twin

Open index.html locally. To publish, upload index.html, dashboard.js, series.js and README.md together at the top level of a new GitHub repository. In Settings → Pages select Deploy from a branch, main, /(root), Save.

This browser demo replays a simulated participant. The series.js file contains 120 daily rows per measurement in the order reading, simulated truth, filtered level and slope. The original Python AdaptiveKalman filter generated the estimates. Projections extend the current slope. The example uses synthetic data and is independent of the manuscript validation cohorts.

No backend, accounts, database or clinical prediction model are included. Keep the original project archive, settings, private data and credentials outside this repository.
