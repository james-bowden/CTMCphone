"""
phone-ctmc — model iPhone Screen Time as a continuous-time Markov chain.

Modules, roughly in pipeline order:

    paths        where the project may write, and with what permissions
    collect      daily launchd job: Biome App.InFocus -> SQLite
    normalize    raw intervals -> a clean CTMC state path
    ctmc         estimator, stationary distribution, P(t), sampler, elimination
    diagnostics  do the model's assumptions hold?
    interactive  the offline explorer  (out/index.html)
    report       the static statistical report  (out/report.html)
    names        bundle id -> the name you see on your phone; state grouping
    icons        app icon cache; the only module that touches the network
    install      LaunchAgent install / status / uninstall
    demo         builds the simulated example in docs/

Every entry point runs as a module, e.g. `python -m phone_ctmc.collect`.
"""

__version__ = "0.1.0"
