# Network files used by the logged runs

The Fossolo and ZJ runs in `logs/` read two network files that were later corrected against their
EPANET sources.

- `Fossolo_WDN_Water_Consumption.txt` held Apulia's demands (J-1 to J-23 and T-1 copied from
  Apulia, J-24 to J-36 set to Apulia's J-23 value), not those of `fossolo.inp`.
- `ZJ_WDN_Edges.txt` had 6 repeated rows, lacked 10 pipes of `Zhi Jiang.inp` and had 8 edges that
  are not in it.

This folder keeps the Fossolo and ZJ files as the runs read them, in the layout
`src.network.WDN_network_data` expects, so the logged energies can still be checked
(`tests/integration/test_pipeline.py`). The Fossolo and ZJ results in `logs/` therefore describe
the old network data, and the corrected files in `Data/WDN_Data` give different optima. The
Apulia and Modena runs used the files that are still in `Data/WDN_Data`.
