# V16: ClusterM=8 full-B multicast and M=128 transpose coverage

V16 starts from `v15-cluster4-fullb` and adds persistent ClusterM=8 pingpong candidates for TileN=128. These candidates use full-B TMA multicast from cluster rank 0, distinct mode IDs, cluster occupancy checks, and `_cluster8_pingpong..._full_b_multicast` labels. ClusterM=8 rejects nonpersistent candidates and any TileN other than 128.

The `smallm_transpose` tuner and runtime ABI now accept TileN=16 variants (modes 0-9) through M=128. TileN=8 variants (modes 10-19) remain limited to M=16. The fixed smallM entrypoint is unchanged. Stage generation and retention keep V15 semantics.

This is a source-only experiment branch; H100 builds and measurements are not included.
