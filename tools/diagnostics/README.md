# Optional diagnostics

Run `python3 tools/diagnostics --help` from the repository root. The serving plugin does not import these tools.

| Subcommand | Input and interpretation |
|---|---|
| `doctor` | Local software versions, GPU models, memory and NVMe capacities. Omits GPU IDs, device names, PCI addresses and hostname. |
| `config FILE --layers 36 --tp 8` | Read an injected model's engram.json and report the one-based blocks and half-open head ranges owned by each rank. |
| `address-spacing FILE --qd 2` | Read JSON such as `{"rank0":[1,2,4]}`. Compute gaps and spans within each stream in bytes. LBAs default to 512-byte sectors. |
| `window --layers 36 --blocks 2 15 --n 3 --heads 8 --dp 1 --tokens 128 --forward-ms 20 --miops 2 --saving 80` | Estimate exposed time at uniform layer cost and constant IOPS. Savings are a percentage. |
| `ssd-read FILE --span-mib 4 --seconds 1 --warmup 0` | Run a read-only Linux AIO check on an existing, populated regular file. Requires cc and a filesystem with direct I/O support. |

The window estimate and Linux AIO check are exploratory tools. Figure 4 uses the separate measurement code in experiments/ssd. Keep local traces, hardware reports and job directories outside the repository.
