def gpu_pci_bus(device):
    import ctypes as c
    driver = c.CDLL("libcuda.so.1")
    bus = c.create_string_buffer(32)
    if driver.cuDeviceGetPCIBusId(bus, len(bus), device) or not bus.value:
        raise RuntimeError("CUDA device PCI identity unavailable")
    return bus.value.decode().lower()


def queue_assignment(queues, swap_pairs=False):
    if queues not in (1, 2) or (swap_pairs and queues != 1):
        raise ValueError("invalid queue count for rank-to-QID mapping")
    return {str(i): (i ^ int(swap_pairs)) + 1 for i in range(8 * queues)}
