"""Forward token traces through the versioned vLLM completion adapter."""
from load_server import enable_replay

if __name__=='__main__':
    from five_seconds import install_ready_clock
    install_ready_clock()
    enable_replay()
    from vllm.entrypoints.launchers.api_server.entry import main
    main()
