from seed_emulator import (
    makeEmulatorBaseWith5StubASAndHosts,
    createInternetExchange,
    createAutonomousSystem,
    BgpAttackerComponent,
    BgpAttackerInjectorHook,
    joinInternetExchange,
    joinNetwork,
    getInternetExchanges,
    setInternetExchange,
    shouldMerge,
    createEmulation,
    Emulator
)
import os

def create_stub_as_with_web_server_and_router():
    as_name = "StubAS"
    asn = 65001
    as_obj = createAutonomousSystem(as_name, asn)
    
    # Create a web server host
    web_server = as_obj.createHost("web-server", "192.168.1.10")
    web_server.addService("http", 80)
    
    # Create a router
    router = as_obj.createHost("router", "192.168.1.1")
    
    return as_obj, web_server, router

def setup_network_topology():
    # Create base emulator with stub ASes
    emulator = makeEmulatorBaseWith5StubASAndHosts()
    
    # Create three Internet Exchanges
    iex1 = createInternetExchange("IX1", 64512)
    iex2 = createInternetExchange("IX2", 64513)
    iex3 = createInternetExchange("IX3", 64514)
    
    # Create two main Autonomous Systems
    main_as1 = createAutonomousSystem("MainAS1", 65002)
    main_as2 = createAutonomousSystem("MainAS2", 65003)
    
    # Create routers for main ASes
    router1 = main_as1.createHost("main-router1", "10.0.0.1")
    router2 = main_as2.createHost("main-router2", "10.0.0.2")
    
    # Create networks
    network1 = main_as1.createNetwork("Net1", "10.0.0.0/24")
    network2 = main_as2.createNetwork("Net2", "10.0.1.0/24")
    
    # Join main ASes to networks
    main_as1.joinNetwork(network1)
    main_as2.joinNetwork(network2)
    
    # Join main ASes to Internet Exchanges
    main_as1.joinInternetExchange(iex1)
    main_as2.joinInternetExchange(iex2)
    
    # Create private peerings between main ASes
    main_as1.addPrivatePeering(main_as2)
    main_as2.addPrivatePeering(main_as1)
    
    # Create stub ASes and join them to exchanges
    for i in range(5):
        stub_as = createAutonomousSystem(f"StubAS{i+1}", 65004 + i)
        stub_router = stub_as.createHost(f"stub-router{i+1}", f"192.168.{i+1}.1")
        
        # Join to different exchanges based on index
        if i % 3 == 0:
            stub_as.joinInternetExchange(iex1)
        elif i % 3 == 1:
            stub_as.joinInternetExchange(iex2)
        else:
            stub_as.joinInternetExchange(iex3)
        
        # Join to networks
        stub_as.joinNetwork(stub_as.createNetwork(f"StubNet{i+1}", f"192.168.{i+1}.0/24"))
    
    # Create BGP Attacker
    attacker_as = createAutonomousSystem("BGPAttacker", 65009)
    attacker_router = attacker_as.createHost("attacker-router", "172.16.0.1")
    
    # Hijack certain prefixes
    hijacked_prefix = "192.168.100.0/24"
    attacker_as.addHijackedPrefix(hijacked_prefix)
    
    # Join attacker to an Internet Exchange
    attacker_as.joinInternetExchange(iex3)
    
    # Create BGP Attacker Component
    attacker_component = BgpAttackerComponent(attacker_as, hijacked_prefix)
    
    # Merge attacker with emulator
    hook = BgpAttackerInjectorHook(attacker_component)
    emulator.mergeComponent(hook)
    
    # Set internet exchange for routing
    setInternetExchange(emulator, iex1)
    
    return emulator

def compile_emulator_to_docker(emulator, output_dir):
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Create emulation object
    emulation = createEmulation(emulator)
    
    # Compile to Docker
    docker_path = os.path.join(output_dir, "emulator_container")
    emulation.compileToDocker(docker_path)
    
    return docker_path

if __name__ == "__main__":
    output_directory = "./emulator_output"
    
    # Setup the network topology
    emulator = setup_network_topology()
    
    # Compile the emulator
    docker_result = compile_emulator_to_docker(emulator, output_directory)
    
    print(f"Emulator compiled successfully to: {docker_result}")